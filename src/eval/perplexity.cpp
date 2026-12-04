#include "eval/perplexity.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "util/error.h"
#include "util/half.h"
#include "util/parallel.h"

namespace xs::eval {

namespace {

constexpr char kMagic[4] = {'X', 'S', 'L', 'P'};
constexpr uint32_t kVersion = 1;

void put_u32(std::ofstream& out, uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

uint32_t get_u32(std::ifstream& in, const std::filesystem::path& path) {
    uint32_t v = 0;
    in.read(reinterpret_cast<char*>(&v), sizeof(v));
    if (!in) fail("base file '", path.string(), "' ends inside its header");
    return v;
}

// Log-softmax of one row of logits, in place (-inf stays -inf).
void log_softmax(float* row, int64_t n) {
    float peak = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n; ++i)
        peak = std::max(peak, row[i]);
    double sum = 0;
    for (int64_t i = 0; i < n; ++i)
        sum += std::exp(static_cast<double>(row[i]) - peak);
    const auto shift = static_cast<float>(peak + std::log(sum));
    for (int64_t i = 0; i < n; ++i)
        row[i] -= shift;
}

int64_t argmax(const float* row, int64_t n) {
    return std::max_element(row, row + n) - row;
}

}  // namespace

std::vector<std::vector<int32_t>> make_chunks(std::span<const int32_t> text, std::span<const int32_t> prefix,
                                              int64_t context, int64_t max_chunks) {
    const auto own = static_cast<int64_t>(prefix.size());
    if (context < 4 || context <= own + 1) fail("perplexity: a context of ", context, " tokens is too short");
    const int64_t per = context - own;
    int64_t count = static_cast<int64_t>(text.size()) / per;
    if (max_chunks > 0) count = std::min(count, max_chunks);
    if (count == 0) {
        fail("perplexity: the text has ", text.size(), " tokens, fewer than one chunk of ", context, " (--ctx)");
    }
    std::vector<std::vector<int32_t>> chunks;
    for (int64_t c = 0; c < count; ++c) {
        std::vector<int32_t> chunk(prefix.begin(), prefix.end());
        chunk.insert(chunk.end(), text.begin() + c * per, text.begin() + (c + 1) * per);
        chunks.push_back(std::move(chunk));
    }
    return chunks;
}

BaseWriter::BaseWriter(const std::filesystem::path& path, int64_t vocab,
                       const std::vector<std::vector<int32_t>>& chunks)
    : path_(path), out_(path, std::ios::binary), vocab_(vocab) {
    if (!out_) fail("cannot write the base file '", path.string(), "'");
    XS_CHECK(!chunks.empty(), "base file: no chunks");
    const auto context = static_cast<int64_t>(chunks.front().size());
    out_.write(kMagic, sizeof(kMagic));
    put_u32(out_, kVersion);
    put_u32(out_, static_cast<uint32_t>(vocab));
    put_u32(out_, static_cast<uint32_t>(context));
    put_u32(out_, static_cast<uint32_t>(chunks.size()));
    for (const auto& chunk : chunks) {
        XS_CHECK(static_cast<int64_t>(chunk.size()) == context, "base file: chunks of different lengths");
        out_.write(reinterpret_cast<const char*>(chunk.data()),
                   static_cast<std::streamsize>(chunk.size() * sizeof(int32_t)));
    }
    rows_left_ = static_cast<int64_t>(chunks.size()) * (context - 1 - first_scored(context));
    buffer_.resize(static_cast<size_t>(vocab));
}

void BaseWriter::add(std::span<const float> log_probs) {
    XS_CHECK(static_cast<int64_t>(log_probs.size()) == vocab_, "base file: a row of ", log_probs.size(), " values for ",
             vocab_);
    XS_CHECK(rows_left_ > 0, "base file: more rows than its chunks score");
    for (size_t i = 0; i < log_probs.size(); ++i)
        buffer_[i] = f32_to_f16(log_probs[i]);
    out_.write(reinterpret_cast<const char*>(buffer_.data()), static_cast<std::streamsize>(buffer_.size() * 2));
    --rows_left_;
}

void BaseWriter::finish() {
    XS_CHECK(rows_left_ == 0, "base file: ", rows_left_, " scored rows never came");
    out_.flush();
    if (!out_) fail("writing the base file '", path_.string(), "' failed");
}

BaseReader::BaseReader(const std::filesystem::path& path) : path_(path), in_(path, std::ios::binary) {
    if (!in_) fail("cannot read the base file '", path.string(), "'");
    char magic[4] = {};
    in_.read(magic, sizeof(magic));
    if (!in_ || std::memcmp(magic, kMagic, sizeof(magic)) != 0) {
        fail("'", path.string(), "' is not a base file of xpu-serve perplexity");
    }
    if (const uint32_t v = get_u32(in_, path); v != kVersion) {
        fail("base file '", path.string(), "' is of version ", v, ", this build reads ", kVersion);
    }
    vocab_ = get_u32(in_, path);
    context_ = get_u32(in_, path);
    const uint32_t chunks = get_u32(in_, path);
    for (uint32_t c = 0; c < chunks; ++c) {
        std::vector<int32_t> chunk(static_cast<size_t>(context_));
        in_.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size() * sizeof(int32_t)));
        if (!in_) fail("base file '", path.string(), "' ends inside its tokens");
        chunks_.push_back(std::move(chunk));
    }
    buffer_.resize(static_cast<size_t>(vocab_));
}

void BaseReader::next(std::vector<float>& log_probs) {
    in_.read(reinterpret_cast<char*>(buffer_.data()), static_cast<std::streamsize>(buffer_.size() * 2));
    if (!in_) fail("base file '", path_.string(), "' ends before its last scored row");
    log_probs.resize(buffer_.size());
    for (size_t i = 0; i < buffer_.size(); ++i)
        log_probs[i] = f16_to_f32(buffer_[i]);
}

Summary summarize(std::vector<double> values) {
    Summary s;
    if (values.empty()) return s;
    const auto n = static_cast<double>(values.size());
    double sum = 0, sq = 0;
    for (const double v : values) {
        sum += v;
        sq += v * v;
    }
    s.mean = sum / n;
    s.stderr_mean = values.size() > 1 ? std::sqrt(std::max(0.0, sq / n - s.mean * s.mean) / (n - 1)) : 0.0;
    std::sort(values.begin(), values.end());
    const auto at = [&](double q) { return values[static_cast<size_t>(std::min(n - 1, std::floor(q * (n - 1))))]; };
    s.median = at(0.5);
    s.p99 = at(0.99);
    s.max = values.back();
    return s;
}

double PerplexityReport::perplexity() const {
    return std::exp(nll);
}
double PerplexityReport::base_perplexity() const {
    return std::exp(base_nll);
}

PerplexityReport perplexity(const Model& model, Session& session, const std::vector<std::vector<int32_t>>& chunks,
                            const PerplexityOptions& options, BaseWriter* save, BaseReader* base) {
    XS_CHECK(!chunks.empty(), "perplexity: no chunks");
    XS_CHECK(options.step > 0, "perplexity: a step of ", options.step, " rows");
    const auto context = static_cast<int64_t>(chunks.front().size());
    const int64_t first = first_scored(context);
    if (base != nullptr) {
        XS_CHECK(base->chunks() == chunks, "perplexity: the chunks are not the base file's");
    }
    PerplexityReport report;
    std::vector<double> nll, base_nll, kl, delta_p;
    int64_t same = 0;
    std::vector<float> reference;
    const std::string wanted[] = {"logits"};
    for (const auto& chunk : chunks) {
        XS_CHECK(static_cast<int64_t>(chunk.size()) == context, "perplexity: chunks of different lengths");
        session.reset();
        for (int64_t start = 0; start < context - 1; start += options.step) {
            const int64_t rows = std::min(options.step, context - 1 - start);
            TensorMap inputs, outputs;
            const std::span<const int32_t> fed =
                std::span<const int32_t>(chunk).subspan(static_cast<size_t>(start), static_cast<size_t>(rows));
            const int64_t back = std::min(start, model.token_history());
            std::vector<RotaryPosition> positions(static_cast<size_t>(rows));
            for (int64_t i = 0; i < rows; ++i) {
                const auto at = static_cast<int32_t>(start + i);
                positions[static_cast<size_t>(i)] = {at, at, at};
            }
            model.prepare_step_inputs(std::span<const int32_t>(chunk).subspan(static_cast<size_t>(start - back),
                                                                              static_cast<size_t>(back)),
                                      fed, start, positions, {}, inputs);
            session.run(0, inputs, outputs, wanted);
            HostTensor& logits = outputs.at("logits");
            XS_CHECK(logits.rank() == 2 && logits.dim(0) == rows, "perplexity: the program gives logits of ",
                     logits.dim(0), " rows for ", rows, " (it must give every row's: Model::batch_graph)");
            const int64_t vocab = logits.dim(1);
            if (base != nullptr) {
                XS_CHECK(base->vocab() == vocab, "perplexity: the base file's vocabulary is ", base->vocab(),
                         " tokens, this model's ", vocab);
            }
            const int64_t from = std::max(start, first);
            if (from >= start + rows) continue;
            auto* data = logits.data<float>();
            parallel_ranges(start + rows - from, [&](int64_t a, int64_t b) {
                for (int64_t r = a; r < b; ++r)
                    log_softmax(data + (from - start + r) * vocab, vocab);
            });
            for (int64_t r = from; r < start + rows; ++r) {
                const float* lq = data + (r - start) * vocab;
                const int32_t next = chunk[static_cast<size_t>(r + 1)];
                nll.push_back(-lq[next]);
                if (save != nullptr) save->add(std::span<const float>(lq, static_cast<size_t>(vocab)));
                if (base == nullptr) continue;
                base->next(reference);
                const float* lp = reference.data();
                // Renormalized: the f16 rounding of the stored values would otherwise move the KL by their sum's
                // error (about 1e-4 for a flat distribution), more than a q8 pack moves it.
                double z = 0;
                for (int64_t i = 0; i < vocab; ++i)
                    z += std::exp(static_cast<double>(lp[i]));
                const double log_z = std::log(z);
                double d = 0;
                for (int64_t i = 0; i < vocab; ++i) {
                    if (std::isinf(lp[i])) continue;  // the base rules the token out: no mass
                    const double l = static_cast<double>(lp[i]) - log_z;
                    d += std::exp(l) * (l - lq[i]);
                }
                kl.push_back(std::max(0.0, d));
                base_nll.push_back(-lp[next]);
                same += argmax(lp, vocab) == argmax(lq, vocab) ? 1 : 0;
                delta_p.push_back(std::exp(static_cast<double>(lq[next])) - std::exp(static_cast<double>(lp[next])));
            }
        }
        ++report.chunks;
    }
    if (save != nullptr) save->finish();
    report.scored = static_cast<int64_t>(nll.size());
    const Summary s = summarize(nll);
    report.nll = s.mean;
    report.nll_stderr = s.stderr_mean;
    if (base != nullptr) {
        report.compared = true;
        report.base_nll = summarize(base_nll).mean;
        report.kl = summarize(kl);
        report.same_top = static_cast<double>(same) / static_cast<double>(report.scored);
        double sq = 0;
        for (const double d : delta_p)
            sq += d * d;
        report.rms_delta_p = std::sqrt(sq / static_cast<double>(delta_p.size()));
    }
    return report;
}

}  // namespace xs::eval
