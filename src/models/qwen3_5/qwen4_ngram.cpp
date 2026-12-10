#include "models/qwen3_5/qwen4_ngram.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

#include "quant/quant.h"
#include "util/error.h"
#include "util/log.h"
#include "util/mmap_file.h"
#include "util/parallel.h"
#include "util/timer.h"

namespace xs::qwen3_5 {
namespace {

// transformers' constants (_SPLITMIX_*, _PRIME_1) and derivations (_splitmix64, _build_layer_multipliers,
// _find_nth_prime_after), in unsigned 64-bit arithmetic as Python's masked integers are.
constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kM1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kM2 = 0x94D049BB133111EBULL;
constexpr uint64_t kPrime1 = 10007;

uint64_t splitmix64(uint64_t v) {
    v += kGamma;
    v = (v ^ (v >> 30)) * kM1;
    v = (v ^ (v >> 27)) * kM2;
    return v ^ (v >> 31);
}

bool is_prime(int64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

// The first prime above `after`, then `count - 1` more: the count-th prime above it.
int64_t nth_prime_after(int64_t after, int64_t count) {
    int64_t p = after;
    for (int64_t i = 0; i < count; ++i) {
        ++p;
        while (!is_prime(p))
            ++p;
    }
    return p;
}

// A checkpoint's int64 buffer, when it has it.
std::vector<int64_t> int64_buffer(const WeightStore& weights, const std::string& name) {
    const TensorView* t = weights.find(name);
    if (t == nullptr) return {};
    XS_CHECK(t->dtype == DType::I64 && t->shape.size() == 1, "qwen4: ", name, " is ", dtype_name(t->dtype),
             dims_to_string(t->shape), ", expected an int64 vector");
    std::vector<int64_t> v(static_cast<size_t>(t->numel()));
    std::memcpy(v.data(), t->data, v.size() * sizeof(int64_t));
    return v;
}

// torch.remainder for a positive divisor: in [0, b).
int64_t floor_mod(int64_t a, int64_t b) {
    const int64_t r = a % b;
    return r < 0 ? r + b : r;
}

// A step's rows are read on the calling thread up to this many (a decode step's 16 a token, a speculative verify's):
// waking the pool costs more than reading them (docs/decisions/0047, round 2). Past it, on up to kRowThreads of the
// pool, at least kRowsPerThread rows each.
constexpr int64_t kOneThreadRows = 1024;
constexpr int64_t kRowThreads = 32;
constexpr int64_t kRowsPerThread = 64;

}  // namespace

NgramHash::NgramHash(const Ngram& cfg, int64_t vocab_size) : cfg_(cfg) {
    XS_CHECK(cfg.layer >= 0 && cfg.size >= 2, "qwen4: an n-gram table needs an n-gram embedding in the config");
    // Multipliers: odd, below (2^63 - 1) / vocab so a token id times one stays below 2^63. The model has one n-gram
    // layer (ple_layer_index 0).
    const auto max_long = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t half_bound =
        std::max<uint64_t>(1, max_long / static_cast<uint64_t>(std::max<int64_t>(vocab_size, 1)) / 2);
    const uint64_t base_seed = cfg.seed + kPrime1 * 0;
    for (int64_t i = 0; i < cfg.size; ++i) {
        const uint64_t v = base_seed + kGamma * static_cast<uint64_t>(i + 1);
        multipliers_.push_back(static_cast<int64_t>(2 * (splitmix64(v) % half_bound) + 1));
    }
    int64_t total = 0;
    for (int64_t h = 0; h < cfg.heads(); ++h) {
        sizes_.push_back(nth_prime_after(cfg.vocab_base - 1, h + 1));
        offsets_.push_back(total);
        total += sizes_.back();
    }
    rows_ = (total + cfg.divisible_by - 1) / cfg.divisible_by * cfg.divisible_by;
}

NgramTable::NgramTable(const Ngram& cfg, int64_t vocab_size, const WeightStore& weights, const std::string& prefix)
    : hash_(cfg, vocab_size) {
    head_dim_ = cfg.embed_dim / cfg.heads();
    // The checkpoint's own copies of the constants must agree.
    const std::string E = prefix;
    const auto agree = [&](const std::string& name, const std::vector<int64_t>& ours) {
        const std::vector<int64_t> theirs = int64_buffer(weights, E + name);
        if (!theirs.empty() && theirs != ours) {
            fail("qwen4: ", E, name, " differs from what config.json derives (ngram_vocab_size_base, seed, ",
                 "vocab_size); the hashing would not be the checkpoint's");
        }
    };
    agree("layer_multipliers", hash_.multipliers());
    agree("ngram_heads_vocab_sizes", hash_.head_sizes());
    agree("ngram_heads_offsets", hash_.head_offsets());

    if (weights.contains(E + "ngram_embedding.weight")) {
        names_.push_back(E + "ngram_embedding.weight");
    } else {
        for (int64_t i = 0; i < cfg.shards; ++i)
            names_.push_back(E + "ngram_embedding.shard_" + std::to_string(i) + ".weight");
    }
    XS_CHECK(hash_.rows() % static_cast<int64_t>(names_.size()) == 0, "qwen4: the n-gram table's ", hash_.rows(),
             " rows do not split into ", names_.size(), " shards");
    shard_rows_ = hash_.rows() / static_cast<int64_t>(names_.size());
    for (const std::string& name : names_) {
        const TensorView* t = weights.find(name);
        if (t == nullptr) fail("qwen4: the n-gram table has no ", name, " (", names_.size(), " parts expected)");
        XS_CHECK(t->shape == (Dims{shard_rows_, head_dim_}), "qwen4: ", name, " has shape ", dims_to_string(t->shape),
                 ", expected [", shard_rows_, ", ", head_dim_, "]");
        shards_.push_back(t);
    }
    // The table's pages mapped now: a step's rows fall on pages at random, each a page fault the first time it is read.
    // A table of more than half the host's memory is left to fault its pages in as rows need them: the page cache
    // would not keep it, and reading it whole at load would only push out what the cache holds.
    std::vector<std::pair<const void*, size_t>> parts;
    size_t bytes = 0;
    for (const TensorView* t : shards_) {
        parts.emplace_back(t->data, t->nbytes());
        if (is_quantized(t->dtype)) {
            const auto group_bytes = static_cast<size_t>(t->numel() / t->quant.group) * sizeof(uint16_t);
            parts.emplace_back(t->quant.scales, group_bytes);
            if (t->quant.biases != nullptr) parts.emplace_back(t->quant.biases, group_bytes);
        }
    }
    for (const auto& part : parts) bytes += part.second;
    const size_t memory = host_memory_bytes();
    if (memory > 0 && bytes > memory / 2) {
        log::info("qwen4: the n-gram table's ", bytes >> 20, " MiB are more than half the host's ", memory >> 20,
                  " MiB of memory: its pages are read as steps need them, not at load");
        return;
    }
    Timer timer;
    for (const auto& [data, n] : parts) populate(data, n);
    log::debug("qwen4: the n-gram table's ", bytes >> 20, " MiB mapped in ", static_cast<int>(timer.elapsed_ms()),
               " ms");
}

std::vector<int64_t> NgramHash::ids(std::span<const int32_t> history, std::span<const int32_t> tokens,
                                    int32_t media) const {
    const int64_t context = cfg_.size - 1, heads = cfg_.heads();
    // The tokens the hashes read: `context` before the step (eos where the sequence has none), then the step's.
    std::vector<int64_t> seq(static_cast<size_t>(context), cfg_.eos);
    const size_t keep = std::min(history.size(), static_cast<size_t>(context));
    for (size_t i = 0; i < keep; ++i) {
        const int32_t t = history[history.size() - keep + i];
        seq[static_cast<size_t>(context) - keep + i] = t < 0 ? media : t;
    }
    for (const int32_t t : tokens)
        seq.push_back(t < 0 ? media : t);

    std::vector<int64_t> out(tokens.size() * static_cast<size_t>(heads));
    std::vector<int64_t> shifted(static_cast<size_t>(cfg_.size));
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto at = static_cast<int64_t>(context + i);
        // The token `s` back, or eos when an eos lies between it and this one (a new segment started after it).
        bool cut = false;
        for (int64_t s = 0; s < cfg_.size; ++s) {
            if (s > 0) cut = cut || seq[static_cast<size_t>(at - s)] == cfg_.eos;
            shifted[static_cast<size_t>(s)] = s == 0 ? seq[static_cast<size_t>(at)]
                                              : cut  ? cfg_.eos
                                                     : seq[static_cast<size_t>(at - s)];
        }
        for (int64_t n = 2; n <= cfg_.size; ++n) {
            // Products and XOR in wrapping 64-bit arithmetic, as torch's int64 tensors compute them.
            uint64_t mixed = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(multipliers_[0]);
            for (int64_t p = 1; p < n; ++p) {
                mixed ^= static_cast<uint64_t>(shifted[static_cast<size_t>(p)]) *
                         static_cast<uint64_t>(multipliers_[static_cast<size_t>(p)]);
            }
            for (int64_t h = (n - 2) * cfg_.heads_per_ngram; h < (n - 1) * cfg_.heads_per_ngram; ++h) {
                out[i * static_cast<size_t>(heads) + static_cast<size_t>(h)] =
                    floor_mod(static_cast<int64_t>(mixed), sizes_[static_cast<size_t>(h)]) +
                    offsets_[static_cast<size_t>(h)];
            }
        }
    }
    return out;
}

HostTensor NgramTable::rows(std::span<const int32_t> history, std::span<const int32_t> tokens, int32_t media) const {
    const std::vector<int64_t> id = hash_.ids(history, tokens, media);
    const int64_t heads = hash_.config().heads(), n = static_cast<int64_t>(tokens.size());
    HostTensor out(DType::F32, {n, hash_.config().embed_dim});
    float* dst = out.data<float>();
    const int64_t rows = n * heads;
    const int64_t threads = rows <= kOneThreadRows ? 1 : std::min(kRowThreads, rows / kRowsPerThread);
    parallel_ranges(
        rows,
        [&](int64_t a, int64_t b) {
            for (int64_t k = a; k < b; ++k) {
                const int64_t row = id[static_cast<size_t>(k)];
                quant::read_rows(*shards_[static_cast<size_t>(row / shard_rows_)], row % shard_rows_, 1,
                                 dst + k * head_dim_);
            }
        },
        threads);
    return out;
}

}  // namespace xs::qwen3_5
