#include "models/tiny_asr/tiny_asr.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "tokenizer/unicode.h"
#include "tokenizer/utf8.h"
#include "util/error.h"
#include "util/parallel.h"

namespace xs::tiny_asr {
namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr int kWinLen = 400;
constexpr int kHopLen = 160;
constexpr int kFftSize = 512;
constexpr int kHalfFft = kFftSize / 2;
constexpr int32_t kEouToken = 12;
constexpr double kFrameSec = 0.04;  // 25 Hz encoder output
constexpr double kTransducerLagSec = 0.32;

double mel_scale(double hz) { return 1127.0 * std::log(1.0 + hz / 700.0); }

struct FbankTables {
    struct MelBin {
        int first = 0;
        std::vector<float> weights;
    };
    std::array<float, kWinLen> window{};
    std::array<float, kHalfFft> tw_cos{};
    std::array<float, kHalfFft> tw_sin{};
    std::vector<MelBin> mels;

    FbankTables() {
        for (int i = 0; i < kWinLen; ++i) {
            const double c = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kWinLen - 1));
            window[static_cast<size_t>(i)] = static_cast<float>(std::pow(c, 0.85));
        }
        for (int k = 0; k < kHalfFft; ++k) {
            const double a = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(kFftSize);
            tw_cos[static_cast<size_t>(k)] = static_cast<float>(std::cos(a));
            tw_sin[static_cast<size_t>(k)] = static_cast<float>(std::sin(a));
        }
        const double lo = mel_scale(20.0);
        const double hi = mel_scale(8000.0 - 400.0);
        const double delta = (hi - lo) / static_cast<double>(kMelBins + 1);
        mels.resize(kMelBins);
        for (int b = 0; b < kMelBins; ++b) {
            const double l = lo + static_cast<double>(b) * delta;
            const double c = lo + static_cast<double>(b + 1) * delta;
            const double r = lo + static_cast<double>(b + 2) * delta;
            int first = -1;
            std::vector<float> w;
            for (int i = 0; i < kHalfFft; ++i) {
                const double m = mel_scale(static_cast<double>(i) * static_cast<double>(kSampleRate) /
                                           static_cast<double>(kFftSize));
                if (m > l && m < r) {
                    if (first < 0) first = i;
                    const double val = (m <= c) ? ((m - l) / (c - l)) : ((r - m) / (r - c));
                    w.push_back(static_cast<float>(val));
                }
            }
            mels[static_cast<size_t>(b)] = MelBin{first < 0 ? 0 : first, std::move(w)};
        }
    }

    void fft_half(std::array<float, kHalfFft>& re, std::array<float, kHalfFft>& im) const {
        int j = 0;
        for (int i = 1; i < kHalfFft; ++i) {
            int bit = kHalfFft >> 1;
            while ((j & bit) != 0) {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if (i < j) {
                std::swap(re[static_cast<size_t>(i)], re[static_cast<size_t>(j)]);
                std::swap(im[static_cast<size_t>(i)], im[static_cast<size_t>(j)]);
            }
        }
        for (int len = 2; len <= kHalfFft; len <<= 1) {
            const int step = kFftSize / len;
            const int half = len >> 1;
            for (int s = 0; s < kHalfFft; s += len) {
                for (int k = 0; k < half; ++k) {
                    const float c = tw_cos[static_cast<size_t>(k * step)];
                    const float d = tw_sin[static_cast<size_t>(k * step)];
                    const size_t a = static_cast<size_t>(s + k);
                    const size_t b = static_cast<size_t>(s + k + half);
                    const float xr = re[b] * c - im[b] * d;
                    const float xi = re[b] * d + im[b] * c;
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
        }
    }

    void compute_frame(std::span<const float> x, int64_t frame_idx, float* out) const {
        const int64_t n = static_cast<int64_t>(x.size());
        const int64_t start = frame_idx * kHopLen + (kHopLen / 2) - (kWinLen / 2);
        std::array<float, kWinLen> w{};
        if (start >= 0 && start + kWinLen <= n) {
            std::copy_n(x.data() + start, kWinLen, w.data());
        } else {
            for (int j = 0; j < kWinLen; ++j) {
                int64_t s = start + j;
                while (s < 0 || s >= n) {
                    s = (s < 0) ? (-s - 1) : (2 * n - 1 - s);
                }
                w[static_cast<size_t>(j)] = x[static_cast<size_t>(s)];
            }
        }
        float sum = 0.0f;
        for (float v : w) sum += v;
        const float mean = sum / static_cast<float>(kWinLen);
        for (float& v : w) v -= mean;
        for (int j = kWinLen - 1; j >= 1; --j) {
            w[static_cast<size_t>(j)] -= 0.97f * w[static_cast<size_t>(j - 1)];
        }
        w[0] -= 0.97f * w[0];

        std::array<float, kHalfFft> re{};
        std::array<float, kHalfFft> im{};
        for (int k = 0; k < kWinLen / 2; ++k) {
            re[static_cast<size_t>(k)] = w[static_cast<size_t>(2 * k)] * window[static_cast<size_t>(2 * k)];
            im[static_cast<size_t>(k)] = w[static_cast<size_t>(2 * k + 1)] * window[static_cast<size_t>(2 * k + 1)];
        }
        fft_half(re, im);

        std::array<float, kHalfFft> pow{};
        const float x0 = re[0] + im[0];
        pow[0] = x0 * x0;
        for (int k = 1; k < kHalfFft / 2; ++k) {
            const int nk = kHalfFft - k;
            const float zr = re[static_cast<size_t>(k)], zi = im[static_cast<size_t>(k)];
            const float znr = re[static_cast<size_t>(nk)], zni = im[static_cast<size_t>(nk)];
            const float er = 0.5f * (zr + znr), ei = 0.5f * (zi - zni);
            const float or_ = 0.5f * (zi + zni), oi = 0.5f * (znr - zr);
            const float c = tw_cos[static_cast<size_t>(k)], s = tw_sin[static_cast<size_t>(k)];
            const float tr = or_ * c - oi * s, ti = or_ * s + oi * c;
            const float ar = er + tr, ai = ei + ti;
            const float br = er - tr, bi = ti - ei;
            pow[static_cast<size_t>(k)] = ar * ar + ai * ai;
            pow[static_cast<size_t>(nk)] = br * br + bi * bi;
        }
        const int q = kHalfFft / 2;
        pow[static_cast<size_t>(q)] =
            re[static_cast<size_t>(q)] * re[static_cast<size_t>(q)] + im[static_cast<size_t>(q)] * im[static_cast<size_t>(q)];

        const float eps = std::numeric_limits<float>::epsilon();
        for (int b = 0; b < kMelBins; ++b) {
            const MelBin& mb = mels[static_cast<size_t>(b)];
            float energy = 0.0f;
            for (size_t j = 0; j < mb.weights.size(); ++j) {
                energy += mb.weights[j] * pow[static_cast<size_t>(mb.first) + j];
            }
            out[b] = std::log(std::max(energy, eps));
        }
    }
};

const FbankTables& fbank_tables() {
    static const FbankTables tables;
    return tables;
}

bool starts_with_sp_space(std::string_view p) {
    return p.size() >= 3 && static_cast<uint8_t>(p[0]) == 0xE2 && static_cast<uint8_t>(p[1]) == 0x96 &&
           static_cast<uint8_t>(p[2]) == 0x81;
}

std::string strip_sp_space(std::string_view p) {
    std::string out;
    out.reserve(p.size());
    for (size_t i = 0; i < p.size();) {
        if (i + 3 <= p.size() && static_cast<uint8_t>(p[i]) == 0xE2 && static_cast<uint8_t>(p[i + 1]) == 0x96 &&
            static_cast<uint8_t>(p[i + 2]) == 0x81) {
            i += 3;
        } else {
            out.push_back(p[i++]);
        }
    }
    return out;
}

bool has_alnum(std::string_view s) {
    for (size_t pos = 0; pos < s.size();) {
        const char32_t c = tok::utf8::decode_at(s, pos);
        const auto cat = tok::unicode::category(c);
        if (cat == tok::unicode::Category::kLetter || cat == tok::unicode::Category::kNumber) return true;
        pos += tok::utf8::char_length(s, pos);
    }
    return false;
}

bool is_sentence_end(std::string_view w) {
    if (w.empty()) return false;
    const char last = w.back();
    if (last == '.' || last == '?' || last == '!') return true;
    // UTF-8 CJK / Arabic / Khmer / ellipsis sentence-end punctuation
    for (const std::string_view suf : {"。", "？", "！", "…", "។", "؟"}) {
        if (w.size() >= suf.size() && w.compare(w.size() - suf.size(), suf.size(), suf) == 0) return true;
    }
    return false;
}

}  // namespace

std::vector<float> extract_fbank(std::span<const float> audio_16k, int64_t* num_frames_out) {
    XS_CHECK(!audio_16k.empty(), "tiny_asr: empty audio");
    const int64_t n = static_cast<int64_t>(audio_16k.size());
    const int64_t num_frames = (n + kHopLen / 2) / kHopLen;
    if (num_frames_out != nullptr) *num_frames_out = num_frames;
    std::vector<float> out(static_cast<size_t>(num_frames * kMelBins), 0.0f);
    if (num_frames <= 0) return out;
    const FbankTables& tables = fbank_tables();
    parallel_ranges(num_frames, [&](int64_t lo, int64_t hi) {
        for (int64_t f = lo; f < hi; ++f) {
            tables.compute_frame(audio_16k, f, out.data() + static_cast<size_t>(f) * kMelBins);
        }
    });
    return out;
}

DecodedSegment detokenize_segment(const Config& cfg, size_t lang_idx, std::span<const EmittedToken> tokens,
                                  double segment_offset_s, double segment_audio_s) {
    struct RawWord {
        std::string w;
        double t = 0.0;
        double tw = 0.0;
    };
    std::vector<RawWord> raw;
    raw.reserve(tokens.size());

    for (const EmittedToken& tok : tokens) {
        if (tok.id == cfg.blank_id || tok.id == kEouToken) continue;
        if (tok.id < 0 || static_cast<size_t>(tok.id) >= cfg.pieces.size()) continue;
        const std::string& p = cfg.pieces[static_cast<size_t>(tok.id)];
        if (p.empty() || (p.front() == '<' && p.back() == '>')) continue;
        const double t = segment_offset_s + static_cast<double>(tok.frame) * kFrameSec;
        if (!raw.empty() && !starts_with_sp_space(p)) {
            raw.back().w += p;
            if (has_alnum(p)) raw.back().tw = t;
        } else {
            raw.push_back(RawWord{strip_sp_space(p), t, t});
        }
    }
    std::erase_if(raw, [](const RawWord& rw) { return rw.w.empty(); });

    DecodedSegment out;
    if (raw.empty()) return out;

    const bool no_space = (cfg.langs[lang_idx].units == Units::Char || cfg.langs[lang_idx].units == Units::Khmer);

    // Apply tinyasr's transducer lag compensation (0.32 s) and monotonic non-overlapping spans.
    double prev_end = segment_offset_s;
    const double seg_end = segment_offset_s + segment_audio_s;
    out.words.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const RawWord& rw = raw[i];
        int64_t a = std::max(static_cast<int64_t>(std::llround((rw.t - kTransducerLagSec) / kFrameSec)),
                             static_cast<int64_t>(std::llround(prev_end / kFrameSec)));
        int64_t b = static_cast<int64_t>(std::llround((std::max(rw.tw, rw.t) + kFrameSec - kTransducerLagSec) / kFrameSec));
        b = std::max(b, a + 1);
        double start_s = std::clamp(static_cast<double>(a) * kFrameSec, segment_offset_s, seg_end);
        double end_s = std::clamp(static_cast<double>(b) * kFrameSec, start_s, seg_end);
        out.words.push_back(TimedWord{rw.w, start_s, end_s});
        prev_end = end_s;
    }

    // Close tiny gaps (<= 3 frames = 120 ms) so word highlight spans stay continuous (tinyasr text.rs).
    for (size_t i = 1; i < out.words.size(); ++i) {
        if (out.words[i].start - out.words[i - 1].end <= 3.0 * kFrameSec + 1e-6) {
            out.words[i - 1].end = out.words[i].start;
        }
    }

    for (size_t i = 0; i < out.words.size(); ++i) {
        if (i > 0 && !no_space) out.text += ' ';
        out.text += out.words[i].word;
    }
    return out;
}

std::vector<TimedSegment> build_segments(std::span<const TimedWord> words, bool no_space,
                                         std::string_view fallback_text, double total_seconds) {
    std::vector<TimedSegment> segs;
    if (words.empty()) {
        if (!fallback_text.empty()) {
            segs.push_back(TimedSegment{0, 0.0, total_seconds, std::string(fallback_text)});
        }
        return segs;
    }
    constexpr double kPauseThresholdSec = 0.75;
    size_t start_idx = 0;
    for (size_t i = 0; i < words.size(); ++i) {
        const bool is_last = (i + 1 == words.size());
        const bool long_pause = !is_last && (words[i + 1].start - words[i].end >= kPauseThresholdSec);
        const bool end_punct = is_sentence_end(words[i].word);
        if (is_last || long_pause || end_punct) {
            std::string text;
            for (size_t j = start_idx; j <= i; ++j) {
                if (j > start_idx && !no_space) text += ' ';
                text += words[j].word;
            }
            segs.push_back(TimedSegment{static_cast<int>(segs.size()), words[start_idx].start, words[i].end,
                                        std::move(text)});
            start_idx = i + 1;
        }
    }
    return segs;
}

}  // namespace xs::tiny_asr
