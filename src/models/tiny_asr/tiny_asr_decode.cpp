#include "models/tiny_asr/tiny_asr.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "tensor/tensor.h"
#include "util/error.h"
#include "util/parallel.h"

namespace xs::tiny_asr {
namespace {

constexpr int kTdtMaxSym = 5;
constexpr int kRnntMaxSym = 3;

inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

std::vector<float> read_f32(const WeightStore& w, const std::string& name) {
    const TensorView& v = w.get(name);
    return HostTensor::borrow(v.dtype, v.shape, const_cast<void*>(v.data)).to_f32();
}

std::vector<float> read_f32_opt(const WeightStore& w, const std::string& name) {
    const TensorView* v = w.find(name);
    if (v == nullptr) return {};
    return HostTensor::borrow(v->dtype, v->shape, const_cast<void*>(v->data)).to_f32();
}

float read_scalar_f32(const WeightStore& w, const std::string& name) {
    const std::vector<float> v = read_f32(w, name);
    XS_CHECK(v.size() == 1, "tiny_asr: expected scalar for '", name, "'");
    return v[0];
}

template <int L>
using VecF [[gnu::vector_size(L * sizeof(float))]] = float;

template <int L, int M>
[[gnu::always_inline]] inline void matmul_rows_fixed(const float* x, int64_t k, const float* w, const float* bias,
                                                     int64_t n0, int64_t n1, int64_t n_stride, float* out) {
    using V = VecF<L>;
    const int64_t k_vec = (k / (2 * L)) * (2 * L);
    for (int64_t j = n0; j < n1; ++j) {
        const float* wr = w + j * k;
        const float b = bias != nullptr ? bias[j] : 0.0f;
        V a0[M]{}, a1[M]{};
        for (int64_t c = 0; c < k_vec; c += 2 * L) {
            V wv0, wv1;
            std::memcpy(&wv0, wr + c, sizeof(V));
            std::memcpy(&wv1, wr + c + L, sizeof(V));
#pragma GCC unroll 4
            for (int r = 0; r < M; ++r) {
                V xv0, xv1;
                std::memcpy(&xv0, x + r * k + c, sizeof(V));
                std::memcpy(&xv1, x + r * k + c + L, sizeof(V));
                a0[r] += xv0 * wv0;
                a1[r] += xv1 * wv1;
            }
        }
#pragma GCC unroll 4
        for (int r = 0; r < M; ++r) {
            V s = a0[r] + a1[r];
            float acc = b;
            for (int l = 0; l < L; ++l) acc += s[l];
            for (int64_t c = k_vec; c < k; ++c) acc += x[r * k + c] * wr[c];
            out[r * n_stride + j] = acc;
        }
    }
}

template <int L>
[[gnu::always_inline]] inline void matmul_rows_impl(const float* x, int64_t m, int64_t k, const float* w,
                                                    const float* bias, int64_t n0, int64_t n1, int64_t n_stride,
                                                    float* out) {
    int64_t r = 0;
    for (; r + 4 <= m; r += 4) matmul_rows_fixed<L, 4>(x + r * k, k, w, bias, n0, n1, n_stride, out + r * n_stride);
    if (m - r == 3) matmul_rows_fixed<L, 3>(x + r * k, k, w, bias, n0, n1, n_stride, out + r * n_stride);
    else if (m - r == 2) matmul_rows_fixed<L, 2>(x + r * k, k, w, bias, n0, n1, n_stride, out + r * n_stride);
    else if (m - r == 1) matmul_rows_fixed<L, 1>(x + r * k, k, w, bias, n0, n1, n_stride, out + r * n_stride);
}

#if defined(__x86_64__)
[[gnu::target("avx512f,fma")]] void matmul_rows_avx512(const float* x, int64_t m, int64_t k, const float* w,
                                                       const float* bias, int64_t n0, int64_t n1, int64_t n_stride,
                                                       float* out) {
    matmul_rows_impl<16>(x, m, k, w, bias, n0, n1, n_stride, out);
}

[[gnu::target("avx2,fma")]] void matmul_rows_avx2(const float* x, int64_t m, int64_t k, const float* w,
                                                  const float* bias, int64_t n0, int64_t n1, int64_t n_stride,
                                                  float* out) {
    matmul_rows_impl<8>(x, m, k, w, bias, n0, n1, n_stride, out);
}
#endif

void matmul_rows_base(const float* x, int64_t m, int64_t k, const float* w, const float* bias, int64_t n0, int64_t n1,
                      int64_t n_stride, float* out) {
    matmul_rows_impl<4>(x, m, k, w, bias, n0, n1, n_stride, out);
}

using MatmulRowsFn = void (*)(const float*, int64_t, int64_t, const float*, const float*, int64_t, int64_t, int64_t,
                              float*);

MatmulRowsFn pick_matmul_rows() {
#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx512f")) return matmul_rows_avx512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return matmul_rows_avx2;
#endif
    return matmul_rows_base;
}

void log_softmax(const float* src, int64_t n, std::vector<float>& dst) {
    dst.resize(static_cast<size_t>(n));
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n; ++i) mx = std::max(mx, src[i]);
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        const float e = std::exp(src[i] - mx);
        dst[static_cast<size_t>(i)] = src[i] - mx;
        sum += e;
    }
    const float log_sum = std::log(sum);
    for (int64_t i = 0; i < n; ++i) dst[static_cast<size_t>(i)] -= log_sum;
}

float log_add_exp(float a, float b) {
    const float hi = std::max(a, b);
    const float lo = std::min(a, b);
    return hi + std::log1p(std::exp(lo - hi));
}

struct LinearW {
    std::vector<float> w;  // row-major [out_dim, in_dim] for simultaneous multi-row SIMD streaming
    std::vector<float> b;  // [out_dim] or empty
    int64_t out_dim = 0;
    int64_t in_dim = 0;

    void init(std::vector<float> weights, std::vector<float> bias, int64_t out_d, int64_t in_d) {
        out_dim = out_d;
        in_dim = in_d;
        w = std::move(weights);
        b = std::move(bias);
    }

    void apply(const float* x, int64_t m, float* y) const {
        static const MatmulRowsFn fn = pick_matmul_rows();
        const float* bp = b.empty() ? nullptr : b.data();
        // Avoid thread-pool wakeup overhead for small per-frame beam steps (m <= 4).
        if (m * out_dim * in_dim >= 16000000 && out_dim >= 512) {
            parallel_ranges(
                out_dim, [&](int64_t lo, int64_t hi) { fn(x, m, in_dim, w.data(), bp, lo, hi, out_dim, y); },
                /*max_threads=*/8);
        } else {
            fn(x, m, in_dim, w.data(), bp, 0, out_dim, out_dim, y);
        }
    }
};

struct DecState {
    std::vector<int32_t> ctx;  // history of emitted token IDs (starts with context_size blanks)
    std::vector<float> h;      // LSTM hidden (if has_lstm)
    std::vector<float> c;      // LSTM cell (if has_lstm)
    std::vector<float> out;    // projected decoder output [joiner_dim]
};

struct Hyp {
    DecState dec;
    float logp = 0.0f;
    std::vector<EmittedToken> toks;
    bool pending = false;
};

}  // namespace

struct TransducerDecoder::Impl {
    int64_t dec_dim = 512;
    int64_t joiner_dim = 512;
    int64_t context_size = 2;
    int64_t k1 = 2;
    int64_t k2 = 0;
    int32_t blank_id = 0;

    std::vector<float> emb;       // [vocab, dec_dim]
    std::vector<float> dec_conv;  // [dec_dim, 4, k1]

    // Zapformer dec_conv2 (when k2 > 1)
    bool has_conv2 = false;
    std::vector<float> conv2_dw_w;  // [dec_dim, k2]
    std::vector<float> conv2_dw_b;  // [dec_dim]
    LinearW conv2_in;               // [dec_dim, dec_dim]
    LinearW conv2_out;              // [dec_dim, dec_dim / 2]
    float conv2_gate = 0.0f;

    // Zipformer hybrid LSTM (when present)
    bool has_lstm = false;
    int64_t lstm_hidden = 0;
    LinearW lstm_ih;    // [4H, dec_dim], bias = b_ih + b_hh
    LinearW lstm_hh;    // [4H, H], no bias
    LinearW lstm_proj;  // [dec_dim, H], no bias
    float lstm_gate = 0.0f;

    // Optional per-language decoder bias (lang_dec.weight)
    std::vector<std::vector<float>> lang_dec;

    // Joiner
    LinearW dec_proj;  // [joiner_dim, dec_dim]
    struct LangOut {
        LinearW out_linear;        // [allowed_ids.size(), joiner_dim]
        std::vector<int32_t> ids;  // vocabulary IDs (ids[0] == blank_id)
    };
    std::vector<LangOut> lang_outs;

    // Optional TDT duration head [num_durations, joiner_dim]
    bool has_dur = false;
    LinearW dur_linear;

    Impl(const Config& cfg, const WeightStore& weights) {
        dec_dim = cfg.decoder_dim;
        joiner_dim = cfg.joiner_dim;
        context_size = cfg.context_size;
        k2 = cfg.dec_conv2_k;
        k1 = (k2 > 1) ? (context_size - k2 + 1) : context_size;
        blank_id = cfg.blank_id;

        emb = read_f32(weights, "decoder.embedding.weight");
        dec_conv = read_f32(weights, "decoder.conv.weight");
        XS_CHECK(static_cast<int64_t>(dec_conv.size()) == dec_dim * 4 * k1, "tiny_asr: decoder.conv.weight mismatch");

        if (k2 > 1 && weights.find("decoder.conv2_dw.weight") != nullptr) {
            has_conv2 = true;
            conv2_dw_w = read_f32(weights, "decoder.conv2_dw.weight");
            conv2_dw_b = read_f32(weights, "decoder.conv2_dw.bias");
            conv2_in.init(read_f32(weights, "decoder.conv2_in.weight"), read_f32(weights, "decoder.conv2_in.bias"),
                          dec_dim, dec_dim);
            conv2_out.init(read_f32(weights, "decoder.conv2_out.weight"), {}, dec_dim, dec_dim / 2);
            conv2_gate = read_scalar_f32(weights, "decoder.conv2_gate.g");
        }

        if (weights.find("decoder.lstm.weight_ih_l0") != nullptr) {
            has_lstm = true;
            const std::vector<float> b1 = read_f32(weights, "decoder.lstm.bias_ih_l0");
            const std::vector<float> b2 = read_f32(weights, "decoder.lstm.bias_hh_l0");
            XS_CHECK(b1.size() == b2.size() && b1.size() % 4 == 0, "tiny_asr: invalid LSTM bias shape");
            lstm_hidden = static_cast<int64_t>(b1.size() / 4);
            std::vector<float> bih(b1.size());
            for (size_t i = 0; i < b1.size(); ++i) bih[i] = b1[i] + b2[i];
            lstm_ih.init(read_f32(weights, "decoder.lstm.weight_ih_l0"), std::move(bih), 4 * lstm_hidden, dec_dim);
            lstm_hh.init(read_f32(weights, "decoder.lstm.weight_hh_l0"), {}, 4 * lstm_hidden, lstm_hidden);
            lstm_proj.init(read_f32(weights, "decoder.lstm_proj.weight"), {}, dec_dim, lstm_hidden);
            lstm_gate = read_scalar_f32(weights, "decoder.lstm_gate_m.g");
        }

        if (weights.find("lang_dec.weight") != nullptr) {
            const std::vector<float> ld = read_f32(weights, "lang_dec.weight");
            lang_dec.resize(cfg.langs.size());
            for (size_t k = 0; k < cfg.langs.size(); ++k) {
                lang_dec[k].assign(ld.begin() + static_cast<std::ptrdiff_t>(k * static_cast<size_t>(dec_dim)),
                                   ld.begin() + static_cast<std::ptrdiff_t>((k + 1) * static_cast<size_t>(dec_dim)));
            }
        }

        dec_proj.init(read_f32(weights, "joiner.decoder_proj.weight"),
                      read_f32_opt(weights, "joiner.decoder_proj.bias"), joiner_dim, dec_dim);

        const std::vector<float> out_w = read_f32(weights, "joiner.output_linear.weight");
        const std::vector<float> out_b = read_f32(weights, "joiner.output_linear.bias");
        lang_outs.resize(cfg.langs.size());
        for (size_t k = 0; k < cfg.langs.size(); ++k) {
            LangOut& lo = lang_outs[k];
            lo.ids = cfg.langs[k].allowed_ids;
            std::vector<float> sub_w(lo.ids.size() * static_cast<size_t>(joiner_dim));
            std::vector<float> sub_b(lo.ids.size());
            for (size_t r = 0; r < lo.ids.size(); ++r) {
                const size_t id = static_cast<size_t>(lo.ids[r]);
                std::copy_n(out_w.data() + id * static_cast<size_t>(joiner_dim), static_cast<size_t>(joiner_dim),
                            sub_w.data() + r * static_cast<size_t>(joiner_dim));
                sub_b[r] = out_b[id];
            }
            lo.out_linear.init(sub_w, std::move(sub_b), static_cast<int64_t>(lo.ids.size()), joiner_dim);
        }

        if (weights.find("joiner.duration_linear.weight") != nullptr) {
            has_dur = true;
            const std::vector<float> db = read_f32(weights, "joiner.duration_linear.bias");
            dur_linear.init(read_f32(weights, "joiner.duration_linear.weight"), db,
                            static_cast<int64_t>(db.size()), joiner_dim);
        }
    }

    const float* emb_row(int32_t id) const { return emb.data() + static_cast<size_t>(id) * static_cast<size_t>(dec_dim); }

    void lstm_step(const float* x, std::vector<float>& h, std::vector<float>& c) const {
        const int64_t n = lstm_hidden;
        std::vector<float> g(static_cast<size_t>(4 * n));
        std::vector<float> r(static_cast<size_t>(4 * n));
        lstm_ih.apply(x, 1, g.data());
        lstm_hh.apply(h.data(), 1, r.data());
        for (int64_t j = 0; j < 4 * n; ++j) g[static_cast<size_t>(j)] += r[static_cast<size_t>(j)];
        for (int64_t j = 0; j < n; ++j) {
            const float ig = sigmoid_f(g[static_cast<size_t>(j)]);
            const float fg = sigmoid_f(g[static_cast<size_t>(n + j)]);
            const float gg = std::tanh(g[static_cast<size_t>(2 * n + j)]);
            const float og = sigmoid_f(g[static_cast<size_t>(3 * n + j)]);
            c[static_cast<size_t>(j)] = fg * c[static_cast<size_t>(j)] + ig * gg;
            h[static_cast<size_t>(j)] = og * std::tanh(c[static_cast<size_t>(j)]);
        }
    }

    void decoder_y(const std::vector<int32_t>& ctx, std::vector<float>& y) const {
        const int64_t d = dec_dim;
        const int64_t c = context_size;
        const size_t base = ctx.size() - static_cast<size_t>(c);
        y.assign(static_cast<size_t>(d), 0.0f);

        if (has_conv2) {
            std::vector<float> h1(static_cast<size_t>(k2 * d), 0.0f);
            for (int64_t t = 0; t < k2; ++t) {
                float* h1_t = h1.data() + static_cast<size_t>(t * d);
                for (int64_t o = 0; o < d; ++o) {
                    const int64_t g = o / 4;
                    float acc = 0.0f;
                    for (int64_t i = 0; i < 4; ++i) {
                        for (int64_t k = 0; k < k1; ++k) {
                            const float* er = emb_row(ctx[base + static_cast<size_t>(t + k)]);
                            acc += dec_conv[static_cast<size_t>((o * 4 + i) * k1 + k)] * er[g * 4 + i];
                        }
                    }
                    h1_t[o] = std::max(acc, 0.0f);
                }
            }
            std::vector<float> dw(static_cast<size_t>(d));
            for (int64_t o = 0; o < d; ++o) {
                float acc = conv2_dw_b[static_cast<size_t>(o)];
                for (int64_t t = 0; t < k2; ++t) {
                    acc += conv2_dw_w[static_cast<size_t>(o * k2 + t)] * h1[static_cast<size_t>(t * d + o)];
                }
                dw[static_cast<size_t>(o)] = acc;
            }
            std::copy_n(h1.data() + static_cast<size_t>((k2 - 1) * d), static_cast<size_t>(d), y.data());
            std::vector<float> vg(static_cast<size_t>(d));
            conv2_in.apply(dw.data(), 1, vg.data());
            const int64_t half = d / 2;
            std::vector<float> mid(static_cast<size_t>(half));
            for (int64_t j = 0; j < half; ++j) {
                const float g = vg[static_cast<size_t>(half + j)];
                mid[static_cast<size_t>(j)] = vg[static_cast<size_t>(j)] * (g * sigmoid_f(g));
            }
            std::vector<float> res(static_cast<size_t>(d));
            conv2_out.apply(mid.data(), 1, res.data());
            for (int64_t o = 0; o < d; ++o) y[static_cast<size_t>(o)] += conv2_gate * res[static_cast<size_t>(o)];
            return;
        }

        for (int64_t o = 0; o < d; ++o) {
            const int64_t g = o / 4;
            float acc = 0.0f;
            for (int64_t i = 0; i < 4; ++i) {
                for (int64_t k = 0; k < c; ++k) {
                    const float* er = emb_row(ctx[base + static_cast<size_t>(k)]);
                    acc += dec_conv[static_cast<size_t>((o * 4 + i) * c + k)] * er[g * 4 + i];
                }
            }
            y[static_cast<size_t>(o)] = std::max(acc, 0.0f);
        }
    }

    void compute_dec_out(DecState& st, size_t lang_idx) const {
        std::vector<float> y;
        decoder_y(st.ctx, y);
        if (has_lstm) {
            std::vector<float> p(static_cast<size_t>(dec_dim));
            lstm_proj.apply(st.h.data(), 1, p.data());
            for (int64_t i = 0; i < dec_dim; ++i) y[static_cast<size_t>(i)] += lstm_gate * p[static_cast<size_t>(i)];
        }
        if (lang_idx < lang_dec.size()) {
            const auto& ld = lang_dec[lang_idx];
            for (int64_t i = 0; i < dec_dim; ++i) y[static_cast<size_t>(i)] += ld[static_cast<size_t>(i)];
        }
        st.out.resize(static_cast<size_t>(joiner_dim));
        dec_proj.apply(y.data(), 1, st.out.data());
    }

    DecState init_state(size_t lang_idx) const {
        DecState st;
        st.ctx.assign(static_cast<size_t>(context_size), blank_id);
        if (has_lstm) {
            st.h.assign(static_cast<size_t>(lstm_hidden), 0.0f);
            st.c.assign(static_cast<size_t>(lstm_hidden), 0.0f);
            // Training runs the LSTM over [blank] + labels, so initial state has seen blank.
            lstm_step(emb_row(blank_id), st.h, st.c);
        }
        compute_dec_out(st, lang_idx);
        return st;
    }

    void advance(DecState& st, int32_t id, size_t lang_idx) const {
        st.ctx.push_back(id);
        if (has_lstm) lstm_step(emb_row(id), st.h, st.c);
        compute_dec_out(st, lang_idx);
    }

    std::vector<EmittedToken> decode_greedy_tdt(const float* enc_proj, int64_t t, size_t lang_idx) const {
        const LangOut& lo = lang_outs[lang_idx];
        DecState dec = init_state(lang_idx);
        std::vector<EmittedToken> toks;
        std::vector<float> h(static_cast<size_t>(joiner_dim));
        std::vector<float> logits(static_cast<size_t>(lo.out_linear.out_dim));
        std::vector<float> dl(static_cast<size_t>(dur_linear.out_dim));
        std::vector<float> lsm;

        int64_t i = 0;
        int run = 0;
        while (i < t) {
            const float* ep = enc_proj + i * joiner_dim;
            for (int64_t c = 0; c < joiner_dim; ++c) h[static_cast<size_t>(c)] = std::tanh(ep[c] + dec.out[static_cast<size_t>(c)]);
            lo.out_linear.apply(h.data(), 1, logits.data());
            dur_linear.apply(h.data(), 1, dl.data());

            const size_t best = static_cast<size_t>(
                std::max_element(logits.begin(), logits.end()) - logits.begin());
            const int32_t id = lo.ids[best];
            int64_t d = 1;
            if (id == blank_id) {
                d = static_cast<int64_t>(std::max_element(dl.begin() + 1, dl.end()) - dl.begin());
                run = 0;
            } else {
                d = static_cast<int64_t>(std::max_element(dl.begin(), dl.end()) - dl.begin());
                log_softmax(logits.data(), lo.out_linear.out_dim, lsm);
                toks.push_back(EmittedToken{id, static_cast<int32_t>(i), lsm[best]});
                advance(dec, id, lang_idx);
                run = (d == 0) ? (run + 1) : 0;
                if (run >= kTdtMaxSym) {
                    d = 1;
                    run = 0;
                }
            }
            i += d;
        }
        return toks;
    }

    std::vector<EmittedToken> decode_beam_tdt(const float* enc_proj, int64_t t, size_t lang_idx, int beam) const {
        if (t <= 0) return {};
        const LangOut& lo = lang_outs[lang_idx];
        const auto same_toks = [](const Hyp& a, const Hyp& b) {
            if (a.toks.size() != b.toks.size()) return false;
            for (size_t k = 0; k < a.toks.size(); ++k) {
                if (a.toks[k].id != b.toks[k].id) return false;
            }
            return true;
        };
        const auto push_merge = [&](std::vector<Hyp>& list, Hyp hy) {
            for (Hyp& o : list) {
                if (same_toks(o, hy)) {
                    o.logp = log_add_exp(o.logp, hy.logp);
                    return;
                }
            }
            list.push_back(std::move(hy));
        };

        std::vector<std::vector<Hyp>> buckets(static_cast<size_t>(t));
        std::vector<Hyp> done;
        buckets[0].push_back(Hyp{init_state(lang_idx), 0.0f, {}, false});

        std::vector<float> hrows;
        std::vector<float> lgall;
        std::vector<float> ldall;
        std::vector<float> lt;
        std::vector<float> ld;

        for (int64_t i = 0; i < t; ++i) {
            std::vector<Hyp> cur = std::move(buckets[static_cast<size_t>(i)]);
            float best_adv = -std::numeric_limits<float>::infinity();
            for (int round = 0; round <= kTdtMaxSym && !cur.empty(); ++round) {
                const size_t keep = std::min(static_cast<size_t>(beam), cur.size());
                std::partial_sort(cur.begin(), cur.begin() + static_cast<std::ptrdiff_t>(keep), cur.end(),
                                  [](const Hyp& a, const Hyp& b) { return a.logp > b.logp; });
                cur.resize(keep);

                for (Hyp& hy : cur) {
                    if (hy.pending) {
                        advance(hy.dec, hy.toks.back().id, lang_idx);
                        hy.pending = false;
                    }
                }

                const int64_t nh = static_cast<int64_t>(cur.size());
                hrows.resize(static_cast<size_t>(nh * joiner_dim));
                const float* ep = enc_proj + i * joiner_dim;
                for (int64_t hi = 0; hi < nh; ++hi) {
                    float* dst = hrows.data() + hi * joiner_dim;
                    const auto& dout = cur[static_cast<size_t>(hi)].dec.out;
                    for (int64_t c = 0; c < joiner_dim; ++c) dst[c] = std::tanh(ep[c] + dout[static_cast<size_t>(c)]);
                }
                const int64_t vn = lo.out_linear.out_dim;
                const int64_t dn = dur_linear.out_dim;
                lgall.resize(static_cast<size_t>(nh * vn));
                ldall.resize(static_cast<size_t>(nh * dn));
                lo.out_linear.apply(hrows.data(), nh, lgall.data());
                dur_linear.apply(hrows.data(), nh, ldall.data());

                std::vector<Hyp> stay;
                for (int64_t hi = 0; hi < nh; ++hi) {
                    const Hyp& hy = cur[static_cast<size_t>(hi)];
                    log_softmax(lgall.data() + hi * vn, vn, lt);
                    log_softmax(ldall.data() + hi * dn, dn, ld);

                    // Top `beam` tokens for this hypothesis
                    const size_t kk = std::min(static_cast<size_t>(beam), lt.size());
                    std::vector<std::pair<float, size_t>> top;
                    top.reserve(kk + 1);
                    for (size_t idx = 0; idx < lt.size(); ++idx) {
                        const float v = lt[idx];
                        if (top.size() < kk || v > top.back().first) {
                            auto it = std::find_if(top.begin(), top.end(), [&](const auto& p) { return v > p.first; });
                            top.insert(it, {v, idx});
                            if (top.size() > kk) top.pop_back();
                        }
                    }

                    struct Cand {
                        float score;
                        size_t k;
                        int64_t d;
                    };
                    std::vector<Cand> cand;
                    cand.reserve(static_cast<size_t>(beam) + 1);
                    for (const auto& [lv, k] : top) {
                        for (int64_t d = 0; d < dn; ++d) {
                            if (lo.ids[k] == blank_id && d == 0) continue;
                            const float score = hy.logp + lv + ld[static_cast<size_t>(d)];
                            if (cand.size() < static_cast<size_t>(beam) || score > cand.back().score) {
                                auto it = std::find_if(cand.begin(), cand.end(),
                                                       [&](const Cand& c) { return score > c.score; });
                                cand.insert(it, Cand{score, k, d});
                                if (cand.size() > static_cast<size_t>(beam)) cand.pop_back();
                            }
                        }
                    }

                    for (const Cand& c : cand) {
                        Hyp nhy = hy;
                        nhy.logp = c.score;
                        const int32_t id = lo.ids[c.k];
                        if (id != blank_id) {
                            nhy.toks.push_back(EmittedToken{id, static_cast<int32_t>(i), lt[c.k]});
                            nhy.pending = true;
                        }
                        if (c.d == 0) {
                            push_merge(stay, std::move(nhy));
                        } else if (i + c.d >= t) {
                            best_adv = std::max(best_adv, nhy.logp);
                            push_merge(done, std::move(nhy));
                        } else {
                            best_adv = std::max(best_adv, nhy.logp);
                            push_merge(buckets[static_cast<size_t>(i + c.d)], std::move(nhy));
                        }
                    }
                }
                // Log-probabilities are non-positive, so d=0 stay branches far behind the frame's
                // advancing best cannot recover on subsequent rounds of the same frame.
                constexpr float kStayPruneMargin = 6.0f;
                if (std::isfinite(best_adv)) {
                    std::erase_if(stay, [&](const Hyp& h) { return h.logp < best_adv - kStayPruneMargin; });
                }
                cur = std::move(stay);
            }
            for (Hyp& hy : cur) {
                if (hy.pending) {
                    advance(hy.dec, hy.toks.back().id, lang_idx);
                    hy.pending = false;
                }
                if (i + 1 >= t) push_merge(done, std::move(hy));
                else push_merge(buckets[static_cast<size_t>(i + 1)], std::move(hy));
            }
        }
        if (done.empty()) return {};
        const auto best =
            std::max_element(done.begin(), done.end(), [](const Hyp& a, const Hyp& b) { return a.logp < b.logp; });
        return best->toks;
    }

    std::vector<EmittedToken> decode_greedy_rnnt(const float* enc_proj, int64_t t, size_t lang_idx) const {
        const LangOut& lo = lang_outs[lang_idx];
        DecState dec = init_state(lang_idx);
        std::vector<EmittedToken> toks;
        std::vector<float> h(static_cast<size_t>(joiner_dim));
        std::vector<float> logits(static_cast<size_t>(lo.out_linear.out_dim));
        std::vector<float> lsm;
        for (int64_t i = 0; i < t; ++i) {
            const float* ep = enc_proj + i * joiner_dim;
            for (int sym = 0; sym < kRnntMaxSym; ++sym) {
                for (int64_t c = 0; c < joiner_dim; ++c)
                    h[static_cast<size_t>(c)] = std::tanh(ep[c] + dec.out[static_cast<size_t>(c)]);
                lo.out_linear.apply(h.data(), 1, logits.data());
                const size_t best = static_cast<size_t>(
                    std::max_element(logits.begin(), logits.end()) - logits.begin());
                const int32_t id = lo.ids[best];
                if (id == blank_id) break;
                log_softmax(logits.data(), lo.out_linear.out_dim, lsm);
                toks.push_back(EmittedToken{id, static_cast<int32_t>(i), lsm[best]});
                advance(dec, id, lang_idx);
            }
        }
        return toks;
    }
};

TransducerDecoder::TransducerDecoder(const Config& cfg, const WeightStore& weights)
    : impl_(std::make_unique<Impl>(cfg, weights)) {}

TransducerDecoder::~TransducerDecoder() = default;
TransducerDecoder::TransducerDecoder(TransducerDecoder&&) noexcept = default;
TransducerDecoder& TransducerDecoder::operator=(TransducerDecoder&&) noexcept = default;

std::vector<EmittedToken> TransducerDecoder::decode(const float* enc_proj, int64_t num_frames, size_t lang_idx,
                                                    int beam) const {
    if (impl_->has_dur) {
        if (beam > 1) return impl_->decode_beam_tdt(enc_proj, num_frames, lang_idx, beam);
        return impl_->decode_greedy_tdt(enc_proj, num_frames, lang_idx);
    }
    return impl_->decode_greedy_rnnt(enc_proj, num_frames, lang_idx);
}

}  // namespace xs::tiny_asr
