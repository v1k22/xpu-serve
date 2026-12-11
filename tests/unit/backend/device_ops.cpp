// Kernel contract for the GPU backend: every op against an fp64 reference (reference_ops.h), on the device in
// XS_DEVICE_TEST_DEVICE at its precision.
#include <doctest/doctest.h>

#include <utility>

#include "device_test_support.h"
#include "reference_ops.h"
#include "util/error.h"

using namespace xs;
using namespace xs::graph;
using xs::test::Tensor64;
using xs::test::to_f64;
namespace dev = xs::test::device;

namespace {

// Elementwise results of O(1) inputs: f32 rounding vs f16 rounding of inputs and output.
const dev::Tolerance kElementwise = dev::tolerance({1e-5, 1e-5}, {2e-3, 2e-3});

// Data movement only: exact in f32; f16 activations round each value once (half an f16 ulp).
const dev::Tolerance kStorage = dev::tolerance({0, 0}, {0, 4.9e-4});

HostTensor run_out(const Graph& g, const WeightStore& w, const TensorMap& inputs) {
    return dev::run(g, w, inputs).at("out");
}

}  // namespace

TEST_SUITE("device ops" * doctest::skip(!dev::enabled())) {
    TEST_CASE("matmul against fp64 for every weight dtype, static and dynamic T") {
        test::TensorRng rng(1);
        struct Case {
            Dims x_shape;
            bool dynamic_t;
            int64_t n;
            DType w_dtype;
        };
        for (const Case& c : {Case{{1, 7}, true, 5, DType::F32}, Case{{3, 64}, true, 33, DType::BF16},
                              Case{{2, 3, 40}, false, 17, DType::F16}, Case{{5, 1536}, true, 96, DType::BF16}}) {
            CAPTURE(dims_to_string(c.x_shape));
            CAPTURE(dtype_name(c.w_dtype));
            const int64_t k = c.x_shape.back();
            test::MemoryWeights w;
            // 1/sqrt(K) keeps outputs O(1) so one tolerance fits every K.
            w.add("w", rng.uniform(c.w_dtype, {c.n, k}, 1.0f / std::sqrt(static_cast<float>(k))));
            const HostTensor x = rng.uniform(DType::F32, c.x_shape);
            Dims x_dims = c.x_shape;
            if (c.dynamic_t) x_dims[0] = kT;
            Graph g;
            g.output("out", g.matmul(g.input("x", DType::F32, x_dims), g.weight(w, "w")));
            const HostTensor out = run_out(g, w, {{"x", x}});
            const Tensor64 expected = test::ref::matmul(to_f64(x), to_f64(w.tensor("w")));
            CHECK(dev::close("matmul", out, expected, dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
        }
    }

    TEST_CASE("a residual add folded into the GEMM: in the residual's memory or on a copy, the same values") {
        test::TensorRng rng(52);
        const int64_t k = 128, n = 64;
        // f16 weights (oneMKL, beta 1) and q8 / q4 ones (the quantized kernels' adding epilogue: quant_gemm_tiled, or
        // quant_gemm on an integrated GPU; past the tiled rows, dequantize + oneMKL)
        for (const DType format : {DType::F16, DType::Q8, DType::Q4}) {
        for (const int64_t m : {24, 600}) {
        CAPTURE(dtype_name(format));
        CAPTURE(m);
        test::MemoryWeights w;
        const HostTensor dense = rng.uniform(DType::F32, {n, k}, 1.0f / std::sqrt(static_cast<float>(k)));
        if (format == DType::F16) {
            w.add("w", rng.uniform(DType::F16, {n, k}, 1.0f / std::sqrt(static_cast<float>(k))));
        } else {
            w.add_quantized("w", quant::quantize(dense.view(), format, 32));
        }
        const HostTensor x = rng.uniform(DType::F32, {m, k});
        const HostTensor a = rng.uniform(DType::F32, {m, n});
        const HostTensor b = rng.uniform(DType::F32, {m, n});
        const Tensor64 mm = test::ref::matmul(to_f64(x), to_f64(w.tensor("w")));
        // form 0: the residual is an input (a copy); 1: computed and read only by the add (in place); 2: computed and
        // read again after the add (a copy, or the later read would see the sum)
        for (int form = 0; form < 3; ++form) {
            CAPTURE(form);
            Graph g;
            Value h = g.input("a", DType::F32, {m, n});
            if (form > 0) h = g.add(h, g.input("b", DType::F32, {m, n}));
            g.output("out", g.add(h, g.matmul(g.input("x", DType::F32, {m, k}), g.weight(w, "w"))));
            if (form == 2) g.output("again", g.mul(h, h));
            TensorMap inputs = {{"x", x}, {"a", a}};
            if (form > 0) inputs["b"] = b;
            const TensorMap out = dev::run(g, w, inputs);
            const auto plus = [](double p, double q) { return p + q; };
            Tensor64 h64 = to_f64(a);
            if (form > 0) h64 = test::ref::broadcast(h64, to_f64(b), plus);
            CHECK(dev::close("residual gemm", out.at("out"), test::ref::broadcast(h64, mm, plus),
                             dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
            if (form == 2) {
                const Tensor64 sq = test::ref::broadcast(h64, h64, [](double p, double q) { return p * q; });
                CHECK(dev::close("residual kept", out.at("again"), sq, {1e-5, 1e-5}));
            }
        }
        }
        }
    }

    TEST_CASE("a GeGLU pair past 64 rows: one GEMM pair with its product, x in f32 or f16, the product in either") {
        test::TensorRng rng(53);
        const int64_t k = 256, n = 512, d = 64;
        test::MemoryWeights w;
        const float scale = 1.0f / std::sqrt(static_cast<float>(k));
        w.add("wg", rng.uniform(DType::F16, {n, k}, 2.0f * scale));
        w.add("wu", rng.uniform(DType::F16, {n, k}, scale));
        w.add("wd", rng.uniform(DType::F16, {d, n}, 1.0f / std::sqrt(static_cast<float>(n))));
        // 50 rows: few_gemm_geglu; 200 and 700 the two shapes of geglu_gemm's work-groups (and row tails); x
        // straight from an input (converted for the kernel) or computed (kept in f16); the product read by a residual
        // GEMM (kept in f16) or an output (f32)
        for (const int64_t m : {50, 200, 700}) {
            for (const bool computed : {false, true}) {
                for (const bool to_output : {false, true}) {
                    CAPTURE(m);
                    CAPTURE(computed);
                    CAPTURE(to_output);
                    const HostTensor x = rng.uniform(DType::F32, {m, k});
                    const HostTensor res = rng.uniform(DType::F32, {m, d});
                    Graph g;
                    Value xv = g.input("x", DType::F32, {m, k});
                    if (computed) {
                        const std::vector<float> zero(static_cast<size_t>(k), 0.0f);
                        xv = g.add(xv, g.constant(HostTensor::from_vector(DType::F32, {k}, zero)));
                    }
                    const Value act = g.gelu_tanh(g.matmul(xv, g.weight(w, "wg")));
                    const Value p = g.mul(act, g.matmul(xv, g.weight(w, "wu")));
                    if (to_output) {
                        g.output("out", p);
                    } else {
                        g.output("out", g.add(g.input("res", DType::F32, {m, d}), g.matmul(p, g.weight(w, "wd"))));
                    }
                    const Tensor64 gate = test::ref::matmul(to_f64(x), to_f64(w.tensor("wg")));
                    const Tensor64 up = test::ref::matmul(to_f64(x), to_f64(w.tensor("wu")));
                    Tensor64 prod = test::ref::broadcast(
                        gate, up, [](double a, double b) { return test::ref::gelu_tanh(a) * b; });
                    Tensor64 expected = prod;
                    if (!to_output) {
                        expected = test::ref::broadcast(to_f64(res), test::ref::matmul(prod, to_f64(w.tensor("wd"))),
                                                        [](double a, double b) { return a + b; });
                    }
                    TensorMap inputs = {{"x", x}};
                    if (!to_output) inputs["res"] = res;
                    const HostTensor out = dev::run(g, w, inputs).at("out");
                    CHECK(dev::close("geglu", out, expected, dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
                }
            }
        }
    }

    TEST_CASE("packed GEMMs past 64 rows: q, k, v of one x (a bias on q), a bias and GELU, a residual GEMM") {
        test::TensorRng rng(55);
        const int64_t k = 256, n = 200, f = 448, d = 192;  // N not a multiple of a panel (128): padded, dropped
        test::MemoryWeights w;
        const float sk = 1.0f / std::sqrt(static_cast<float>(k));
        for (const char* name : {"wq", "wk", "wv"}) w.add(name, rng.uniform(DType::F16, {n, k}, sk));
        w.add("bq", rng.uniform(DType::F32, {n}));
        w.add("w1", rng.uniform(DType::F16, {f, k}, sk));
        w.add("b1", rng.uniform(DType::F32, {f}));
        w.add("wo", rng.uniform(DType::F16, {d, f}, 1.0f / std::sqrt(static_cast<float>(f))));
        for (const int64_t m : {200, 700}) {  // two work-group shapes and row tails
            CAPTURE(m);
            const HostTensor x = rng.uniform(DType::F32, {m, k});
            const HostTensor res = rng.uniform(DType::F32, {m, d});
            Graph g;
            const std::vector<float> zero(static_cast<size_t>(k), 0.0f);
            const Value xv =
                g.add(g.input("x", DType::F32, {m, k}), g.constant(HostTensor::from_vector(DType::F32, {k}, zero)));
            const Value q = g.add(g.matmul(xv, g.weight(w, "wq")), g.weight(w, "bq"));
            const Value kk = g.matmul(xv, g.weight(w, "wk"));
            const Value vv = g.matmul(xv, g.weight(w, "wv"));
            const Value h = g.gelu_tanh(g.add(g.matmul(xv, g.weight(w, "w1")), g.weight(w, "b1")));
            g.output("qkv", g.concat({q, kk, vv}, 1));  // the concat reads them in either dtype
            g.output("out", g.add(g.input("res", DType::F32, {m, d}), g.matmul(h, g.weight(w, "wo"))));
            const TensorMap out = dev::run(g, w, {{"x", x}, {"res", res}});
            const auto plus = [](double a, double b) { return a + b; };
            const Tensor64 x64 = to_f64(x);
            const Tensor64 q64 = test::ref::broadcast(test::ref::matmul(x64, to_f64(w.tensor("wq"))),
                                                      to_f64(w.tensor("bq")), plus);
            const Tensor64 k64 = test::ref::matmul(x64, to_f64(w.tensor("wk")));
            const Tensor64 v64 = test::ref::matmul(x64, to_f64(w.tensor("wv")));
            Tensor64 qkv({m, 3 * n});
            for (int64_t r = 0; r < m; ++r) {
                for (int64_t c = 0; c < n; ++c) {
                    qkv[r * 3 * n + c] = q64[r * n + c];
                    qkv[r * 3 * n + n + c] = k64[r * n + c];
                    qkv[r * 3 * n + 2 * n + c] = v64[r * n + c];
                }
            }
            Tensor64 h64 =
                test::ref::broadcast(test::ref::matmul(x64, to_f64(w.tensor("w1"))), to_f64(w.tensor("b1")), plus);
            for (double& v : h64.data) v = test::ref::gelu_tanh(v);
            const Tensor64 expected =
                test::ref::broadcast(to_f64(res), test::ref::matmul(h64, to_f64(w.tensor("wo"))), plus);
            const dev::Tolerance tol = dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3});
            CHECK(dev::close("packed q, k, v", out.at("qkv"), qkv, tol));
            CHECK(dev::close("packed gelu, residual", out.at("out"), expected, tol));
        }
    }

    TEST_CASE("few-row packed GEMMs: matmuls of one x in one launch (f32 and f16 outputs), gated residuals") {
        test::TensorRng rng(56);
        const int64_t k = 256, n = 192, d = 64;
        test::MemoryWeights w;
        const float sk = 1.0f / std::sqrt(static_cast<float>(k));
        for (const char* name : {"wa", "wb", "wc"}) w.add(name, rng.uniform(DType::F16, {n, k}, sk));
        w.add("wr", rng.uniform(DType::F16, {d, n}, 1.0f / std::sqrt(static_cast<float>(n))));
        const HostTensor gate = rng.uniform(DType::F32, {d});
        for (const int64_t m : {12, 50, 64}) {  // row tiles of 2, 7 and 8
            CAPTURE(m);
            const HostTensor x = rng.uniform(DType::F32, {m, k});
            const HostTensor res = rng.uniform(DType::F32, {m, d});
            Graph g;
            const std::vector<float> zero(static_cast<size_t>(k), 0.0f);
            const Value xv =
                g.add(g.input("x", DType::F32, {m, k}), g.constant(HostTensor::from_vector(DType::F32, {k}, zero)));
            const Value a = g.matmul(xv, g.weight(w, "wa"));
            const Value b = g.matmul(xv, g.weight(w, "wb"));
            const Value c = g.matmul(xv, g.weight(w, "wc"));
            g.output("a", a);  // f32
            // b read by a GEMM (kept in f16), c by a gated residual: one launch writes a, b and c
            const Value r = g.matmul(b, g.weight(w, "wr"));
            const Value h = g.add(g.input("res", DType::F32, {m, d}), g.mul(r, g.constant(gate)));
            g.output("h", h);
            g.output("c", g.mul(c, c));
            const TensorMap out = dev::run(g, w, {{"x", x}, {"res", res}});
            const Tensor64 x64 = to_f64(x);
            const Tensor64 a64 = test::ref::matmul(x64, to_f64(w.tensor("wa")));
            const Tensor64 b64 = test::ref::matmul(x64, to_f64(w.tensor("wb")));
            const Tensor64 c64 = test::ref::matmul(x64, to_f64(w.tensor("wc")));
            const Tensor64 r64 = test::ref::matmul(b64, to_f64(w.tensor("wr")));
            Tensor64 h64 = to_f64(res);
            for (int64_t i = 0; i < h64.numel(); ++i) h64[i] += static_cast<double>(gate.data<float>()[i % d]) * r64[i];
            Tensor64 cc = c64;
            for (double& v : cc.data) v *= v;
            const dev::Tolerance tol = dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3});
            CHECK(dev::close("few a", out.at("a"), a64, tol));
            CHECK(dev::close("few gated residual", out.at("h"), h64, tol));
            CHECK(dev::close("few c", out.at("c"), cc, dev::tolerance({1e-5, 1e-4}, {8e-3, 8e-3})));
        }
    }

    TEST_CASE("attention on its fused kernels, read by its output projection (in f16) or an output (f32)") {
        test::TensorRng rng(54);
        struct Case {
            int64_t tokens, first, second, heads, kv_heads, dim, block;
        };
        // head_dim 72 over 16 heads: the flash kernel (96 tokens), block_attention_d72 (two blocks of 256, and one
        // image's 256 tokens alone); 8 heads over one KV head at 256, keys whole and in two parts (mqa_attention); a
        // key bias on the last
        for (const Case c : {Case{96, 96, 0, 16, 16, 72, 0}, Case{512, 512, 0, 16, 16, 72, 256},
                             Case{256, 256, 0, 16, 16, 72, 256}, Case{64, 64, 0, 8, 1, 256, 0},
                             Case{50, 300, 50, 8, 1, 256, 0}}) {
        for (const bool projected : {true, false}) {
            CAPTURE(c.tokens);
            CAPTURE(c.dim);
            CAPTURE(c.second);
            CAPTURE(projected);
            const int64_t keys = c.first + c.second;
            const int64_t width = c.heads * c.dim;
            test::MemoryWeights w;
            w.add("wo", rng.uniform(DType::F16, {64, width}, 1.0f / std::sqrt(static_cast<float>(width))));
            HostTensor q = rng.uniform(DType::F32, {c.tokens, c.heads, c.dim});
            for (int64_t i = 0; i < q.numel(); ++i) q.data<float>()[i] *= 4.0f;
            const HostTensor k = rng.uniform(DType::F32, {keys, c.kv_heads, c.dim});
            const HostTensor v = rng.uniform(DType::F32, {keys, c.kv_heads, c.dim});
            std::vector<float> bias(static_cast<size_t>(keys), 0.0f);
            for (int64_t j = 0; j < keys; j += 7) bias[static_cast<size_t>(j)] = -INFINITY;
            const bool biased = c.second > 0;
            Graph g;
            const Value zero = g.constant(
                HostTensor::from_vector(DType::F32, {c.dim}, std::vector<float>(static_cast<size_t>(c.dim), 0.0f)));
            const auto computed = [&](const char* name, int64_t n, int64_t h) {  // kept in f16 for the kernels
                return g.add(g.input(name, DType::F32, {n, h, c.dim}), zero);
            };
            const auto kv = [&](const char* whole, const char* a, const char* b) {
                if (c.second == 0) return computed(whole, keys, c.kv_heads);
                return g.concat({computed(a, c.first, c.kv_heads), computed(b, c.second, c.kv_heads)}, 0);
            };
            AttentionAttrs attrs;
            attrs.causal = false;
            attrs.scale = 1.0f / std::sqrt(static_cast<float>(c.dim));
            attrs.block = c.block;
            const Value qv = computed("q", c.tokens, c.heads);
            const Value att = biased ? g.attention(qv, kv("k", "k1", "k2"), kv("v", "v1", "v2"),
                                                   g.input("bias", DType::F32, {keys}), attrs)
                                     : g.attention(qv, kv("k", "k1", "k2"), kv("v", "v1", "v2"), attrs);
            if (projected) {
                g.output("out", g.matmul(g.reshape(att, {c.tokens, width}), g.weight(w, "wo")));
            } else {
                g.output("out", att);
            }
            TensorMap inputs = {{"q", q}};
            if (biased) inputs["bias"] = HostTensor::from_vector(DType::F32, {keys}, bias);
            if (c.second > 0) {
                inputs["k1"] = test::rows(k, 0, c.first);
                inputs["k2"] = test::rows(k, c.first, keys);
                inputs["v1"] = test::rows(v, 0, c.first);
                inputs["v2"] = test::rows(v, c.first, keys);
            } else {
                inputs["k"] = k;
                inputs["v"] = v;
            }
            test::ref::AttentionSpec spec;
            spec.scale = attrs.scale;
            spec.causal = false;
            if (biased) spec.key_bias.assign(bias.begin(), bias.end());
            if (c.block > 0) {  // block b's queries see block b's keys: groups 1, 2, ...
                for (int64_t t = 0; t < c.tokens; ++t) spec.groups.push_back(static_cast<int32_t>(1 + t / c.block));
            }
            Tensor64 expected = test::ref::attention(to_f64(q), to_f64(k), to_f64(v), spec);
            if (projected) {
                expected.shape = {c.tokens, width};
                expected = test::ref::matmul(expected, to_f64(w.tensor("wo")));
            }
            CHECK(dev::close("fused attention", dev::run(g, w, inputs).at("out"), expected,
                             dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
        }
        }
    }

    TEST_CASE("quantized matmuls chained past the GEMV: the value between them in f16 (written by the first)") {
        test::TensorRng rng(53);
        const int64_t k = 256, h = 128, n = 64;
        for (const DType format : {DType::Q8, DType::Q4}) {
            for (const int64_t m : {24, 300, 700}) {
                CAPTURE(dtype_name(format));
                CAPTURE(m);
                test::MemoryWeights w;
                w.add_quantized("w1", quant::quantize(rng.uniform(DType::F32, {h, k}, 1.0f / 16).view(), format, 32));
                w.add_quantized("w2", quant::quantize(rng.uniform(DType::F32, {n, h}, 1.0f / 11).view(), format, 32));
                const HostTensor x = rng.uniform(DType::F32, {m, k});
                const HostTensor zero(DType::F32, {m, k});
                Graph g;
                const Value xs = g.add(g.input("x", DType::F32, {m, k}), g.input("zero", DType::F32, {m, k}));
                g.output("out", g.matmul(g.matmul(xs, g.weight(w, "w1")), g.weight(w, "w2")));
                const Tensor64 expected =
                    test::ref::matmul(test::ref::matmul(to_f64(x), to_f64(w.tensor("w1"))), to_f64(w.tensor("w2")));
                CHECK(dev::close("chained matmul_quant", run_out(g, w, {{"x", x}, {"zero", zero}}), expected,
                                 dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
            }
        }
    }

    TEST_CASE("matmul and gather on q8 / q4 pack weights against fp64 of the dequantized values") {
        test::TensorRng rng(41);
        // K = 2048 lets quant_gemm split K between up to 8 sub-groups of a work-group; N = 96 is no multiple of
        // quant_gemm_tiled's 64 features (dequantize + GEMM)
        for (const auto& [n, k] : {std::pair<int64_t, int64_t>{96, 512}, std::pair<int64_t, int64_t>{64, 2048},
                                   std::pair<int64_t, int64_t>{128, 512}}) {
        CAPTURE(k);
        for (const DType format : {DType::Q8, DType::Q4}) {
            for (const int64_t group : {32, 128}) {
                CAPTURE(dtype_name(format));
                CAPTURE(group);
                test::MemoryWeights w;
                const HostTensor dense = rng.uniform(DType::F32, {n, k}, 1.0f / std::sqrt(static_cast<float>(k)));
                if (format == DType::Q4 && group == 128) {  // with AWQ input scales
                    std::vector<double> ms(static_cast<size_t>(k), 1.0);
                    for (int64_t c = 0; c < k; c += 29)
                        ms[static_cast<size_t>(c)] = 300.0;
                    w.add_quantized("w", quant::quantize_awq(dense.view(), group, ms, nullptr));
                } else {
                    w.add_quantized("w", quant::quantize(dense.view(), format, group));
                }
                // the GEMV up to 8 rows, quant_gemm up to 64 (with the matrix engines; 2, 4, 7 and 8 row tiles, the
                // last 32-row load of x partly or wholly past M), dequantize + GEMM beyond
                for (const int64_t m : {1, 3, 8, 9, 24, 37, 50, 64, 65}) {
                    CAPTURE(m);
                    const HostTensor x = rng.uniform(DType::F32, {m, k});
                    Graph g;
                    g.output("out", g.matmul(g.input("x", DType::F32, {kT, k}), g.weight(w, "w")));
                    const Tensor64 expected = test::ref::matmul(to_f64(x), to_f64(w.tensor("w")));
                    CHECK(dev::close("matmul_quant", run_out(g, w, {{"x", x}}), expected,
                                     dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
                }
                // many rows (prefill): quant_gemm_tiled's work-groups of 128, 256 and 512 rows and past them, on the
                // devices that take it by themselves and (tiled_rows) on any other; x made by an op of a static
                // shape is kept in f16 (plan_half_values), of a dynamic one in f32
                for (const int64_t m : {65, 200, 513, 1100}) {
                    CAPTURE(m);
                    const HostTensor x = rng.uniform(DType::F32, {m, k});
                    const HostTensor zero(DType::F32, {m, k});
                    const Tensor64 expected = test::ref::matmul(to_f64(x), to_f64(w.tensor("w")));
                    for (const bool static_rows : {true, false}) {
                        CAPTURE(static_rows);
                        const int64_t rows = static_rows ? m : kT;
                        Graph g;
                        const Value xs = g.add(g.input("x", DType::F32, {rows, k}), g.input("zero", DType::F32, {rows, k}));
                        g.output("out", g.matmul(xs, g.weight(w, "w")));
                        for (const char* tiled_rows : {"", "2048"}) {
                            CAPTURE(tiled_rows);
                            SessionOptions o = dev::options();
                            if (*tiled_rows != 0) o.extra["tiled_rows"] = tiled_rows;
                            const TensorMap out = dev::run(g, w, {{"x", x}, {"zero", zero}}, o);
                            CHECK(dev::close("matmul_quant rows", out.at("out"), expected,
                                             dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
                        }
                    }
                }
                Graph g;
                g.output("out", g.gather(g.weight(w, "w"), g.input("ids", DType::I32, {kT})));
                const HostTensor ids = HostTensor::from_vector(DType::I32, {4}, std::vector<int32_t>{5, 0, 63, 17});
                const Tensor64 expected = test::ref::gather(to_f64(w.tensor("w")), test::to_ints(ids));
                CHECK(dev::close("gather_quant", run_out(g, w, {{"ids", ids}}), expected, {1e-6, 1e-6}));
            }
        }
        }
    }

    TEST_CASE("quantized matmuls that read the same x: one launch at decode sizes, each output intact") {
        test::TensorRng rng(43);
        const int64_t k = 512;
        test::MemoryWeights w;
        struct Spec {
            const char* name;
            int64_t n;
            DType format;
            int64_t group;
            bool awq;
        };
        // w1..w4 run together (q4); w5 and w7 (AWQ) together; w6 (q8) and w8 (q4 without AWQ, after w7) alone
        const Spec specs[] = {{"w1", 96, DType::Q4, 32, false},  {"w2", 40, DType::Q4, 64, false},
                              {"w3", 130, DType::Q4, 32, false}, {"w4", 33, DType::Q4, 128, false},
                              {"w5", 64, DType::Q4, 128, true},  {"w6", 48, DType::Q8, 64, false},
                              {"w7", 96, DType::Q4, 128, true},  {"w8", 24, DType::Q4, 32, false}};
        for (const Spec& sp : specs) {
            const HostTensor dense = rng.uniform(DType::F32, {sp.n, k}, 1.0f / std::sqrt(static_cast<float>(k)));
            if (sp.awq) {
                std::vector<double> ms(static_cast<size_t>(k), 1.0);
                for (int64_t c = 0; c < k; c += 29)
                    ms[static_cast<size_t>(c)] = 300.0;
                w.add_quantized(sp.name, quant::quantize_awq(dense.view(), sp.group, ms, nullptr));
            } else {
                w.add_quantized(sp.name, quant::quantize(dense.view(), sp.format, sp.group));
            }
        }
        Graph g;
        const Value x = g.input("x", DType::F32, {kT, k});
        const Value y1 = g.matmul(x, g.weight(w, "w1"));
        const Value t = g.scale(y1, 2.0f);  // made and dead between the first matmul and the others
        g.output("u", g.add(t, t));
        for (const Spec& sp : specs) {
            g.output(std::string("y") + (sp.name + 1),
                     std::string(sp.name) == "w1" ? y1 : g.matmul(x, g.weight(w, sp.name)));
        }
        for (const int64_t m : {1, 3, 8, 9}) {  // one launch per group up to kGemvMaxRows rows
            CAPTURE(m);
            const HostTensor xv = rng.uniform(DType::F32, {m, k});
            const TensorMap out = dev::run(g, w, {{"x", xv}});
            for (const Spec& sp : specs) {
                CAPTURE(sp.name);
                const Tensor64 expected = test::ref::matmul(to_f64(xv), to_f64(w.tensor(sp.name)));
                CHECK(dev::close("matmul_quant parts", out.at(std::string("y") + (sp.name + 1)), expected,
                                 dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
            }
            const Tensor64 y1_ref = test::ref::matmul(to_f64(xv), to_f64(w.tensor("w1")));
            const Tensor64 u_ref = test::ref::broadcast(y1_ref, y1_ref, [](double a, double b) { return 2 * a + 2 * b; });
            CHECK(dev::close("between", out.at("u"), u_ref, dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
        }
    }

    TEST_CASE("quantized matmuls that read the same x past the GEMV's rows: one launch, f32 and f16 outputs") {
        test::TensorRng rng(47);
        const int64_t k = 512;
        for (const DType format : {DType::Q8, DType::Q4}) {
            CAPTURE(dtype_name(format));
            test::MemoryWeights w;
            // a, b and c share a launch (N of 96, 64 and 32: runs of work-groups of different lengths; two group
            // sizes); `next` reads a and b in f16 when x is made by an op
            using Spec = std::tuple<const char*, int64_t, int64_t, int64_t>;
            for (const auto& [name, n, cols, group] : {Spec{"a", 96, k, 32},
                                                       Spec{"b", 64, k, 64},
                                                       Spec{"c", 32, k, 32},
                                                       Spec{"na", 32, 96, 32},
                                                       Spec{"nb", 32, 64, 32},
                                                       Spec{"nc", 32, 32, 32}}) {
                const HostTensor dense = rng.uniform(DType::F32, {n, cols}, 1.0f / std::sqrt(static_cast<float>(cols)));
                w.add_quantized(name, quant::quantize(dense.view(), format, group));
            }
            for (const int64_t m : {9, 12, 16, 17, 24, 32, 50, 64}) {
                CAPTURE(m);
                const HostTensor xv = rng.uniform(DType::F32, {m, k});
                const HostTensor zero =
                    HostTensor::from_vector(DType::F32, {m, k}, std::vector<float>(static_cast<size_t>(m * k), 0.0f));
                for (const bool chained : {false, true}) {
                    CAPTURE(chained);
                    Graph g;
                    Value x = g.input("x", DType::F32, {m, k});
                    if (chained) x = g.add(x, g.input("zero", DType::F32, {m, k}));  // made by an op: kept in f16
                    for (const char* name : {"a", "b", "c"}) {
                        const Value y = g.matmul(x, g.weight(w, name));
                        g.output(name, chained ? g.matmul(y, g.weight(w, std::string("n") + name)) : y);
                    }
                    TensorMap inputs{{"x", xv}};
                    if (chained) inputs["zero"] = zero;
                    const TensorMap out = dev::run(g, w, inputs);
                    for (const char* name : {"a", "b", "c"}) {
                        CAPTURE(name);
                        Tensor64 expected = test::ref::matmul(to_f64(xv), to_f64(w.tensor(name)));
                        if (chained) expected = test::ref::matmul(expected, to_f64(w.tensor(std::string("n") + name)));
                        CHECK(dev::close("matmul_quant parts", out.at(name), expected,
                                         dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
                    }
                }
            }
        }
    }

    TEST_CASE("quantized matmul at every row count from 1 to 32: the GEMV, its matrix-engine version, quant_gemm") {
        test::TensorRng rng(48);
        // q4 affine at groups 32, 64 and 128, q8 at 32 and 64, and a symmetric q4 (Q4_0 blocks: a pack's q4 without
        // biases); N 48 (three sub-groups of 16), K 768 (three steps of 256: slices of one); xmx_rows=8 keeps
        // quant_gemm past 8 rows, gemv=xmx takes the matrix engines from one row, and with it up to 8 rows xmx_wide
        // runs them at 256 registers a thread (0: every weight) or at 128 (a bound past any weight) on any device
        const int64_t n = 48, k = 768;
        struct Spec {
            const char* name;
            DType format;
            int64_t group;
        };
        const Spec specs[] = {{"q4g32", DType::Q4, 32},  {"q4g64", DType::Q4, 64}, {"q4g128", DType::Q4, 128},
                              {"q8g32", DType::Q8, 32},  {"q8g64", DType::Q8, 64}, {"q4sym", DType::Block, 32}};
        test::MemoryWeights w;
        for (const Spec& sp : specs) {
            if (sp.format == DType::Block) {
                w.add_block(sp.name, BlockFormat::Q4_0, {n, k},
                            test::random_blocks(BlockFormat::Q4_0, n * k / block_layout(BlockFormat::Q4_0).weights, 7));
            } else {
                const HostTensor dense = rng.uniform(DType::F32, {n, k}, 1.0f / std::sqrt(static_cast<float>(k)));
                w.add_quantized(sp.name, quant::quantize(dense.view(), sp.format, sp.group));
            }
        }
        for (const std::string mode : {"auto", "xmx", "rows8", "wide", "narrow"}) {
            CAPTURE(mode);
            SessionOptions o = dev::options();
            if (mode == "xmx" || mode == "wide" || mode == "narrow") o.extra["gemv"] = "xmx";
            if (mode == "rows8") o.extra["xmx_rows"] = "8";
            if (mode == "wide") o.extra["xmx_wide"] = "0";
            if (mode == "narrow") o.extra["xmx_wide"] = "1000000000000";
            const int64_t rows = mode == "wide" || mode == "narrow" ? 8 : 32;
            for (const Spec& sp : specs) {
                CAPTURE(sp.name);
                Graph g;
                g.output("out", g.matmul(g.input("x", DType::F32, {kT, k}), g.weight(w, sp.name)));
                const Tensor64 w64 = to_f64(w.tensor(sp.name));
                double w_max = 0;
                for (const double v : w64.data) w_max = std::max(w_max, std::abs(v));
                const double scale = w_max * std::sqrt(static_cast<double>(k));
                for (int64_t m = 1; m <= rows; ++m) {
                    CAPTURE(m);
                    const HostTensor x = rng.uniform(DType::F32, {m, k});
                    CHECK(dev::close("matmul_quant rows", dev::run(g, w, {{"x", x}}, o).at("out"),
                                     test::ref::matmul(to_f64(x), w64),
                                     dev::tolerance({2e-5 * scale, 2e-5}, {3e-3 * scale, 3e-3})));
                }
            }
        }
    }

    TEST_CASE("a gated MLP's gate and up over quantized weights: one launch with act(gate) * up, or as before") {
        test::TensorRng rng(49);
        // SwiGLU and GeGLU over q4 (affine; and AWQ input scales, which the GEMV's GLU leaves to the parts launch) and
        // q8; N 48 takes the GLU launch at every row count up to 32 (1: the GEMV's, from 2: the matrix engines'), N 40
        // (no multiple of 16) the GEMV's up to 8 rows and the matmuls past them; a gate read by another op too keeps
        // the matmuls; past 32 rows the matmuls and act_mul. A static step whose x is made by an op reads it in f16
        // past 8 rows, and the GLU then writes f16 for the matmul after it.
        const int64_t k = 512;
        struct Spec {
            const char* name;
            DType format;
            int64_t group;
            int64_t n;
            bool awq;
        };
        const Spec specs[] = {{"q4", DType::Q4, 32, 48, false},  {"q4n40", DType::Q4, 32, 40, false},
                              {"q8", DType::Q8, 64, 48, false},  {"q4g128", DType::Q4, 128, 48, false},
                              {"awq", DType::Q4, 128, 48, true}};
        for (const Spec& sp : specs) {
            CAPTURE(sp.name);
            test::MemoryWeights w;
            for (const char* part : {"gate", "up"}) {
                const HostTensor dense = rng.uniform(DType::F32, {sp.n, k}, 1.0f / std::sqrt(static_cast<float>(k)));
                if (sp.awq) {
                    std::vector<double> ms(static_cast<size_t>(k), 1.0);
                    for (int64_t c = 0; c < k; c += 29)
                        ms[static_cast<size_t>(c)] = std::string(part) == "up" ? 7.0 : 300.0;
                    w.add_quantized(part, quant::quantize_awq(dense.view(), sp.group, ms, nullptr));
                } else {
                    w.add_quantized(part, quant::quantize(dense.view(), sp.format, sp.group));
                }
            }
            w.add("down", rng.uniform(DType::F32, {16, sp.n}, 1.0f / 8));
            const Tensor64 wg = to_f64(w.tensor("gate"));
            const Tensor64 wu = to_f64(w.tensor("up"));
            for (const bool gelu : {false, true}) {
                CAPTURE(gelu);
                const auto act = [gelu](double v) {
                    return gelu ? 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
                                : v / (1.0 + std::exp(-v));
                };
                const auto expected = [&](const HostTensor& x) {
                    const Tensor64 g = test::ref::matmul(to_f64(x), wg);
                    const Tensor64 u = test::ref::matmul(to_f64(x), wu);
                    return test::ref::broadcast(g, u, [&](double a, double b) { return act(a) * b; });
                };
                const auto glu = [&](Graph& g, Value x) {
                    const Value gate = g.matmul(x, g.weight(w, "gate"));
                    const Value up = g.matmul(x, g.weight(w, "up"));
                    return std::make_pair(gate, g.mul(gelu ? g.gelu_tanh(gate) : g.silu(gate), up));
                };
                Graph dyn;
                dyn.output("h", glu(dyn, dyn.input("x", DType::F32, {kT, k})).second);
                Graph shared;  // the gate's output read by another op: no GLU launch
                const auto [gate, h] = glu(shared, shared.input("x", DType::F32, {kT, k}));
                shared.output("h", h);
                shared.output("gate", shared.scale(gate, 2.0f));
                for (const int64_t m : {1, 2, 3, 8, 9, 16, 17, 32, 33}) {
                    CAPTURE(m);
                    const HostTensor x = rng.uniform(DType::F32, {m, k});
                    const Tensor64 want = expected(x);
                    const dev::Tolerance tol = dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3});
                    CHECK(dev::close("glu", dev::run(dyn, w, {{"x", x}}).at("h"), want, tol));
                    CHECK(dev::close("glu, gate shared", dev::run(shared, w, {{"x", x}}).at("h"), want, tol));
                    for (const int64_t s : {m}) {  // static rows, x made by an op, the product read by a matmul
                        Graph st;
                        const Value xs =
                            st.add(st.input("x", DType::F32, {s, k}), st.input("zero", DType::F32, {s, k}));
                        st.output("y", st.matmul(glu(st, xs).second, st.weight(w, "down")));
                        const HostTensor zero(DType::F32, {s, k});
                        CHECK(dev::close("glu, static", dev::run(st, w, {{"x", x}, {"zero", zero}}).at("y"),
                                         test::ref::matmul(want, to_f64(w.tensor("down"))),
                                         dev::tolerance({1e-5, 1e-4}, {6e-3, 6e-3})));
                    }
                }
            }
        }
    }

    TEST_CASE("quantized GEMV on the matrix engines (gemv=xmx) against fp64, alone and with siblings") {
        test::TensorRng rng(44);
        SessionOptions xmx = dev::options();
        xmx.extra["gemv"] = "xmx";
        struct Spec {
            const char* name;
            int64_t n;
            int64_t group;
            bool awq;
        };
        // a, b and c share x, a group and AWQ-ness: one launch; d (group 64) and e (AWQ) another each; f is q8 (the
        // GEMV); g's 40 features are no multiple of 16 (the GEMV)
        for (const int64_t k : {512, 2048}) {
            CAPTURE(k);
            const Spec specs[] = {{"a", 96, 32, false}, {"b", 48, 32, false}, {"c", 16, 32, false}, {"d", 64, 64, false},
                                  {"e", 32, 128, true}, {"f", 32, 64, false}, {"g", 40, 32, false}};
            test::MemoryWeights w;
            for (const Spec& sp : specs) {
                const HostTensor dense = rng.uniform(DType::F32, {sp.n, k}, 1.0f / std::sqrt(static_cast<float>(k)));
                if (sp.awq) {
                    std::vector<double> ms(static_cast<size_t>(k), 1.0);
                    for (int64_t c = 0; c < k; c += 29)
                        ms[static_cast<size_t>(c)] = 300.0;
                    w.add_quantized(sp.name, quant::quantize_awq(dense.view(), sp.group, ms, nullptr));
                } else {
                    w.add_quantized(sp.name, quant::quantize(dense.view(), std::string(sp.name) == "f" ? DType::Q8 : DType::Q4,
                                                             sp.group));
                }
            }
            Graph g;
            const Value x = g.input("x", DType::F32, {kT, k});
            for (const Spec& sp : specs) g.output(sp.name, g.matmul(x, g.weight(w, sp.name)));
            Graph alone;  // one weight per matmul input: no siblings
            alone.output("a", alone.matmul(alone.input("x", DType::F32, {kT, k}), alone.weight(w, "a")));
            for (int64_t m = 1; m <= 8; ++m) {
                CAPTURE(m);
                const HostTensor xv = rng.uniform(DType::F32, {m, k});
                const TensorMap out = dev::run(g, w, {{"x", xv}}, xmx);
                for (const Spec& sp : specs) {
                    CAPTURE(std::string(sp.name));
                    const Tensor64 expected = test::ref::matmul(to_f64(xv), to_f64(w.tensor(sp.name)));
                    CHECK(dev::close("gemv xmx", out.at(sp.name), expected, dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
                }
                const Tensor64 expected = test::ref::matmul(to_f64(xv), to_f64(w.tensor("a")));
                CHECK(dev::close("gemv xmx alone", dev::run(alone, w, {{"x", xv}}, xmx).at("a"), expected,
                                 dev::tolerance({1e-5, 1e-4}, {4e-3, 4e-3})));
            }
        }
    }

    TEST_CASE("add and mul broadcast like numpy, including a dynamic T operand") {
        test::TensorRng rng(2);
        struct Case {
            Dims a, b;
        };
        // the last three: an operand of the other's shape with trailing dims of 1, each element held across a block
        for (const Case& c : {Case{{4, 6}, {4, 6}}, Case{{4, 6}, {6}}, Case{{4, 1, 6}, {3, 1}}, Case{{1}, {2, 3}},
                              Case{{2, 1, 5}, {1, 4, 1}}, Case{{5, 3, 6}, {5, 3, 1}}, Case{{5, 1, 1}, {5, 3, 6}},
                              Case{{5, 3, 6}, {5, 1, 1}}}) {
            CAPTURE(dims_to_string(c.a));
            CAPTURE(dims_to_string(c.b));
            const HostTensor a = rng.uniform(DType::F32, c.a);
            const HostTensor b = rng.uniform(DType::F32, c.b);
            Dims a_dims = c.a;
            if (c.a.size() > c.b.size()) a_dims[0] = kT;  // a leading dim b does not have may be dynamic
            for (const OpKind kind : {OpKind::Add, OpKind::Mul}) {
                Graph g;
                const Value va = g.input("a", DType::F32, a_dims);
                const Value vb = g.input("b", DType::F32, c.b);
                g.output("out", kind == OpKind::Add ? g.add(va, vb) : g.mul(va, vb));
                const HostTensor out = run_out(g, test::MemoryWeights{}, {{"a", a}, {"b", b}});
                const Tensor64 expected = test::ref::broadcast(
                    to_f64(a), to_f64(b), [kind](double x, double y) { return kind == OpKind::Add ? x + y : x * y; });
                CHECK(dev::close(kind == OpKind::Add ? "add" : "mul", out, expected, kElementwise));
            }
        }
    }

    TEST_CASE("scale, tanh, gelu, gelu_tanh and softcap") {
        test::TensorRng rng(3);
        const HostTensor x = rng.uniform(DType::F32, {3, 50}, 8.0f);
        const Tensor64 x64 = to_f64(x);
        struct Case {
            const char* name;
            Value (*build)(Graph&, Value);
            double (*ref)(double);
        };
        const Case cases[] = {
            {"scale", [](Graph& g, Value v) { return g.scale(v, 0.125f); }, [](double v) { return v * 0.125; }},
            {"tanh", [](Graph& g, Value v) { return g.tanh(v); }, [](double v) { return std::tanh(v); }},
            {"gelu_tanh", [](Graph& g, Value v) { return g.gelu_tanh(v); }, test::ref::gelu_tanh},
            {"gelu", [](Graph& g, Value v) { return g.gelu(v); }, test::ref::gelu},
            {"softcap", [](Graph& g, Value v) { return g.softcap(v, 3.0f); },
             [](double v) { return 3.0 * std::tanh(v / 3.0); }},
        };
        for (const Case& c : cases) {
            CAPTURE(c.name);
            Graph g;
            g.output("out", c.build(g, g.input("x", DType::F32, {kT, 50})));
            const HostTensor out = run_out(g, test::MemoryWeights{}, {{"x", x}});
            CHECK(dev::close(c.name, out, test::ref::map(x64, c.ref), dev::tolerance({1e-5, 1e-5}, {1e-2, 2e-3})));
        }
    }

    TEST_CASE("rms_norm with and without weight, no +1 offset, and with activations far beyond the f16 range") {
        test::TensorRng rng(4);
        test::MemoryWeights w;
        w.add("norm", rng.uniform(DType::BF16, {1536}, 2.0f));
        for (const float magnitude : {1.0f, 3000.0f}) {
            CAPTURE(magnitude);
            // At 3000, x^2 reaches 9e6: an f16 sum of squares would overflow, so this passes only with f32 inside.
            const HostTensor x = rng.uniform(DType::F32, {4, 1536}, magnitude);
            for (const bool with_weight : {false, true}) {
                CAPTURE(with_weight);
                Graph g;
                const Value in = g.input("x", DType::F32, {kT, 1536});
                g.output("out", with_weight ? g.rms_norm(in, g.weight(w, "norm"), 1e-6f) : g.rms_norm(in, 1e-6f));
                const HostTensor out = run_out(g, w, {{"x", x}});
                const Tensor64 weight = to_f64(w.tensor("norm"));
                const Tensor64 expected = test::ref::rms_norm(to_f64(x), with_weight ? &weight : nullptr, 1e-6);
                CHECK(dev::close(magnitude > 1 ? "rms_norm_large" : "rms_norm", out, expected,
                                 dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3})));
            }
        }
    }

    TEST_CASE("a residual's add and the rms_norm of its sum (one launch on SYCL) at decode and prefill rows") {
        // x + y read by the norm and by the next add, as a dense decoder's residual stream; widths whose rows the
        // fused pass takes at 8, 16 and 20 columns an item, and one it does not (the add and the norm as before)
        for (const int64_t width : {2560, 4096, 5120, 1004}) {
            CAPTURE(width);
            test::TensorRng rng(static_cast<uint32_t>(width));
            test::MemoryWeights w;
            w.add("norm", rng.uniform(DType::F32, {width}, 1.0f));
            Graph g;
            const Value x = g.input("x", DType::F32, {kT, width});
            const Value sum = g.add(x, g.input("y", DType::F32, {kT, width}));
            g.output("norm", g.rms_norm(sum, g.weight(w, "norm"), 1e-6f));
            g.output("next", g.add(sum, g.input("z", DType::F32, {kT, width})));
            for (const int64_t rows : {1, 3, 8, 70, 512}) {
                CAPTURE(rows);
                const HostTensor xh = rng.uniform(DType::F32, {rows, width}, 2.0f);
                const HostTensor yh = rng.uniform(DType::F32, {rows, width}, 2.0f);
                const HostTensor zh = rng.uniform(DType::F32, {rows, width}, 2.0f);
                const TensorMap out = dev::run(g, w, {{"x", xh}, {"y", yh}, {"z", zh}});
                const auto plus = [](Tensor64 a, const Tensor64& b) {
                    for (int64_t i = 0; i < a.numel(); ++i) a[i] += b[i];
                    return a;
                };
                const Tensor64 s64 = plus(to_f64(xh), to_f64(yh));
                const Tensor64 weight = to_f64(w.tensor("norm"));
                CHECK(dev::close("add_rms_norm", out.at("norm"), test::ref::rms_norm(s64, &weight, 1e-6),
                                 dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3})));
                CHECK(dev::close("add_rms_norm sum", out.at("next"), plus(s64, to_f64(zh)), kElementwise));
            }
        }
    }

    TEST_CASE("rms_norm over a map's channels (axis 1 of [N, C, H, W])") {
        test::TensorRng rng(42);
        test::MemoryWeights w;
        w.add("gamma", rng.uniform(DType::F32, {144}, 2.0f));
        const HostTensor x = rng.uniform(DType::F32, {1, 144, 33, 70}, 3.0f);
        Graph g;
        g.output("out", g.rms_norm_over(g.input("x", DType::F32, {1, 144, 33, 70}), g.weight(w, "gamma"), 1, 1e-6f));
        const HostTensor out = run_out(g, w, {{"x", x}});
        const Tensor64 gamma = to_f64(w.tensor("gamma"));
        CHECK(dev::close("rms_norm_over", out, test::ref::rms_norm_over(to_f64(x), gamma, 1, 1e-6),
                         dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3})));
        CHECK_FALSE(dev::close("rms_norm_over planted", out, test::ref::rms_norm_over(to_f64(x), gamma, 2, 1e-6),
                               dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3})));
    }

    TEST_CASE("gather picks rows of a bf16 table by i32 and i64 ids") {
        test::TensorRng rng(5);
        test::MemoryWeights w;
        w.add("table", rng.uniform(DType::BF16, {100, 24}));
        for (const DType id_type : {DType::I32, DType::I64}) {
            const HostTensor ids = rng.ints(id_type, {6}, 0, 99);
            Graph g;
            g.output("out", g.gather(g.weight(w, "table"), g.input("ids", id_type, {kT})));
            const HostTensor out = run_out(g, w, {{"ids", ids}});
            // bf16 values are exact in f16 and f32, so a gather must be exact.
            CHECK(dev::close("gather", out, test::ref::gather(to_f64(w.tensor("table")), test::to_ints(ids)), {0, 0}));
        }
    }

    TEST_CASE("gather picks rows of an i32 table as i32, bit for bit") {
        std::vector<int32_t> table(300 * 5);
        for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<int32_t>(1000003 * i % 262147);  // denormal bits
        const std::vector<int32_t> ids = {299, 0, 17, 17, 128};
        Graph g;
        g.output("out", g.gather(g.constant(test::make_tensor(DType::I32, {300, 5}, table)), g.input("ids", DType::I32, {kT})));
        const HostTensor out = run_out(g, test::MemoryWeights{}, {{"ids", test::make_tensor(DType::I32, {5}, ids)}});
        REQUIRE(out.dtype() == DType::I32);
        std::vector<int32_t> want;
        for (const int32_t id : ids) want.insert(want.end(), table.begin() + id * 5, table.begin() + id * 5 + 5);
        CHECK(std::vector<int32_t>(out.data<int32_t>(), out.data<int32_t>() + out.numel()) == want);
    }

    TEST_CASE("prev_row: each row's predecessor, zeros for the first") {
        test::TensorRng rng(8);
        for (const int64_t rows : {1, 2, 7}) {
            CAPTURE(rows);
            const HostTensor x = rng.uniform(DType::F32, {rows, 3, 4});
            Graph g;
            g.output("out", g.prev_row(g.input("x", DType::F32, {kT, 3, 4})));
            const HostTensor out = run_out(g, test::MemoryWeights{}, {{"x", x}});
            Tensor64 expected({rows, 3, 4});
            const Tensor64 x64 = to_f64(x);
            for (int64_t i = 12; i < rows * 12; ++i) expected[i] = x64[i - 12];
            CHECK(dev::close("prev_row", out, expected, kStorage));
        }
    }

    TEST_CASE("slice with static ranges and the symbolic last-n form; reshape resolves T") {
        test::TensorRng rng(6);
        const HostTensor x = rng.uniform(DType::F32, {5, 4, 8});
        const Tensor64 x64 = to_f64(x);
        struct Case {
            int axis;
            int64_t begin, end;
            int64_t ref_begin, ref_end;
        };
        for (const Case& c :
             {Case{2, 2, 6, 2, 6}, Case{1, -3, kSliceEnd, 1, 4}, Case{0, -2, kSliceEnd, 3, 5}, Case{2, 0, -1, 0, 7}}) {
            CAPTURE(c.axis);
            CAPTURE(c.begin);
            Graph g;
            g.output("out", g.slice(g.input("x", DType::F32, {kT, 4, 8}), c.axis, c.begin, c.end));
            const HostTensor out = run_out(g, test::MemoryWeights{}, {{"x", x}});
            const Tensor64 expected = test::ref::slice(x64, static_cast<size_t>(c.axis), c.ref_begin, c.ref_end);
            CHECK(dev::close("slice", out, expected, kStorage));
        }
        Graph g;
        const Value flat = g.reshape(g.input("x", DType::F32, {kT, 4, 8}), {kT, 32});
        g.output("out", g.reshape(g.scale(flat, 2.0f), {2, kT, 16}));
        const HostTensor out = run_out(g, test::MemoryWeights{}, {{"x", x}});
        Tensor64 expected = test::ref::map(x64, [](double v) { return 2 * v; });
        expected.shape = {2, 5, 16};
        CHECK(dev::close("reshape", out, expected, kStorage));
    }

    TEST_CASE("rope rotate-half with zero inv_freq entries, at small and large positions") {
        test::TensorRng rng(7);
        const int64_t heads = 3;
        const int64_t dim = 256;
        std::vector<float> inv_freq(dim / 2);
        for (size_t i = 0; i < inv_freq.size(); ++i) {
            // Gemma-style partial rotary: the upper half of the frequencies is zero (those dims pass through).
            inv_freq[i] = i < inv_freq.size() / 2 ? std::pow(10000.0f, -2.0f * static_cast<float>(i) / dim) : 0.0f;
        }
        for (const int32_t first_pos : {0, 30000}) {
            CAPTURE(first_pos);
            const HostTensor x = rng.uniform(DType::F32, {5, heads, dim});
            const HostTensor pos = test::arange_i32(first_pos, first_pos + 5);
            Graph g;
            const Value freq = g.constant(HostTensor::from_vector(DType::F32, {dim / 2}, inv_freq));
            g.output("out", g.rope(g.input("x", DType::F32, {kT, heads, dim}), g.input("pos", DType::I32, {kT}), freq));
            const HostTensor out = run_out(g, test::MemoryWeights{}, {{"x", x}, {"pos", pos}});
            const std::vector<double> freq64(inv_freq.begin(), inv_freq.end());
            const Tensor64 expected = test::ref::rope(to_f64(x), test::to_ints(pos), freq64);
            // At position 30000 an f32 angle is off by up to ~2e-3 rad (one f32 ulp of the product), as in HF.
            const dev::Tolerance tol =
                first_pos > 0 ? dev::tolerance({5e-3, 0}, {6e-3, 4e-3}) : dev::tolerance({1e-5, 1e-5}, {4e-3, 4e-3});
            CHECK(dev::close(first_pos > 0 ? "rope_pos30000" : "rope", out, expected, tol));
            const Tensor64 interleaved =
                test::ref::rope(to_f64(x), test::to_ints(pos), freq64, test::ref::RopeLayout::Interleaved);
            CHECK_FALSE(test::all_close(out, interleaved, 4e-3, 4e-3));
        }
    }

    TEST_CASE("kv_cache outputs read back in the logical [L, Hkv, D] layout across steps") {
        test::TensorRng rng(8);
        Graph g;
        const int slot = g.add_kv_slot(2, 8, 0, "layer0");
        const auto [k_all, v_all] =
            g.kv_cache(slot, g.input("k", DType::F32, {kT, 2, 8}), g.input("v", DType::F32, {kT, 2, 8}));
        g.output("k_all", k_all);
        g.output("v_all", g.scale(v_all, 1.0f));
        const auto session = dev::backend().compile(g, test::MemoryWeights{}, dev::options());
        std::vector<HostTensor> ks, vs;
        for (const int64_t t : {3, 1, 2}) {
            ks.push_back(rng.uniform(DType::F32, {t, 2, 8}));
            vs.push_back(rng.uniform(DType::F32, {t, 2, 8}));
            TensorMap out;
            session->run({{"k", ks.back()}, {"v", vs.back()}}, out);
            Tensor64 k_expected, v_expected;
            for (size_t s = 0; s < ks.size(); ++s) {
                const Tensor64 k64 = to_f64(ks[s]);
                const Tensor64 v64 = to_f64(vs[s]);
                k_expected.data.insert(k_expected.data.end(), k64.data.begin(), k64.data.end());
                v_expected.data.insert(v_expected.data.end(), v64.data.begin(), v64.data.end());
            }
            k_expected.shape = v_expected.shape = {session->num_cached(), 2, 8};
            CHECK(dev::close("kv_cache", out.at("k_all"), k_expected, kElementwise));
            CHECK(dev::close("kv_cache", out.at("v_all"), v_expected, kElementwise));
        }
    }

    TEST_CASE("w4a8 prefill matmul: q4 single, multi-part and residual add across groups 32, 64 and 128") {
        if (!dev::is_f16()) return;
        test::TensorRng rng(71);
        for (const int64_t group : {32, 64, 128}) {
            for (const int64_t m : {137, 256}) {
                CAPTURE(group);
                CAPTURE(m);
                const int64_t k = 256, n1 = 128, n2 = 192;
                test::MemoryWeights w;
                const float sc = 1.0f / std::sqrt(static_cast<float>(k));
                w.add_quantized("w1", xs::quant::quantize(rng.uniform(DType::F32, {n1, k}, sc).view(), DType::Q4,
                                                          group));
                w.add_quantized("w2", xs::quant::quantize(rng.uniform(DType::F32, {n2, k}, sc).view(), DType::Q4,
                                                          group));
                w.add_quantized("w3", xs::quant::quantize(rng.uniform(DType::F32, {n1, k}, sc).view(), DType::Q4,
                                                          group));
                const HostTensor x = rng.uniform(DType::F32, {m, k});
                const HostTensor res = rng.uniform(DType::F32, {m, n1});
                Graph g;
                const Value xv = g.input("x", DType::F32, {kT, k});
                const Value y1 = g.matmul(xv, g.weight(w, "w1"));
                const Value y2 = g.matmul(xv, g.weight(w, "w2"));
                const Value y3 = g.add(g.input("res", DType::F32, {kT, n1}), g.matmul(xv, g.weight(w, "w3")));
                g.output("y1", y1);
                g.output("y2", y2);
                g.output("y3", y3);
                xs::SessionOptions o_ref = dev::options();
                o_ref.extra["w4a8"] = "off";
                xs::SessionOptions o_a8 = dev::options();
                o_a8.extra["w4a8"] = "on";
                const auto s_ref = dev::backend().compile(g, w, o_ref);
                const auto s_a8 = dev::backend().compile(g, w, o_a8);
                TensorMap out_ref, out_a8;
                s_ref->run({{"x", x}, {"res", res}}, out_ref);
                s_a8->run({{"x", x}, {"res", res}}, out_a8);
                for (const char* name : {"y1", "y2", "y3"}) {
                    const Tensor64 r = to_f64(out_ref.at(name));
                    const Tensor64 a = to_f64(out_a8.at(name));
                    double num = 0.0, den = 0.0;
                    for (size_t idx = 0; idx < r.data.size(); ++idx) {
                        const double d = a.data[idx] - r.data[idx];
                        num += d * d;
                        den += r.data[idx] * r.data[idx];
                    }
                    const double rel = std::sqrt(num / (den + 1e-12));
                    CAPTURE(name);
                    CAPTURE(rel);
                    CHECK(rel < 0.015);
                }
            }
        }
    }

    TEST_CASE("planted bug: a matmul reference against the transposed weight must not match") {
        test::TensorRng rng(9);
        test::MemoryWeights w;
        w.add("w", rng.uniform(DType::BF16, {16, 16}, 0.25f));
        const HostTensor x = rng.uniform(DType::F32, {3, 16});
        Graph g;
        g.output("out", g.matmul(g.input("x", DType::F32, {kT, 16}), g.weight(w, "w")));
        const HostTensor out = run_out(g, w, {{"x", x}});
        Tensor64 w_t = to_f64(w.tensor("w"));
        for (int64_t i = 0; i < 16; ++i) {
            for (int64_t j = 0; j < i; ++j)
                std::swap(w_t[i * 16 + j], w_t[j * 16 + i]);
        }
        CHECK(test::all_close(out, test::ref::matmul(to_f64(x), to_f64(w.tensor("w"))), 4e-3, 4e-3));
        CHECK_FALSE(test::all_close(out, test::ref::matmul(to_f64(x), w_t), 4e-3, 4e-3));
    }
}
