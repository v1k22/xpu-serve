#pragma once

// Backend-agnostic cases for the hyper-connection ops (MhcRoute, StreamMix, GatedStreamRead, GatedStreamWrite and
// Qwen4's gated residual around them), against fp64 references. Each backend's test file runs them with its own
// tolerance.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "backend_test_util.h"
#include "reference_ops.h"

namespace xs::test::hc {

using graph::Graph;
using graph::kT;
using graph::Value;

struct Env {
    std::function<std::unique_ptr<Session>(const Graph&, const WeightStore&)> compile;
    double atol = 1e-5;
    double rtol = 1e-5;
    // gated_branch: the error bound (max |out - ref| / max |ref|) over quantized weights, and whether the backend runs
    // the branch fused at all (its outputs then differ in their bits from a run it cannot fuse) and the same bits twice
    double branch_rel = 1e-5;
    bool fused = false;
};

inline TensorMap run(const Env& env, const Graph& g, const TensorMap& inputs) {
    TensorMap out;
    env.compile(g, MemoryWeights{})->run(inputs, out);
    return out;
}

// 2 streams (SenseNova Loop's) and 4, with a bias and without, router outputs as large as a trained router's and
// larger (the logsumexp must subtract its peak); 20 iterations as the checkpoints run, and 1 and 3, which a backend
// that ran a fixed count, or the column step first, would get wrong.
inline void mhc_route(const Env& env) {
    TensorRng rng(41);
    const HostTensor z2 = rng.uniform(DType::F32, {7, 8}, 4.0f);
    const HostTensor b2 = rng.uniform(DType::F32, {8}, 2.0f);
    HostTensor z4 = rng.uniform(DType::F32, {7, 24}, 4.0f);
    z4.data<float>()[13] = 60.0f;
    z4.data<float>()[100] = -60.0f;
    Graph g;
    const Value v2 = g.input("z2", DType::F32, {kT, 8});
    const Value v4 = g.input("z4", DType::F32, {kT, 24});
    const auto out_maps = [&](const std::string& name, const graph::MhcMaps& m) {
        g.output(name + ".pre", m.pre);
        g.output(name + ".post", m.post);
        g.output(name + ".mix", m.mix);
    };
    out_maps("s2_20", g.mhc_route(v2, g.input("b2", DType::F32, {8}), 2, 20));
    out_maps("s2_1", g.mhc_route(v2, Value{}, 2, 1));
    out_maps("s4_20", g.mhc_route(v4, Value{}, 4, 20));
    out_maps("s4_3", g.mhc_route(v4, Value{}, 4, 3));
    const TensorMap out = run(env, g, {{"z2", z2}, {"b2", b2}, {"z4", z4}});
    const Tensor64 bias = to_f64(b2);
    const auto check = [&](const std::string& name, const ref::MhcMaps& e) {
        CAPTURE(name);
        CHECK(all_close(out.at(name + ".pre"), e.pre, env.atol, env.rtol));
        CHECK(all_close(out.at(name + ".post"), e.post, env.atol, env.rtol));
        CHECK(all_close(out.at(name + ".mix"), e.mix, env.atol, env.rtol));
    };
    check("s2_20", ref::mhc_route(to_f64(z2), &bias, 2, 20));
    check("s2_1", ref::mhc_route(to_f64(z2), nullptr, 2, 1));
    check("s4_20", ref::mhc_route(to_f64(z4), nullptr, 4, 20));
    check("s4_3", ref::mhc_route(to_f64(z4), nullptr, 4, 3));
    // planted: one iteration is not three; the bias counts
    CHECK_FALSE(all_close(out.at("s4_3.mix"), ref::mhc_route(to_f64(z4), nullptr, 4, 1).mix, env.atol, env.rtol));
    CHECK_FALSE(all_close(out.at("s2_20.mix"), ref::mhc_route(to_f64(z2), nullptr, 2, 20).mix, env.atol, env.rtol));
    // after the last column step every column of a mix sums to 1
    const std::vector<float> m = out.at("s2_20.mix").to_f32();
    for (size_t r = 0; r < 7; ++r) {
        CHECK(m[r * 4 + 0] + m[r * 4 + 2] == doctest::Approx(1.0).epsilon(1e-3));
        CHECK(m[r * 4 + 1] + m[r * 4 + 3] == doctest::Approx(1.0).epsilon(1e-3));
    }
}

// Streams of a width no multiple of a lane count and of a model's width; one token (a decode) and several; the read
// (P = 1), the mix alone and the mix with the branch's update.
inline void stream_mix(const Env& env, int64_t tokens) {
    for (const int64_t d : {int64_t{100}, int64_t{4096}}) {
        CAPTURE(d);
        TensorRng rng(static_cast<uint32_t>(42 + d + tokens));
        const HostTensor mix = rng.uniform(DType::F32, {tokens, 2, 2});
        const HostTensor pre = rng.uniform(DType::F32, {tokens, 1, 2});
        const HostTensor post = rng.uniform(DType::F32, {tokens, 2}, 2.0f);
        const HostTensor x = rng.uniform(DType::F32, {tokens, 2, d}, 3.0f);
        const HostTensor y = rng.uniform(DType::F32, {tokens, d}, 3.0f);
        const HostTensor m4 = rng.uniform(DType::F32, {tokens, 4, 4});
        const HostTensor x4 = rng.uniform(DType::F32, {tokens, 4, d}, 3.0f);
        Graph g;
        const Value vx = g.input("x", DType::F32, {kT, 2, d});
        const Value vmix = g.input("mix", DType::F32, {kT, 2, 2});
        g.output("read", g.stream_mix(g.input("pre", DType::F32, {kT, 1, 2}), vx));
        g.output("mix", g.stream_mix(vmix, vx));
        const Value vpost = g.input("post", DType::F32, {kT, 2});
        g.output("merge", g.stream_mix(vmix, vx, vpost, g.input("y", DType::F32, {kT, d})));
        g.output("mix4", g.stream_mix(g.input("m4", DType::F32, {kT, 4, 4}), g.input("x4", DType::F32, {kT, 4, d})));
        const TensorMap out =
            run(env, g, {{"x", x}, {"mix", mix}, {"pre", pre}, {"post", post}, {"y", y}, {"m4", m4}, {"x4", x4}});
        const Tensor64 post64 = to_f64(post), y64 = to_f64(y);
        CHECK(all_close(out.at("read"), ref::stream_mix(to_f64(pre), to_f64(x)), env.atol, env.rtol));
        CHECK(all_close(out.at("mix"), ref::stream_mix(to_f64(mix), to_f64(x)), env.atol, env.rtol));
        CHECK(all_close(out.at("merge"), ref::stream_mix(to_f64(mix), to_f64(x), &post64, &y64), env.atol, env.rtol));
        CHECK(all_close(out.at("mix4"), ref::stream_mix(to_f64(m4), to_f64(x4)), env.atol, env.rtol));
        // planted: the mix transposed
        CHECK_FALSE(all_close(out.at("mix"), ref::stream_mix(ref::transpose(to_f64(mix), {0, 2, 1}), to_f64(x)),
                              env.atol, env.rtol));
    }
}

// Qwen4's gated residual: GatedStreamRead (the streams' mean weighted by sigmoid gates per channel), GatedStreamWrite
// (a branch's output into each stream by its gate) and RmsNorm with a weight per stream; widths of a vector of four
// and not, logits as large as a trained model's.
inline void gated_streams(const Env& env, int64_t tokens) {
    constexpr int64_t s = 4;
    for (const int64_t d : {int64_t{102}, int64_t{2048}}) {
        CAPTURE(d);
        TensorRng rng(static_cast<uint32_t>(71 + d + tokens));
        const HostTensor u = rng.uniform(DType::F32, {tokens, s, d}, 6.0f);
        const HostTensor x = rng.uniform(DType::F32, {tokens, s, d}, 3.0f);
        const HostTensor v = rng.uniform(DType::F32, {tokens, s}, 8.0f);
        const HostTensor y = rng.uniform(DType::F32, {tokens, d}, 3.0f);
        const HostTensor w = rng.uniform(DType::F32, {s, d}, 2.0f);
        Graph g;
        const Value vx = g.input("x", DType::F32, {kT, s, d});
        g.output("read", g.gated_stream_read(g.input("u", DType::F32, {kT, s, d}), vx, 0.25f));
        g.output("write", g.gated_stream_write(vx, g.input("v", DType::F32, {kT, s}), g.input("y", DType::F32, {kT, d}),
                                               0.25f, 2.0f));
        g.output("norm", g.rms_norm(vx, g.input("w", DType::F32, {s, d}), 1e-6f));
        const TensorMap out = run(env, g, {{"u", u}, {"x", x}, {"v", v}, {"y", y}, {"w", w}});
        Tensor64 read{{tokens, d}, std::vector<double>(static_cast<size_t>(tokens * d))};
        Tensor64 swapped = read;  // planted: the gates read from the next stream
        Tensor64 write{{tokens, s, d}, std::vector<double>(static_cast<size_t>(tokens * s * d))};
        Tensor64 norm = write;
        const auto at = [&](const HostTensor& t, int64_t i) { return static_cast<double>(t.data<float>()[i]); };
        const auto sigmoid = [](double z) { return 1.0 / (1.0 + std::exp(-z)); };
        for (int64_t t = 0; t < tokens; ++t) {
            for (int64_t j = 0; j < s; ++j) {
                double ms = 0;
                for (int64_t c = 0; c < d; ++c)
                    ms += at(x, (t * s + j) * d + c) * at(x, (t * s + j) * d + c);
                const double inv = 1.0 / std::sqrt(ms / static_cast<double>(d) + 1e-6);
                const double gate = 2.0 * sigmoid(0.25 * at(v, t * s + j));
                for (int64_t c = 0; c < d; ++c) {
                    const int64_t i = (t * s + j) * d + c;
                    read.data[static_cast<size_t>(t * d + c)] += 0.25 * sigmoid(at(u, i)) * at(x, i);
                    swapped.data[static_cast<size_t>(t * d + c)] +=
                        0.25 * sigmoid(at(u, (t * s + (j + 1) % s) * d + c)) * at(x, i);
                    write.data[static_cast<size_t>(i)] = at(x, i) + gate * at(y, t * d + c);
                    norm.data[static_cast<size_t>(i)] = at(x, i) * inv * at(w, j * d + c);
                }
            }
        }
        CHECK(all_close(out.at("read"), read, env.atol, env.rtol));
        CHECK(all_close(out.at("write"), write, env.atol, env.rtol));
        CHECK(all_close(out.at("norm"), norm, env.atol, env.rtol));
        CHECK_FALSE(all_close(out.at("read"), swapped, env.atol, env.rtol));
    }
}

// The weights of a gated residual branch: a pack's q4 (affine, by `group`) or q8, or GGUF's Q4_0 (a symmetric q4
// read through the pack's kernels); F16 only for the inject (a pack keeps so small a weight in f16).
enum class BranchFormat { Q4, Q8, Q4_0, F16 };

inline void add_branch_weight(MemoryWeights& w, const std::string& name, int64_t n, int64_t k, BranchFormat f,
                              int64_t group, uint32_t seed, float range) {
    if (f == BranchFormat::Q4_0) {
        w.add_block(name, BlockFormat::Q4_0, {n, k}, random_blocks(BlockFormat::Q4_0, n * k / 32, seed));
        return;
    }
    TensorRng rng(seed);
    if (f == BranchFormat::F16) {
        w.add(name, rng.uniform(DType::F16, {n, k}, range));
        return;
    }
    const HostTensor dense = rng.uniform(DType::F32, {n, k}, range);
    w.add_quantized(name, quant::quantize(dense.view(), f == BranchFormat::Q4 ? DType::Q4 : DType::Q8, group));
}

// max |a - e| / max |e|
inline double rel_error(const HostTensor& actual, const Tensor64& expected) {
    double scale = 0;
    for (const double e : expected.data) scale = std::max(scale, std::abs(e));
    return max_abs_diff(actual, expected) / std::max(scale, 1e-30);
}

// Qwen4's gated residual as qwen4_layers.cpp builds it, over quantized weights: a branch (the previous branch's output
// written into 4 streams of d by their gates, the streams' norm, the down and inject matmuls, silu(down / 4), the up
// matmul and the read by sigmoid gates) and a read alone (the final mix: the norm of streams no write made, no
// inject), each at decode rows, a verify's and prefill chunks of one session; what a backend may fuse (the SYCL
// session's plan_gated_residual) against fp64 over the weights' values; the inject in `format` too, or in f16 (a
// pack's). With env.fused also the same bits twice, and other bits than a graph the backend cannot fuse (silu's output
// an output too). Planted: the gates of the next stream.
inline void gated_branch(const Env& env, int64_t d, int64_t rank, BranchFormat format, int64_t group,
                         const std::vector<int64_t>& tokens, bool f16_inject = false) {
    constexpr int64_t s = 4;
    const int64_t width = s * d;
    CAPTURE(d);
    CAPTURE(rank);
    CAPTURE(static_cast<int>(format));
    CAPTURE(group);
    CAPTURE(f16_inject);
    MemoryWeights w;
    const auto seed = static_cast<uint32_t>(d + rank + 7 * static_cast<int>(format) + group);
    // ranges of a trained model's: the down rows over 4 d inputs, the up rows' gates of a few units
    add_branch_weight(w, "down", rank, width, format, group, seed, 3.0f / std::sqrt(static_cast<float>(width)));
    add_branch_weight(w, "inject", s, width, f16_inject ? BranchFormat::F16 : format, group, seed + 1,
                      3.0f / std::sqrt(static_cast<float>(width)));
    add_branch_weight(w, "up", width, rank, format, group, seed + 2, 6.0f / std::sqrt(static_cast<float>(rank)));
    add_branch_weight(w, "down0", rank, width, format, group, seed + 3, 3.0f / std::sqrt(static_cast<float>(width)));
    add_branch_weight(w, "up0", width, rank, format, group, seed + 4, 6.0f / std::sqrt(static_cast<float>(rank)));
    TensorRng rng(seed + 5);
    HostTensor nw = rng.uniform(DType::F32, {s, d}, 0.5f);
    for (int64_t i = 0; i < nw.numel(); ++i) nw.data<float>()[i] += 1.0f;  // 1 + w, as norm_streams makes it
    const HostTensor nw0 = nw;
    // the graph; with `split` silu's outputs are outputs too, which leaves nothing for a backend to fuse there
    const auto build = [&](bool split) {
        Graph g;
        const Value r = g.input("r", DType::F32, {kT, s, d});
        const Value v = g.input("v", DType::F32, {kT, s});
        const Value y = g.input("y", DType::F32, {kT, d});
        const auto read = [&](Value streams, const HostTensor& norm_w, const std::string& down, const std::string& up,
                              const std::string& name) {
            const Value normed = g.rms_norm(streams, g.constant(norm_w), 1e-6f);
            const Value flat = g.reshape(normed, {kT, width});
            const Value lora = g.silu(g.scale(g.matmul(flat, g.weight(w, down)), 0.25f));
            if (split) g.output(name + ".silu", lora);
            const Value u = g.matmul(lora, g.weight(w, up));
            g.output(name, g.gated_stream_read(g.reshape(u, {kT, s, d}), normed, 0.25f));
            return flat;
        };
        const Value streams = g.gated_stream_write(r, v, y, 0.25f, 2.0f);
        g.output("streams", streams);
        const Value flat = read(streams, nw, "down", "up", "x");
        g.output("inject", g.matmul(flat, g.weight(w, "inject")));
        read(r, nw0, "down0", "up0", "x0");
        return g;
    };
    const Graph fused_graph = build(false);
    const std::unique_ptr<Session> session = env.compile(fused_graph, w);
    std::unique_ptr<Session> plain;
    if (env.fused) plain = env.compile(build(true), w);
    const auto f64 = [&](const std::string& name) { return to_f64(w.tensor(name)); };
    const Tensor64 down = f64("down"), inject = f64("inject"), up = f64("up"), down0 = f64("down0"), up0 = f64("up0");
    const auto sigmoid = [](double z) { return 1.0 / (1.0 + std::exp(-z)); };
    for (const int64_t t : tokens) {
        CAPTURE(t);
        const HostTensor r = rng.uniform(DType::F32, {t, s, d}, 2.0f);
        const HostTensor v = rng.uniform(DType::F32, {t, s}, 6.0f);
        const HostTensor y = rng.uniform(DType::F32, {t, d}, 2.0f);
        const TensorMap inputs{{"r", r}, {"v", v}, {"y", y}};
        TensorMap out;
        session->run(inputs, out);
        // fp64: the streams, then each read
        Tensor64 streams({t, s, d});
        for (int64_t i = 0; i < t * s * d; ++i) {
            const int64_t row = i / d;
            streams[i] = r.data<float>()[i] + 2.0 * sigmoid(0.25 * v.data<float>()[row]) *
                                                  y.data<float>()[row / s * d + i % d];
        }
        struct Read {
            Tensor64 x, x_swapped, flat;
        };
        const auto reference = [&](const Tensor64& in, const HostTensor& norm_w, const Tensor64& wd,
                                   const Tensor64& wu) {
            Read o{Tensor64({t, d}), Tensor64({t, d}), Tensor64({t, width})};
            for (int64_t row = 0; row < t * s; ++row) {
                double ms = 0;
                for (int64_t c = 0; c < d; ++c) ms += in[row * d + c] * in[row * d + c];
                const double inv = 1.0 / std::sqrt(ms / static_cast<double>(d) + 1e-6);
                for (int64_t c = 0; c < d; ++c)
                    o.flat[row * d + c] = in[row * d + c] * inv * norm_w.data<float>()[row % s * d + c];
            }
            std::vector<double> lora(static_cast<size_t>(rank)), u(static_cast<size_t>(width));
            for (int64_t row = 0; row < t; ++row) {
                const double* xr = o.flat.data.data() + row * width;
                for (int64_t j = 0; j < rank; ++j) {
                    double acc = 0;
                    for (int64_t c = 0; c < width; ++c) acc += xr[c] * wd[j * width + c];
                    const double z = 0.25 * acc;
                    lora[static_cast<size_t>(j)] = z * sigmoid(z);
                }
                for (int64_t f = 0; f < width; ++f) {
                    double acc = 0;
                    for (int64_t j = 0; j < rank; ++j) acc += lora[static_cast<size_t>(j)] * wu[f * rank + j];
                    u[static_cast<size_t>(f)] = acc;
                }
                for (int64_t j = 0; j < s; ++j) {
                    for (int64_t c = 0; c < d; ++c) {
                        const double n = xr[j * d + c];
                        o.x[row * d + c] += 0.25 * sigmoid(u[static_cast<size_t>(j * d + c)]) * n;
                        o.x_swapped[row * d + c] += 0.25 * sigmoid(u[static_cast<size_t>((j + 1) % s * d + c)]) * n;
                    }
                }
            }
            return o;
        };
        const Read branch = reference(streams, nw, down, up);
        const Read alone = reference(to_f64(r), nw0, down0, up0);
        Tensor64 inj({t, s});
        for (int64_t row = 0; row < t; ++row) {
            for (int64_t j = 0; j < s; ++j) {
                double acc = 0;
                for (int64_t c = 0; c < width; ++c) acc += branch.flat[row * width + c] * inject[j * width + c];
                inj[row * s + j] = acc;
            }
        }
        CHECK(rel_error(out.at("streams"), streams) <= 1e-6);
        CHECK(rel_error(out.at("x"), branch.x) <= env.branch_rel);
        CHECK(rel_error(out.at("x0"), alone.x) <= env.branch_rel);
        CHECK(rel_error(out.at("inject"), inj) <= env.branch_rel);
        CHECK(rel_error(out.at("x"), branch.x_swapped) > 10 * env.branch_rel);
        if (!env.fused) continue;
        TensorMap again, unfused;
        session->run(inputs, again);
        plain->run(inputs, unfused);
        for (const char* name : {"streams", "x", "x0", "inject"}) {
            CAPTURE(name);
            CHECK(std::memcmp(out.at(name).raw(), again.at(name).raw(), out.at(name).nbytes()) == 0);
        }
        CHECK(rel_error(unfused.at("x"), branch.x) <= env.branch_rel);
        CHECK(std::memcmp(out.at("x").raw(), unfused.at("x").raw(), out.at("x").nbytes()) != 0);
    }
}

}  // namespace xs::test::hc
