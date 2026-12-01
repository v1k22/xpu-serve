// Qwen-Image 2.1's VAE decoder (AutoencoderKLQwenImage21.decode of one frame) for one image size: latent tokens to
// pixels. NCHW with a batch of one; each causal 3-D convolution of the release is its image's 2-D one. Its stages:
// the head (the latents' convolutions and the mid block, whose attention reads every pixel) over the whole grid,
// then each up block (the last with the output layers) over windows of rows of the previous stage's output. Past the
// mid block every layer reads a pixel's neighbours at most a row away (3x3 convolutions) or the pixel alone (norms
// over its channels, 1x1 convolutions, the nearest upsampling and the shortcut's channel shuffle), so a window's
// rows far enough from its cut edges come out as the whole image's.

#include <algorithm>
#include <cmath>

#include "models/qwen_image/qwen_image.h"
#include "util/error.h"

namespace xs::qwen_image {
namespace {

using graph::AttentionAttrs;
using graph::Conv2dAttrs;
using graph::Graph;
using graph::Value;

class Decoder {
public:
    Decoder(Graph& g, const VaeConfig& c, const WeightStore& w) : g_(g), c_(c), w_(w) {}

    Value weight(const std::string& name) const { return g_.weight(w_, name); }
    const Dims& shape(Value x) const { return g_.type(x).shape; }

    Value conv(Value x, const std::string& name, int64_t kernel) const {
        Conv2dAttrs a;
        a.pad_top = a.pad_bottom = a.pad_left = a.pad_right = kernel / 2;
        return g_.conv2d(x, weight(name + ".weight"), weight(name + ".bias"), a);
    }

    // [1, C, H, W] <-> [H * W, C]: a pixel's channels as a row.
    Value rows(Value x) const {
        const Dims& s = shape(x);
        return g_.transpose(g_.reshape(x, {s[1], s[2] * s[3]}), {1, 0});
    }
    Value image(Value r, int64_t height, int64_t width) const {
        return g_.reshape(g_.transpose(r, {1, 0}), {1, shape(r)[1], height, width});
    }

    // QwenImage21RMS_norm: F.normalize over the channels times sqrt(C) times gamma, which is an RMS norm over each
    // pixel's channels; its eps keeps F.normalize's (a norm under 1e-12 is taken as 1e-12) out of reach.
    Value channel_norm_rows(Value r, const std::string& gamma) const {
        const int64_t ch = shape(r)[1];
        const Value w = g_.reshape(weight(gamma), {ch});
        return g_.rms_norm(r, w, 1e-24f / static_cast<float>(ch));
    }
    Value channel_norm(Value x, const std::string& gamma) const {
        const int64_t ch = shape(x)[1];
        return g_.rms_norm_over(x, g_.reshape(weight(gamma), {ch}), 1, 1e-24f / static_cast<float>(ch));
    }

    // QwenImage21ResidualBlock: shortcut (a 1x1 convolution when the channels change), norm, SiLU, conv, norm, SiLU,
    // conv.
    Value residual(Value x, const std::string& p, int64_t in, int64_t out) const {
        const Value h = in == out ? x : conv(x, p + "conv_shortcut", 1);
        Value y = conv(g_.silu(channel_norm(x, p + "norm1.gamma")), p + "conv1", 3);
        y = conv(g_.silu(channel_norm(y, p + "norm2.gamma")), p + "conv2", 3);
        return g_.add(y, h);
    }

    // QwenImage21AttentionBlock: one head over every pixel, its 1x1 projections as matmuls over the pixels' rows.
    Value attention(Value x, const std::string& p) const {
        const Dims& s = shape(x);
        const int64_t ch = s[1], pixels = s[2] * s[3];
        const Value r = channel_norm_rows(rows(x), p + "norm.gamma");
        const Value qkv =
            g_.add(g_.matmul(r, g_.reshape(weight(p + "to_qkv.weight"), {3 * ch, ch})), weight(p + "to_qkv.bias"));
        const auto head = [&](int64_t part) {
            return g_.reshape(g_.slice(qkv, 1, part * ch, (part + 1) * ch), {pixels, 1, ch});
        };
        AttentionAttrs a;
        a.causal = false;
        a.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(ch)));
        const Value att = g_.reshape(g_.attention(head(0), head(1), head(2), a), {pixels, ch});
        const Value o =
            g_.add(g_.matmul(att, g_.reshape(weight(p + "proj.weight"), {ch, ch})), weight(p + "proj.bias"));
        return g_.add(image(o, s[2], s[3]), x);
    }

    // nearest-exact x2 (each pixel a 2x2 block): [C, H, 1, W, 1] times ones [2, 1, 2].
    Value upsample(Value x) const {
        const Dims& s = shape(x);
        const Value ones = g_.constant(HostTensor::from_vector(DType::F32, {1, 1, 2, 1, 2}, std::vector<float>(4, 1)));
        const Value up = g_.mul(g_.reshape(x, {s[1], s[2], 1, s[3], 1}), ones);
        return g_.reshape(up, {1, s[1], 2 * s[2], 2 * s[3]});
    }

    // QwenImage21DupUp3D of one frame (first_chunk): out[c, 2h + i, 2w + j] = x[k / r, h, w] for the row k = c ft 4 +
    // (ft - 1) 4 + 2i + j of x's channels each repeated r = out ft 4 / in times (ft: the block's frame factor).
    Value dup_up(Value x, int64_t in, int64_t out, int64_t ft) const {
        const Dims& s = shape(x);
        const int64_t r = out * ft * 4 / in;
        const auto row = [&](int64_t c, int64_t i, int64_t j) { return (c * ft * 4 + (ft - 1) * 4 + 2 * i + j) / r; };
        const Value table = g_.reshape(x, {in, s[2] * s[3]});
        bool by_row = true;  // the channel read depends on the output row's parity alone: whole rows move
        for (int64_t c = 0; c < out; ++c) {
            for (int64_t i = 0; i < 2; ++i)
                by_row = by_row && row(c, i, 0) == row(c, i, 1);
        }
        if (by_row) {  // [out, 2, h, w] -> [out, h, 2, w], each column doubled: x's rows copied whole, then widened
            std::vector<int32_t> ids;
            for (int64_t c = 0; c < out; ++c) {
                for (int64_t i = 0; i < 2; ++i)
                    ids.push_back(static_cast<int32_t>(row(c, i, 0)));
            }
            const Value picked = g_.gather(table, g_.constant(HostTensor::from_vector(DType::I32, {out * 2}, ids)));
            const Value rows2 = g_.transpose(g_.reshape(picked, {out, 2, s[2], s[3]}), {0, 2, 1, 3});
            const Value ones =
                g_.constant(HostTensor::from_vector(DType::F32, {1, 1, 1, 1, 2}, std::vector<float>(2, 1.0f)));
            const Value wide = g_.mul(g_.reshape(rows2, {out, s[2], 2, s[3], 1}), ones);
            return g_.reshape(wide, {1, out, 2 * s[2], 2 * s[3]});
        }
        std::vector<int32_t> ids;
        for (int64_t c = 0; c < out; ++c) {
            for (int64_t ij = 0; ij < 4; ++ij)
                ids.push_back(static_cast<int32_t>(row(c, ij / 2, ij % 2)));
        }
        const Value picked = g_.gather(table, g_.constant(HostTensor::from_vector(DType::I32, {out * 4}, ids)));
        const Value moved = g_.transpose(g_.reshape(picked, {out, 2, 2, s[2], s[3]}), {0, 3, 1, 4, 2});
        return g_.reshape(moved, {1, out, 2 * s[2], 2 * s[3]});
    }

    // The head: latent tokens [h * w, z] to the mid block's output [1, C, h, w].
    Value head(Value latents, int64_t h, int64_t w) const {
        const int64_t z = c_.z_dim;
        // Unpack the tokens (row-major over the grid) and undo the latents' normalization: z * std + mean.
        Value x = g_.reshape(g_.transpose(latents, {1, 0}), {1, z, h, w});
        x = g_.add(g_.mul(x, g_.constant(HostTensor::from_vector(DType::F32, {1, z, 1, 1}, c_.latents_std))),
                   g_.constant(HostTensor::from_vector(DType::F32, {1, z, 1, 1}, c_.latents_mean)));
        x = conv(x, "post_quant_conv", 1);
        x = conv(x, "decoder.conv_in", 3);
        {
            Graph::Scope s(g_, "mid");
            const int64_t ch = c_.up_in(0);
            x = residual(x, "decoder.mid_block.resnets.0.", ch, ch);
            x = attention(x, "decoder.mid_block.attentions.0.");
            x = residual(x, "decoder.mid_block.resnets.1.", ch, ch);
        }
        return x;
    }

    // Up block i over x [1, in, rows, columns]: [1, out, 2 rows, 2 columns]; the last block keeps its resolution and
    // ends in the output layers: the image [out_channels, rows, columns] in [-1, 1].
    Value up(size_t i, Value x) const {
        Graph::Scope s(g_, "up." + std::to_string(i));
        const std::string p = "decoder.up_blocks." + std::to_string(i) + ".";
        const int64_t in = c_.up_in(i), out = c_.up_out(i);
        const Value block_in = x;
        for (int64_t j = 0; j <= c_.res_blocks; ++j)
            x = residual(x, p + "resnets." + std::to_string(j) + ".", j == 0 ? in : out, out);
        if (i + 1 < c_.levels()) {
            x = conv(upsample(x), p + "upsampler.resample.1", 3);
            return g_.add(x, dup_up(block_in, in, out, c_.temporal_upsample[i] ? 2 : 1));
        }
        x = conv(g_.silu(channel_norm(x, "decoder.norm_out.gamma")), "decoder.conv_out", 3);
        const Dims& d = shape(x);
        return g_.reshape(g_.clamp(x, -1.0f, 1.0f), {d[1], d[2], d[3]});
    }

private:
    Graph& g_;
    const VaeConfig& c_;
    const WeightStore& w_;
};

// The buffer up block i's input goes through (graph.h's buffers).
std::string buffer_label(size_t i) {
    return "decoder.up." + std::to_string(i);
}

// Up blocks [first, last) over `window` of the `rows` rows of the first one's input (all of its columns): after the
// head when `head` (its rows the latent grid's), else read from the first's buffer from row "at"; written to the
// next block's buffer at "place", or the image past the last.
Graph stage_program(const VaeConfig& c, const WeightStore& w, bool head, size_t first, size_t last, int64_t rows,
                    int64_t window, int64_t columns) {
    Graph g;
    const Decoder d(g, c, w);
    Value x = head ? d.head(g.input("latents", DType::F32, {rows * columns, c.z_dim}), rows, columns)
                   : g.buffer_read(buffer_label(first), {1, c.up_in(first), rows, columns}, 2, window,
                                   g.input("at", DType::I32, {1}));
    int64_t scale = 1;
    for (size_t i = first; i < last; ++i) {
        x = d.up(i, x);
        scale *= i + 1 < c.levels() ? 2 : 1;
    }
    if (last == c.levels()) {
        g.output("image", x);
    } else {
        g.output("written", g.buffer_write(buffer_label(last), {1, c.up_in(last), rows * scale, columns * scale}, 2, x,
                                           g.input("place", DType::I32, {3})));
    }
    g.validate();
    return g;
}

// The most elements one of the program's values holds.
int64_t widest(const Graph& g) {
    int64_t m = 0;
    for (const auto& n : g.nodes()) {
        for (const auto& t : n.outputs)
            m = std::max(m, numel(t.shape));
    }
    return m;
}

int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

}  // namespace

std::vector<DecoderStage> decoder_stages(const VaeConfig& c, const WeightStore& w, int64_t width, int64_t height,
                                         int64_t band_elements) {
    XS_CHECK(width > 0 && height > 0 && width % c.scale == 0 && height % c.scale == 0, "qwen_image: a ", width, "x",
             height, " image is not a whole number of ", c.scale, "-pixel latents");
    XS_CHECK(band_elements >= 0, "qwen_image: a band of ", band_elements, " elements");
    const size_t levels = c.levels();
    const auto scale = [&](size_t i) -> int64_t { return i + 1 < levels ? 2 : 1; };
    // A cut edge reaches a block's output through its residual blocks' two 3x3 convolutions each and one more
    // (the upsampler's convolution, a row of the doubled input being half a row of the block's; or conv_out).
    const int64_t halo = 2 * (c.res_blocks + 1) + 1;
    // The windows each up block takes (0: none): as few as keep its widest value within band_elements, of even
    // size.
    std::vector<int64_t> window(levels, 0);
    for (size_t i = 0, rows = height / c.scale, columns = width / c.scale; i < levels && band_elements > 0; ++i) {
        const auto r = static_cast<int64_t>(rows), col = static_cast<int64_t>(columns);
        const int64_t per_row = ceil_div(widest(stage_program(c, w, false, i, i + 1, r, r, col)), r);
        const int64_t most = std::max(4 * halo, band_elements / per_row);
        if (most < r) {
            const int64_t n = ceil_div(r, most - 2 * halo);
            if (ceil_div(r, n) + 2 * halo < r) window[i] = ceil_div(r, n) + 2 * halo;
        }
        rows *= static_cast<size_t>(scale(i));
        columns *= static_cast<size_t>(scale(i));
    }
    // The stages: the head with the up blocks after it that need no windows, then each block with windows alone and
    // the blocks without windows after one together.
    std::vector<DecoderStage> stages;
    int64_t rows = height / c.scale, columns = width / c.scale;
    for (size_t first = 0; first < levels || stages.empty();) {
        const bool head = stages.empty();
        size_t last = first;
        DecoderStage s;
        s.rows = rows;
        if (!head && window[first] > 0) {
            s.window = window[first];
            s.halo = halo;
            last = first + 1;
        } else {
            s.window = rows;
            while (last < levels && window[last] == 0)
                ++last;
        }
        for (size_t i = first; i < last; ++i)
            s.scale *= scale(i);
        if (last < levels) s.buffer_elements = c.up_in(last) * rows * s.scale * columns * s.scale;
        s.program = stage_program(c, w, head, first, last, rows, s.window, columns);
        rows *= s.scale;
        columns *= s.scale;
        first = last;
        stages.push_back(std::move(s));
    }
    return stages;
}

}  // namespace xs::qwen_image
