#pragma once

// A reference prompt with an image, as the engine feeds it: the vision tower's rows of the image, each prompt token's
// row in place of its embedding (the image's soft tokens) and every token's rotary position.

#include <filesystem>
#include <span>
#include <vector>

#include "backend/backend.h"
#include "engine/media.h"
#include "image/image.h"
#include "models/model.h"
#include "parity_util.h"
#include "util/error.h"

namespace xs::test {

struct MediaPrompt {
    std::vector<MediaInput> media;
    std::vector<float> rows;            // the encoder's rows, [soft tokens, hidden]
    std::vector<const float*> row_of;   // per prompt token: its row, or null
    PromptPositions positions;          // per prompt token, and the position of a text token after them
    // What the engine's calls take: empty for a prompt of text alone.
    std::span<const float* const> embeddings() const {
        return media.empty() ? std::span<const float* const>() : std::span<const float* const>(row_of);
    }
};

// `image` empty: a prompt of text, at positions 0, 1, ... on every axis. Otherwise the image of `prompt`'s run of soft
// tokens, encoded by `vision` (a session of the model's vision tower).
inline MediaPrompt media_prompt(const Model& model, Session* vision, const std::filesystem::path& image,
                                const std::vector<int32_t>& prompt) {
    MediaPrompt p;
    std::vector<int32_t> item(prompt.size(), -1);
    std::vector<int64_t> row(prompt.size(), 0);
    p.row_of.assign(prompt.size(), nullptr);
    if (!image.empty()) {
        const VisionEncoder* tower = model.vision();
        XS_CHECK(tower != nullptr && vision != nullptr, "an image prompt needs the vision tower");
        const std::vector<char> raw = read_bytes(image);
        const image::Image img =
            image::decode(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(raw.data()), raw.size()));
        p.media.push_back(tower->prepare(img));
        const int64_t width = model.info().hidden_size;
        for (const EncoderRun& run : p.media.back().runs) {
            TensorMap out;
            vision->run(run.program, run.inputs, out);
            const HostTensor& e = out.at("embeddings");
            for (int64_t r = 0; r < run.rows; ++r) {
                p.rows.insert(p.rows.end(), e.data<float>() + r * e.dim(1), e.data<float>() + r * e.dim(1) + width);
            }
        }
        int64_t next = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (prompt[i] != tower->soft_token()) continue;
            item[i] = 0;
            row[i] = next++;
        }
        XS_CHECK(next == p.media.back().num_tokens, "the prompt holds ", next, " soft tokens for an image of ",
                 p.media.back().num_tokens);
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (item[i] == 0) p.row_of[i] = p.rows.data() + row[i] * width;
        }
    }
    p.positions = rotary_positions(item, row, p.media);
    return p;
}

}  // namespace xs::test
