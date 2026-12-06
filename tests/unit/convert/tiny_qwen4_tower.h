#pragma once

// The tiny Qwen4 of tiny_qwen4_gguf.h with Qwen3.5's tower file beside it (tiny_qwen35_projector.h), imported into a
// pack under `dir`/pack: a language model with a vision tower, for what the service and convert do with one.

#include <filesystem>

#include "convert/gguf/gguf_import.h"
#include "convert/tiny_qwen35_projector.h"
#include "convert/tiny_qwen4_gguf.h"

namespace xs::test {

inline std::filesystem::path import_tiny_qwen4_with_tower(const std::filesystem::path& dir) {
    GgufWriter w = build_tiny_qwen4_gguf(dir / "src", 7);
    w.drop_value("qwen4exp.rope.dimension_sections").i32s("qwen4exp.rope.dimension_sections", {2, 1, 1, 0});
    gguf_import::ImportOptions o;
    o.source = write_tiny_qwen4_parts(w, (dir / "tiny").string());
    tiny_qwen35_projector(TinyQwen4{}.hidden).write(dir / "mmproj.gguf");
    o.mmproj = dir / "mmproj.gguf";
    o.output = dir / "pack";
    gguf_import::import_gguf(o);
    return o.output;
}

}  // namespace xs::test
