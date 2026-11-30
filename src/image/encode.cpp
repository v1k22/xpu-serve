#include "image/encode.h"

#include <mutex>

#include <stb_image_write.h>

#include "util/error.h"

namespace xs::image {
namespace {

void append(void* context, void* data, int size) {
    auto* out = static_cast<std::vector<uint8_t>*>(context);
    const auto* bytes = static_cast<const uint8_t*>(data);
    out->insert(out->end(), bytes, bytes + size);
}

void check(std::span<const uint8_t> pixels, int64_t width, int64_t height, int channels, const char* what) {
    XS_CHECK(width > 0 && height > 0 && width <= (1 << 16) && height <= (1 << 16) && channels >= 1 && channels <= 4,
             what, ": a ", width, "x", height, " image of ", channels, " channels");
    XS_CHECK(pixels.size() == static_cast<size_t>(width * height * channels), what, ": ", pixels.size(),
             " bytes for a ", width, "x", height, " image of ", channels, " channels");
}

std::mutex& png_level_mutex() {  // stb_image_write reads its PNG level from a global
    static std::mutex m;
    return m;
}

}  // namespace

std::vector<uint8_t> encode_png(std::span<const uint8_t> pixels, int64_t width, int64_t height, int channels,
                                int level) {
    check(pixels, width, height, channels, "encode_png");
    XS_CHECK(level >= -1 && level <= 9, "encode_png: level ", level, " is not -1 to 9");
    std::vector<uint8_t> out;
    std::lock_guard lock(png_level_mutex());
    stbi_write_png_compression_level = level < 0 ? 8 : level;
    const int ok = stbi_write_png_to_func(append, &out, static_cast<int>(width), static_cast<int>(height), channels,
                                          pixels.data(), static_cast<int>(width) * channels);
    XS_CHECK(ok != 0 && !out.empty(), "encode_png: the encoder failed");
    return out;
}

std::vector<uint8_t> encode_jpeg(std::span<const uint8_t> pixels, int64_t width, int64_t height, int channels,
                                 int quality) {
    check(pixels, width, height, channels, "encode_jpeg");
    XS_CHECK(quality >= 1 && quality <= 100, "encode_jpeg: quality ", quality, " is not 1 to 100");
    std::vector<uint8_t> out;
    const int ok = stbi_write_jpg_to_func(append, &out, static_cast<int>(width), static_cast<int>(height), channels,
                                          pixels.data(), quality);
    XS_CHECK(ok != 0 && !out.empty(), "encode_jpeg: the encoder failed");
    return out;
}

}  // namespace xs::image
