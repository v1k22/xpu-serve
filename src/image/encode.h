#pragma once

// Images written out: PNG (1 to 4 channels, alpha kept) and JPEG (no alpha: an RGBA image's alpha is dropped, as
// PIL's convert("RGB") does), through stb_image_write.

#include <cstdint>
#include <span>
#include <vector>

namespace xs::image {

// `pixels` row-major, `channels` interleaved 8-bit values a pixel. `level`: zlib's 0 (none) to 9, -1 the encoder's
// default (8).
std::vector<uint8_t> encode_png(std::span<const uint8_t> pixels, int64_t width, int64_t height, int channels,
                                int level = -1);
// `quality` 1 to 100.
std::vector<uint8_t> encode_jpeg(std::span<const uint8_t> pixels, int64_t width, int64_t height, int channels,
                                 int quality);

}  // namespace xs::image
