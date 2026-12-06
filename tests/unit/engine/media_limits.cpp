// The service's limits on a media item: device memory for an encoder's largest run is reserved at load
// (Session::reserve_run), at most the context's tokens, and an image the processor makes larger is refused by name
// before anything runs. A tiny Qwen4 with its tower (a GGUF import, tiny_qwen4_tower.h) on cpu-ref, where the context
// is the bound.
#include <doctest/doctest.h>

#include <filesystem>
#include <string>
#include <vector>

#include "convert/import_test_util.h"
#include "convert/tiny_qwen4_tower.h"
#include "image/encode.h"
#include "service/engine_service.h"
#include "util/error.h"

using namespace xs;
namespace fs = std::filesystem;

namespace {

std::vector<uint8_t> png(int64_t width, int64_t height) {
    std::vector<uint8_t> rgb(static_cast<size_t>(width * height * 3));
    for (size_t i = 0; i < rgb.size(); ++i)
        rgb[i] = static_cast<uint8_t>((i * 37 + i / 7) % 251);
    return image::encode_png(rgb, width, height, 3);
}

}  // namespace

TEST_SUITE("media limits") {
    TEST_CASE("an image past what its encoder holds memory for beside the context is refused by name") {
        const test::TempDir work("xs_media_limits");
        const fs::path pack = test::import_tiny_qwen4_with_tower(work.path);
        ServiceOptions o;
        o.backend = "cpu-ref";
        o.session.precision = DType::F32;
        o.engine.max_context = 100;  // images of up to 99 tokens
        o.engine.prefill_chunk = 64;
        const auto service = EngineService::create(pack, o);
        REQUIRE(service->accepts(Modality::Image));
        // 256 x 256: the processor's least pixels, 8 x 8 tokens
        CHECK(service->prepare_media(Modality::Image, png(256, 256)).num_tokens == 64);
        // 512 x 512: 16 x 16 tokens
        try {
            service->prepare_media(Modality::Image, png(512, 512));
            FAIL("an image of 256 tokens was taken");
        } catch (const Error& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.find("an image of 512 x 512 pixels is 256 tokens") != std::string::npos);
            CHECK(what.find("more than the 99 image tokens") != std::string::npos);
            CHECK(what.find("--image-max-pixels 101376") != std::string::npos);  // 99 tokens of 32 x 32 pixels
        }
    }
}
