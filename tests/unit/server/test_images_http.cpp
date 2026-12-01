// The images API against a fake model: the request's fields and their defaults, each refusal a 400 naming its field,
// seeds of n images, PNG with and without alpha, JPEG, the transparency the reply reports, and the server around it
// (models, ready, health, no chat routes).

#include <doctest/doctest.h>

#include <thread>

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "image/encode.h"
#include "image/image.h"
#include "imagegen/service.h"
#include "server/image_handlers.h"
#include "server/server.h"
#include "util/base64.h"
#include "util/error.h"

namespace {

using Json = nlohmann::ordered_json;

xs::ImageModelSpec fake_spec() {
    xs::ImageModelSpec s;
    s.id = "fake-painter";
    s.arch = "fake";
    s.default_width = 64;
    s.default_height = 64;
    s.size_multiple = 32;
    s.min_side = 64;
    s.max_pixels = 128 * 128;
    s.default_steps = 4;
    s.max_steps = 20;
    s.default_guidance = 1.0f;
    s.channels = 4;
    s.latent_channels = 2;
    s.max_prompt_tokens = 64;
    return s;
}

// Pixels a function of the request: red = the seed, green = the steps, blue = the guidance, alpha 255 unless the
// prompt says "glass" (then the left half is transparent). "BOOM" breaks the device.
xs::ImageResult fake_generate(const xs::ImageRequest& r) {
    if (r.prompt == "BOOM") xs::fail("the device fell over");
    const xs::ImageRequest q = xs::resolve_image_request(fake_spec(), r);
    xs::ImageResult out;
    out.width = q.width;
    out.height = q.height;
    out.channels = 4;
    out.timing.steps = q.steps;
    out.timing.total_ms = 2.0;
    for (int64_t y = 0; y < q.height; ++y) {
        for (int64_t x = 0; x < q.width; ++x) {
            const bool clear = q.prompt.find("glass") != std::string::npos && x < q.width / 2;
            out.pixels.insert(out.pixels.end(),
                              {static_cast<uint8_t>(q.seed % 256), static_cast<uint8_t>(q.steps),
                               static_cast<uint8_t>(q.guidance * 10), static_cast<uint8_t>(clear ? 0 : 255)});
        }
    }
    return out;
}

xs::server::ImagesRequest parse(const std::string& body) {
    return xs::server::parse_images_request(Json::parse(body), fake_spec(), 77);
}

void refused(const std::string& body, const std::string& field, const std::string& words) {
    CAPTURE(body);
    try {
        parse(body);
        FAIL("accepted");
    } catch (const xs::server::InvalidRequest& e) {
        CHECK(e.param() == field);
        CHECK(std::string(e.what()).find(words) != std::string::npos);
    }
}

class RunningServer {
public:
    explicit RunningServer(xs::ImageService& service)
        : server_(service, options()), thread_([this] { server_.run(); }) {
        REQUIRE(server_.wait_until_listening(5000));
    }
    ~RunningServer() {
        server_.stop();
        thread_.join();
    }
    httplib::Client client() const { return httplib::Client("127.0.0.1", server_.bound_port()); }

private:
    static xs::server::ServerOptions options() {
        xs::server::ServerOptions o;
        o.port = 0;
        return o;
    }
    xs::server::Server server_;
    std::thread thread_;
};

std::vector<uint8_t> image_bytes(const Json& data_entry) {
    const auto bytes = xs::base64_decode(data_entry["b64_json"].get<std::string>());
    REQUIRE(bytes.has_value());
    return *bytes;
}

}  // namespace

TEST_CASE("images request: defaults, the vLLM-Omni fields, seeds") {
    const auto r = parse(R"({"prompt": "a cat"})");
    CHECK(r.image.prompt == "a cat");
    CHECK(r.image.width == 64);
    CHECK(r.image.height == 64);
    CHECK(r.image.steps == 4);
    CHECK(r.image.guidance == 1.0f);
    CHECK(r.image.seed == 77);  // drawn by the server when absent
    CHECK(r.n == 1);
    CHECK_FALSE(r.jpeg);
    CHECK(r.compression == -1);

    const auto s = parse(R"({"prompt": "a cat", "size": "128x96", "n": 3, "seed": 5, "num_inference_steps": 12,
        "negative_prompt": "blur", "true_cfg_scale": 4.5, "output_format": "jpeg", "output_compression": 80,
        "background": "opaque", "quality": "auto", "response_format": "b64_json", "model": "x", "user": "u",
        "stream": false, "moderation": "auto"})");
    CHECK(s.image.width == 128);
    CHECK(s.image.height == 96);
    CHECK(s.n == 3);
    CHECK(s.image.seed == 5);
    CHECK(s.image.steps == 12);
    CHECK(s.image.negative_prompt == "blur");
    CHECK(s.image.guidance == 4.5f);
    CHECK(s.jpeg);
    CHECK(s.compression == 80);
    CHECK(s.opaque);
    CHECK(parse(R"({"prompt": "a cat", "size": "auto"})").image.width == 64);
}

TEST_CASE("images request: each refusal names its field") {
    refused(R"({"size": "64x64"})", "prompt", "required");
    refused(R"({"prompt": 3})", "prompt", "string");
    refused(R"({"prompt": "x", "size": "64"})", "size", "WIDTHxHEIGHT");
    refused(R"({"prompt": "x", "size": "48x64"})", "size", "multiples of 32");
    refused(R"({"prompt": "x", "size": "256x256"})", "size", "pixels");
    refused(R"({"prompt": "x", "size": "32x64"})", "size", "under the 64 pixels a side");
    refused(R"({"prompt": "x", "n": 0})", "n", "1 to 10");
    refused(R"({"prompt": "x", "num_inference_steps": 21})", "num_inference_steps", "1 to 20");
    refused(R"({"prompt": "x", "negative_prompt": "y"})", "negative_prompt", "true_cfg_scale");
    refused(R"({"prompt": "x", "true_cfg_scale": 0.5})", "true_cfg_scale", "1 to 20");
    refused(R"({"prompt": "x", "guidance_scale": 3})", "guidance_scale", "true_cfg_scale");
    refused(R"({"prompt": "x", "response_format": "url"})", "response_format", "b64_json");
    refused(R"({"prompt": "x", "output_format": "webp"})", "output_format", "png and jpeg");
    refused(R"({"prompt": "x", "output_compression": 101})", "output_compression", "0 to 100");
    refused(R"({"prompt": "x", "background": "transparent"})", "background", "prompt asks");
    refused(R"({"prompt": "x", "quality": "high"})", "quality", "not supported");
    refused(R"({"prompt": "x", "style": "vivid"})", "style", "not supported");
    refused(R"({"prompt": "x", "stream": true})", "stream", "whole");
    refused(R"({"prompt": "x", "partial_images": 2})", "partial_images", "whole");
    refused(R"({"prompt": "x", "lora": {"name": "a"}})", "lora", "not a field");
    refused(R"({"prompt": "x", "seed": "7"})", "seed", "integer");
}

TEST_CASE("images: PNG keeps the pixels and the alpha, JPEG and an opaque background drop it") {
    xs::ImageResult r = fake_generate(parse(R"({"prompt": "glass"})").image);
    xs::server::ImagesRequest q = parse(R"({"prompt": "glass"})");
    const std::vector<uint8_t> png = xs::server::encode_image(r, q);
    const xs::image::Image back = xs::image::decode(png);  // decodes RGB: the alpha's bytes dropped
    REQUIRE(back.width == r.width);
    REQUIRE(back.height == r.height);
    for (size_t p = 0; p < back.rgb.size() / 3; ++p) {
        for (int c = 0; c < 3; ++c)
            CHECK(back.rgb[p * 3 + c] == r.pixels[p * 4 + c]);
    }
    CHECK(png[25] == 6);  // IHDR color type 6: RGBA
    q.opaque = true;
    CHECK(xs::server::encode_image(r, q)[25] == 2);  // RGB
    q.opaque = false;
    q.jpeg = true;
    const std::vector<uint8_t> jpeg = xs::server::encode_image(r, q);
    CHECK(jpeg[0] == 0xFF);
    CHECK(jpeg[1] == 0xD8);
    const xs::image::Image j = xs::image::decode(jpeg);
    CHECK(j.width == r.width);
    CHECK(std::abs(static_cast<int>(j.rgb[0]) - static_cast<int>(r.pixels[0])) <= 3);
    // PNG levels do not change the pixels
    q.jpeg = false;
    for (const int c : {1, 50, 100}) {
        q.compression = c;
        CHECK(xs::image::decode(xs::server::encode_image(r, q)).rgb == back.rgb);
    }
}

TEST_CASE("images API over HTTP: n seeds, formats, transparency, refusals, models and ready") {
    xs::ImageService service(fake_spec(), fake_generate, {});
    RunningServer server(service);
    auto client = server.client();
    const auto post = [&](const std::string& body) {
        return client.Post("/v1/images/generations", body, "application/json");
    };
    auto res = post(R"({"prompt": "a cat", "n": 3, "seed": 10, "num_inference_steps": 7})");
    REQUIRE(res);
    REQUIRE(res->status == 200);
    CHECK(res->has_header("Server-Timing"));
    Json body = Json::parse(res->body);
    REQUIRE(body["data"].size() == 3);
    CHECK(body["size"] == "64x64");
    CHECK(body["output_format"] == "png");
    CHECK(body["background"] == "opaque");
    CHECK(body["data"][0]["revised_prompt"].is_null());
    for (int i = 0; i < 3; ++i) {
        const xs::image::Image img = xs::image::decode(image_bytes(body["data"][i]));
        CHECK(img.rgb[0] == 10 + i);  // seed, seed + 1, ...
        CHECK(img.rgb[1] == 7);
    }
    res = post(R"({"prompt": "glass dragon", "seed": 1})");
    REQUIRE(res);
    CHECK(Json::parse(res->body)["background"] == "transparent");
    res = post(R"({"prompt": "glass dragon", "seed": 1, "output_format": "jpeg"})");
    REQUIRE(res);
    body = Json::parse(res->body);
    CHECK(body["output_format"] == "jpeg");
    CHECK(body["background"] == "opaque");

    res = post(R"({"prompt": "x", "size": "48x64"})");
    REQUIRE(res);
    CHECK(res->status == 400);
    CHECK(Json::parse(res->body)["error"]["param"] == "size");
    res = post(R"({"prompt": "BOOM"})");
    REQUIRE(res);
    CHECK(res->status == 500);
    res = client.Get("/v1/models");
    REQUIRE(res);
    CHECK(Json::parse(res->body)["data"][0]["id"] == "fake-painter");
    res = client.Get("/ready");
    REQUIRE(res);
    CHECK(res->status == 200);
    res = client.Get("/health");
    REQUIRE(res);
    CHECK(res->status == 200);
    res = client.Post("/v1/chat/completions", R"({"messages": []})", "application/json");
    REQUIRE(res);
    CHECK(res->status == 404);
}
