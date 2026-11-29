// Image decoding, the torchvision-exact bicubic resize and content hashing.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "image/image.h"
#include "util/base64.h"
#include "util/error.h"

using namespace xs;

namespace {

std::vector<uint8_t> b64(std::string_view text) {
    auto bytes = base64_decode(text);
    REQUIRE(bytes.has_value());
    return *bytes;
}

image::Image from_rgb(int64_t width, int64_t height, std::vector<uint8_t> rgb) {
    image::Image img;
    img.width = width;
    img.height = height;
    img.rgb = std::move(rgb);
    return img;
}

// 3x2 RGB, 2x1 RGBA and 2x1 grayscale PNGs, and a uniform 16x8 JPEG, written by Pillow.
constexpr std::string_view kRgbPng =
    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAGElEQVR4nGP4z8DA8J+BgeE/I5eIHAQAADEzA++e06gjAAAAAElFTkSuQmCC";
constexpr std::string_view kRgbaPng =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGM4kWLEwMjE3AAACsEB5eZCaQEAAAAASUVORK5CYII=";
constexpr std::string_view kGrayPng =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAAAAADRSSBWAAAAC0lEQVR4nGNg/wUAAQsBAsdd+yMAAAAASUVORK5CYII=";
constexpr std::string_view kJpeg =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsK"
    "DAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAIABAD"
    "ASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKB"
    "kaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZ"
    "mqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQF"
    "BgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5"
    "OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX"
    "2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDPooor+Kz8fP/Z";

}  // namespace

TEST_SUITE("image") {
    TEST_CASE("decode PNG: RGB as is, RGBA drops alpha, grayscale is replicated") {
        const image::Image rgb = image::decode(b64(kRgbPng));
        CHECK(rgb.width == 3);
        CHECK(rgb.height == 2);
        CHECK(rgb.rgb == std::vector<uint8_t>{255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30, 40, 50, 60, 70, 80, 90});
        CHECK(image::decode(b64(kRgbaPng)).rgb == std::vector<uint8_t>{200, 100, 50, 1, 2, 3});
        CHECK(image::decode(b64(kGrayPng)).rgb == std::vector<uint8_t>{7, 7, 7, 250, 250, 250});
    }

    TEST_CASE("decode JPEG within a level or two of libjpeg") {
        const image::Image img = image::decode(b64(kJpeg));
        REQUIRE(img.width == 16);
        REQUIRE(img.height == 8);
        for (int64_t i = 0; i < img.width * img.height; ++i) {  // Pillow decodes every pixel as (90, 159, 30)
            CHECK(std::abs(img.rgb[static_cast<size_t>(3 * i)] - 90) <= 2);
            CHECK(std::abs(img.rgb[static_cast<size_t>(3 * i + 1)] - 159) <= 2);
            CHECK(std::abs(img.rgb[static_cast<size_t>(3 * i + 2)] - 30) <= 2);
        }
    }

    TEST_CASE("decode refuses empty, truncated and unknown data by name") {
        CHECK_THROWS_WITH_AS(image::decode({}), doctest::Contains("empty"), xs::Error);
        const std::vector<uint8_t> png = b64(kRgbPng);
        CHECK_THROWS_WITH_AS(image::decode(std::span(png).first(30)), doctest::Contains("could not be decoded"),
                             xs::Error);
        const std::string webp = "RIFF\x1a\0\0\0WEBPVP8 ";
        CHECK_THROWS_WITH_AS(image::decode(std::span(reinterpret_cast<const uint8_t*>(webp.data()), webp.size())),
                             doctest::Contains("supported formats: PNG, JPEG"), xs::Error);
    }

    TEST_CASE("resize_bicubic is bit-exact with torchvision's uint8 antialiased bicubic") {
        std::ifstream in(std::filesystem::path(XS_SOURCE_DIR) / "tests/fixtures/image/resize_cases.json");
        REQUIRE(in.good());
        const nlohmann::json fixture = nlohmann::json::parse(in);
        std::vector<image::Image> sources;
        for (const auto& s : fixture.at("sources")) {
            sources.push_back(from_rgb(s.at("width"), s.at("height"), b64(s.at("rgb").get<std::string>())));
        }
        for (const auto& c : fixture.at("cases")) {
            const image::Image& src = sources.at(c.at("source").get<size_t>());
            const int64_t width = c.at("width"), height = c.at("height");
            CAPTURE(src.width);
            CAPTURE(src.height);
            CAPTURE(width);
            CAPTURE(height);
            const image::Image out = image::resize_bicubic(src, width, height);
            CHECK(out.width == width);
            CHECK(out.height == height);
            const std::vector<uint8_t> expected = b64(c.at("rgb").get<std::string>());
            REQUIRE(out.rgb.size() == expected.size());
            size_t mismatches = 0;
            for (size_t i = 0; i < expected.size(); ++i)
                mismatches += out.rgb[i] != expected[i];
            CHECK(mismatches == 0);
        }
    }

    // torch.nn.functional.interpolate(u8 / 255, mode="bilinear", align_corners=False) of the image below, HWC.
    TEST_CASE("resize_bilinear_unit matches torch's bilinear interpolate of u8 / 255") {
        const auto pattern = [](int64_t w, int64_t h) {
            image::Image img;
            img.width = w;
            img.height = h;
            for (int64_t y = 0; y < h; ++y)
                for (int64_t x = 0; x < w; ++x)
                    for (int64_t c = 0; c < 3; ++c)
                        img.rgb.push_back(static_cast<uint8_t>((y * 37 + x * 11 + c * 71 + (x * y) % 13) % 256));
            return img;
        };
        const auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
            REQUIRE(a.size() == b.size());
            float d = 0.0f;
            for (size_t i = 0; i < a.size(); ++i)
                d = std::max(d, std::abs(a[i] - b[i]));
            return d;
        };
        const std::vector<float> shrink = {
            0.102450982f, 0.380882353f,  0.659313738f, 0.159640521f, 0.438071877f, 0.716503263f,
            0.21683006f,  0.495261431f,  0.773692787f, 0.274019599f, 0.552451015f, 0.83088237f,
            0.442156851f, 0.720588267f,  0.873529434f, 0.510784328f, 0.789215684f, 0.0637254938f,
            0.579411745f, 0.857843161f,  0.132352948f, 0.648039222f, 0.926470578f, 0.200980395f,
            0.781862676f, 0.0563725047f, 0.334803879f, 0.736437976f, 0.136437863f, 0.414869249f,
            0.575490475f, 0.184640482f,  0.463071853f, 0.636438191f, 0.245588198f, 0.524019599f};
        CHECK(max_diff(image::resize_bilinear_unit(pattern(5, 7), 4, 3), shrink) <= 1e-7f);
        const std::vector<float> grow = {
            0.0f,         0.278431386f,  0.556862772f,  0.010784314f, 0.289215684f,  0.567647099f,  0.032352943f,
            0.31078434f,  0.589215696f,  0.0431372561f, 0.321568638f, 0.600000024f,  0.0580392219f, 0.336470604f,
            0.61490202f,  0.0692156926f, 0.347647071f,  0.626078486f, 0.0915686339f, 0.370000005f,  0.64843142f,
            0.102745101f, 0.381176472f,  0.659607887f,  0.145098045f, 0.423529416f,  0.701960802f,  0.156862751f,
            0.435294122f, 0.713725507f,  0.180392161f,  0.458823532f, 0.737254918f,  0.192156866f,  0.470588237f,
            0.749019623f, 0.232156888f,  0.510588288f,  0.789019644f, 0.244509846f,  0.522941232f,  0.801372588f,
            0.269215703f, 0.547647059f,  0.826078475f,  0.281568646f, 0.560000062f,  0.838431418f,  0.290196091f,
            0.568627477f, 0.847058833f,  0.302941173f,  0.581372559f, 0.859803915f,  0.328431368f,  0.606862783f,
            0.885294139f, 0.34117648f,   0.619607866f,  0.898039222f};
        CHECK(max_diff(image::resize_bilinear_unit(pattern(2, 3), 4, 5), grow) <= 1e-7f);
        // LeRobot's LIBERO cameras (360 x 360) to pi0.5's 224 x 224.
        const std::vector<float> big = image::resize_bilinear_unit(pattern(360, 360), 224, 224);
        double sum = 0.0;
        for (const float v : big)
            sum += v;
        CHECK(sum == doctest::Approx(75255.3916).epsilon(1e-9));
        for (const auto& [i, want] : std::vector<std::pair<size_t, float>>{{0, 0.0575042479f},
                                                                           {1, 0.335935622f},
                                                                           {1000, 0.16672267f},
                                                                           {50000, 0.0740220994f},
                                                                           {150527, 0.846512318f}}) {
            CHECK(std::abs(big[i] - want) <= 1e-7f);
        }
    }

    TEST_CASE("resize to the same size is a copy") {
        const image::Image img = image::decode(b64(kRgbPng));
        CHECK(image::resize_bicubic(img, 3, 2).rgb == img.rgb);
    }

    TEST_CASE("content_hash tells images apart by pixels and by shape") {
        const image::Image a = from_rgb(2, 1, {1, 2, 3, 4, 5, 6});
        image::Image b = a;
        CHECK(image::content_hash(a) == image::content_hash(b));
        b.rgb[5] = 7;
        CHECK(image::content_hash(a) != image::content_hash(b));
        CHECK(image::content_hash(a) != image::content_hash(from_rgb(1, 2, {1, 2, 3, 4, 5, 6})));
    }
}
