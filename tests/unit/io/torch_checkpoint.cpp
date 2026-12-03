// io/torch_checkpoint.h on files torch.save wrote (tests/fixtures/torch): the zip archive and the pickle read without
// Python, every dtype a state dict holds, views into a shared storage, a state dict nested under a key, and the
// refusals of what is not a checkpoint.

#include <doctest/doctest.h>

#include <cstring>
#include <filesystem>
#include <fstream>

#include "io/torch_checkpoint.h"
#include "util/error.h"

namespace {

const std::filesystem::path kDir = std::filesystem::path(XS_SOURCE_DIR) / "tests/fixtures/torch";

template <typename T>
std::vector<T> values(const xs::TensorView& v) {
    std::vector<T> out(static_cast<size_t>(v.numel()));
    std::memcpy(out.data(), v.data, out.size() * sizeof(T));
    return out;
}

void check_state_dict(const xs::TorchCheckpoint& c) {
    const auto& t = c.tensors();
    CHECK(t.size() == 8);
    const xs::TensorView& w = t.at("a.weight");
    CHECK(w.dtype == xs::DType::F32);
    CHECK(w.shape == xs::Dims{3, 5});
    CHECK(values<float>(w)[0] == doctest::Approx(1.5409960746765137));
    CHECK(values<float>(t.at("a.bias")) == std::vector<float>{1.5f, -2.0f, 3.25f});
    CHECK(t.at("half").dtype == xs::DType::F16);
    CHECK(values<uint16_t>(t.at("half"))[3] == 0x7bff);  // 65504
    CHECK(t.at("bf16").dtype == xs::DType::BF16);
    CHECK(values<uint16_t>(t.at("bf16"))[1] == 0xbec0);  // -0.375
    CHECK(values<int64_t>(t.at("ids")) == std::vector<int64_t>{7, -3, int64_t{1} << 40});
    CHECK(t.at("row_of_big").shape == xs::Dims{6});
    CHECK(values<float>(t.at("row_of_big")) == std::vector<float>{12, 13, 14, 15, 16, 17});
    CHECK(static_cast<const float*>(t.at("row_of_big").data) == static_cast<const float*>(t.at("big").data) + 12);
    CHECK(t.at("scalar").shape.empty());
    CHECK(values<float>(t.at("scalar"))[0] == 42.0f);
}

}  // namespace

TEST_SUITE("torch checkpoint") {
    TEST_CASE("a state dict torch.save wrote, at the top and under a key") {
        check_state_dict(xs::TorchCheckpoint(kDir / "plain.pth"));
        check_state_dict(xs::TorchCheckpoint(kDir / "nested.pth", "generator"));
        // Not under that key: the top-level dict, which holds a number beside the state dict.
        CHECK_THROWS_WITH_AS(xs::TorchCheckpoint(kDir / "nested.pth"), doctest::Contains("is not a tensor"), xs::Error);
    }

    TEST_CASE("what is not a checkpoint is refused by name") {
        const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "xs_not_a_checkpoint.pth";
        {
            std::ofstream f(tmp, std::ios::binary);
            f << "this is not a zip archive, just text that is long enough to look for one";
        }
        CHECK_THROWS_WITH_AS(xs::TorchCheckpoint{tmp}, doctest::Contains("not a zip archive"), xs::Error);
        std::filesystem::remove(tmp);
    }
}
