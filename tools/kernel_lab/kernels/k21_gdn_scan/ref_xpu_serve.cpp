#include "kernel_api.hpp"
#include "backend/sycl/linear_attention/sycl_linear_attention.h"

namespace {

class FixedScratch final : public xs::sycl_be::Scratch {
public:
    FixedScratch(void* p, size_t cap) : p_(p), cap_(cap) {}
    void* get(size_t bytes) override {
        XS_CHECK(bytes <= cap_, "k21 FixedScratch: need ", bytes, " bytes, have ", cap_);
        return p_;
    }
    void* get_host(size_t) override { return nullptr; }

private:
    void* p_;
    size_t cap_;
};

}  // namespace

// Live xpu-serve production baseline adapter (linked only into trusted xs_klab_ref_k21_gdn_scan).
// Calls xs::sycl_be::gdn_scan directly on all 8 shapes.
void launch_gdn_scan(
    sycl::queue& q,
    const float* y,
    const float* a,
    const float* b,
    const float* dt_bias,
    const float* neg_a,
    const float* state_in,
    float* state_out,
    float* out,
    void* scratch,
    size_t scratch_bytes,
    int T,
    int Hk,
    int Hv) {
    xs::sycl_be::GdnShape s;
    s.k_heads = Hk;
    s.v_heads = Hv;
    s.dk = 128;
    s.dv = 128;
    s.kernel = 4;
    s.tiled = false;

    xs::sycl_be::GdnGates gates;
    gates.a = a;
    gates.b = b;
    gates.ld = Hv;
    gates.dt_bias = dt_bias;
    gates.neg_a = neg_a;

    FixedScratch fs(scratch, scratch_bytes);
    xs::sycl_be::gdn_scan(q, fs, s, y, gates, 0, T / 64, state_in, state_out, out);
}
