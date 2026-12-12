#include "kernel_api.hpp"

void launch_dflash_selector(
    sycl::queue& q,
    const float* unary,
    const int32_t* cand,
    const int32_t* anchor,
    const float* hidden,
    const sycl::half* pred,
    const sycl::half* succ,
    float* scores,
    int n,
    int k,
    int r,
    int /*V*/) {
    constexpr int kSg = 16;
    const size_t wg = static_cast<size_t>(k) * kSg;
    const size_t slm_floats = static_cast<size_t>(2 * k * r);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(slm_floats), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n) * wg, wg),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kSg)]] {
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                const int j = static_cast<int>(sg.get_group_linear_id());
                const int i = static_cast<int>(it.get_group(0));
                float* pred_s = slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                float* succ_s = pred_s + k * r;

                const int32_t sid = (i == 0) ? anchor[j] : cand[(i - 1) * k + j];
                const int32_t cid = cand[i * k + j];
                const sycl::half* pr = pred + static_cast<size_t>(sid) * r;
                const sycl::half* sr = succ + static_cast<size_t>(cid) * r;
                const float* hr = hidden + static_cast<size_t>(i) * r;
                float* p_dst = pred_s + j * r;
                float* s_dst = succ_s + j * r;
                for (int d = lane; d < r; d += kSg) {
                    p_dst[d] = static_cast<float>(pr[d]);
                    s_dst[d] = static_cast<float>(sr[d]) * hr[d];
                }
                sycl::group_barrier(it.get_group());

                float* out_row = scores + (static_cast<size_t>(i) * k + j) * k;
                const float* un = unary + static_cast<size_t>(i) * k;
                int c = 0;
                for (; c + 4 <= k; c += 4) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    const float* b0 = succ_s + (c + 0) * r;
                    const float* b1 = succ_s + (c + 1) * r;
                    const float* b2 = succ_s + (c + 2) * r;
                    const float* b3 = succ_s + (c + 3) * r;
                    for (int d = lane; d < r; d += kSg) {
                        const float pv = p_dst[d];
                        a0 += pv * b0[d];
                        a1 += pv * b1[d];
                        a2 += pv * b2[d];
                        a3 += pv * b3[d];
                    }
                    const float s0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                    const float s1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                    const float s2 = sycl::reduce_over_group(sg, a2, sycl::plus<float>());
                    const float s3 = sycl::reduce_over_group(sg, a3, sycl::plus<float>());
                    if (lane == 0) {
                        out_row[c + 0] = un[c + 0] + s0;
                        out_row[c + 1] = un[c + 1] + s1;
                        out_row[c + 2] = un[c + 2] + s2;
                        out_row[c + 3] = un[c + 3] + s3;
                    }
                }
                for (; c < k; ++c) {
                    float acc = 0.0f;
                    const float* bc = succ_s + c * r;
                    for (int d = lane; d < r; d += kSg) acc += p_dst[d] * bc[d];
                    const float sv = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lane == 0) out_row[c] = un[c] + sv;
                }
            });
    });
}
