#include "backend/sycl/attention/sycl_qsa_index.h"

#include "util/error.h"

namespace xs::sycl_be {

template <typename T>
void qsa_group_keys(sycl::queue& q, const T* ik, const T* iv, const float* key_norm, const float* inv_freq,
                    const QsaRowPositions& at, sycl::half* kg, int64_t first, int64_t groups, int64_t half,
                    int64_t group, int64_t rotary_dim, float eps) {
    if (groups <= first) return;
    const int64_t dim = 2 * half, pairs = rotary_dim / 2;
    XS_CHECK(dim % 16 == 0 && dim <= 1024 && rotary_dim <= dim && rotary_dim % 2 == 0, "qsa_group_keys: a key of ", dim,
             " values with ", rotary_dim, " rotary dims");
    XS_CHECK(at.pos == nullptr || (at.axes > 0 && at.pair_axes != nullptr), "qsa_group_keys: positions on ", at.axes,
             " axes");
    const float* row_pos = at.pos;
    const int64_t axes = at.axes;
    const int32_t* pair_axes = at.pair_axes;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> row(sycl::range<1>(static_cast<size_t>(dim)), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>((groups - first) * dim)),
                                         sycl::range<1>(static_cast<size_t>(dim))),
                       [=](sycl::nd_item<1> it) {
                           const int64_t g = first + static_cast<int64_t>(it.get_group(0));
                           const int64_t c = static_cast<int64_t>(it.get_local_id(0));
                           const T* src = c < half ? ik : iv;
                           const int64_t col = c < half ? c : c - half;
                           float s = 0.0f;
                           for (int64_t r = g * group; r < (g + 1) * group; ++r)
                               s += static_cast<float>(src[r * half + col]);
                           const float mean = s / static_cast<float>(group);
                           const float ms = sycl::reduce_over_group(it.get_group(), mean * mean, sycl::plus<float>());
                           const float x = mean * sycl::rsqrt(ms / static_cast<float>(dim) + eps) * key_norm[c];
                           row[static_cast<size_t>(c)] = x;
                           sycl::group_barrier(it.get_group());
                           float y = x;
                           if (c < 2 * pairs) {
                               const int64_t i = c < pairs ? c : c - pairs;
                               const float pos = row_pos != nullptr ? row_pos[g * group * axes + pair_axes[i]]
                                                                    : static_cast<float>(g * group);
                               const float angle = pos * inv_freq[i];
                               const float cs = sycl::cos(angle), sn = sycl::sin(angle);
                               y = c < pairs ? x * cs - row[static_cast<size_t>(c + pairs)] * sn
                                             : x * cs + row[static_cast<size_t>(c - pairs)] * sn;
                           }
                           kg[g * dim + c] = static_cast<sycl::half>(y);
                       });
    });
}

template void qsa_group_keys<sycl::half>(sycl::queue&, const sycl::half*, const sycl::half*, const float*, const float*,
                                         const QsaRowPositions&, sycl::half*, int64_t, int64_t, int64_t, int64_t,
                                         int64_t, float);
template void qsa_group_keys<float>(sycl::queue&, const float*, const float*, const float*, const float*,
                                    const QsaRowPositions&, sycl::half*, int64_t, int64_t, int64_t, int64_t, int64_t,
                                    float);

void qsa_positions(sycl::queue& q, int32_t* pos, int64_t tokens, int64_t first) {
    if (tokens == 0) return;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(tokens)),
                   [=](sycl::id<1> t) { pos[t] = static_cast<int32_t>(first + static_cast<int64_t>(t[0])); });
}

}  // namespace xs::sycl_be
