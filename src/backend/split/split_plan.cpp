// Choosing a split: where the cuts go, and the head and the media encoders, from what each layer holds on a device.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <set>

#include "backend/split/regions.h"
#include "util/error.h"

namespace xs::split {

using graph::Graph;
using graph::Node;
using graph::OpKind;
using graph::Value;

namespace {

std::vector<std::string> split_list(std::string_view text) {
    std::vector<std::string> out;
    for (size_t pos = 0; pos <= text.size();) {
        const size_t comma = std::min(text.find(',', pos), text.size());
        std::string item(text.substr(pos, comma - pos));
        item.erase(0, item.find_first_not_of(' '));
        item.erase(item.find_last_not_of(' ') + 1);
        out.push_back(std::move(item));
        pos = comma + 1;
    }
    return out;
}

int64_t device_bytes(const TensorView& v, DType precision) {
    const int64_t n = v.numel();
    const int64_t f = precision == DType::F32 ? 4 : 2;
    switch (v.dtype) {
        case DType::F32:
        case DType::F16:
        case DType::BF16:
        case DType::F8:
        case DType::F4:
            return n * f;
        case DType::Q8:
        case DType::Q4: {
            int64_t b = static_cast<int64_t>(storage_bytes(v.dtype, n));
            if (v.quant.group > 0) b += n / v.quant.group * (v.dtype == DType::Q4 ? 4 : 2);  // f16 scales (and biases)
            return b;
        }
        case DType::Block:
            return static_cast<int64_t>(block_storage_bytes(v.block, n));
        default:
            return static_cast<int64_t>(storage_bytes(v.dtype, n));
    }
}

// What the programs hold, by key: a layer (0 to layers - 1), or the head (`layers`), whose device the plan decides.
// A program without layers belongs to the key of the KV slots it reads, else to the head's.
struct Holdings {
    int64_t layers = 0;
    std::map<std::string, std::set<int64_t>> weights;          // a weight's name -> the keys that read it
    std::map<std::string, std::pair<int64_t, int64_t>> state;  // a slot -> (its key, bytes of every sequence)
    // Persistent row-indexed buffers (BufferScatter / BufferGather): label -> (keys touching it, f32 bytes).
    std::map<std::string, std::pair<std::set<int64_t>, int64_t>> buffers;
    std::set<std::pair<int64_t, int64_t>> cache_edges;         // (key, key): a KV cache's value read under another key
    std::set<std::string> encoder_weights;
};

int64_t state_bytes(const Graph& g, const Node& n, const SessionOptions& o, int64_t largest_step) {
    const int64_t sequences = std::max<int64_t>(1, o.sequences);
    switch (n.kind) {
        case OpKind::KvCache: {
            const graph::KvSlot& s = g.kv_slots()[static_cast<size_t>(std::get<graph::KvCacheAttrs>(n.attrs).slot)];
            const auto row = [&](quant::KvFormat f) -> int64_t {
                if (f == quant::KvFormat::Float) return s.head_dim * (o.precision == DType::F32 ? 4 : 2);
                const quant::KvRowBytes b = quant::kv_row_bytes(f, s.head_dim);
                return b.codes + b.scales;
            };
            const bool window = s.sliding_window > 0 && (o.window_kv || g.has_fixed_state());
            const int64_t tokens = window ? std::min(o.max_context, s.sliding_window + largest_step) : o.max_context;
            return sequences * tokens * s.num_kv_heads * (row(o.kv.k) + row(o.kv.v));
        }
        case OpKind::CausalConv:
        case OpKind::DynamicConv: {  // f32, double-buffered
            const graph::ConvSlot& s = g.conv_slots()[static_cast<size_t>(std::get<graph::StateAttrs>(n.attrs).slot)];
            return sequences * 2 * 4 * (s.kernel - 1) * s.channels;
        }
        case OpKind::GatedDelta: {
            const graph::RecurrentSlot& s =
                g.recurrent_slots()[static_cast<size_t>(std::get<graph::StateAttrs>(n.attrs).slot)];
            return sequences * 2 * 4 * s.heads * s.key_dim * s.value_dim;
        }
        default:
            return 0;
    }
}

// The weights node `i` reads, directly or through values of weights alone.
void weights_read(const Graph& g, const std::vector<char>& fixed, Value v, std::set<std::string>& out) {
    const Node& n = g.node(v);
    if (n.kind == OpKind::Weight) {
        out.insert(std::get<graph::WeightAttrs>(n.attrs).name);
        return;
    }
    if (!fixed[static_cast<size_t>(v.node)]) return;
    for (const Value& in : n.inputs)
        weights_read(g, fixed, in, out);
}

Holdings holdings(std::span<const Graph* const> programs, std::span<const Graph* const> encoders,
                  const SessionOptions& options) {
    Holdings h;
    h.layers = count_layers(programs);
    const int64_t head = h.layers;
    int64_t largest_step = 0;
    for (const int64_t s : options.max_step_tokens)
        largest_step = std::max(largest_step, s);
    if (largest_step == 0) largest_step = options.max_context;
    std::map<std::string, int64_t> kv_key;  // a KV slot's key, from the programs with layers
    std::vector<std::vector<int64_t>> region(programs.size());
    for (size_t p = 0; p < programs.size(); ++p) {
        region[p] = regions(*programs[p]);
        for (size_t i = 0; i < region[p].size(); ++i) {
            const int64_t r = region[p][i];
            if (r == kDrafter || programs[p]->nodes()[i].kind != OpKind::KvCache) continue;
            if (r != kAnywhere) kv_key.emplace(state_key(*programs[p], programs[p]->nodes()[i]), r == kTail ? head : r);
        }
    }
    for (size_t p = 0; p < programs.size(); ++p) {
        const Graph& g = *programs[p];
        const std::vector<char> fixed = g.weight_only();
        int64_t drafter_key = head;  // a program without layers: the key of the KV slots it reads
        for (const Node& n : g.nodes()) {
            if (n.kind != OpKind::KvRead) continue;
            if (const auto it = kv_key.find(state_key(g, n)); it != kv_key.end()) drafter_key = it->second;
        }
        std::vector<int64_t> key(region[p].size(), kAnywhere);
        for (size_t i = 0; i < key.size(); ++i) {
            const int64_t r = region[p][i];
            key[i] = r == kAnywhere ? kAnywhere : r == kTail ? head : r == kDrafter ? drafter_key : r;
        }
        for (size_t i = 0; i < key.size(); ++i) {
            if (key[i] == kAnywhere) continue;
            const Node& n = g.nodes()[i];
            std::set<std::string> read;
            for (const Value& in : n.inputs) {
                weights_read(g, fixed, in, read);
                const int64_t from = key[static_cast<size_t>(in.node)];
                const Dims& shape = g.type(in).shape;
                if (from != kAnywhere && from != key[i] &&
                    std::find(shape.begin(), shape.end(), graph::kL) != shape.end()) {
                    h.cache_edges.emplace(from, key[i]);
                }
            }
            for (const std::string& w : read)
                h.weights[w].insert(key[i]);
            if (const int64_t b = state_bytes(g, n, options, largest_step); b > 0) {
                h.state.emplace(state_key(g, n), std::pair{key[i], b});
            }
            if (n.kind == OpKind::BufferScatter || n.kind == OpKind::BufferGather) {
                const auto& b = std::get<graph::BufferAttrs>(n.attrs);
                auto& entry = h.buffers[b.label];
                entry.first.insert(key[i]);
                entry.second = numel(b.shape) * static_cast<int64_t>(sizeof(float));
            }
        }
    }
    for (const Graph* g : encoders) {
        for (const Node& n : g->nodes()) {
            if (n.kind == OpKind::Weight) h.encoder_weights.insert(std::get<graph::WeightAttrs>(n.attrs).name);
        }
    }
    return h;
}

std::vector<DeviceBill> bill(const Holdings& h, const WeightStore& weights, DType precision, const Plan& plan) {
    std::vector<DeviceBill> out(plan.devices.size());
    const auto device = [&](int64_t key) { return key >= h.layers ? plan.head : plan.device_of_layer(key); };
    for (const auto& [name, keys] : h.weights) {
        std::set<size_t> on;
        for (const int64_t k : keys)
            on.insert(device(k));
        const int64_t b = device_bytes(weights.get(name), precision);
        for (const size_t d : on)
            out[d].weights += b;
    }
    for (const auto& [label, at] : h.state)
        out[device(at.first)].state += at.second;
    for (const auto& [label, info] : h.buffers) {
        std::set<size_t> on;
        for (const int64_t k : info.first) on.insert(device(k));
        for (const size_t d : on) out[d].state += info.second;
    }
    for (const std::string& name : h.encoder_weights) {
        out[plan.encoders].weights += device_bytes(weights.get(name), precision);
    }
    return out;
}

// Whether a device may start at layer `cut`: no layer at or past it reads a KV cache of a layer before it.
bool cut_allowed(const Holdings& h, int64_t cut) {
    return std::none_of(h.cache_edges.begin(), h.cache_edges.end(), [&](const auto& e) {
        return e.first < h.layers && e.second < h.layers && std::min(e.first, e.second) < cut &&
               std::max(e.first, e.second) >= cut;
    });
}

std::string allowed_cuts(const Holdings& h) {
    std::string s;
    for (int64_t k = 1; k < h.layers;) {
        if (!cut_allowed(h, k)) {
            ++k;
            continue;
        }
        int64_t e = k;
        while (e + 1 < h.layers && cut_allowed(h, e + 1))
            ++e;
        s += str_cat(s.empty() ? "" : ", ", k, e > k ? str_cat("-", e) : "");
        k = e + 1;
    }
    return s.empty() ? "none" : s;
}

// The first layers of devices 1.. that leave the most room on the device with the least, each layer's bytes on its
// device, `fixed` bytes on each device beside them (DP over the cuts, each device at least a layer).
std::vector<int64_t> balanced_cuts(const Holdings& h, const std::vector<int64_t>& layer_bytes,
                                   const std::vector<int64_t>& fixed, const std::vector<int64_t>& room) {
    const int64_t n = h.layers;
    const size_t devices = room.size();
    std::vector<int64_t> sum(static_cast<size_t>(n) + 1, 0);
    for (int64_t i = 0; i < n; ++i)
        sum[static_cast<size_t>(i) + 1] = sum[static_cast<size_t>(i)] + layer_bytes[static_cast<size_t>(i)];
    constexpr int64_t kNone = std::numeric_limits<int64_t>::min();
    // best[d][k]: the least room left on devices 0..d-1 holding layers [0, k); from[d][k] the first layer of d - 1.
    std::vector<std::vector<int64_t>> best(devices + 1, std::vector<int64_t>(static_cast<size_t>(n) + 1, kNone));
    std::vector<std::vector<int64_t>> from(devices + 1, std::vector<int64_t>(static_cast<size_t>(n) + 1, -1));
    best[0][0] = std::numeric_limits<int64_t>::max();
    for (size_t d = 0; d < devices; ++d) {
        for (int64_t j = 0; j < n; ++j) {
            if (best[d][static_cast<size_t>(j)] == kNone || (d > 0 && !cut_allowed(h, j))) continue;
            for (int64_t k = j + 1; k <= n; ++k) {
                if ((d + 1 == devices) != (k == n)) continue;
                const int64_t left = room[d] - fixed[d] - (sum[static_cast<size_t>(k)] - sum[static_cast<size_t>(j)]);
                const int64_t v = std::min(best[d][static_cast<size_t>(j)], left);
                if (v > best[d + 1][static_cast<size_t>(k)]) {
                    best[d + 1][static_cast<size_t>(k)] = v;
                    from[d + 1][static_cast<size_t>(k)] = j;
                }
            }
        }
    }
    if (best[devices][static_cast<size_t>(n)] == kNone) {
        fail("split: the ", n, " layers cannot go to ", devices, " devices: a device may start only at layers ",
             allowed_cuts(h), " (a layer that reads another's KV cache runs on that layer's device)");
    }
    std::vector<int64_t> first(devices, 0);
    int64_t k = n;
    for (size_t d = devices; d-- > 0;) {
        k = from[d + 1][static_cast<size_t>(k)];
        first[d] = k;
    }
    return first;
}

}  // namespace

Request parse_request(std::string_view devices, std::string_view shares, std::string_view layers) {
    Request r;
    r.devices = split_list(devices);
    std::set<std::string> seen;
    for (const std::string& d : r.devices) {
        if (d.empty()) fail("--devices: an empty device name in '", devices, "'");
        if (!seen.insert(d).second) fail("--devices names ", d, " twice");
    }
    if (r.devices.size() < 2) fail("--devices splits a model across two or more devices; for one, give --device");
    if (!shares.empty() && !layers.empty()) fail("give --split or --split-layers, not both");
    if (!shares.empty()) {
        for (const std::string& s : split_list(shares)) {
            double v = 0.0;
            const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
            if (ec != std::errc() || end != s.data() + s.size() || !(v > 0.0) || !std::isfinite(v)) {
                fail("--split takes a positive share of the layers a device, e.g. 3,1; got '", s, "'");
            }
            r.shares.push_back(v);
        }
        if (r.shares.size() != r.devices.size()) {
            fail("--split gives ", r.shares.size(), " shares for the ", r.devices.size(), " devices of --devices");
        }
    }
    if (!layers.empty()) {
        for (const std::string& s : split_list(layers)) {
            int64_t v = 0;
            const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
            if (ec != std::errc() || end != s.data() + s.size() || v <= 0 ||
                (!r.layers.empty() && v <= r.layers.back())) {
                fail(
                    "--split-layers takes the first layer of each device after the first, ascending, e.g. 20 or "
                    "16,32; ",
                    "got '", layers, "'");
            }
            r.layers.push_back(v);
        }
        if (r.layers.size() + 1 != r.devices.size()) {
            fail("--split-layers gives ", r.layers.size(), " first layers; the ", r.devices.size(),
                 " devices of --devices take ", r.devices.size() - 1);
        }
    }
    return r;
}

std::vector<DeviceBill> bills(std::span<const Graph* const> programs, std::span<const Graph* const> encoders,
                              const WeightStore& weights, const SessionOptions& options, const Plan& plan) {
    return bill(holdings(programs, encoders, options), weights, options.precision, plan);
}

Plan plan(std::span<const Graph* const> programs, std::span<const Graph* const> encoders, const WeightStore& weights,
          const SessionOptions& options, const Request& request, std::span<const DeviceInfo> devices) {
    const size_t count = request.devices.size();
    XS_CHECK(count >= 2, "split: a split takes two or more devices");
    const Holdings h = holdings(programs, encoders, options);
    if (h.layers < static_cast<int64_t>(count)) {
        fail("split: the model has ", h.layers, " decoder layers (nodes labelled layers.<i>), fewer than the ", count,
             " devices of --devices");
    }
    // Room on each device: what it holds less the driver's share, or equal for devices of no known size.
    std::vector<int64_t> room(count, 0);
    bool known = true;
    for (size_t d = 0; d < count; ++d) {
        const auto it = std::find_if(devices.begin(), devices.end(),
                                     [&](const DeviceInfo& i) { return i.id == request.devices[d]; });
        if (it == devices.end()) {
            std::string list;
            for (const DeviceInfo& i : devices)
                list += (list.empty() ? "" : ", ") + i.id;
            fail("--devices: no device ", request.devices[d], " (the backend has ", list, ")");
        }
        const auto total = static_cast<int64_t>(it->memory_bytes);
        room[d] = total - total / 128;
        known = known && total > 0;
    }
    if (!known) std::fill(room.begin(), room.end(), 0);

    Plan p;
    p.devices = request.devices;
    p.layers = h.layers;
    std::vector<int64_t> layer_bytes(static_cast<size_t>(h.layers), 0);
    for (const auto& [name, keys] : h.weights) {  // a weight read by several keys counted at the first
        if (*keys.begin() < h.layers)
            layer_bytes[static_cast<size_t>(*keys.begin())] += device_bytes(weights.get(name), options.precision);
    }
    for (const auto& [label, at] : h.state) {
        if (at.first < h.layers) layer_bytes[static_cast<size_t>(at.first)] += at.second;
    }
    std::vector<int64_t> asked;  // the first layers the request names
    if (!request.layers.empty()) {
        asked.push_back(0);
        asked.insert(asked.end(), request.layers.begin(), request.layers.end());
        if (asked.back() >= h.layers) {
            fail("--split-layers: ", request.devices.back(), " would start at layer ", asked.back(), "; the model has ",
                 h.layers);
        }
    } else if (!request.shares.empty()) {
        double total = 0.0, run = 0.0;
        for (const double s : request.shares)
            total += s;
        asked.push_back(0);
        for (size_t d = 0; d + 1 < count; ++d) {
            run += request.shares[d];
            const auto k = static_cast<int64_t>(std::llround(run / total * static_cast<double>(h.layers)));
            asked.push_back(std::clamp<int64_t>(k, asked.back() + 1, h.layers - static_cast<int64_t>(count - d - 1)));
        }
    }
    for (size_t d = 1; d < asked.size(); ++d) {
        if (!cut_allowed(h, asked[d])) {
            fail("split: ", request.devices[d], " cannot start at layer ", asked[d], ": a layer from it on reads the ",
                 "KV cache of a layer before it (layers that share a KV cache run on one device); a device may start ",
                 "at layers ", allowed_cuts(h));
        }
    }
    // Each choice of the head's device and the encoders': its cuts, and the bills they give.
    struct Option {
        Plan plan;
        std::vector<DeviceBill> bills;
        int64_t total = 0, least = 0;
    };
    std::vector<Option> options_tried;
    for (const size_t head : std::set<size_t>{0, count - 1}) {
        for (size_t enc = 0; enc < (encoders.empty() ? 1 : count); ++enc) {
            Option o;
            o.plan = p;
            o.plan.head = head;
            o.plan.encoders = enc;
            if (!asked.empty()) {
                o.plan.first_layer = asked;
            } else {
                std::vector<int64_t> fixed(count, 0);  // the head's and the encoders' bytes, beside the layers'
                for (const auto& [name, keys] : h.weights) {
                    const bool tail = keys.count(h.layers) > 0;
                    if (tail && (*keys.begin() == h.layers || head != 0)) {
                        fixed[head] += device_bytes(weights.get(name), options.precision);
                    }
                }
                for (const auto& [label, at] : h.state) {
                    if (at.first >= h.layers) fixed[head] += at.second;
                }
                for (const auto& [label, info] : h.buffers) {
                    if (info.first.count(h.layers) > 0) fixed[head] += info.second;
                }
                for (const std::string& name : h.encoder_weights) {
                    fixed[enc] += device_bytes(weights.get(name), options.precision);
                }
                o.plan.first_layer = balanced_cuts(h, layer_bytes, fixed, room);
            }
            o.bills = bill(h, weights, options.precision, o.plan);
            o.least = std::numeric_limits<int64_t>::max();
            for (size_t d = 0; d < count; ++d) {
                o.total += o.bills[d].total();
                o.least = std::min(o.least, room[d] - o.bills[d].total());
            }
            options_tried.push_back(std::move(o));
        }
    }
    // The head where its weights already are (the fewest bytes held twice), else after the last layer; then the
    // encoders where the most room is left.
    const Option* best = nullptr;
    for (const Option& o : options_tried) {
        if (best == nullptr || o.total < best->total ||
            (o.total == best->total &&
             (o.plan.head > best->plan.head || (o.plan.head == best->plan.head && o.least > best->least)))) {
            best = &o;
        }
    }
    return best->plan;
}

int64_t weight_bytes(const TensorView& v, DType precision) {
    return device_bytes(v, precision);
}

}  // namespace xs::split
