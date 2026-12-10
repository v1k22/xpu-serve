// Which device runs each node of a split's programs, and the programs cut into the stages each device runs.

#include <algorithm>
#include <charconv>
#include <map>
#include <set>

#include "backend/split/regions.h"
#include "util/error.h"

namespace xs::split {

using graph::Graph;
using graph::Node;
using graph::OpKind;
using graph::Value;

int64_t layer_of(std::string_view label) {
    constexpr std::string_view kPrefix = "layers.";
    if (label.substr(0, kPrefix.size()) != kPrefix) return -1;
    const std::string_view rest = label.substr(kPrefix.size());
    int64_t i = -1;
    const auto [end, ec] = std::from_chars(rest.data(), rest.data() + rest.size(), i);
    if (ec != std::errc() || end == rest.data() || i < 0) return -1;
    return end == rest.data() + rest.size() || *end == '.' ? i : -1;
}

int64_t count_layers(std::span<const Graph* const> programs) {
    int64_t n = 0;
    for (const Graph* g : programs) {
        for (const Node& node : g->nodes())
            n = std::max(n, layer_of(node.label) + 1);
    }
    return n;
}

size_t Plan::device_of_layer(int64_t layer) const {
    XS_CHECK(layer >= 0 && layer < layers, "split: no layer ", layer, " of ", layers);
    size_t d = 0;
    while (d + 1 < first_layer.size() && first_layer[d + 1] <= layer)
        ++d;
    return d;
}

std::string Plan::describe() const {
    std::string s;
    for (size_t d = 0; d < devices.size(); ++d) {
        const int64_t first = first_layer[d];
        const int64_t last = (d + 1 < devices.size() ? first_layer[d + 1] : layers) - 1;
        s += str_cat(d == 0 ? "" : ", ", first == last ? "layer " : "layers ", first);
        if (last != first) s += str_cat("-", last);
        if (head == d) s += " and the head";
        s += " on " + devices[d];
    }
    return s;
}

std::vector<int64_t> regions(const Graph& g) {
    const std::vector<Node>& nodes = g.nodes();
    const std::vector<char> fixed = g.weight_only();
    std::vector<int64_t> region(nodes.size(), kAnywhere);
    int64_t first = -1;  // the first layer node's layer
    size_t last = 0;     // the last layer node
    for (size_t i = 0; i < nodes.size(); ++i) {
        const int64_t layer = layer_of(nodes[i].label);
        if (layer < 0) continue;
        if (first < 0) first = layer;
        last = i;
    }
    int64_t current = first < 0 ? kDrafter : first;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const Node& n = nodes[i];
        if (fixed[i] || n.kind == OpKind::Input) continue;
        if (first >= 0) {
            const int64_t layer = layer_of(n.label);
            if (layer >= 0) current = layer;
            if (i > last) current = kTail;
        }
        region[i] = current;
    }
    return region;
}

std::string state_key(const Graph& g, const Node& n) {
    switch (n.kind) {
        case OpKind::KvCache:
        case OpKind::KvRead:
            return "kv:" + g.kv_slots()[static_cast<size_t>(std::get<graph::KvCacheAttrs>(n.attrs).slot)].label;
        case OpKind::CausalConv:
        case OpKind::DynamicConv:
            return "conv:" + g.conv_slots()[static_cast<size_t>(std::get<graph::StateAttrs>(n.attrs).slot)].label;
        case OpKind::GatedDelta:
            return "recurrent:" +
                   g.recurrent_slots()[static_cast<size_t>(std::get<graph::StateAttrs>(n.attrs).slot)].label;
        case OpKind::BufferWrite:
        case OpKind::BufferRead:
        case OpKind::BufferScatter:
        case OpKind::BufferGather:
            return "buffer:" + std::get<graph::BufferAttrs>(n.attrs).label;
        default:
            return {};
    }
}

std::vector<std::vector<int>> owners(std::span<const Graph* const> programs, const Plan& plan) {
    std::vector<std::vector<int>> out(programs.size());
    std::map<std::string, int> written;  // a KV slot's label -> the device of the program nodes that append to it
    std::vector<size_t> drafters;
    for (size_t p = 0; p < programs.size(); ++p) {
        const Graph& g = *programs[p];
        const std::vector<int64_t> region = regions(g);
        out[p].assign(region.size(), -1);
        if (std::find(region.begin(), region.end(), kDrafter) != region.end()) {
            drafters.push_back(p);
            continue;
        }
        for (size_t i = 0; i < region.size(); ++i) {
            if (region[i] == kAnywhere) continue;
            const int d = static_cast<int>(region[i] == kTail ? plan.head : plan.device_of_layer(region[i]));
            out[p][i] = d;
            if (g.nodes()[i].kind == OpKind::KvCache) written.emplace(state_key(g, g.nodes()[i]), d);
        }
    }
    for (const size_t p : drafters) {
        const Graph& g = *programs[p];
        int device = -1;
        std::string first_read;
        for (const Node& n : g.nodes()) {
            if (n.kind != OpKind::KvRead) continue;
            const std::string key = state_key(g, n);
            const auto it = written.find(key);
            XS_CHECK(it != written.end(), "split: program ", p, " reads KV slot '", key.substr(3),
                     "', which no program with layers writes");
            if (device >= 0 && it->second != device) {
                fail("split: program ", p, " reads KV slots on two devices ('", first_read.substr(3), "' on ",
                     plan.devices[static_cast<size_t>(device)], ", '", key.substr(3), "' on ",
                     plan.devices[static_cast<size_t>(it->second)], "); put the layers that write them on one device");
            }
            device = it->second;
            first_read = key;
        }
        if (device < 0) device = static_cast<int>(plan.head);
        const std::vector<int64_t> region = regions(g);
        for (size_t i = 0; i < region.size(); ++i) {
            if (region[i] != kAnywhere) out[p][i] = device;
        }
    }
    return out;
}

namespace {

bool writes_state(OpKind k) {
    return k == OpKind::KvCache || k == OpKind::CausalConv || k == OpKind::DynamicConv || k == OpKind::GatedDelta;
}

bool writes_buffer(OpKind k) { return k == OpKind::BufferWrite || k == OpKind::BufferScatter; }

bool reads_cache(const Graph& g, Value v) {  // a value of a KV cache's length: the cache itself, or made from it
    const Dims& shape = g.type(v).shape;
    return std::find(shape.begin(), shape.end(), graph::kL) != shape.end();
}

}  // namespace

std::vector<std::vector<Stage>> place(std::span<const Graph* const> programs, const Plan& plan) {
    XS_CHECK(plan.devices.size() >= 2 && plan.first_layer.size() == plan.devices.size() && plan.first_layer[0] == 0,
             "split: a plan of ", plan.devices.size(), " devices and ", plan.first_layer.size(), " first layers");
    for (size_t d = 1; d < plan.first_layer.size(); ++d) {
        XS_CHECK(plan.first_layer[d] > plan.first_layer[d - 1] && plan.first_layer[d] < plan.layers,
                 "split: ", plan.devices[d], " would start at layer ", plan.first_layer[d], " of ", plan.layers,
                 " (each device runs at least one layer, in order)");
    }
    XS_CHECK(plan.head < plan.devices.size() && plan.encoders < plan.devices.size(), "split: no device ", plan.head,
             " for the head or ", plan.encoders, " for the encoders");
    const std::vector<std::vector<int>> owner = owners(programs, plan);
    std::map<std::string, std::set<size_t>> buffer_readers;  // row-indexed buffer label -> devices reading it
    std::map<std::string, Dims> buffer_shapes;
    for (size_t p = 0; p < programs.size(); ++p) {
        const Graph& g = *programs[p];
        for (size_t i = 0; i < g.nodes().size(); ++i) {
            const Node& n = g.nodes()[i];
            if (n.kind != OpKind::BufferScatter && n.kind != OpKind::BufferGather) continue;
            const auto& b = std::get<graph::BufferAttrs>(n.attrs);
            const auto [it, fresh] = buffer_shapes.emplace(b.label, b.shape);
            XS_CHECK(fresh || it->second == b.shape, "split: buffer '", b.label, "' has shape ",
                     dims_to_string(it->second), " and ", dims_to_string(b.shape));
            if (n.kind == OpKind::BufferGather && owner[p][i] >= 0) {
                buffer_readers[b.label].insert(static_cast<size_t>(owner[p][i]));
            }
        }
    }
    std::map<std::string, size_t> state_device;  // every slot and slice buffer on one device
    std::vector<std::vector<Stage>> out(programs.size());
    for (size_t p = 0; p < programs.size(); ++p) {
        const Graph& g = *programs[p];
        const std::vector<Node>& nodes = g.nodes();
        const std::vector<int>& own = owner[p];
        // Stages: runs of computed nodes on one device, in order.
        std::vector<int> stage_of(nodes.size(), -1);
        std::vector<std::vector<int32_t>> members;
        std::vector<size_t> device;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (own[i] < 0) continue;
            if (device.empty() || device.back() != static_cast<size_t>(own[i])) {
                device.push_back(static_cast<size_t>(own[i]));
                members.emplace_back();
            }
            members.back().push_back(static_cast<int32_t>(i));
            stage_of[i] = static_cast<int>(members.size() - 1);
            const OpKind kind = nodes[i].kind;
            if (const std::string key = state_key(g, nodes[i]);
                !key.empty() && kind != OpKind::KvRead && kind != OpKind::BufferScatter &&
                kind != OpKind::BufferGather) {
                const auto [it, fresh] = state_device.emplace(key, device.back());
                if (!fresh && it->second != device.back()) {
                    fail("split: state '", key, "' would be on ", plan.devices[it->second], " and on ",
                         plan.devices[device.back()], " (program ", p, ", ", nodes[i].label, ")");
                }
            }
        }
        XS_CHECK(!members.empty(), "split: program ", p, " computes nothing");
        // What each stage gives: the program's outputs it computes, and the values later stages read.
        std::vector<std::vector<graph::GraphOutput>> gives(members.size());
        std::vector<std::vector<std::string>> hands(members.size());
        std::vector<std::set<std::pair<int32_t, int32_t>>> handed(members.size());
        std::vector<std::vector<BufferMirror>> mirrors(members.size());
        for (size_t s = 0; s < members.size(); ++s) {
            std::set<std::string> mirror_outs;
            for (const int32_t i : members[s]) {
                for (const Value& in : nodes[static_cast<size_t>(i)].inputs) {
                    const int from = stage_of[static_cast<size_t>(in.node)];
                    if (from < 0 || from == static_cast<int>(s)) continue;
                    if (reads_cache(g, in)) {
                        fail("split: ", nodes[static_cast<size_t>(i)].label, " on ", plan.devices[device[s]],
                             " reads a KV cache of ", nodes[static_cast<size_t>(in.node)].label, " on ",
                             plan.devices[device[static_cast<size_t>(from)]],
                             " (a layer that shares another's KV "
                             "cache runs on that layer's device): split the layers elsewhere");
                    }
                    if (handed[static_cast<size_t>(from)].insert({in.node, in.index}).second) {
                        gives[static_cast<size_t>(from)].push_back({Graph::cut_input(in), in});
                        hands[static_cast<size_t>(from)].push_back(Graph::cut_input(in));
                    }
                }
                const Node& n = nodes[static_cast<size_t>(i)];
                if (n.kind != OpKind::BufferScatter) continue;
                const auto& b = std::get<graph::BufferAttrs>(n.attrs);
                const auto rit = buffer_readers.find(b.label);
                if (rit == buffer_readers.end()) continue;
                const auto resolve = [&](Value v, std::string suffix, bool& from_output) -> std::string {
                    const Node& vn = nodes[static_cast<size_t>(v.node)];
                    if (vn.kind == OpKind::Input) {
                        from_output = false;
                        return std::get<graph::InputAttrs>(vn.attrs).name;
                    }
                    const int from = stage_of[static_cast<size_t>(v.node)];
                    if (from >= 0 && from != static_cast<int>(s)) {
                        from_output = false;
                        return Graph::cut_input(v);
                    }
                    from_output = true;
                    const std::string name = str_cat("__mirror.", i, ".", suffix);
                    if (mirror_outs.insert(name).second) gives[s].push_back({name, v});
                    return name;
                };
                for (const size_t d2 : rit->second) {
                    if (d2 == device[s]) continue;
                    BufferMirror m;
                    m.label = b.label;
                    m.shape = b.shape;
                    m.target_device = d2;
                    m.x_source = resolve(n.inputs[0], "x", m.x_from_output);
                    m.rows_source = resolve(n.inputs[1], "rows", m.rows_from_output);
                    mirrors[s].push_back(std::move(m));
                }
            }
        }
        for (const graph::GraphOutput& o : g.outputs()) {
            const int s = stage_of[static_cast<size_t>(o.value.node)];
            gives[s >= 0 ? static_cast<size_t>(s) : members.size() - 1].push_back(o);
        }
        for (size_t s = 0; s < members.size(); ++s) {
            XS_CHECK(!gives[s].empty(), "split: program ", p, "'s part on ", plan.devices[device[s]],
                     " gives nothing a later part or the caller reads");
            Stage st;
            st.device = device[s];
            st.graph = g.part(members[s], gives[s]);
            st.hands = std::move(hands[s]);
            st.mirrors = std::move(mirrors[s]);
            st.graph.validate();
            st.writes = std::any_of(st.graph.nodes().begin(), st.graph.nodes().end(),
                                    [](const Node& n) { return writes_state(n.kind); });
            st.writes_buffer = std::any_of(st.graph.nodes().begin(), st.graph.nodes().end(),
                                           [](const Node& n) { return writes_buffer(n.kind); });
            out[p].push_back(std::move(st));
        }
    }
    for (size_t p = 0; p < programs.size(); ++p) {  // a KV slot read where it is kept
        const Graph& g = *programs[p];
        for (size_t i = 0; i < g.nodes().size(); ++i) {
            const Node& n = g.nodes()[i];
            if (n.kind != OpKind::KvRead) continue;
            const auto it = state_device.find(state_key(g, n));
            const auto d = static_cast<size_t>(owner[p][i]);
            if (it != state_device.end() && it->second != d) {
                fail("split: ", n.label, " on ", plan.devices[d], " reads KV slot '", state_key(g, n).substr(3),
                     "', which is kept on ", plan.devices[it->second]);
            }
        }
    }
    return out;
}

}  // namespace xs::split
