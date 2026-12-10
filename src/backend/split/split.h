#pragma once

// A model's layers split across devices: a pipeline, not tensor parallelism. Layers [0, k) run on the first device,
// [k, N) on the next, and the values crossing a cut (the residual stream, and whatever else a later layer reads of an
// earlier one) go from one device to the next through the host, once a step. One device works at a time: a split buys
// memory, not speed. The session it makes is a session per device behind one Session that behaves as a session on one
// device does (backend.h), so the engine needs no change. docs/decisions/0046-pipeline-split.md.
//
// Which device runs a node of a program (`place`): a node labelled "layers.<i>" (Graph::Scope in model code) runs where
// layer i does; a node before a program's first layer node runs with that layer, one between two layers with the
// layer before it, one after the last layer on the head's device. A program without layer nodes (a drafter's) runs
// whole on the device of the KV slots it reads (KvRead), else on the head's. Leaves and the values computed from
// weights alone are computed again wherever they are read; every device uploads the weights its nodes read.

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.h"

namespace xs::split {

// The decoder layer a node belongs to: i for a label "layers.<i>" or "layers.<i>.<...>", -1 for any other.
int64_t layer_of(std::string_view label);
// One past the largest layer_of of the programs' nodes (0: no layer).
int64_t count_layers(std::span<const graph::Graph* const> programs);

// Where a split runs what.
struct Plan {
    std::vector<std::string> devices;  // SessionOptions::device of each part, in pipeline order
    std::vector<int64_t> first_layer;  // per device, the first layer it runs: 0, then ascending
    int64_t layers = 0;                // count_layers of the programs
    // The device of what follows the last layer (the final norm, the output layer, what a drafter reads of the
    // target), and of a program without layers that reads no KV slot (a drafter's).
    size_t head = 0;
    size_t encoders = 0;  // the device of the media encoders, which are sessions of their own

    size_t device_of_layer(int64_t layer) const;
    // "layers 0-15 on GPU.0, layers 16-31 and the head on GPU.1"
    std::string describe() const;
};

// A BufferScatter on a stage whose rows a BufferGather on another device reads: the host forwards the scattered rows
// to a helper scatter program on `target_device` after the writing stage runs.
struct BufferMirror {
    std::string label;
    Dims shape;
    size_t target_device = 0;
    std::string x_source;
    std::string rows_source;
    bool x_from_output = false;
    bool rows_from_output = false;
};

// A device's part of a program between two hand-overs: its nodes as a program of their own (Graph::part), fed the
// values earlier parts computed (inputs named Graph::cut_input), giving those later parts read and the program's
// outputs it computes.
struct Stage {
    size_t device = 0;
    graph::Graph graph;
    std::vector<std::string> hands;     // its outputs that later stages are fed
    std::vector<BufferMirror> mirrors;  // BufferScatters forwarded to readers on other devices
    bool writes = false;                // appends to state slots (KvCache, CausalConv, DynamicConv, GatedDelta)
    bool writes_buffer = false;         // writes a session buffer (BufferWrite, BufferScatter)
};

// Each program as its stages under `plan`, in order. Refuses by name what cannot be split there: a value of a KV
// cache read on another device (Gemma 4's KV-shared layers read the cache of an earlier layer), a slot or buffer that
// two devices would hold, a program reading KV slots that lie on two devices.
std::vector<std::vector<Stage>> place(std::span<const graph::Graph* const> programs, const Plan& plan);

// The programs as a session per device of `plan` on `backend`, behind one Session. Each device's session compiles the
// stages it runs with options.device its own, the steps options.max_step_tokens gives each program reserved for its
// stages (a context that does not fit a device is refused naming the device), and uploads the weights they read.
std::unique_ptr<Session> compile(Backend& backend, std::span<const graph::Graph* const> programs,
                                 const WeightStore& weights, const SessionOptions& options, const Plan& plan);

// How a split was asked for: --devices, and --split or --split-layers.
struct Request {
    std::vector<std::string> devices;
    std::vector<double> shares;   // --split: a share of the layers per device (empty: chosen)
    std::vector<int64_t> layers;  // --split-layers: the first layer of each device after the first (empty: chosen)
};
// --devices "GPU.0,GPU.1" (two or more, each once), --split "3,1" (a positive share a device), --split-layers "20"
// (ascending, one fewer than the devices); empty strings leave a part unset. Refuses by name.
Request parse_request(std::string_view devices, std::string_view shares, std::string_view layers);

// What a device holds under a plan, as estimated for choosing one (the device's session checks the real bill).
struct DeviceBill {
    int64_t weights = 0;  // the weights its stages and encoders read, as the device stores them
    int64_t state = 0;    // the KV cache of options.max_context tokens and the conv and recurrent state of its slots
    int64_t total() const { return weights + state; }
};

// The plan for `request` over `programs` (and `encoders`, the media encoders' programs, placed whole): its layers by
// the request's shares or first layers, else the cuts that leave the most room on the device with the least (bills
// against DeviceInfo::memory_bytes; devices of no known size are held to equal bills). The head goes where its
// weights already are (an output layer tied to the embedding: the first device), else after the last layer; the
// encoders where the most room is left. Refuses by name a request the programs cannot take.
Plan plan(std::span<const graph::Graph* const> programs, std::span<const graph::Graph* const> encoders,
          const WeightStore& weights, const SessionOptions& options, const Request& request,
          std::span<const DeviceInfo> devices);
// Each device's bill under `plan` (in plan.devices' order).
std::vector<DeviceBill> bills(std::span<const graph::Graph* const> programs,
                              std::span<const graph::Graph* const> encoders, const WeightStore& weights,
                              const SessionOptions& options, const Plan& plan);
// What a weight takes on a device: float weights in `precision` (an FP8 or NVFP4 checkpoint's decoded to it), a
// pack's and a GGUF file's codes as stored.
int64_t weight_bytes(const TensorView& v, DType precision);

}  // namespace xs::split
