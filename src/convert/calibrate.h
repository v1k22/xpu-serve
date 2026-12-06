#pragma once

// Calibration for data-aware quantization (AWQ, GPTQ): runs token samples through a model on a backend and hands over
// the inputs of the matmuls that read the weights being quantized. The step graph is cut down to what those inputs
// need (Graph::extracted) and run over any weight store, so a quantizer can calibrate layer after layer with the
// layers before already quantized, and a model whose original weights do not fit the device in full calibrates in
// pieces. Any backend and any model work unchanged.

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "graph/graph.h"
#include "models/model.h"

namespace xs {

class Backend;

struct CalibrationOptions {
    std::string backend;          // empty: the first backend of this build (sycl when built)
    std::string device;           // empty: the backend's default
    int64_t max_tokens = 8192;    // tokens used, at most
    int64_t sample_tokens = 512;  // tokens per sample; each sample starts a fresh sequence
    // What every sample starts with, as every sequence the model reads does (a bos: calibration_data.h's
    // sequence_prefix); the samples' other tokens are the next ones of the text.
    std::vector<int32_t> prefix;
};

// The calibration samples: the prefix and the next tokens of `tokens`, options.sample_tokens in all (the last sample
// shorter), at most options.max_tokens of `tokens` in all.
std::vector<std::vector<int32_t>> calibration_samples(std::span<const int32_t> tokens,
                                                      const CalibrationOptions& options);

// One input a quantizer measures: a value of the graph that matmuls read as their x, and the weights they multiply it
// by. An expert bank's input comes with the indices that route its rows (an ExpertMatMul's).
struct CalibrationTap {
    graph::Value x;           // [T, K], or [T, S, K] (an expert bank's input per routed slot)
    graph::Value experts;     // [T, S] i32: the expert each (row, slot) goes to; node -1 for a dense matmul
    int64_t width = 0;        // K
    int64_t num_experts = 0;  // E of the banks that read it; 0 for a dense matmul
    std::vector<std::string> weights;
    int32_t first_reader = 0;  // the graph node of its first matmul, the order layers come in
};

// The taps of `g` whose matmuls read one of `weights`, in the order their first matmul comes.
std::vector<CalibrationTap> find_taps(const graph::Graph& g, const std::set<std::string>& weights);

// A tap's rows of one sample: x [rows, K] f32, and for an expert input the expert of each row (a row a routed slot:
// a [T, K] input given once per slot it is routed to).
using TapSink = std::function<void(size_t tap, const float* x, int64_t rows, const int32_t* experts)>;

// Runs each sample through `g` cut down to `taps` (their values the only outputs), compiled over `store`, and gives
// each tap's rows to `sink`, tap by tap, sample by sample.
void run_taps(const Model& model, const graph::Graph& g, const WeightStore& store, std::span<const CalibrationTap> taps,
              std::span<const std::vector<int32_t>> samples, const CalibrationOptions& options, const TapSink& sink);

// Calibration in passes, each over taps later in the graph than the last pass's (a quantizer's layers, in order). A
// pass runs the graph from the first node the previous pass's own taps needed, fed the values crossing that point as
// the pass before it left them, over the store it is given (the weights quantized so far): what lies between the two
// passes is computed again with the previous pass's weights as they are now, and the rest not at all. A pass then
// costs the nodes between its taps and the previous pass's, not the whole depth; the values it hands on are kept on
// the host, a set per sample.
class StagedCalibration {
public:
    StagedCalibration(const Model& model, const graph::Graph& g, std::vector<std::vector<CalibrationTap>> passes,
                      std::vector<std::vector<int32_t>> samples, CalibrationOptions options);
    ~StagedCalibration();
    // Runs pass `p` (each pass once, in order) over `store`, giving its taps' rows to `sink`.
    void run(size_t p, const WeightStore& store, const TapSink& sink);
    // The first node pass `p` computes.
    int32_t start(size_t p) const { return p == 0 ? 0 : start_[p - 1]; }

private:
    const Model& model_;
    const graph::Graph& g_;
    std::vector<std::vector<CalibrationTap>> passes_;
    std::vector<std::vector<int32_t>> samples_;
    CalibrationOptions options_;
    std::vector<int32_t> start_;                     // start_[p]: the first node only pass p's taps need
    std::vector<std::vector<graph::Value>> handed_;  // handed_[p]: the values pass p computes for later passes
    std::vector<std::vector<char>> later_;           // later_[p][n]: node n is needed by a pass after p
    std::vector<std::map<std::pair<int32_t, int32_t>, HostTensor>> kept_;  // a sample's values handed on
    size_t next_ = 0;
    std::unique_ptr<Backend> backend_;  // every pass's session: one device context for the whole calibration
};

// The program calibration reads a model through: its batch graph (logits of every row, so the output layer's input is
// every row's, not the last one's) when it builds one, else its step graph.
const graph::Graph& calibration_graph(const Model& model);

// AWQ: weight name -> mean of x[c]^2 over every calibration row, per input channel c (dense matmuls).
std::map<std::string, std::vector<double>> input_channel_mean_squares(const Model& model,
                                                                      const std::vector<int32_t>& tokens,
                                                                      const std::set<std::string>& weights,
                                                                      const CalibrationOptions& options);

}  // namespace xs
