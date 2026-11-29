#pragma once

// GPTQ over a whole model (quant/gptq.h does one weight): the q4 weights a model's calibration graph reads as matmul
// weights, dense ones and expert banks, in the order the graph reads them, a layer at a time (a layer: the weights
// whose names agree up to their first number, "model.layers.17"). Each pass runs the calibration samples through the
// model with the weights of the passes before it stored as the pack will store them (q4: what the layers after them
// will see), measures the Hessian X^T X of each of its matmul inputs (an expert's over the rows routed to it), and
// rounds the weights that read them. A pass holds at most `pass_bytes` of Hessians, and a pass's program needs only
// the layers up to it, so a model whose original weights do not fit the device calibrates too.

#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string>

#include "convert/calibrate.h"
#include "models/model.h"
#include "quant/gptq.h"

namespace xs {

struct GptqModelOptions {
    quant::GptqOptions gptq;
    int64_t group = 32;
    CalibrationOptions calibration;
    int64_t pass_bytes = int64_t{16} << 30;  // Hessians held at once (f32)
    // An expert sees a share of the rows: its Hessian gets this many rows' worth of the mean over its bank's experts
    // added, so one that calibration routed few rows to is rounded for typical inputs rather than for those few.
    double expert_prior_rows = 256;
    // Dense weights: AWQ's column scales first (quant::awq_scales from the Hessian's diagonal), stored as the
    // weight's input scales, then GPTQ on the scaled weight. Expert banks take GPTQ alone.
    bool awq = false;
};

struct GptqModelReport {
    int64_t weights = 0;  // weights rounded with GPTQ
    int64_t passes = 0;
    double objective = 0;  // mean over dense weights of GPTQ's objective over round to nearest's (sampled rows)
    double seconds = 0;
};

// name -> its q4 weight, for every weight of `names` the calibration graph reads (the others are left to the caller).
std::map<std::string, quant::Quantized> gptq_model(const Model& model, const std::set<std::string>& names,
                                                   std::span<const int32_t> tokens, const GptqModelOptions& options,
                                                   GptqModelReport* report);

}  // namespace xs
