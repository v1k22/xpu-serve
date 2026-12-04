#pragma once

// CLAUDE.md section 9: every model we enable serves straight from `-hf`. A language model's checkpoint from the Hub
// whose weights do not fit the device(s) a command runs on is converted once into xpu-serve's cache as `convert`
// writes it by default (q4, GPTQ calibrated on the first device), and the command reads that pack; a GGUF file is
// already imported (model_source.h), and a model that fits is served as it is.

#include <cstdint>
#include <string>
#include <vector>

#include "convert/convert.h"
#include "hub/model_source.h"
#include "tensor/dtype.h"

namespace xs::hub {

struct FitOptions {
    std::string backend;                     // the command's; empty: the first of this build
    std::vector<std::string> devices;        // --device (empty: the backend's first) or --devices
    DType precision = DType::F16;            // the session's: what a float weight takes on the device
    bool vision = true;                      // the vision tower's weights count when the command loads it
    QuantMethod method = QuantMethod::Gptq;  // `convert`'s default for a language model's q4
    int64_t calibration_tokens = 65536;      // `convert`'s default for GPTQ
    uint64_t memory_bytes = 0;               // tests: in place of what the devices report (0: theirs)
    std::string converter = "xpu-serve";
};

// What a model takes on the device(s) and what they hold: the weights its programs (and its loaded media encoders)
// read, as the device stores them, against the devices' memory less 10 % (the cache, a step's arena and the
// driver's own). memory 0: the backend does not know (cpu-ref), which fits.
struct DeviceFit {
    int64_t weight_bytes = 0;
    uint64_t memory_bytes = 0;
    bool fits() const;
};
DeviceFit device_fit(const std::filesystem::path& model_dir, const FitOptions& options);

// `model` itself, or the q4 pack it is converted to once in the cache (packs/<folder>/<commit>/q4) when it is a
// language model's checkpoint from the Hub whose weights do not fit.
ModelSource fit_devices(const ModelSource& model, const FitOptions& options, const SourceOptions& source);

}  // namespace xs::hub
