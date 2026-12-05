#include "hub/fit_devices.h"

#include <filesystem>
#include <set>

#include "backend/backend.h"
#include "backend/split/split.h"
#include "io/safetensors.h"
#include "models/config_util.h"
#include "models/model.h"
#include "models/policy.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::hub {

namespace fs = std::filesystem;

namespace {

double gb(int64_t bytes) {
    return static_cast<double>(bytes) / 1e9;
}

// A pack convert made as it makes them now (kConvertRevision).
bool current_pack(const fs::path& dir) {
    return fs::exists(dir / kPackManifest) &&
           cfg::read_json(dir / kPackManifest).value("convert_revision", 1) >= kConvertRevision;
}

std::string device_list(const std::vector<std::string>& devices) {
    std::string out;
    for (const std::string& d : devices)
        out += (out.empty() ? "" : ", ") + d;
    return out;
}

}  // namespace

bool DeviceFit::fits() const {
    return memory_bytes == 0 || static_cast<double>(weight_bytes) <= 0.9 * static_cast<double>(memory_bytes);
}

DeviceFit device_fit(const fs::path& model_dir, const FitOptions& o) {
    DeviceFit fit;
    if (o.memory_bytes > 0) {
        fit.memory_bytes = o.memory_bytes;
    } else {
        const std::vector<DeviceInfo> devices = make_backend(o.backend)->devices();
        const std::vector<std::string> wanted =
            o.devices.empty() && !devices.empty() ? std::vector<std::string>{devices.front().id} : o.devices;
        for (const std::string& id : wanted) {
            const DeviceInfo* hit = nullptr;
            for (const DeviceInfo& d : devices) {
                if (d.id == id) hit = &d;
            }
            for (const DeviceInfo& d : devices) {  // a kind alone ("GPU"): its first device, the one a backend opens
                if (hit == nullptr && d.id.rfind(id + ".", 0) == 0) hit = &d;
            }
            if (hit != nullptr) fit.memory_bytes += hit->memory_bytes;
        }
    }
    if (fit.memory_bytes == 0) return fit;
    LoadOptions lo;
    lo.vision = o.vision;
    const auto model = load_model(model_dir.string(), lo);
    std::vector<const graph::Graph*> programs{&model->graph()};  // the step graph reads every decoder weight
    for (const Modality m : {Modality::Image, Modality::Audio}) {
        if (const MediaEncoder* e = model->encoder(m)) {
            for (const graph::Graph* g : e->programs())
                programs.push_back(g);
        }
    }
    std::set<std::string> names;
    for (const graph::Graph* g : programs) {
        for (const graph::Node& n : g->nodes()) {
            if (n.kind == graph::OpKind::Weight) names.insert(std::get<graph::WeightAttrs>(n.attrs).name);
        }
    }
    for (const std::string& name : names)
        fit.weight_bytes += split::weight_bytes(model->weights().get(name), o.precision);
    return fit;
}

ModelSource fit_devices(const ModelSource& model, const FitOptions& o, const SourceOptions& source) {
    if (model.commit.empty() || fs::exists(model.dir / kPackManifest) || model_kind(model.dir) != ModelKind::Language) {
        return model;
    }
    const DeviceFit fit = device_fit(model.dir, o);
    if (fit.fits()) return model;
    ModelSource out = model;
    out.dir = commit_pack(source.cache, model.folder, model.commit, model.dir, "q4", pack_inputs(model.dir),
                          kPackManifest);
    const std::string where = o.devices.empty() ? std::string("the device") : device_list(o.devices);
    if (fs::exists(out.dir / kPackManifest) && !current_pack(out.dir)) {
        log::info(model.name, "'s q4 pack in ", out.dir.string(), " was made by an earlier convert (revision ",
                  cfg::read_json(out.dir / kPackManifest).value("convert_revision", 1), " of ", kConvertRevision,
                  "): converting again");
    }
    build_once(
        out.dir, [&] { return current_pack(out.dir); },
        [&](const fs::path& partial) {
            log::info(model.name, "'s weights take ", gb(fit.weight_bytes), " GB on ", where, ", more than it holds (",
                      gb(static_cast<int64_t>(fit.memory_bytes)), " GB): converting them once to a q4 pack in ",
                      out.dir.string(), calibrates(o.method) ? " (calibrated on the device; this takes a while)" : "");
            ConvertOptions c;
            c.source = model.dir;
            c.output = partial;
            c.format = DType::Q4;
            c.group = 32;
            c.method = o.method;
            c.calibration_tokens = o.calibration_tokens;
            c.backend = o.backend;
            c.device = o.devices.empty() ? std::string() : o.devices.front();
            c.converter = o.converter;
            convert_model(c);
        });
    const DeviceFit packed = device_fit(out.dir, o);
    if (!packed.fits()) {
        log::warn(model.name, "'s q4 pack takes ", gb(packed.weight_bytes), " GB on ", where, " (",
                  gb(static_cast<int64_t>(packed.memory_bytes)), " GB), which leaves little of it for the context ",
                  "(more devices with --devices, or a smaller --ctx)");
    }
    log::info("serving ", model.name, " from its q4 pack ", out.dir.string());
    return out;
}

}  // namespace xs::hub
