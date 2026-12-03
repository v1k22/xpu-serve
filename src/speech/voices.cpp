#include "speech/voices.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>

#include "util/error.h"
#include "util/log.h"

namespace xs {

namespace fs = std::filesystem;

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

// A name that is a file name of its own: letters, digits, '-', '_' and '.', not starting with '.'.
bool safe_name(const std::string& name) {
    if (name.empty() || name.size() > 128 || name[0] == '.') return false;
    return std::all_of(name.begin(), name.end(),
                       [](unsigned char c) { return std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.'; });
}

}  // namespace

nlohmann::ordered_json VoiceStore::entry(const Voice& v) {
    nlohmann::ordered_json e{{"name", v.name},
                             {"consent", v.consent},
                             {"created_at", v.created_at},
                             {"mime_type", v.mime_type},
                             {"file_size", v.file_size}};
    if (!v.ref_text.empty()) e["ref_text"] = v.ref_text;
    if (!v.speaker_description.empty()) e["speaker_description"] = v.speaker_description;
    return e;
}

VoiceStore::VoiceStore(fs::path dir, std::vector<std::string> reserved, size_t max_voices)
    : dir_(std::move(dir)), reserved_(std::move(reserved)), max_voices_(max_voices) {
    for (std::string& r : reserved_)
        r = lower(r);
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec) fail("voices: cannot create ", dir_.string(), ": ", ec.message());
    for (const auto& e : fs::directory_iterator(dir_)) {
        if (e.path().extension() != ".json") continue;
        try {
            std::ifstream in(e.path());
            const nlohmann::json j = nlohmann::json::parse(in);
            Voice v;
            v.name = j.at("name").get<std::string>();
            if (std::find(reserved_.begin(), reserved_.end(), v.name) != reserved_.end() || !safe_name(v.name)) {
                log::warn("voices: ", e.path().string(), " is ignored: '", v.name, "' is a name voices may not take");
                continue;
            }
            v.consent = j.value("consent", "");
            v.created_at = j.value("created_at", int64_t{0});
            v.mime_type = j.value("mime_type", "");
            v.file_size = j.value("file_size", int64_t{0});
            v.ref_text = j.value("ref_text", "");
            v.speaker_description = j.value("speaker_description", "");
            v.clip.sample_rate = j.at("sample_rate").get<int>();
            std::ifstream f(dir_ / (v.name + ".f32"), std::ios::binary);
            const std::vector<char> bytes{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
            XS_CHECK(!bytes.empty() && bytes.size() % 4 == 0, "voices: ", v.name, ".f32 is missing or truncated");
            v.clip.samples.resize(bytes.size() / 4);
            std::memcpy(v.clip.samples.data(), bytes.data(), bytes.size());
            voices_[v.name] = std::move(v);
        } catch (const std::exception& err) {
            log::warn("voices: ", e.path().string(), " is ignored: ", err.what());
        }
    }
    if (!voices_.empty()) log::info("voices: ", voices_.size(), " uploaded voices in ", dir_.string());
}

std::vector<Voice> VoiceStore::list() const {
    std::lock_guard lock(mutex_);
    std::vector<Voice> out;
    for (const auto& [name, v] : voices_) {
        Voice copy = v;
        copy.clip.samples.clear();
        out.push_back(std::move(copy));
    }
    return out;
}

std::optional<Voice> VoiceStore::get(const std::string& name) const {
    std::lock_guard lock(mutex_);
    const auto it = voices_.find(lower(name));
    if (it == voices_.end()) return std::nullopt;
    return it->second;
}

Voice VoiceStore::add(Voice v) {
    v.name = lower(v.name);
    if (!safe_name(v.name)) {
        fail("'name' must be letters, digits, '-', '_' and '.' (not first), at most 128 of them; got '", v.name, "'");
    }
    if (std::find(reserved_.begin(), reserved_.end(), v.name) != reserved_.end()) {
        fail("'name' '", v.name, "' is one of the model's own voices");
    }
    XS_CHECK(!v.clip.samples.empty() && v.clip.sample_rate > 0, "the voice's audio holds no samples");
    std::lock_guard lock(mutex_);
    if (voices_.count(v.name) == 0 && voices_.size() >= max_voices_) {
        fail("there are ", voices_.size(), " uploaded voices, the most this server keeps: delete one first");
    }
    nlohmann::ordered_json j = entry(v);
    j["sample_rate"] = v.clip.sample_rate;
    {
        std::ofstream f(dir_ / (v.name + ".f32"), std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(v.clip.samples.data()),
                static_cast<std::streamsize>(v.clip.samples.size() * sizeof(float)));
        std::ofstream m(dir_ / (v.name + ".json"), std::ios::trunc);
        m << j.dump(1);
        XS_CHECK(f.good() && m.good(), "voices: writing ", v.name, " to ", dir_.string(), " failed");
    }
    voices_[v.name] = v;
    return v;
}

bool VoiceStore::remove(const std::string& name) {
    std::lock_guard lock(mutex_);
    const auto it = voices_.find(lower(name));
    if (it == voices_.end()) return false;
    std::error_code ec;
    fs::remove(dir_ / (it->first + ".f32"), ec);
    fs::remove(dir_ / (it->first + ".json"), ec);
    voices_.erase(it);
    return true;
}

}  // namespace xs
