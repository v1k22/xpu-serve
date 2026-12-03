// libsndfile through dlopen, driven as soundfile.write(io.BytesIO(), ...) drives it: sf_open_virtual onto an
// in-memory file, SFC_SET_CLIPPING, sf_writef_float of every frame, sf_write_sync, sf_close. soundfile also asks
// for the position before and after writing, but only when the file is seekable, which none of these three are
// for writing (libsndfile clears the flag when it opens them).

#include "audio/sndfile_encode.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "util/error.h"

namespace xs::audio {

namespace {

constexpr const char* kLibrary = "libsndfile.so.1";

// The part of libsndfile's API used here, as sndfile.h of libsndfile 1.2.2 declares it (the library's ABI since
// 1.0; MP3 arrived in 1.1.0).
namespace sf {

using sf_count_t = int64_t;
struct SNDFILE;

struct SF_INFO {
    sf_count_t frames;
    int samplerate;
    int channels;
    int format;
    int sections;
    int seekable;
};

struct SF_VIRTUAL_IO {
    sf_count_t (*get_filelen)(void* user_data);
    sf_count_t (*seek)(sf_count_t offset, int whence, void* user_data);
    sf_count_t (*read)(void* ptr, sf_count_t count, void* user_data);
    sf_count_t (*write)(const void* ptr, sf_count_t count, void* user_data);
    sf_count_t (*tell)(void* user_data);
};

constexpr int SF_FORMAT_FLAC = 0x170000;
constexpr int SF_FORMAT_OGG = 0x200000;
constexpr int SF_FORMAT_MPEG = 0x230000;
constexpr int SF_FORMAT_PCM_16 = 0x0002;
constexpr int SF_FORMAT_OPUS = 0x0064;
constexpr int SF_FORMAT_MPEG_LAYER_III = 0x0082;
constexpr int SFC_SET_CLIPPING = 0x10C0;
constexpr int SF_TRUE = 1;
constexpr int SFM_WRITE = 0x20;

}  // namespace sf

using sf::sf_count_t;

// The library's entry points, or why it cannot be used. Loaded once; never unloaded.
struct Sndfile {
    std::string unusable;  // empty when every entry point was found
    std::string version;   // sf_version_string(), e.g. "libsndfile-1.2.2"
    sf::SNDFILE* (*open_virtual)(sf::SF_VIRTUAL_IO*, int, sf::SF_INFO*, void*) = nullptr;
    int (*command)(sf::SNDFILE*, int, void*, int) = nullptr;
    sf_count_t (*writef_float)(sf::SNDFILE*, const float*, sf_count_t) = nullptr;
    void (*write_sync)(sf::SNDFILE*) = nullptr;
    int (*close)(sf::SNDFILE*) = nullptr;
    int (*error)(sf::SNDFILE*) = nullptr;
    const char* (*strerror)(sf::SNDFILE*) = nullptr;
    const char* (*error_number)(int) = nullptr;
    const char* (*version_string)() = nullptr;
};

const Sndfile& sndfile() {
    static const Sndfile library = [] {
        Sndfile s;
        void* handle = dlopen(kLibrary, RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            const char* why = dlerror();
            s.unusable = str_cat(kLibrary, " could not be loaded (", why != nullptr ? why : "no reason given",
                                 "); install libsndfile 1.1 or later (e.g. apt install libsndfile1)");
            return s;
        }
        const auto bind = [&](auto& entry, const char* name) {
            void* symbol = dlsym(handle, name);
            if (symbol == nullptr && s.unusable.empty()) s.unusable = str_cat(kLibrary, " has no ", name);
            entry = reinterpret_cast<std::remove_reference_t<decltype(entry)>>(symbol);
        };
        bind(s.open_virtual, "sf_open_virtual");
        bind(s.command, "sf_command");
        bind(s.writef_float, "sf_writef_float");
        bind(s.write_sync, "sf_write_sync");
        bind(s.close, "sf_close");
        bind(s.error, "sf_error");
        bind(s.strerror, "sf_strerror");
        bind(s.error_number, "sf_error_number");
        bind(s.version_string, "sf_version_string");
        if (s.unusable.empty()) s.version = s.version_string();
        return s;
    }();
    return library;
}

// libsndfile and LAME are not thread-safe throughout. sf_open keeps the error of a failed open in globals (read back
// by sf_strerror(NULL)) and draws Ogg serial numbers from an unlocked generator: opens take open_lock(). LAME, when an
// MP3 encoder starts (on its first write), rewrites quantizer tables that are global and read by every MP3 encoder
// as it encodes: an MP3 encode holds mp3_lock() from open to close, so MP3 files are written one at a time (about
// 2 ms per second of audio) while FLAC and Opus files are written side by side.
std::mutex& open_lock() {
    static std::mutex lock;
    return lock;
}

std::mutex& mp3_lock() {
    static std::mutex lock;
    return lock;
}

struct Format {
    const char* name;
    int code;
};

Format format_of(Encoding e) {
    switch (e) {
        case Encoding::Flac:
            return {"FLAC", sf::SF_FORMAT_FLAC | sf::SF_FORMAT_PCM_16};
        case Encoding::Mp3:
            return {"MP3", sf::SF_FORMAT_MPEG | sf::SF_FORMAT_MPEG_LAYER_III};
        case Encoding::Opus:
            return {"Opus", sf::SF_FORMAT_OGG | sf::SF_FORMAT_OPUS};
    }
    fail("audio: unknown encoding ", static_cast<int>(e));
}

// The rates a format takes when it takes only some (libsndfile's checks, which name the rates but not the one given).
std::span<const int> rates_of(Encoding e) {
    static constexpr int kOpus[] = {8000, 12000, 16000, 24000, 48000};
    static constexpr int kMpeg[] = {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000};
    switch (e) {
        case Encoding::Opus:
            return kOpus;
        case Encoding::Mp3:
            return kMpeg;
        default:
            return {};
    }
}

// The file being written, held as the io.BytesIO soundfile.write is given behaves: a seek may go past the end, and
// a write there fills the gap with zeros.
struct Memory {
    std::vector<uint8_t> bytes;
    size_t position = 0;

    static Memory& of(void* user_data) { return *static_cast<Memory*>(user_data); }

    static sf_count_t length(void* user_data) { return static_cast<sf_count_t>(of(user_data).bytes.size()); }

    static sf_count_t seek(sf_count_t offset, int whence, void* user_data) {
        Memory& m = of(user_data);
        const sf_count_t from = whence == SEEK_SET   ? 0
                                : whence == SEEK_CUR ? static_cast<sf_count_t>(m.position)
                                                     : static_cast<sf_count_t>(m.bytes.size());
        if (from + offset < 0) return -1;
        m.position = static_cast<size_t>(from + offset);
        return from + offset;
    }

    static sf_count_t read(void* ptr, sf_count_t count, void* user_data) {
        Memory& m = of(user_data);
        if (count <= 0 || m.position >= m.bytes.size()) return 0;
        const size_t n = std::min(static_cast<size_t>(count), m.bytes.size() - m.position);
        std::memcpy(ptr, m.bytes.data() + m.position, n);
        m.position += n;
        return static_cast<sf_count_t>(n);
    }

    static sf_count_t write(const void* ptr, sf_count_t count, void* user_data) {
        Memory& m = of(user_data);
        if (count <= 0) return 0;
        const auto n = static_cast<size_t>(count);
        if (m.bytes.size() < m.position + n) m.bytes.resize(m.position + n);
        std::memcpy(m.bytes.data() + m.position, ptr, n);
        m.position += n;
        return count;
    }

    static sf_count_t tell(void* user_data) { return static_cast<sf_count_t>(of(user_data).position); }
};

// A new in-memory file of `format` open for writing, or nullptr with libsndfile's reason in `why`.
sf::SNDFILE* start(const Sndfile& library, const Format& format, int sample_rate, Memory& memory, std::string& why) {
    sf::SF_VIRTUAL_IO io{Memory::length, Memory::seek, Memory::read, Memory::write, Memory::tell};  // copied by it
    sf::SF_INFO info{};
    info.samplerate = sample_rate;
    info.channels = 1;
    info.format = format.code;
    const std::lock_guard lock(open_lock());
    sf::SNDFILE* file = library.open_virtual(&io, sf::SFM_WRITE, &info, &memory);
    if (file == nullptr) why = library.strerror(nullptr);
    return file;
}

// An open SNDFILE, closed (ignoring the result) if left open, as when an encode fails.
class Open {
public:
    Open(const Sndfile& library, sf::SNDFILE* file) : library_(library), file_(file) {}
    Open(const Open&) = delete;
    Open& operator=(const Open&) = delete;
    ~Open() {
        if (file_ != nullptr) library_.close(file_);
    }

    sf::SNDFILE* get() const { return file_; }

    // sf_close's result: 0, or a libsndfile error number.
    int close() { return library_.close(std::exchange(file_, nullptr)); }

private:
    const Sndfile& library_;
    sf::SNDFILE* file_;
};

}  // namespace

std::vector<uint8_t> encode(std::span<const float> samples, int sample_rate, Encoding e) {
    const Format format = format_of(e);
    const std::span<const int> rates = rates_of(e);
    if (sample_rate <= 0 || (!rates.empty() && std::find(rates.begin(), rates.end(), sample_rate) == rates.end())) {
        std::ostringstream allowed;
        for (size_t i = 0; i < rates.size(); ++i)
            allowed << (i == 0 ? "" : ", ") << rates[i];
        fail("audio: ", format.name, " cannot be written at ", sample_rate, " Hz",
             rates.empty() ? std::string() : str_cat(" (it takes ", allowed.str(), " Hz; resample first)"));
    }
    const Sndfile& library = sndfile();
    if (!library.unusable.empty()) fail("audio: cannot write ", format.name, ": ", library.unusable);

    std::unique_lock<std::mutex> lame;
    if (e == Encoding::Mp3) lame = std::unique_lock(mp3_lock());
    Memory memory;
    std::string why;
    sf::SNDFILE* opened = start(library, format, sample_rate, memory, why);
    if (opened == nullptr) {
        fail("audio: ", library.version, " cannot write ", format.name, " at ", sample_rate, " Hz: ", why);
    }
    Open file(library, opened);  // declared after `lame`, so closed before it is released
    library.command(file.get(), sf::SFC_SET_CLIPPING, nullptr, sf::SF_TRUE);
    const auto frames = static_cast<sf_count_t>(samples.size());
    const sf_count_t written = frames > 0 ? library.writef_float(file.get(), samples.data(), frames) : 0;
    if (written != frames || library.error(file.get()) != 0) {
        fail("audio: ", library.version, " wrote ", written, " of ", frames, " samples of ", format.name, " at ",
             sample_rate, " Hz: ", library.strerror(file.get()));
    }
    library.write_sync(file.get());
    if (const int error = file.close(); error != 0) {
        fail("audio: ", library.version, " could not finish a ", format.name, " file at ", sample_rate,
             " Hz: ", library.error_number(error));
    }
    return std::move(memory.bytes);
}

std::optional<std::string> encoder_unavailable(Encoding e) {
    const Sndfile& library = sndfile();
    if (!library.unusable.empty()) return library.unusable;
    // An empty file at 48 kHz, which all three formats take, opened and closed: libsndfile built without MP3 (before
    // 1.1.0, or without LAME) or without Ogg Opus refuses to open it.
    static const std::array<std::optional<std::string>, 3> verdicts = [&library] {
        std::array<std::optional<std::string>, 3> v;
        for (const Encoding encoding : {Encoding::Flac, Encoding::Mp3, Encoding::Opus}) {
            const Format format = format_of(encoding);
            Memory memory;
            std::string why;
            std::unique_lock<std::mutex> lame;
            if (encoding == Encoding::Mp3) lame = std::unique_lock(mp3_lock());
            if (sf::SNDFILE* file = start(library, format, 48000, memory, why); file != nullptr) {
                library.close(file);
            } else {
                v[static_cast<size_t>(encoding)] =
                    str_cat(library.version, " (", kLibrary, ") cannot write ", format.name, ": ", why);
            }
        }
        return v;
    }();
    return verdicts[static_cast<size_t>(e)];
}

}  // namespace xs::audio
