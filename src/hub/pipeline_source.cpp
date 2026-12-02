#include "hub/pipeline_source.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <optional>
#include <set>
#include <vector>

#include "convert/gguf/architecture.h"
#include "convert/gguf/gguf_import.h"
#include "io/gguf.h"
#include "util/error.h"
#include "util/log.h"

namespace xs::hub {

namespace fs = std::filesystem;

namespace {

std::string trim(std::string s) {
    const auto space = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && space(static_cast<unsigned char>(s.back())))
        s.pop_back();
    size_t i = 0;
    while (i < s.size() && space(static_cast<unsigned char>(s[i])))
        ++i;
    s = s.substr(i);
    if (s.size() >= 2 && (s.front() == '"' || s.front() == '\'') && s.back() == s.front())
        s = s.substr(1, s.size() - 2);
    return s;
}

// The repositories a model card's front matter names as its base_model: `base_model: org/name`, a list under it
// (`- org/name` lines), or a flow list (`[a, b]`).
std::vector<std::string> card_base_models(const fs::path& readme) {
    std::ifstream in(readme);
    std::string line;
    if (!std::getline(in, line) || trim(line) != "---") return {};
    std::vector<std::string> names;
    bool listing = false;
    while (std::getline(in, line) && trim(line) != "---") {
        if (listing) {
            const std::string item = trim(line);
            if (item.rfind("- ", 0) == 0) {
                names.push_back(trim(item.substr(2)));
                continue;
            }
            listing = false;
        }
        if (line.rfind("base_model:", 0) != 0) continue;
        std::string value = trim(line.substr(11));
        if (value.empty()) {
            listing = true;
        } else if (value.front() == '[' && value.back() == ']') {
            value = value.substr(1, value.size() - 2);
            for (size_t at = 0; at <= value.size();) {
                const size_t comma = std::min(value.find(',', at), value.size());
                if (const std::string item = trim(value.substr(at, comma - at)); !item.empty()) names.push_back(item);
                at = comma + 1;
            }
        } else {
            names.push_back(value);
        }
    }
    return names;
}

bool is_weights(const std::string& path) {
    const auto ends = [&](const std::string& tail) {
        return path.size() >= tail.size() && path.compare(path.size() - tail.size(), tail.size(), tail) == 0;
    };
    return ends(".safetensors") || ends(".safetensors.index.json");
}

std::string owner(const std::string& repo) {
    return repo.substr(0, repo.find('/'));
}
std::string name_of(const std::string& repo) {
    return repo.substr(repo.find('/') + 1);
}

// The pipeline named `name` (a directory, or org/name[@revision]): its directory with every file but weights, and the
// listing it came from (none for a directory).
struct Base {
    fs::path dir;
    std::optional<RepoListing> listing;
    std::vector<std::string> weights;  // the listing's weight files, not yet downloaded
};

Base base_files(const std::string& name, const SourceOptions& o) {
    Base b;
    if (fs::is_directory(name)) {
        b.dir = name;
        if (!fs::exists(b.dir / "model_index.json")) {
            fail("'", name, "' is not an image pipeline (diffusers' layout: no model_index.json)");
        }
        return b;
    }
    const HubSpec spec = parse_hub_spec(name);
    if (!spec.quant.empty()) fail("'", name, "': an image pipeline is a repository of checkpoints, not of GGUF files");
    b.listing = list_repo(spec.repo, spec.revision, o.hub);
    const RepoListing& l = *b.listing;
    if (std::none_of(l.files.begin(), l.files.end(), [](const RepoFile& f) { return f.path == "model_index.json"; })) {
        fail(spec.repo, " is not an image pipeline (diffusers' layout: no model_index.json)");
    }
    std::vector<std::string> configs;
    for (const std::string& p : select_files(l, spec, FileRole::Model).paths)
        (is_weights(p) ? b.weights : configs).push_back(p);
    b.dir = fetch_files(l, configs, o.hub);
    return b;
}

// The text encoder's file in `l` at `quant`, else Q8_0, else its one model: downloaded, or empty.
fs::path text_file_of(const RepoListing& l, const std::string& quant, const SourceOptions& o) {
    const Selection sel = select_by_quant(l, quant);
    if (sel.gguf.empty()) return {};
    return fetch_files(l, sel.paths, o.hub) / sel.gguf;
}

}  // namespace

PipelineFiles pipeline_files(const ModelSpec& spec, const fs::path& dit, const RepoListing* repo,
                             const RepoListing* folder, const SourceOptions& o) {
    const std::string file = dit.filename().string();
    PipelineFiles p;
    std::string base_name = spec.base;
    if (base_name.empty()) {
        if (repo == nullptr) {
            fail("'", file, "' is an image pipeline's DiT alone, with no config: name its pipeline with --base ",
                 "<dir | org/name> (Qwen-Image 2.1's: --base Qwen/Qwen-Image-2.1)");
        }
        std::vector<std::string> names;
        if (std::any_of(repo->files.begin(), repo->files.end(),
                        [](const RepoFile& f) { return f.path == "README.md"; }))
            names = card_base_models(fetch_files(*repo, {"README.md"}, o.hub) / "README.md");
        if (names.size() != 1) {
            fail(repo->repo, "'s model card names ",
                 names.empty() ? std::string("no base_model") : "several base models", ", and '", file,
                 "' is an image pipeline's DiT alone: name its pipeline with --base <dir | org/name>");
        }
        base_name = names.front();
        log::info(file, " is a DiT of ", base_name, " (", repo->repo,
                  "'s base_model): the pipeline's other files from it");
    }
    Base base = base_files(base_name, o);
    p.base = base.dir;
    p.on_disk = !base.listing;
    if (base.listing) p.sources += "base " + base.listing->repo + "@" + base.listing->commit + "\n";

    const std::string quant = quant_tag(file);
    if (!spec.text_encoder.empty()) {
        if (fs::exists(spec.text_encoder)) {
            if (!fs::is_regular_file(spec.text_encoder) || !gguf::has_gguf_magic(spec.text_encoder)) {
                fail("--text-encoder '", spec.text_encoder, "' is not a GGUF file");
            }
            p.text_encoder = spec.text_encoder;
            p.on_disk = true;
        } else {
            const HubSpec te = parse_hub_spec(spec.text_encoder);
            const RepoListing l = list_repo(te.repo, te.revision, o.hub);
            const Selection sel = te.quant.empty() ? select_by_quant(l, quant) : select_files(l, te, FileRole::Model);
            if (sel.gguf.empty()) {
                fail("--text-encoder ", spec.text_encoder, ": ", te.repo, " has no GGUF file of ",
                     quant.empty() ? std::string("Q8_0") : quant + " or Q8_0", "; name one (", te.repo, ":<QUANT>)");
            }
            p.text_encoder = fetch_files(l, sel.paths, o.hub) / sel.gguf;
            p.sources += "text-encoder " + l.repo + "@" + l.commit + " " + sel.gguf + "\n";
        }
    } else if (const std::string release = gguf_import::image_text_encoder_release(p.base); !release.empty()) {
        if (repo != nullptr) {
            std::vector<std::string> owners{owner(repo->repo)};
            if (owner(release) != owners.front()) owners.push_back(owner(release));
            for (const std::string& who : owners) {
                const std::string name = who + "/" + name_of(release) + "-GGUF";
                const std::optional<RepoListing> l = find_repo(name, "main", o.hub);
                if (!l) continue;
                p.text_encoder = text_file_of(*l, quant, o);
                if (p.text_encoder.empty()) continue;
                p.sources +=
                    "text-encoder " + l->repo + "@" + l->commit + " " + p.text_encoder.filename().string() + "\n";
                break;
            }
        } else if (folder != nullptr) {
            // the files beside it that are a text encoder's (by a split file's first part), every part of each
            const fs::path dir = folder->repo;
            const auto model = [](const std::string& path) {
                return fs::path(path).parent_path().string() + "/" + gguf::model_name(path);
            };
            std::set<std::string> texts_of;
            for (const RepoFile& f : folder->files) {
                const auto part = gguf::split_name(f.path);
                if ((!part || part->no == 1) && gguf_import::is_image_text_encoder_file(gguf::File(dir / f.path)))
                    texts_of.insert(model(f.path));
            }
            RepoListing texts = *folder;
            texts.files.clear();
            for (const RepoFile& f : folder->files) {
                if (texts_of.count(model(f.path)) != 0) texts.files.push_back(f);
            }
            if (const Selection sel = select_by_quant(texts, quant); !sel.gguf.empty()) p.text_encoder = dir / sel.gguf;
        }
        if (p.text_encoder.empty()) {
            log::info("no GGUF file of ", release, " (the pipeline's text encoder) found",
                      repo != nullptr ? " on the Hub" : " beside " + file,
                      ": the pipeline's own text encoder, at its full size (--text-encoder names a file)");
        }
    }
    if (!p.text_encoder.empty()) log::info(file, ": the text encoder from ", p.text_encoder.filename().string());

    if (base.listing) {
        std::vector<std::string> weights;
        for (const std::string& w : base.weights) {
            const bool replaced =
                w.rfind("transformer/", 0) == 0 || (!p.text_encoder.empty() && w.rfind("text_encoder/", 0) == 0);
            if (!replaced) weights.push_back(w);
        }
        fetch_files(*base.listing, weights, o.hub);
    }
    return p;
}

}  // namespace xs::hub
