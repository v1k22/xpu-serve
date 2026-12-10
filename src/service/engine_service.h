#pragma once

#include <array>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "backend/backend.h"
#include "backend/split/split.h"
#include "engine/engine.h"
#include "engine/service.h"

namespace xs {

// EngineOptions::spec_k as given to the service: the count that suits the kind of drafter asked for. A chain drafter
// drafts 3 a round; a block drafter 7 (its drafts come in one run, and a verify of up to 8 tokens costs little more
// than one of 4: docs/design-spec-decode.md), or its whole block where that is shorter. DSpark drafts 2: its target
// is a mixture of experts whose every verify row reads experts of its own, so a row costs what its token would.
// Prompt lookup drafts 7: its drafts cost nothing to make, and a round finds none where the text does not repeat.
inline constexpr int kDraftersCount = -1;
inline constexpr int kChainDrafts = 3;
inline constexpr int kBlockDrafts = 7;
inline constexpr int kDsparkDrafts = 2;
inline constexpr int kLookupDrafts = 7;

struct ServiceOptions {
    std::string backend = "sycl";
    SessionOptions session;
    // Devices to split the model's layers across (backend/split; two or more, session.device then empty), and how.
    split::Request split;
    EngineOptions engine;  // spec_k: 0 is off, kDraftersCount the drafter's own
    std::string model_id;  // empty = the model directory name
    bool vision = true;    // load the vision encoder when the checkpoint has one
    // Images asked for (--image-max-pixels): a vision encoder that leaves no room for the context is refused at load,
    // where otherwise the model is served as text with a warning.
    bool vision_required = false;
    // A model with sliding attention layers keeps only their window in its KV cache (EngineOptions::window_kv): a
    // prefix then comes back from the snapshot at the end of a chat's messages alone. False: every key is kept.
    bool window_kv = true;
    int64_t image_max_pixels = 0;  // LoadOptions::image_max_pixels
    std::string spec;               // the kind of drafter asked for: "mtp", "dflash", "dspine", "dspark", "ngram" (empty: any)
    std::filesystem::path drafter;  // a drafter checkpoint for speculative decoding (an assistant, a block drafter)
    int64_t draft_shortlist = 64;   // LoadOptions::draft_shortlist
    int64_t candidates = 256;       // LoadOptions::candidates
    std::filesystem::path lora;     // a LoRA adapter (GGUF) read beside the model's weights (models/low_rank_model.h)
    float lora_scale = 1.0f;        // its changes times this
};

// The real InferenceService: loads model, tokenizer and chat template from a model directory, compiles the step
// graph on a backend, and runs every generation on one dedicated engine thread (the only thread that touches the
// device).
class EngineService final : public InferenceService {
public:
    static std::unique_ptr<EngineService> create(const std::filesystem::path& model_dir, const ServiceOptions& options);
    ~EngineService() override;
    EngineService(const EngineService&) = delete;
    EngineService& operator=(const EngineService&) = delete;

    const ModelCard& model() const override { return card_; }
    const tok::Tokenizer& tokenizer() const override { return *tokenizer_; }
    const chat::ChatTemplate& chat_template() const override { return *template_; }
    GenerateResult generate(const GenerateRequest& request, const TokenCallback& on_token) override;
    bool accepts(Modality m) const override { return engine_->accepts(m); }
    MediaInput prepare_media(Modality m, std::span<const uint8_t> encoded) const override;
    std::vector<int32_t> expand_media(std::vector<int32_t> prompt, const std::vector<MediaInput>& media) const override;
    bool transcribes() const override;
    TranscriptionResult transcribe(const TranscriptionRequest& request, const TextCallback& on_text) override;

    // The most rows a run of an encoder program may give, for which device memory was reserved at load (0: no limit
    // beside the warm-up's sizes); `pixels` a row stands for and the `context` it was reserved beside, for messages.
    struct RunLimit {
        int64_t rows = 0;
        int64_t pixels = 0;
        int64_t context = 0;
    };
    using RunLimits = std::array<std::vector<RunLimit>, kModalities>;  // by modality, by program

private:
    struct Job;

    EngineService() = default;
    void worker_loop();
    // Refuses by name an item (`what`) with a run past its program's limit.
    void check_runs(const MediaInput& media, const std::string& what) const;

    ModelCard card_;
    RunLimits run_limits_;
    std::unique_ptr<tok::Tokenizer> tokenizer_;
    std::unique_ptr<chat::ChatTemplate> template_;
    std::unique_ptr<Engine> engine_;

    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Job*> queue_;
    bool stopping_ = false;
    std::thread worker_;
};

}  // namespace xs
