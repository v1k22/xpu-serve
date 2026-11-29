#pragma once

// How well a language model predicts a text, and how far its predictions are from another run's (llama.cpp's
// llama-perplexity, with --kl-divergence): the measure of a quantized pack against the checkpoint it came from.
//
// The text's tokens are cut into chunks of `context` tokens, each run from an empty cache with logits of every row
// (Model::batch_graph); each chunk's second half is scored, every scored token predicted from at least half a chunk
// of context. A run can save the log-probabilities of its scored rows to a base file; a later run (another pack of the
// same model, another device) reads the chunks from it and reports, beside its perplexity, the KL divergence of its
// distributions from the base's, how often both pick the same top token, and how much the probability of the text's
// own next token moved.

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>

#include "backend/backend.h"
#include "models/model.h"

namespace xs::eval {

// Chunks of `context` tokens from `text`: `prefix` (the tokenizer's leading special tokens, e.g. a bos) and the next
// context - prefix.size() tokens of the text each, at most `max_chunks` of them (0: as many as the text fills).
std::vector<std::vector<int32_t>> make_chunks(std::span<const int32_t> text, std::span<const int32_t> prefix,
                                              int64_t context, int64_t max_chunks);

// The first row of a chunk of `context` tokens that is scored (row r predicts token r + 1; rows first .. context - 2).
inline int64_t first_scored(int64_t context) {
    return context / 2;
}

// A base file: a header, the chunks' tokens, and for each scored row of each chunk its log-probabilities over the
// vocabulary as f16 (-inf where the model rules a token out). Little-endian.
class BaseWriter {
public:
    BaseWriter(const std::filesystem::path& path, int64_t vocab, const std::vector<std::vector<int32_t>>& chunks);
    // The next scored row's log-probabilities, chunks and rows in order.
    void add(std::span<const float> log_probs);
    // Checks every row came and flushes; throws on a short write.
    void finish();

private:
    std::filesystem::path path_;
    std::ofstream out_;
    int64_t vocab_ = 0;
    int64_t rows_left_ = 0;
    std::vector<uint16_t> buffer_;
};

class BaseReader {
public:
    explicit BaseReader(const std::filesystem::path& path);
    int64_t vocab() const { return vocab_; }
    int64_t context() const { return context_; }
    const std::vector<std::vector<int32_t>>& chunks() const { return chunks_; }
    // The next scored row's log-probabilities, in the order they were written.
    void next(std::vector<float>& log_probs);

private:
    std::filesystem::path path_;
    std::ifstream in_;
    int64_t vocab_ = 0;
    int64_t context_ = 0;
    std::vector<std::vector<int32_t>> chunks_;
    std::vector<uint16_t> buffer_;
};

struct PerplexityOptions {
    int64_t step = 512;  // rows a run; a chunk is run in steps of at most this many
};

// Mean, its standard error, and the order statistics of a per-token measure.
struct Summary {
    double mean = 0;
    double stderr_mean = 0;
    double median = 0;
    double p99 = 0;
    double max = 0;
};
Summary summarize(std::vector<double> values);

struct PerplexityReport {
    int64_t chunks = 0;
    int64_t scored = 0;  // tokens scored
    double nll = 0;      // mean negative log-likelihood of the next token, nats
    double nll_stderr = 0;
    double perplexity() const;
    // With a base:
    bool compared = false;
    double base_nll = 0;     // the base's, over the same tokens
    Summary kl;              // KL(base || this) per token, nats
    double same_top = 0;     // fraction of tokens where both put the same token first
    double rms_delta_p = 0;  // root mean square of the change in the next token's probability
    double base_perplexity() const;
};

// Runs `chunks` through `session` (compiled from model.batch_graph(), max_context at least the chunks' length) and
// scores them; `save` gets each scored row's log-probabilities, `base` gives the ones to compare against (the chunks
// must then be the base's).
PerplexityReport perplexity(const Model& model, Session& session, const std::vector<std::vector<int32_t>>& chunks,
                            const PerplexityOptions& options, BaseWriter* save, BaseReader* base);

}  // namespace xs::eval
