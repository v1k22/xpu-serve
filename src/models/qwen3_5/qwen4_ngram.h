#pragma once

// Qwen4's n-gram table read on the host (Qwen4MoeTextNGramEmbedding; docs/decisions/0045): each token's bigram ...
// size-gram over the tokens before it, hashed per head to a row of a table of about 160M rows (20.5B values in the
// release), whose rows the step's "ngram_rows" input takes. The table never goes to the device.

#include <span>
#include <string>
#include <vector>

#include "io/safetensors.h"
#include "models/qwen3_5/qwen3_5.h"
#include "tensor/tensor.h"

namespace xs::qwen3_5 {

// The hashing: transformers' constants derived from the config, and each token's row ids.
class NgramHash {
public:
    NgramHash(const Ngram& cfg, int64_t vocab_size);
    // Each token's table row ids [tokens.size() * heads], head by head: `history` the tokens before tokens[0] (at most
    // size - 1 are read; the sequence's start reads as eos before them), `media` the id a media row (-1) stands for.
    std::vector<int64_t> ids(std::span<const int32_t> history, std::span<const int32_t> tokens, int32_t media) const;
    const Ngram& config() const { return cfg_; }
    const std::vector<int64_t>& multipliers() const { return multipliers_; }  // one an n-gram position, odd
    const std::vector<int64_t>& head_sizes() const { return sizes_; }         // the primes from vocab_base on
    const std::vector<int64_t>& head_offsets() const { return offsets_; }     // each head's first row
    int64_t rows() const { return rows_; }  // the table's rows, padded to divisible_by

private:
    Ngram cfg_;
    std::vector<int64_t> multipliers_, sizes_, offsets_;
    int64_t rows_ = 0;
};

class NgramTable {
public:
    // The table's tensors under `prefix` (".../ple.ple_embedding."): ngram_embedding.shard_<i>.weight, cfg.shards of
    // them, each its share of the rows in order; or one ngram_embedding.weight. The hash constants are checked against
    // the checkpoint's buffers (layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets) where it has them.
    NgramTable(const Ngram& cfg, int64_t vocab_size, const WeightStore& weights, const std::string& prefix);

    // The tensors the table is read from (Model::host_tables).
    const std::vector<std::string>& tensors() const { return names_; }
    const NgramHash& hash() const { return hash_; }
    // The rows of NgramHash::ids side by side: [tokens.size(), embed_dim] f32.
    HostTensor rows(std::span<const int32_t> history, std::span<const int32_t> tokens, int32_t media) const;

private:
    NgramHash hash_;
    int64_t head_dim_ = 0;
    int64_t shard_rows_ = 0;
    std::vector<const TensorView*> shards_;
    std::vector<std::string> names_;
};

}  // namespace xs::qwen3_5
