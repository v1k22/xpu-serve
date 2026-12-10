#include "engine/spec/chain_drafter.h"

#include <algorithm>
#include <limits>

#include "util/error.h"

namespace xs::spec {

namespace {

const ChainDrafting& chain_of(const Speculation& spec) {
    XS_CHECK(spec.chain() != nullptr, "spec: ", spec.drafter_name(), " is not a chain drafter");
    return *spec.chain();
}

}  // namespace

ChainDrafter::ChainDrafter(const Speculation& spec, Session& session, int64_t sequence)
    : chain_(chain_of(spec)),
      session_(session),
      sequence_(sequence),
      ring_(chain_.draft_ring()),
      data_slots_(ring_ - 2) {
    XS_CHECK(ring_ >= 3, "spec: drafter ring must hold at least 3 rows, got ", ring_);
    XS_CHECK(sequence_ >= 0 && sequence_ < chain_.draft_sequences(), "spec: drafter sequence ", sequence_,
             " out of range (", chain_.draft_sequences(), " configured)");
}

std::span<const std::string> ChainDrafter::target_outputs() const { return {}; }

int32_t ChainDrafter::target_slot(int64_t pos) const {
    return static_cast<int32_t>(sequence_ * ring_ + (pos % data_slots_));
}

int32_t ChainDrafter::draft_slot(int depth) const {
    return static_cast<int32_t>(sequence_ * ring_ + data_slots_ + (depth & 1));
}

void ChainDrafter::target_inputs(int64_t start, int64_t n, bool prefill, TensorMap& inputs) {
    XS_CHECK(n >= 1 && start >= 0, "spec: target run of ", n, " tokens at ", start);
    std::vector<int32_t> at(static_cast<size_t>(n), -1);
    if (!chain_.drafter_keeps_state() && prefill) {
        at.back() = target_slot(start + n - 1);
    } else {
        if (chain_.drafter_keeps_state() && start == start_ + count_ && count_ + n > data_slots_ && !next_.empty()) {
            flush();
        }
        const int64_t live = chain_.drafter_keeps_state() && start == start_ + count_ ? count_ + n : n;
        XS_CHECK(live <= data_slots_, "spec: ", live, " target rows exceed the drafter ring of ", data_slots_,
                 " slots");
        for (int64_t i = 0; i < n; ++i) at[static_cast<size_t>(i)] = target_slot(start + i);
    }
    chain_.prepare_target_rows(at, inputs);
}

int ChainDrafter::max_drafts() const { return std::numeric_limits<int>::max(); }

void ChainDrafter::add(const TensorMap&, int64_t keep, const Fed& fed) {
    const std::span<const int32_t> tokens = fed.tokens;
    const auto n = static_cast<int64_t>(tokens.size());
    XS_CHECK(keep >= 1 && n >= keep, "spec: ", keep, " kept rows of ", n, " tokens");
    XS_CHECK((fed.positions.empty() || static_cast<int64_t>(fed.positions.size()) == n) &&
                 (fed.embeddings.empty() || static_cast<int64_t>(fed.embeddings.size()) == n),
             "spec: ", fed.positions.size(), " positions and ", fed.embeddings.size(), " embeddings for ", n,
             " tokens");
    const auto position = [&](int64_t i) {
        if (!fed.positions.empty()) return fed.positions[static_cast<size_t>(i)];
        const auto p = static_cast<int32_t>(fed.start + i);
        return RotaryPosition{p, p, p};
    };
    const auto row = [&](int64_t i) {
        return fed.embeddings.empty() ? nullptr : fed.embeddings[static_cast<size_t>(i)];
    };
    if (fed.start == start_ + count_) {
        if (count_ > static_cast<int64_t>(next_.size())) push_token(tokens[0], row(0), fed.width);
    } else {
        // Not where the waiting rows end (the target restarted elsewhere): the drafter never sees their pairs.
        reset();
        start_ = fed.start;
    }
    count_ += keep;
    for (int64_t i = 0; i < keep; ++i) pos_.push_back(position(i));
    for (int64_t i = 1; i < keep; ++i) push_token(tokens[static_cast<size_t>(i)], row(i), fed.width);
    if (!chain_.drafter_keeps_state() && count_ > 1) drop(count_ - 1);  // a round starts from the last pair alone
}

void ChainDrafter::push_token(int32_t token, const float* row, int64_t width) {
    XS_CHECK(row == nullptr || width > 0, "spec: an embedding row of no width");
    next_.push_back(token);
    embedded_.push_back(row == nullptr ? std::vector<float>() : std::vector<float>(row, row + width));
}

void ChainDrafter::prepare_pairs(int64_t n, int32_t next_slot, bool batched, TensorMap& inputs) const {
    std::vector<const float*> rows(static_cast<size_t>(n), nullptr);
    bool any = false;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (embedded_[i].empty()) continue;
        rows[i] = embedded_[i].data();
        any = true;
    }
    std::vector<int32_t> hidden_at(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) hidden_at[static_cast<size_t>(i)] = target_slot(start_ + i);
    std::vector<int32_t> next_at(batched ? static_cast<size_t>(n) : size_t{1}, -1);
    next_at.back() = next_slot;
    const auto count = static_cast<size_t>(n);
    chain_.prepare_draft(std::span<const int32_t>(next_).first(count), hidden_at, next_at,
                         std::span<const RotaryPosition>(pos_).first(count),
                         any ? std::span<const float* const>(rows) : std::span<const float* const>(), 0, inputs);
}

void ChainDrafter::flush() {
    const auto complete = static_cast<int64_t>(next_.size());
    if (!chain_.drafter_keeps_state() || complete == 0) return;
    TensorMap out;
    run_pairs(complete, out);
}

std::vector<int32_t> ChainDrafter::propose(int32_t pending, int k) {
    XS_CHECK(k >= 1, "spec: a round drafts at least one token");
    TensorMap out;
    begin(pending, inputs_);
    session_.run(kDraft, inputs_, out);
    std::vector<int32_t> drafts{first(out, 0)};
    for (int s = 1; s < k; ++s) {
        chained(s, inputs_);
        session_.run(kDraft, inputs_, out);
        drafts.push_back(next(out, 0));
    }
    end();
    return drafts;
}

int64_t ChainDrafter::begin(int32_t pending, TensorMap& inputs, bool batched) {
    XS_CHECK(count_ > 0 && static_cast<int64_t>(next_.size()) == count_ - 1, "spec: no target row to draft after");
    push_token(pending, nullptr, 0);
    position_ = pos_.back();  // of the last pair: chained drafts follow it
    const int64_t n = count_;
    // The pairs are the sequence's: the drafter keeps them; what the chained runs append is cut back.
    kept_ = chain_.drafter_keeps_state() ? session_.num_cached(kDraft) + n : 0;
    inputs.clear();
    prepare_pairs(n, draft_slot(0), batched, inputs);
    return n;
}

int32_t ChainDrafter::first(const TensorMap& out, int64_t row) {
    drop(count_);
    return take(out, row);
}

void ChainDrafter::chained(int depth, TensorMap& inputs) const {
    const int32_t token[] = {last_};
    const int32_t hidden_at[] = {draft_slot(depth - 1)};
    const int32_t next_at[] = {draft_slot(depth)};
    const RotaryPosition at[] = {position_};
    inputs.clear();
    chain_.prepare_draft(token, hidden_at, next_at, at, {}, depth, inputs);
}

int32_t ChainDrafter::next(const TensorMap& out, int64_t row) { return take(out, row); }

void ChainDrafter::end() {
    if (chain_.drafter_keeps_state()) session_.truncate(kDraft, kept_);  // chained pairs were drafts, not the sequence
}

void ChainDrafter::truncate(int64_t n) {
    if (n <= start_) {
        // The drafter took the pair of position n - 1 with the token the target no longer holds at n: it restarts.
        if (chain_.drafter_keeps_state()) session_.truncate(kDraft, 0);
        reset();
        start_ = n;
        return;
    }
    // The row at n - 1 waits for the token the target is fed next at n.
    const int64_t keep = std::min(n - start_, count_);
    count_ = keep;
    pos_.resize(static_cast<size_t>(keep));
    next_.resize(std::min(next_.size(), static_cast<size_t>(keep - 1)));
    embedded_.resize(next_.size());
}

void ChainDrafter::reset() {
    count_ = 0;
    pos_.clear();
    next_.clear();
    embedded_.clear();
    start_ = 0;
}

void ChainDrafter::run_pairs(int64_t n, TensorMap& out) {
    inputs_.clear();
    prepare_pairs(n, /*next_slot=*/-1, /*batched=*/false, inputs_);
    session_.run(kDraft, inputs_, out);
    drop(n);
}

void ChainDrafter::drop(int64_t n) {
    count_ -= n;
    pos_.erase(pos_.begin(), pos_.begin() + n);
    const auto tokens = std::min(n, static_cast<int64_t>(next_.size()));
    next_.erase(next_.begin(), next_.begin() + tokens);
    embedded_.erase(embedded_.begin(), embedded_.begin() + tokens);
    start_ += n;
}

int32_t ChainDrafter::take(const TensorMap& out, int64_t row) {
    const HostTensor& logits = out.at("logits");
    XS_CHECK(logits.rank() == 2 && row < logits.dim(0), "spec: the drafter's outputs hold no row ", row);
    const int64_t n = logits.dim(1);
    const float* l = logits.data<float>() + row * n;
    const auto best = std::max_element(l, l + n) - l;
    const auto it = out.find("candidates");
    if (it == out.end()) {
        last_ = static_cast<int32_t>(best);
    } else {  // [n] for the last pair's run, [rows, n] for every row's
        const HostTensor& c = it->second;
        last_ = c.data<int32_t>()[(c.rank() == 2 ? row * c.dim(1) : 0) + best];
    }
    return last_;
}

}  // namespace xs::spec
