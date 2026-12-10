// A session per device behind one Session: each program's stages run one after another on their devices, the values
// crossing a cut handed on through the host; state operations go to every stage that keeps state.

#include <algorithm>
#include <cstring>
#include <set>

#include "backend/split/split.h"
#include "util/error.h"
#include "util/log.h"
#include "util/timer.h"

namespace xs::split {

namespace {

// A stage as its device's session runs it.
struct Part {
    size_t device = 0;
    size_t program = 0;                // in its device's session
    bool writes = false;               // appends to state slots
    bool fixed = false;                // keeps conv or recurrent state
    std::vector<std::string> inputs;   // the program's inputs it reads
    std::vector<std::string> fed;      // the values earlier parts hand it
    std::vector<std::string> outputs;  // the program's outputs it gives
    std::vector<std::string> hands;    // the values it hands later parts
};

class SplitSession final : public Session {
public:
    SplitSession(std::vector<std::unique_ptr<Session>> sessions, std::vector<std::vector<Part>> parts,
                 std::vector<std::vector<Stage>> stages)
        : sessions_(std::move(sessions)), parts_(std::move(parts)), stages_(std::move(stages)) {
        for (const std::vector<Part>& program : parts_) {
            std::set<std::string>& names = outputs_.emplace_back();
            for (const Part& part : program)
                names.insert(part.outputs.begin(), part.outputs.end());
        }
    }

    void run(size_t program, const TensorMap& inputs, TensorMap& outputs, std::span<const std::string> only) override {
        last_program_ = program;
        step(program, {}, inputs, outputs, only);
    }
    void run_segments(size_t program, std::span<const Segment> segments, const TensorMap& inputs, TensorMap& outputs,
                      std::span<const std::string> only) override {
        XS_CHECK(!segments.empty(), "split: a step of no segment");
        last_program_ = program;
        step(program, segments, inputs, outputs, only);
    }
    // From the device of the part that gives each output: the last part of the step on it.
    void fetch(std::span<const std::string> names, TensorMap& outputs) override {
        for (const std::string& name : names) {
            const std::vector<Part>& parts = at(last_program_);
            const auto part = std::find_if(parts.begin(), parts.end(), [&](const Part& p) {
                return std::find(p.outputs.begin(), p.outputs.end(), name) != p.outputs.end();
            });
            XS_CHECK(part != parts.end(), "split: program ", last_program_, " has no output '", name, "'");
            const std::string one[] = {name};
            sessions_[part->device]->fetch(one, outputs);
        }
    }

    int64_t num_cached(size_t program) const override {
        for (const Part& part : at(program)) {
            if (part.writes) return sessions_[part.device]->num_cached(part.program);
        }
        return 0;
    }
    void reset() override {
        for (const auto& s : sessions_)
            s->reset();
    }
    void use(int64_t sequence) override {
        for (const auto& s : sessions_)
            s->use(sequence);
    }
    int64_t current_sequence() const override { return sessions_.front()->current_sequence(); }

    // Parts with conv or recurrent state first: they are the ones that can refuse a count, and a refusal then changes
    // nothing (the parts keep the same history, so the others would refuse it too or take it).
    void truncate(size_t program, int64_t n) override {
        for (const bool fixed : {true, false}) {
            for (const Part& part : at(program)) {
                if (part.writes && part.fixed == fixed) sessions_[part.device]->truncate(part.program, n);
            }
        }
    }

    // The snapshot's first part holds how many parts each stage's snapshot has (int64 each, stages in order); then
    // those parts, stage after stage.
    StateSnapshot save_state(size_t program) const override {
        StateSnapshot out;
        std::vector<int64_t> counts;
        std::vector<StateSnapshot> subs;
        for (const Part& part : at(program)) {
            if (!part.writes) continue;
            subs.push_back(sessions_[part.device]->save_state(part.program));
            XS_CHECK(subs.size() == 1 || subs.back().tokens == subs.front().tokens, "split: the devices' snapshots ",
                     "hold ", subs.front().tokens, " and ", subs.back().tokens, " tokens");
            counts.push_back(static_cast<int64_t>(subs.back().parts.size()));
        }
        out.tokens = subs.empty() ? 0 : subs.front().tokens;
        const auto* bytes = reinterpret_cast<const uint8_t*>(counts.data());
        out.parts.emplace_back(bytes, bytes + counts.size() * sizeof(int64_t));
        for (StateSnapshot& s : subs) {
            for (std::vector<uint8_t>& p : s.parts)
                out.parts.push_back(std::move(p));
        }
        return out;
    }
    void restore_state(size_t program, const StateSnapshot& snapshot) override {
        const std::vector<Part>& parts = at(program);
        const auto writing =
            static_cast<size_t>(std::count_if(parts.begin(), parts.end(), [](const Part& p) { return p.writes; }));
        XS_CHECK(!snapshot.parts.empty() && snapshot.parts[0].size() == writing * sizeof(int64_t),
                 "split: a snapshot of another program's stages");
        std::vector<int64_t> counts(writing);
        if (writing > 0) std::memcpy(counts.data(), snapshot.parts[0].data(), snapshot.parts[0].size());
        size_t next = 1, k = 0;
        std::vector<StateSnapshot> subs(writing);
        for (StateSnapshot& s : subs) {
            XS_CHECK(counts[k] >= 0 && next + static_cast<size_t>(counts[k]) <= snapshot.parts.size(),
                     "split: a snapshot of another program's stages");
            s.tokens = snapshot.tokens;
            s.parts.assign(snapshot.parts.begin() + static_cast<std::ptrdiff_t>(next),
                           snapshot.parts.begin() + static_cast<std::ptrdiff_t>(next + static_cast<size_t>(counts[k])));
            next += static_cast<size_t>(counts[k++]);
        }
        XS_CHECK(next == snapshot.parts.size(), "split: a snapshot of another program's stages");
        k = 0;
        for (const Part& part : parts) {
            if (part.writes) sessions_[part.device]->restore_state(part.program, subs[k++]);
        }
    }
    void copy_prefix(size_t program, int64_t from, int64_t tokens) override {
        for (const Part& part : at(program)) {
            if (part.writes) sessions_[part.device]->copy_prefix(part.program, from, tokens);
        }
    }
    void release_scratch() override {
        for (const auto& s : sessions_)
            s->release_scratch();
    }
    // The least any of the devices has left.
    int64_t free_device_bytes() const override {
        int64_t least = -1;
        for (const auto& s : sessions_) {
            const int64_t f = s->free_device_bytes();
            if (f >= 0 && (least < 0 || f < least)) least = f;
        }
        return least;
    }

private:
    const std::vector<Part>& at(size_t program) const {
        XS_CHECK(program < parts_.size(), "split: no program ", program, " (", parts_.size(), " compiled)");
        return parts_[program];
    }

    // One step of `program` (over `segments` when not empty): its parts in order, each fed what the parts before it
    // handed on. A part runs when it keeps state, gives an output asked for, or hands a running part a value. A failure
    // undoes the steps of the parts that ran.
    void step(size_t program, std::span<const Segment> segments, const TensorMap& inputs, TensorMap& outputs,
              std::span<const std::string> only) {
        const std::vector<Part>& parts = at(program);
        const std::set<std::string> asked_for(only.begin(), only.end());
        for (const std::string& name : only) {
            XS_CHECK(outputs_[program].count(name) == 1, "split: program ", program, " has no output '", name, "'");
        }
        std::vector<std::vector<std::string>> ask(parts.size());
        std::vector<char> runs(parts.size(), 0);
        std::set<std::string> wanted;  // values running parts are fed
        for (size_t s = parts.size(); s-- > 0;) {
            const Part& part = parts[s];
            for (const std::string& name : part.outputs) {
                if (only.empty() || asked_for.count(name)) ask[s].push_back(name);
            }
            for (const std::string& name : part.hands) {
                if (wanted.count(name)) ask[s].push_back(name);
            }
            runs[s] = part.writes || !ask[s].empty();
            if (runs[s]) wanted.insert(part.fed.begin(), part.fed.end());
        }
        TensorMap handed;
        std::vector<std::pair<const Part*, int64_t>> done;  // parts that wrote state, and their tokens before
        try {
            for (size_t s = 0; s < parts.size(); ++s) {
                if (!runs[s]) continue;
                const Part& part = parts[s];
                Session& session = *sessions_[part.device];
                TensorMap in, out;
                for (const std::string& name : part.inputs) {
                    if (const auto it = inputs.find(name); it != inputs.end()) in.emplace(name, it->second);
                }
                for (const std::string& name : part.fed)
                    in.emplace(name, handed.at(name));
                // A part asked for nothing but its state gives every output (only empty).
                const std::span<const std::string> ask_part =
                    only.empty() || ask[s].empty() ? std::span<const std::string>() : std::span(ask[s]);
                const int64_t before = part.writes && segments.empty() ? session.num_cached(part.program) : 0;
                if (segments.empty()) {
                    session.run(part.program, in, out, ask_part);
                } else {
                    session.run_segments(part.program, segments, in, out, ask_part);
                }
                if (part.writes) done.emplace_back(&part, before);
                for (auto& [name, t] : out) {
                    if (std::find(part.hands.begin(), part.hands.end(), name) != part.hands.end()) {
                        handed[name] = std::move(t);
                    } else if (only.empty() || asked_for.count(name)) {
                        outputs[name] = std::move(t);
                    }
                }
            }
        } catch (...) {
            undo(done, segments);
            throw;
        }
    }

    // The last step of each part undone whole (a step a part ran is one the backend can undo).
    void undo(const std::vector<std::pair<const Part*, int64_t>>& done, std::span<const Segment> segments) {
        for (const auto& [part, before] : done) {
            Session& session = *sessions_[part->device];
            if (segments.empty()) {
                session.truncate(part->program, before);
                continue;
            }
            const int64_t current = session.current_sequence();
            for (const Segment& seg : segments) {
                session.use(seg.sequence);
                session.truncate(part->program, session.num_cached(part->program) - seg.tokens);
            }
            session.use(current);
        }
    }

    std::vector<std::unique_ptr<Session>> sessions_;  // by device
    std::vector<std::vector<Part>> parts_;            // by program, in order
    std::vector<std::vector<Stage>> stages_;          // the graphs the sessions were compiled from
    std::vector<std::set<std::string>> outputs_;      // by program, the outputs it gives
    size_t last_program_ = 0;                         // the program of the last run (fetch)
};

}  // namespace

std::unique_ptr<Session> compile(Backend& backend, std::span<const graph::Graph* const> programs,
                                 const WeightStore& weights, const SessionOptions& options, const Plan& plan) {
    std::vector<std::vector<Stage>> stages = place(programs, plan);
    const size_t devices = plan.devices.size();
    std::vector<std::vector<const graph::Graph*>> graphs(devices);
    std::vector<std::vector<int64_t>> steps(devices);
    std::vector<std::vector<Part>> parts(programs.size());
    for (size_t p = 0; p < stages.size(); ++p) {
        std::set<std::string> handed;  // by the parts before
        for (const Stage& st : stages[p]) {
            Part part;
            part.device = st.device;
            part.program = graphs[st.device].size();
            part.writes = st.writes;
            part.fixed = st.graph.has_fixed_state();
            for (const graph::Value v : st.graph.inputs()) {
                const std::string& name = std::get<graph::InputAttrs>(st.graph.node(v).attrs).name;
                (handed.count(name) ? part.fed : part.inputs).push_back(name);
            }
            part.hands = st.hands;
            for (const graph::GraphOutput& o : st.graph.outputs()) {
                if (std::find(st.hands.begin(), st.hands.end(), o.name) == st.hands.end()) {
                    part.outputs.push_back(o.name);
                }
            }
            handed.insert(part.hands.begin(), part.hands.end());
            graphs[st.device].push_back(&st.graph);
            steps[st.device].push_back(p < options.max_step_tokens.size() ? options.max_step_tokens[p] : 0);
            parts[p].push_back(std::move(part));
        }
    }
    std::vector<std::unique_ptr<Session>> sessions;
    for (size_t d = 0; d < devices; ++d) {
        XS_CHECK(!graphs[d].empty(), "split: nothing runs on ", plan.devices[d]);
        SessionOptions o = options;
        o.device = plan.devices[d];
        if (!options.max_step_tokens.empty()) o.max_step_tokens = steps[d];
        Timer timer;
        sessions.push_back(backend.compile(graphs[d], weights, o));
        log::info("split: compiled ", graphs[d].size(), " stages on ", plan.devices[d], " in ",
                  static_cast<int>(timer.elapsed_ms()), " ms");
    }
    return std::make_unique<SplitSession>(std::move(sessions), std::move(parts), std::move(stages));
}

}  // namespace xs::split
