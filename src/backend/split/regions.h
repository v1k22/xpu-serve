#pragma once

// What placement and planning share (split.h): the part of its program each node belongs to, whatever the plan.

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "backend/split/split.h"

namespace xs::split {

// A node's region: a layer (>= 0), what follows the last layer (kTail), a program without layers (kDrafter), or none
// (kAnywhere: a leaf or a value of weights alone, computed wherever it is read).
inline constexpr int64_t kAnywhere = -1;
inline constexpr int64_t kTail = -2;
inline constexpr int64_t kDrafter = -3;

// The region of each node of `g`: a layer node's layer; a node before the first layer node that layer's, one after
// a layer node the last layer before it, one after the last layer node kTail; every computed node of a program
// without layer nodes kDrafter.
std::vector<int64_t> regions(const graph::Graph& g);

// The device of each node of each program under `plan` (-1: kAnywhere). A program without layers runs on the device
// that writes the KV slots it reads, else on the head's; refused by name when those slots lie on two devices.
std::vector<std::vector<int>> owners(std::span<const graph::Graph* const> programs, const Plan& plan);

// The state a node keeps between runs, by kind and label ("kv:layers.3", "conv:layers.0", "recurrent:layers.0",
// "buffer:<label>"; the programs of a session share a slot by kind and label), or "" for a node that keeps none.
// A KvRead names the slot it reads.
std::string state_key(const graph::Graph& g, const graph::Node& n);

}  // namespace xs::split
