#pragma once

#include <span>
#include <vector>

namespace xs::audio {

// The audio at `speed` times its pace, its pitch kept (vLLM-Omni's speed change): what vLLM-Omni's
// AudioMixin.apply_speed_adjustment computes with torchaudio, a phase vocoder (TimeStretch at rate `speed`) between a
// 768-point periodic Hann STFT with hop 192 (centred, reflect padding) and its inverse, cut to int(n / speed) samples.
// Speed 1 returns the samples unchanged. Computed in double; how close it comes to torchaudio's float32 result is in
// REPORT.md. Throws for a speed outside [0.25, 4] and for fewer than 385 samples, which torch's reflect padding of
// 384 samples per side refuses (vLLM-Omni then fails the request). Keeps no state between calls.
// Time and memory: one 768-point transform per input frame read and per output frame (every 192 samples), and a few
// frames of memory besides the output.
std::vector<float> change_speed(std::span<const float> samples, double speed);

}  // namespace xs::audio
