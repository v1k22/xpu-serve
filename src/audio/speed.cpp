// torchaudio's phase vocoder (torchaudio.functional.phase_vocoder) between torch.stft and torch.istft, as vLLM-Omni's
// AudioMixin.apply_speed_adjustment chains them. Output frame j reads input frames i = floor(j * speed) and i + 1: its
// magnitudes interpolate theirs, and its phases are frame 0's plus, for every earlier output frame, the phase step
// from that frame's i to its i + 1. torch sums those steps as angles (wrapped to (-pi, pi] around the bin's expected
// advance, which only adds whole turns); here they are products of unit phasors, which give the same bins without an
// atan2, sin or cos per output bin. Input frames are analysed as output frames first need them (i never decreases)
// and output samples are finished as soon as no later frame overlaps them, so memory stays at a few frames.

#include "audio/speed.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <sstream>
#include <stdexcept>

#include "audio/fft.h"
#include "util/error.h"

namespace xs::audio {

namespace {

constexpr int kFft = 768;  // vLLM-Omni's window, sized for speech
constexpr int kHop = kFft / 4;
constexpr int kBins = kFft / 2 + 1;
constexpr int kPad = kFft / 2;  // torch.stft's centring: the input reflected this far beyond each end

using Frame = std::array<double, kFft>;
using Bins = std::array<double, kBins>;

// torch.hann_window(kFft), periodic.
const Frame& hann() {
    static const Frame w = [] {
        Frame v{};
        for (int i = 0; i < kFft; ++i) {
            v[static_cast<size_t>(i)] = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / kFft);
        }
        return v;
    }();
    return w;
}

// One STFT frame's bins as magnitudes and unit phasors (a zero bin's phasor is that of the angle torch gives it).
struct Spectrum {
    Bins magnitude{}, unit_re{}, unit_im{};
};

class Analysis {
public:
    explicit Analysis(std::span<const float> samples)
        : samples_(samples), n_(static_cast<int64_t>(samples.size())), frames_(1 + n_ / kHop) {}

    // torch.stft's frame count.
    int64_t frames() const { return frames_; }

    // Frame t, which holds input samples t * kHop - kPad onwards (reflected at the ends); zero for t >= frames(),
    // as phase_vocoder pads two zero frames (torch.nn.functional.pad's zeros, of angle 0).
    void frame(int64_t t, Spectrum& out) {
        if (t >= frames_) {
            out.magnitude.fill(0.0);
            out.unit_re.fill(1.0);
            out.unit_im.fill(0.0);
            return;
        }
        const Frame& window = hann();
        const int64_t first = t * kHop - kPad;
        if (first >= 0 && first + kFft <= n_) {
            const float* x = samples_.data() + first;
            for (size_t i = 0; i < kFft; ++i)
                frame_[i] = window[i] * x[i];
        } else {
            for (int i = 0; i < kFft; ++i) {
                int64_t at = first + i;
                at = at < 0 ? -at : at >= n_ ? 2 * (n_ - 1) - at : at;
                frame_[static_cast<size_t>(i)] = window[static_cast<size_t>(i)] * samples_[static_cast<size_t>(at)];
            }
        }
        fft_.forward(frame_.data(), bins_.data());
        for (size_t k = 0; k < kBins; ++k) {
            const double re = bins_[k].real(), im = bins_[k].imag();
            const double m = std::sqrt(re * re + im * im);
            const double inverse = m > 0.0 ? 1.0 / m : 0.0;
            out.magnitude[k] = m;
            out.unit_re[k] = m > 0.0 ? re * inverse : zero_bin_[k];
            out.unit_im[k] = im * inverse;
        }
    }

private:
    std::span<const float> samples_;
    int64_t n_ = 0;
    int64_t frames_ = 0;
    RealFft fft_{kFft};
    Frame frame_{};
    std::array<std::complex<double>, kBins> bins_{};
    // A zero bin's phasor. torch's angle is atan2 of the bin's signed zeros, and the MKL transform under torch.stft
    // gives bins kFft / 4 + 1 to kFft / 2 - 1 of an all-zero frame a real part of -0, so angle pi: digital silence
    // turns those bins' phases by pi, and the audio after it carries the turn.
    static constexpr Bins zero_bin_ = [] {
        Bins b{};
        for (size_t k = 0; k < kBins; ++k)
            b[k] = k > kFft / 4 && k < kFft / 2 ? -1.0 : 1.0;
        return b;
    }();
};

}  // namespace

std::vector<float> change_speed(std::span<const float> samples, double speed) {
    if (!(speed >= 0.25 && speed <= 4.0)) fail("audio: a speed of ", speed, " is not supported (0.25 to 4 are)");
    if (speed == 1.0) return {samples.begin(), samples.end()};
    const auto n = static_cast<int64_t>(samples.size());
    if (n <= kPad) {
        fail("audio: changing the speed of ", n, " samples is not supported (at least ", kPad + 1,
             " are needed, as the 768-point analysis reflects ", kPad, " samples beyond each end)");
    }
    const Frame& window = hann();
    Analysis analysis(samples);
    const auto stretched = static_cast<int64_t>(std::ceil(static_cast<double>(analysis.frames()) / speed));
    const auto length = static_cast<int64_t>(static_cast<double>(n) / speed);  // Python's int()
    std::vector<float> out(static_cast<size_t>(length));

    // Input frames i and i + 1 (`at` is i), and the phasor that turns the first's phases into the second's.
    Spectrum lower, upper;
    int64_t at = 0;
    analysis.frame(0, lower);
    analysis.frame(1, upper);
    Bins phase_re = lower.unit_re, phase_im = lower.unit_im;  // output frame j's phases: frame 0's to begin with
    Bins turn_re{}, turn_im{};
    const auto set_turn = [&] {
        for (size_t k = 0; k < kBins; ++k) {
            turn_re[k] = upper.unit_re[k] * lower.unit_re[k] + upper.unit_im[k] * lower.unit_im[k];
            turn_im[k] = upper.unit_im[k] * lower.unit_re[k] - upper.unit_re[k] * lower.unit_im[k];
        }
    };
    set_turn();

    // Output samples start .. start + kFft - 1 (output sample s is padded position s + kPad): the frames overlap-added
    // so far, and their squared windows, which the istft divides by.
    Frame sum{}, envelope{};
    const auto emit = [&](int64_t first, int count) {
        for (int k = 0; k < count; ++k) {
            const int64_t s = first + k;
            if (s >= 0 && s < length) {
                out[static_cast<size_t>(s)] =
                    static_cast<float>(sum[static_cast<size_t>(k)] / (kFft * envelope[static_cast<size_t>(k)]));
            }
        }
    };
    Bins y_re{}, y_im{};
    Frame spectrum{}, wave{};
    std::array<std::complex<double>, kBins> bins{};
    RealFft fft(kFft);
    int64_t start = -kPad;  // output frame j's first sample
    for (int64_t j = 0; j < stretched && start < length; ++j, start += kHop) {
        // torch.arange(0, frames, speed) is float32: the time step, its whole part and the interpolation weight are
        // those of float(j * speed).
        const auto step = static_cast<float>(static_cast<double>(j) * speed);
        const auto i = static_cast<int64_t>(step);
        const double alpha = static_cast<double>(step) - static_cast<double>(i);
        if (i != at) {
            if (i == at + 1) {
                std::swap(lower, upper);
            } else {
                analysis.frame(i, lower);
            }
            analysis.frame(i + 1, upper);
            at = i;
            set_turn();
        }
        for (size_t k = 0; k < kBins; ++k) {
            const double m = alpha * upper.magnitude[k] + (1.0 - alpha) * lower.magnitude[k];
            const double p_re = phase_re[k], p_im = phase_im[k];
            y_re[k] = m * p_re;
            y_im[k] = m * p_im;
            phase_re[k] = p_re * turn_re[k] - p_im * turn_im[k];
            phase_im[k] = p_re * turn_im[k] + p_im * turn_re[k];
        }
        // The inverse transform as a forward one: for a spectrum X with X[N - k] = conj(X[k]), the real sequence
        // h[k] = Re X[k] + Im X[k] has the transform H with x[n] = (Re H[n] + Im H[n]) / N and
        // x[N - n] = (Re H[n] - Im H[n]) / N. The imaginary parts of bins 0 and N / 2 are dropped, as irfft does.
        spectrum[0] = y_re[0];
        spectrum[kFft / 2] = y_re[kFft / 2];
        for (size_t k = 1; k < kFft / 2; ++k) {
            spectrum[k] = y_re[k] + y_im[k];
            spectrum[kFft - k] = y_re[k] - y_im[k];
        }
        fft.forward(spectrum.data(), bins.data());
        wave[0] = bins[0].real() + bins[0].imag();
        wave[kFft / 2] = bins[kFft / 2].real() + bins[kFft / 2].imag();
        for (size_t k = 1; k < kFft / 2; ++k) {
            wave[k] = bins[k].real() + bins[k].imag();
            wave[kFft - k] = bins[k].real() - bins[k].imag();
        }
        for (size_t k = 0; k < kFft; ++k) {
            sum[k] += wave[k] * window[k];
            envelope[k] += window[k] * window[k];
        }
        // No later frame reaches below start + kHop.
        emit(start, kHop);
        std::copy(sum.begin() + kHop, sum.end(), sum.begin());
        std::copy(envelope.begin() + kHop, envelope.end(), envelope.begin());
        std::fill(sum.end() - kHop, sum.end(), 0.0);
        std::fill(envelope.end() - kHop, envelope.end(), 0.0);
    }
    emit(start, kFft - kHop);
    return out;
}

}  // namespace xs::audio
