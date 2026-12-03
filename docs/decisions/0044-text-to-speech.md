# 0044: Text to speech (Fish Audio S2 Pro behind vLLM-Omni's speech API)

Status: **accepted**, done · 2026-12-03

## Context

`fishaudio/s2-pro` is Fish Audio's text-to-speech model (model_type fish_qwen3_omni; Fish Audio Research License):
a 4B Qwen3 backbone over the text that picks one semantic code a frame of audio, a 4-layer code predictor that picks
the frame's nine residual codes, and Fish's DAC codec (21.5 frames a second, 2048 samples each at 44.1 kHz), which
also encodes a reference clip for voice cloning. ggml-org publishes llama.cpp's GGUF files of it: the backbone as
`qwen3` (Q8_0, BF16) and an mmproj with the predictor and the codec. vLLM-Omni serves it behind OpenAI's
`/v1/audio/speech` with fields of its own; llama.cpp behind `/tts` and `/v1/audio/speech`; fish-speech's own code is
the reference.

## Decision

- **The API is vLLM-Omni's** (docs/serving/speech_api.md, its Fish Speech adapter and prompt helpers): its request
  fields for S2 Pro, `wav` by default, the streams (Server-Sent Events `speech.audio.*`, raw audio with a WAV header
  of unknown size), its headers (`x-audio-*`, `x-vllm-omni-*-tokens`), its voices endpoints, its PCM16 conversion
  (libsndfile's), its speed change (a phase vocoder, torchaudio's, ported) and its prompt to the token. Its sampling
  is its deployment's: temperature 0.8, top-p 0.9, top-k 30 for the backbone and the predictor, seed 42 unless the
  request names one (so a text gives the same audio every time), the predictor's head read on the 1024 entries of the
  residual codebooks. Where it does more than this server can, the request is refused by name: a remote or local
  reference file (the server fetches nothing, as for images), Qwen3-TTS's fields, `instructions` (S2 Pro reads
  delivery from tags in the text), timestamps; FLAC, MP3 and Opus are libsndfile's, as vLLM-Omni's are (soundfile),
  loaded at run time and refused by name where missing. Opus takes no 44.1 kHz: without a `sample_rate` it comes at
  48 kHz (vLLM-Omni's call fails there).
- **A voice per speaker, beyond vLLM-Omni.** Speaker tags alone rarely change the voice (a second voice for 1 to 2
  seeds in 13), so `voice`, `ref_audio` and `ref_text` also take arrays, entry i speaker i's, as fish-speech's own
  API takes several references (vLLM-Omni's S2 Pro takes one; its protocol types `ref_audio` as a string or a list,
  and a list here is per speaker). Strings keep vLLM-Omni's rules (ref_audio over voice); with arrays a speaker with
  both is refused. The prompt is fish-speech's multi-reference system turn in vLLM-Omni's clone prompt (one
  reference gives vLLM-Omni's ids as before). A reference is a speaker, a transcript and a clip or its frames; an
  uploaded voice is a clip with a cache key, so the service resolves every reference the same way.
- **A model kind of its own** (`models/speech_model.h`, `src/speech/`, `server/speech_handlers`): a dual-
  autoregressive model's programs (backbone, the predictor's first and next steps, the codec in two, the reference
  encoder in stages) and the frame loop on the host with the engine's `Sampler`. The frame loop is not the engine's:
  a frame's row is a token and ten codes, the predictor runs between backbone steps, and the codec streams.
- **Both forms, one set of names.** The release is read in place: q, k and v as row ranges of the fused wqkv, the
  semantic head as rows of the embedding table, and codec.pth read natively (`io/torch_checkpoint`: the zip and the
  pickle without Python, only a state dict's objects) with its weight norms folded, its quantizer's projections folded
  into tables and its transposed convolutions laid out as their phases. The GGUF import maps llama.cpp's tensors onto
  the same names; where its converter reordered (q and k rows in rotate-half order) the model follows it behind a
  config.json key (`xs_rope_rotate_half`), as 8.8 of CLAUDE.md asks; float tensors it laid out otherwise (the
  encoder's taps-major convolutions) are put back. `-hf ggml-org/s2-pro-GGUF` takes Q8_0 when a repository has no
  Q4_K_M, as llama.cpp's `-hf` does (for every GGUF repository), and the mmproj is needed (`needs_projector`).
- **Exact streaming.** The codec is causal throughout: its transformer runs over each new chunk of frames through KV
  slots, its convolutions over windows of 26 latent rows that start 10 rows back (its receptive field is 9.15 rows):
  a piece's samples are the ones a whole decode gives. Whole and streamed replies use the same windows (two window
  sizes gave samples one 16-bit step apart), and a piece is one window, 16 frames: small enough that it is made
  before the one before it has played. The first version streamed a first piece of 8 frames, then windows of 64
  rows: the second piece's 54 frames took 2 s to make while 0.37 s played, a gap a listener heard. The smaller
  windows cost under 1 % of a reply's time; the first audio comes 0.2 s later (0.69 s). The reference encoder's
  convolutions run over the longest clip (30 s, zero-padded: causal, so a shorter clip's frames are unchanged), its
  transformers over the clip's rows (KV slots need a symbolic length, so a static stage hands its rows to the next
  through the host).
- **Snake** is a graph op (DAC's activation per channel), the transposed convolutions are a Conv2d of two taps into
  stride x channels and a transpose; RoPE over adjacent channels is the Rope op's interleaved form, new in
  `blocks::AttentionSpec` and `qwen3::Config`.

## Evidence

Against fish-speech in float32 (its rotary tables in float32, as vLLM-Omni's and llama.cpp's; it rounds them to
bfloat16): prompt ids equal; teacher-forced over a 155-frame utterance the backbone's logits within 2.9e-5 and the
predictor's within 2.3e-5 (every argmax equal) at f32, 7e-3 and 8e-3 at f16; 48 greedy frames and 24 cloned ones
equal; the codec's audio at SNR 115 dB, a clip's codes all equal (at 44.1 kHz and resampled from 24 kHz). Two
voices: prompt ids equal (fish-speech's Conversation gives them without vLLM-Omni's audio markers) and 24 greedy
frames equal at f32 and f16; with two voices the model made as references, 15 of 16 turns sound like their own
speaker's reference (ECAPA), and swapped references swap them. The BF16
GGUF pack's 950 tensors are the release's within bfloat16 rounding; its codec (some weights in float16) gives 59 dB.
Every reply of the API test (five formats, two streams, a speed change, cloning both ways) was transcribed back by
Qwen3-ASR-1.7B served by xpu-serve. B60, f16: a frame (46 ms of audio) takes 34.8 ms from the Q8_0 file (backbone
14.2, code predictor 20.6), 43 ms from BF16 weights; first streamed audio 0.67 s, and a player that starts 100 ms
after it never waits (Q8_0, a 35 s paragraph); the codec about 0.1 s a second of audio.

The predictor's nine steps became one program (a program a step and the draws on the host before: 22.6 ms a frame,
now 20.6): the graph op `Sample` draws each code on the device from a uniform draw the host's sampler makes from its
own stream, so a seed still gives the same audio every run, and at f32 the same frames as the host steps (64 of 64
sampled). The drawing is the host Sampler's, step for step (cpu-ref in f64 equal on 2880 of 2880 draws; the device in
f32 on 2879). The remaining predictor time is its weight reads at 80 to 90 % of the B60's bandwidth.
