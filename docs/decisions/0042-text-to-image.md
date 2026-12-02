# 0042: Text-to-image models (Qwen-Image 2.1) and the images API

Status: **accepted**, done · 2026-11-30

## Context

Qwen-Image 2.1 (`Qwen/Qwen-Image-2.1`, diffusers' QwenImage21Pipeline) is a diffusion pipeline, not a step graph
the engine advances a token at a time: a text encoder (stock Qwen3-VL-8B-Instruct: every one of its 750 tensors is
byte-identical to that release's), a 7B single-stream DiT run 40 times over the image's latent tokens, and a VAE
decoder from 64 latent channels to RGBA pixels at 16 times their size. Three things shaped how it fits:

- The DiT's sequence is the prompt's rows, then the image's tokens: text rows causal, the image block bidirectional
  and seeing every text row. Text rows are modulated from t = 0 (`causal_condition`), so their keys and values are the
  same at every flow step; the pipeline computes them once (its prefix KV cache) and every later step runs only the
  image's tokens. A program unrolling every step would be one program per size, step count and prompt length, each
  compiled and each holding its own copy of 14 GB of weights (a session uploads its weights).
- The step attends to the prefix's keys and its own, every key visible. The IR's Concat cannot join a cache of `kL`
  rows with a step of `kT`, and appending the step's keys to the cache would keep 32 layers of them (2 GB at 1024 x
  1024, 8.6 GB at 2048 x 2048) for the step's length.
- vLLM serves it in vLLM-Omni behind OpenAI's Images API (`POST /v1/images/generations`) with diffusion fields of its
  own; Google's Gemini API offers the same endpoint in its OpenAI compatibility layer.

## Decision

- A model kind of its own (`ModelKind::Image`, `models/image_model.h`): a pipeline in diffusers' layout
  (model_index.json and a folder a component) whose model code builds the text encoder's program, the denoiser's two
  programs and a decoder program per image size; the image runtime (`src/imagegen/`) runs the schedule.
- The denoiser is two programs of one session: the prefix program keys a prompt's rows into a KV slot a layer (causal,
  through the cache, as a decoder's prefill), the step program reads them (`KvRead`) and runs one flow step over the
  image's tokens, `kT` of them: any size, any step count, any prompt length, compiled once. Guidance (a negative
  prompt with `true_cfg_scale` above 1) keys the negative prompt into a second sequence of the session and runs each
  step on both; the Euler update and the guidance mix are host work between steps (a few MB a step).
- Two IR extensions: attention after a cache (`AttentionAttrs::after_cache`, `Graph::attention_after_cache`: the
  cache's keys, then the step's own, every key visible, an optional bias over the cache's rows), which the SYCL
  backend runs by copying both into one buffer for its attention paths; and RoPE over pairs of adjacent channels
  (`RopeAttrs::interleaved`, the complex form Qwen-Image rotates its three axes with).
- The SYCL backend's Conv2d unfolds a band of output rows at a time (256 MiB of patches, `--backend-opt conv_band`),
  and its GEMM attention path takes a head past 512 channels over an unquantized cache (the VAE's one head of 1152).
- The images API is OpenAI's, with vLLM-Omni's extension fields under their names: `prompt`, `n`, `size`,
  `response_format` (b64_json), `output_format` (png, jpeg), `output_compression`, `background` (auto, opaque),
  `quality` (auto), `user`; and `seed`, `num_inference_steps`, `negative_prompt`, `true_cfg_scale`. Everything else
  is refused by name, a field the API does not have included: a URL response (nothing hosts images), a transparent
  background on request (the model makes one when the prompt asks, which `background` in the reply reports), WebP
  and GIF, streaming and partial images, qualities and styles, `guidance_scale` (this model reads `true_cfg_scale`),
  vLLM-Omni's LoRA, layers and VAE settings. A size must be a multiple of 32 on each side (vLLM rounds it down; a
  refusal is never a silent change) and at most the release's largest (2528 x 1696). A negative prompt without
  guidance is refused where the pipeline would ignore it.
- The noise comes from the request's seed through a 64-bit Mersenne Twister and Box-Muller, the same on every
  platform; it is not torch's generator, so a seed does not give vLLM's or diffusers' image (theirs differ from each
  other's too, by the generator's device). n images take seeds seed, seed + 1, and so on.
- The text encoder may sit on another device (`--text-encoder-device`): the release at f16 is 31 GB, the denoiser
  and the decoder 14.7 of it.
- GGUF files are the default way to one card. Unsloth's Qwen-Image-2.1-GGUF holds the DiT alone, without any
  metadata (ComfyUI's layout); `convert <dit.gguf> <out> --base <pipeline> --text-encoder <qwen3vl.gguf>` makes a
  pipeline of it and a Qwen3-VL text decoder's file, each a pack of its own, the VAE, processor and scheduler from the
  base. Like llama.cpp's `-hf` (which takes a model's vision tower from its repository), `-hf
  unsloth/Qwen-Image-2.1-GGUF:Q8_0` finds the rest itself (hub/pipeline_source.h): the pipeline is the base_model
  the DiT repository's model card names (unsloth's says Qwen/Qwen-Image-2.1), downloaded without the weights the GGUF
  files stand in for; the text encoder's file is one of the release the pipeline's text encoder is
  (QwenImage21Pipeline: Qwen/Qwen3-VL-8B-Instruct, its tensors as released) from that release's `-GGUF` repository
  under the DiT repository's owner, else the release's own owner, at the DiT file's quantization, else Q8_0. Nothing
  in the pipeline's files names its text encoder's release (its config is Qwen3-VL's, the shards' hashes are not the
  release's), so that one fact is the importer's, and the import checks the file's metadata against the pipeline's
  text_config whatever it is. Without such a file the pipeline's own text encoder is downloaded, and said so. The
  pack is filed under the DiT repository's commit and imported again when the pipeline's or the text encoder's
  repository moves. Q8_0 of the DiT is within the noise of fp16 arithmetic (diffusers: LPIPS 0.007 against bf16,
  where fp16 compute of the same weights gives 0.011), Q4_K_M is not (0.086): Q8_0 is the recipe's.

## Evidence

A tiny pipeline (`tests/parity/image/qwen_image_reference.py --make-tiny`: the release's processor and configs, two
layers, random weights) against diffusers 0.42 in float32 on cpu-ref: the prompt's tokens identical, text rows within
3e-7, the first step's velocity within 1.2e-6, the decoder's image within 2.5e-6, end to end (guided, non-square,
empty prompt) latents within 2.7e-6 and the RGBA bytes identical (one byte of 24,576 off by one). On the Arc Pro B60
at f32 the same; at f16 the latents' cosine 1 and the bytes within 1 (mean 0.05).

The release at f16 on two Arc Pro B60s (the denoiser and decoder on one, the text encoder on the other) against
diffusers in float32 on the CPU, 256 x 256 and 384 x 256 with 2 to 4 steps: the first step's velocity cosine 1.0000
(max |diff| 0.010), the decoder's image cosine 1.0000, the latents cosine 0.99998 to 1.0000, the RGBA bytes mean
|diff| 0.02 to 0.38. A 1024 x 1024 image of 40 steps: 73 s (1.73 s a step, the decoder 3.8 s) where diffusers in bf16
on one B60 takes 48 s (1.19 s a step, its decoder 0.7 s) and vLLM-Omni on both B60s 54 s.

## Consequences

- Text to image only: image editing (`/v1/images/edits`: condition images through Qwen3-VL's vision tower and the
  VAE's encoder, up to 10 of them) and the RGBA layer edits are not read yet.
- A size the runtime has not decoded before compiles a decoder (a few hundred ms; two sizes kept).
- The decoder runs in stages so its memory stays bounded at any size. The VAE's decoder takes 5.2 GB of activations
  at 1024 x 1024 and four times that at 2048 x 2048, where one B60 holds 23 GB in all and the Q8_0 pipeline's weights
  take 16. Past the mid block (whose attention reads every pixel) each layer reads a pixel and the pixels a row
  around it, so an up block over a window of rows gives the whole block's output for the rows 7 rows (its six 3x3
  convolutions and the upsampler's) inside each cut edge: `ImageModel::decoder` returns stages, the head with the up
  blocks that fit whole as one program and each block that does not over even windows of rows (`DecoderStage`), and
  the runtime (`run_decoder`) takes each output row from a window it is far enough inside. The image is the whole
  decoder's: identical on cpu-ref (a test plants a halo one row short). The windows are sized to the memory the
  device has left once the denoiser's values are freed (`Session::release_scratch`, `free_device_bytes`). Each stage
  hands its output to the next on the device through a buffer (graph.h's BufferWrite and BufferRead: rows of a
  tensor the session keeps between runs, by label, in f16 at f16 precision): through the host the hand-offs took most
  of a 2048 x 2048 decode (about 0.35 s a GB each way on that box's PCIe link, 23.5 s of decode against 9.8). The
  alternative, diffusers' tiled decoding (tiles of 256 pixels blended over 64), changes the image (each tile's
  attention sees only the tile) and was not taken.
- The SYCL backend refuses an allocation past what the device holds (global_mem_size less 1/128, by device): Level
  Zero hands out more and then loses the device at the first kernel that touches the rest (UR_RESULT_ERROR_DEVICE_LOST
  for every session on it), which a 1536 x 1024 image did before the stages.
- Attention over the image's tokens has a kernel of its own (`sycl_long_attention.cpp`): every query over every key
  at head_dim 128, 128 rows of a head a work-group, the scores computed as K Q^T so that a row's softmax stays in its
  lane, the 128 columns of O split between two sub-groups that share P through local memory. 64.6 TFLOPS at 4096
  tokens and 70 at 16384 on a B60 where FlashKernel (8 rows a sub-group) ran 12.3 and 10.4; its errors against fp64
  are FlashKernel's (it rounds q times the scale to f16 once, where FlashKernel rounds q), and the image after 40
  steps differs from FlashKernel's by 0.02 of 255 on average (PSNR 64.5 dB).
- The VAE's norms over each pixel's channels run in place (RmsNorm over an axis, `rms_norm_over`) instead of
  between two transposes, which took two thirds of the decoder's device time: 3.3 -> 2.1 s at 1024 x 1024.
- Its convolutions run on the matrix engines (`sycl_conv_xmx.cpp`, an implicit GEMM over input rows staged in local
  memory as f16, 57 to 91 TFLOPS where unfolding patches into oneMKL GEMMs ran 4 to 27), the upsampler's over the
  half-resolution map (Conv2dAttrs::upsample, which the IR gained for it): a decode 2.1 -> 0.56 s at 1024 x 1024 and
  10.6 -> 2.7 s at 2048 x 2048.
- The step program's runs take at least 16 tokens (`Graph::min_tokens`; an image is at least 64 pixels a side), so the
  backend plans its `kT` values as it does a static shape's: those that only matrix-engine kernels read stay f16 (the
  matmuls' x, the SwiGLU product), with no conversion pass before each GEMM. 1.18 -> 1.02 s a step at 1024 x 1024 and
  6.28 -> 5.41 at 2048 x 2048; after 40 steps the image differs from the f32 values' by 0.022 of 255 on average.
- More speed is left for later: attention after the cache copies the step's keys into one buffer, the q / k norms
  and RoPE are two passes, and the MLP's down projection at 2048 x 2048 runs where oneMKL is at 56 TFLOPS.
