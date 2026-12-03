#!/usr/bin/env python3
"""Reference outputs of Fish Audio S2 Pro (fishaudio/s2-pro) from Fish Audio's own code, for xpu-serve's parity test.

Runs fish-speech's DualARTransformer and its DAC codec (fish_speech/models/dac, modded_dac_vq.yaml with codec.pth) in
float32 on the CPU, with one change: the rotary tables in float32. fish-speech stores cos and sin in bfloat16 (its
precompute_freqs_cis), vLLM-Omni and llama.cpp compute them in float32, and so does xpu-serve; --bf16-rope keeps the
tables as fish-speech has them, to show what that rounding alone moves.

Writes into --out (raw little-endian files and manifest.json):
  prompts: the token ids of vLLM-Omni's prompts (vllm_omni/model_executor/models/fish_speech/prompt_utils.py) for a
    few inputs, text only and with a reference;
  a sampled utterance (the frames the model makes, seeded) and, over its prompt and frames teacher-forced: the slow
    AR's logits of every frame (the semantic band and <|im_end|>), its normed hidden state (the fast AR's input), and
    the fast AR's logits of codebooks 1..9 (the first 1024 entries; the rest are reported, not stored);
  a greedy utterance (top-k 1): the first frames an implementation that picks the argmax must give;
  the codec: the sampled frames decoded to 44.1 kHz audio, and that audio (its first seconds, at 44.1 kHz and
    resampled to 24 kHz as torchaudio resamples it) encoded back to codes;
  a voice-cloning prompt over those codes, and its greedy frames.

    python fish_s2_reference.py --model <snapshot of fishaudio/s2-pro> --fish-speech <fish-speech checkout> --out DIR
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

TEXT = "Hello! This is Fish Audio S2 Pro, speaking from an Intel GPU. [laughing] It is a sunny day."
GREEDY_FRAMES = 48
CLONE_FRAMES = 24
MAX_FRAMES = 360
SEED = 1234


def exact_freqs(seq_len, n_elem, base):
    """fish-speech's precompute_freqs_cis computed in float64 and kept in float32 (it keeps bfloat16)."""
    freqs = 1.0 / (base ** (torch.arange(0, n_elem, 2, dtype=torch.float64)[: n_elem // 2] / n_elem))
    t = torch.arange(seq_len, dtype=torch.float64)
    angles = torch.outer(t, freqs)
    return torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).to(torch.float32)


def set_freqs(module, name, base, n_elem):
    old = getattr(module, name)
    module.register_buffer(name, exact_freqs(old.shape[0], n_elem, base), persistent=False)


def write(out, name, array, dtype):
    a = np.ascontiguousarray(np.asarray(array, dtype=dtype))
    a.tofile(os.path.join(out, name))
    return {"file": name, "shape": list(a.shape), "dtype": np.dtype(dtype).name}


# vLLM-Omni's prompt (prompt_utils.py): pieces encoded one by one.
def encode_text(tok, text):
    return tok.encode(text, add_special_tokens=False)


def special(tok, token):
    i = tok.convert_tokens_to_ids(token)
    assert i is not None and i != tok.unk_token_id, token
    return [int(i)]


def prompt_ids(tok, text, ref_text=None, semantic_ids=None):
    def prefix(role):
        return special(tok, "<|im_start|>") + encode_text(tok, f"{role}\n")

    if ref_text is None:
        system = encode_text(tok, "convert the provided text to speech")
    else:
        if "<|speaker:" not in ref_text:
            ref_text = "<|speaker:0|>" + ref_text
        system = (encode_text(tok, "convert the provided text to speech reference to the following:\n\nText:\n"
                              + ref_text + "\n\nSpeech:\n")
                  + special(tok, "<|audio_start|>") + list(semantic_ids) + special(tok, "<|audio_end|>"))
    return (prefix("system") + system + special(tok, "<|im_end|>") + encode_text(tok, "\n")
            + prefix("user") + encode_text(tok, text) + special(tok, "<|im_end|>") + encode_text(tok, "\n")
            + prefix("assistant") + special(tok, "<|voice|>"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fish-speech", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bf16-rope", action="store_true")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    sys.path.insert(0, args.fish_speech)
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    import hydra
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer

    from fish_speech.models.text2semantic.inference import decode_one_token_ar, generate
    from fish_speech.models.text2semantic.llama import BaseTransformer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = BaseTransformer.from_pretrained(args.model, load_weights=True).float().eval()
    cfg = model.config
    if not args.bf16_rope:
        set_freqs(model, "freqs_cis", cfg.rope_base, cfg.head_dim)
        set_freqs(model, "fast_freqs_cis", cfg.rope_base, cfg.fast_head_dim)
    model.setup_caches(max_batch_size=1, max_seq_len=2048, dtype=torch.float32)
    model._cache_setup_done = True
    sem_begin, sem_end = cfg.semantic_begin_id, cfg.semantic_end_id
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    n_cb = cfg.num_codebooks
    print(f"model loaded in {time.time() - t0:.0f} s: semantic ids {sem_begin}..{sem_end}, im_end {im_end}", flush=True)

    codec = hydra.utils.instantiate(OmegaConf.load(os.path.join(args.fish_speech,
                                                                "fish_speech/configs/modded_dac_vq.yaml")))
    state = torch.load(os.path.join(args.model, "codec.pth"), map_location="cpu", weights_only=True)
    state = state.get("generator", state)
    missing, unexpected = codec.load_state_dict(state, strict=False)
    print(f"codec: {len(missing)} missing, {len(unexpected)} unexpected keys", flush=True)
    assert not missing, missing[:8]
    codec = codec.float().eval()
    if not args.bf16_rope:
        for m in codec.modules():
            if hasattr(m, "freqs_cis") and isinstance(m.freqs_cis, torch.Tensor):
                set_freqs(m, "freqs_cis", m.config.rope_base, m.config.head_dim)

    manifest = {"model": os.path.abspath(args.model), "bf16_rope": args.bf16_rope, "text": TEXT,
                "semantic_begin": sem_begin, "semantic_end": sem_end, "im_end": im_end, "num_codebooks": n_cb,
                "prompts": []}

    for text in [TEXT, "<|speaker:0|>Did you remember the bread? <|speaker:1|>Of course [laughing] it is here.",
                 "你好，世界！今天天气很好。", "Numbers 1234 and 3.14, e-mail x@y.z\nnew line"]:
        manifest["prompts"].append({"text": text, "ids": prompt_ids(tok, text)})

    def as_rows(ids, codes=None, at=None):
        """The model's input [1 + n_cb, T]: ids, then each codebook's codes (zero off the audio rows)."""
        rows = torch.zeros((1 + n_cb, len(ids)), dtype=torch.long)
        rows[0] = torch.tensor(ids)
        if codes is not None:
            rows[1:, at:at + codes.shape[1]] = codes
        return rows

    def run(rows, frames, **sampling):
        with torch.no_grad():
            seq = generate(model=model, prompt=rows, max_new_tokens=frames, audio_masks=None, audio_parts=None,
                           decode_one_token=decode_one_token_ar, **sampling)
        return seq[:, rows.shape[1]:]

    # The sampled utterance: the defaults of vLLM-Omni's deploy config.
    ids = prompt_ids(tok, TEXT)
    torch.manual_seed(SEED)
    t0 = time.time()
    frames = run(as_rows(ids), MAX_FRAMES, temperature=0.8, top_p=0.9, top_k=30)
    ended = int(frames[0, -1]) == im_end
    print(f"sampled {frames.shape[1]} frames in {time.time() - t0:.0f} s, ended by <|im_end|>: {ended}", flush=True)

    # Teacher-forced over the prompt and the frames (the closing <|im_end|> frame has codes, all zero).
    full = torch.cat([as_rows(ids), frames], dim=1)
    t0 = time.time()
    model.setup_caches(max_batch_size=1, max_seq_len=full.shape[1] + 8, dtype=torch.float32)
    with torch.no_grad():
        # DualARTransformer.forward_generate keeps the last row only; its base takes return_all.
        res = BaseTransformer.forward_generate(model, full[None], return_all=True)
    logits = res.logits[0]  # [T, vocab]
    hidden = res.hidden_states[0]  # [T, dim], normed
    p = len(ids) - 1  # the row whose logits pick frame 0
    n = frames.shape[1]
    keep = list(range(sem_begin, sem_end + 1)) + [im_end]
    slow_logits = logits[p:p + n][:, keep]
    print(f"teacher-forced slow AR in {time.time() - t0:.0f} s", flush=True)

    # The fast AR of each frame, teacher-forced with the frame's codes.
    fast = torch.zeros((n, n_cb - 1, 1024))
    tail_max = -math.inf
    t0 = time.time()
    with torch.no_grad():
        for f in range(n):
            h = hidden[p + f].view(1, 1, -1)
            model.forward_generate_fast(h, torch.tensor([0]))
            for cb in range(1, n_cb):
                x = model.fast_embeddings(frames[cb, f].view(1, 1))  # row cb: codebook cb - 1
                lg = model.forward_generate_fast(x, torch.tensor([cb]))[0, -1]
                fast[f, cb - 1] = lg[:1024]
                tail_max = max(tail_max, float((lg[1024:] - lg[:1024].max()).max()))
    print(f"teacher-forced fast AR in {time.time() - t0:.0f} s; logits past 1024 at most {tail_max:.1f} "
          f"above the best of the first 1024", flush=True)

    utt = {"prompt_ids": ids, "frames": write(args.out, "sampled.frames.i32", frames.T.numpy(), np.int32),
           "ended": ended, "seed": SEED, "sampling": {"temperature": 0.8, "top_p": 0.9, "top_k": 30},
           "slow_logits": write(args.out, "sampled.slow_logits.f32", slow_logits.numpy(), np.float32),
           "hidden": write(args.out, "sampled.hidden.f32", hidden[p:p + n].numpy(), np.float32),
           "fast_logits": write(args.out, "sampled.fast_logits.f32", fast.numpy(), np.float32),
           "fast_tail_margin": tail_max}
    manifest["sampled"] = utt

    # Greedy: top-k 1 (fish-speech's sampler then always takes the argmax).
    t0 = time.time()
    model.setup_caches(max_batch_size=1, max_seq_len=2048, dtype=torch.float32)
    greedy = run(as_rows(ids), GREEDY_FRAMES, temperature=1e-5, top_p=1.0, top_k=1)
    manifest["greedy"] = {"prompt_ids": ids, "frames": write(args.out, "greedy.frames.i32", greedy.T.numpy(), np.int32)}
    print(f"greedy {greedy.shape[1]} frames in {time.time() - t0:.0f} s", flush=True)

    # Codec: the sampled frames (without a closing <|im_end|> frame) to audio.
    audio_frames = frames[1:, :n - 1] if ended else frames[1:]
    t0 = time.time()
    with torch.no_grad():
        codes = audio_frames.clone()  # [codebooks, frames], codebook 0 (the semantic one) first
        z = codec.quantizer.decode(codes[None].clone())
        wav = codec.decoder(z)[0, 0]
    print(f"decoded {codes.shape[1]} frames to {wav.shape[0]} samples in {time.time() - t0:.0f} s", flush=True)
    manifest["decode"] = {"codes": write(args.out, "decode.codes.i32", codes.T.numpy(), np.int32),
                          "latent": write(args.out, "decode.latent.f32", z[0].T.numpy(), np.float32),
                          "audio": write(args.out, "decode.audio.f32", wav.numpy(), np.float32), "sample_rate": 44100}

    # Codec encoder: that audio's first 4 s back to codes, at 44.1 kHz and from 24 kHz.
    import torchaudio
    clip = wav[: 44100 * 4].clone()
    clip24 = torchaudio.transforms.Resample(44100, 24000)(clip[None])[0]
    clip24 = clip24.clamp(-1, 1)
    enc = {}
    for name, x, sr in (("enc44", clip, 44100), ("enc24", clip24, 24000)):
        y = x if sr == 44100 else torchaudio.transforms.Resample(sr, 44100)(x[None])[0]
        with torch.no_grad():
            got, lens = codec.encode(y[None, None], torch.tensor([y.shape[0]]))
            zq = codec.encoder(torch.nn.functional.pad(
                y[None, None], (0, math.ceil(y.shape[0] / 2048) * 2048 - y.shape[0])))
        enc[name] = {"audio": write(args.out, f"{name}.audio.f32", x.numpy(), np.float32), "sample_rate": sr,
                     "codes": write(args.out, f"{name}.codes.i32", got[0].T.numpy(), np.int32),
                     "encoder_out": write(args.out, f"{name}.encoder_out.f32", zq[0].T.numpy(), np.float32)}
        print(f"{name}: {x.shape[0]} samples at {sr} Hz -> {got.shape[2]} frames", flush=True)
    manifest["encode"] = enc

    # Voice cloning over the 44.1 kHz codes: vLLM-Omni's prompt, then greedy frames.
    ref_codes = torch.from_numpy(np.fromfile(os.path.join(args.out, "enc44.codes.i32"), dtype=np.int32)
                                 .reshape(-1, n_cb).T.copy()).long()
    ref_text = "Hello! This is Fish Audio S2 Pro, speaking from an Intel GPU."
    clone_text = "Now the same voice reads another sentence."
    sem_ids = (ref_codes[0] + sem_begin).tolist()
    cids = prompt_ids(tok, clone_text, ref_text, sem_ids)
    at = cids.index(tok.convert_tokens_to_ids("<|audio_start|>")) + 1
    model.setup_caches(max_batch_size=1, max_seq_len=2048, dtype=torch.float32)
    t0 = time.time()
    clone = run(as_rows(cids, ref_codes, at), CLONE_FRAMES, temperature=1e-5, top_p=1.0, top_k=1)
    manifest["clone"] = {"text": clone_text, "ref_text": ref_text, "ref_codes": "enc44.codes.i32",
                         "prompt_ids": cids, "audio_at": at,
                         "frames": write(args.out, "clone.frames.i32", clone.T.numpy(), np.int32)}
    print(f"clone: {len(cids)} prompt rows, {clone.shape[1]} greedy frames in {time.time() - t0:.0f} s", flush=True)

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
