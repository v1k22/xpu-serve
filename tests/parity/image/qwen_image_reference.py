#!/usr/bin/env python3
"""Reference fixtures for Qwen-Image 2.1 (diffusers QwenImage21Pipeline), and a tiny random checkpoint of it.

  # a tiny pipeline in the release's layout (random weights; the release's processor and configs, sizes shrunk)
  python qwen_image_reference.py --make-tiny /tmp/qwen-image-tiny --release /path/to/Qwen-Image-2.1

  # fixtures: per case the prompt's tokens and encoder rows, the initial noise, the velocity of the first step,
  # the latents after the last step, the decoder's image in [-1, 1] and the RGBA bytes the pipeline returns
  python qwen_image_reference.py --model /tmp/qwen-image-tiny --out /tmp/qwen-image-fixtures [--device cpu]

The run is diffusers' own pipeline in float32 (`--dtype bfloat16` for a run like the release's), with the noise
passed in (`latents=`) so another runtime can start from the same values. Written for diffusers 0.42 and
transformers 5.19.
"""

import argparse
import json
import os
import shutil

import numpy as np
import torch


def make_tiny(out, release):
    from diffusers import (AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline,
                           QwenImage21Transformer2DModel)
    from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(0)
    with open(os.path.join(release, "text_encoder", "config.json")) as f:
        te = json.load(f)
    te["text_config"].update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=16, max_position_embeddings=4096)
    te["text_config"]["rope_scaling"]["mrope_section"] = [4, 2, 2]
    te["vision_config"].update(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                               deepstack_visual_indexes=[0], num_position_embeddings=64)
    config = Qwen3VLConfig(**{k: v for k, v in te.items() if k not in ("architectures", "transformers_version")})
    text_encoder = Qwen3VLForConditionalGeneration(config).to(torch.bfloat16)
    # Random weights of a larger spread than the initializer's, so every layer changes what it reads.
    with torch.no_grad():
        for name, p in text_encoder.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.05 * torch.randn_like(p))

    transformer = QwenImage21Transformer2DModel(patch_size=1, in_channels=16, out_channels=16, num_layers=2,
                                                attention_head_dim=32, num_attention_heads=2, context_in_dim=64,
                                                mlp_ratio=3, axes_dims_rope=(8, 12, 12), eps=1e-6,
                                                causal_condition=True)
    with torch.no_grad():
        for name, p in transformer.named_parameters():
            if name.endswith("norm_q.weight") or name.endswith("norm_k.weight"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif "text_norm" in name:
                p.copy_(0.1 * torch.randn_like(p))  # stored zero-centred: the scale is 1 + w
            else:
                p.copy_(torch.randn_like(p) / np.sqrt(p.shape[-1]))
    transformer = transformer.to(torch.bfloat16)

    rng = np.random.default_rng(1)
    vae = AutoencoderKLQwenImage21(base_dim=8, decoder_base_dim=8, z_dim=16, dim_mult=[1, 2, 4, 8, 8],
                                   num_res_blocks=2, latents_mean=rng.normal(0, 1, 16).round(4).tolist(),
                                   latents_std=(1.5 + rng.uniform(0, 2, 16)).round(4).tolist())
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if name.endswith("gamma"):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            else:
                fan_in = int(np.prod(p.shape[1:])) if p.dim() > 1 else 1
                p.copy_(torch.randn_like(p) / np.sqrt(fan_in))

    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(release, subfolder="scheduler")
    processor = AutoProcessor.from_pretrained(os.path.join(release, "processor"))
    pipe = QwenImage21Pipeline(scheduler=scheduler, vae=vae, text_encoder=text_encoder, processor=processor,
                               transformer=transformer)
    pipe.save_pretrained(out)
    # The text encoder's config.json in the release's layout (transformers 4.57: rope_scaling with mrope_section).
    with open(os.path.join(out, "text_encoder", "config.json"), "w") as f:
        json.dump(te, f, indent=2)
    print(f"wrote {out}")


def save(arr, path):
    np.ascontiguousarray(arr.detach().to(torch.float32).cpu().numpy()).tofile(path)


def run_cases(model, out, device, dtype):
    from diffusers import QwenImage21Pipeline

    os.makedirs(out, exist_ok=True)
    torch_dtype = getattr(torch, dtype)
    pipe = QwenImage21Pipeline.from_pretrained(model, torch_dtype=torch_dtype).to(device)
    tiny = pipe.transformer.config.num_layers < 8
    size = 64 if tiny else 256
    cases = [
        {"name": "square", "prompt": "A red fox asleep in fresh snow, ink wash painting", "width": size,
         "height": size, "steps": 4},
        {"name": "wide_guided", "prompt": "A lighthouse in a storm at dusk, oil painting",
         "negative_prompt": "blurry, low quality", "true_cfg_scale": 4.0, "width": size + size // 2,
         "height": size, "steps": 3},
        {"name": "empty", "prompt": "", "width": size, "height": size + size // 2, "steps": 2},
    ]
    manifest = {"model": os.path.abspath(model), "dtype": dtype, "device": device, "cases": []}
    gen = torch.Generator("cpu")
    for case in cases:
        name = case["name"]
        w, h = case["width"], case["height"]
        tokens = (h // 16) * (w // 16)
        channels = pipe.transformer.config.in_channels
        gen.manual_seed(1234)
        noise = torch.randn((1, tokens, channels), generator=gen, dtype=torch.float32)

        # The prompt as the pipeline reads it: the template's tokens and the encoder rows after the system part.
        template = pipe.prompt_template_t2i.format(case["prompt"] or " ")
        ids = pipe.processor.tokenizer(template)["input_ids"]
        with torch.no_grad():
            embeds, _, _ = pipe.encode_prompt(case["prompt"], device=torch.device(device))
            neg_embeds = None
            if "negative_prompt" in case:
                neg_embeds, _, _ = pipe.encode_prompt(case["negative_prompt"], device=torch.device(device))

        velocities = []
        # The first step runs the prompt's rows with the image's (filling the prefix cache): its velocity is the
        # output's last rows, the image's.
        hook = pipe.transformer.register_forward_hook(
            lambda m, a, o: velocities.append(o[0][0, -tokens:].detach().clone()))
        sigmas = []
        captured = {}

        def on_step(p, i, t, kw):
            if i == 0:
                sigmas.extend(p.scheduler.sigmas.tolist())
            captured["latents"] = kw["latents"].detach().clone()
            return kw

        kwargs = dict(prompt=case["prompt"], width=w, height=h, num_inference_steps=case["steps"],
                      latents=noise.to(device=device, dtype=torch_dtype), output_type="pt",
                      callback_on_step_end=on_step)
        if "negative_prompt" in case:
            kwargs.update(negative_prompt=case["negative_prompt"], true_cfg_scale=case["true_cfg_scale"])
        with torch.no_grad():
            image = pipe(**kwargs).images[0]  # [C, H, W] in [0, 1]
            latents = captured["latents"]
            # The decoder alone, on the final latents: its image in [-1, 1].
            z = pipe._unpack_latents(latents, h, w, pipe.vae_scale_factor).to(pipe.vae.dtype)
            mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(z)
            std = torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1).to(z)
            decoded = pipe.vae.decode(z * std + mean, return_dict=False)[0][0, :, 0]
        hook.remove()
        rgba = (image.permute(1, 2, 0).float().cpu().numpy() * 255).round().astype(np.uint8)

        files = {k: f"{name}.{k}.bin" for k in ("text", "noise", "velocity0", "latents", "decoded", "rgba")}
        save(embeds[0], os.path.join(out, files["text"]))
        if neg_embeds is not None:
            files["negative_text"] = f"{name}.negative_text.bin"
            save(neg_embeds[0], os.path.join(out, files["negative_text"]))
        save(noise[0], os.path.join(out, files["noise"]))
        # With guidance the first forward is the prompt's, the second the negative prompt's.
        save(velocities[0], os.path.join(out, files["velocity0"]))
        if neg_embeds is not None:
            files["negative_velocity0"] = f"{name}.negative_velocity0.bin"
            save(velocities[1], os.path.join(out, files["negative_velocity0"]))
        save(latents[0], os.path.join(out, files["latents"]))
        save(decoded, os.path.join(out, files["decoded"]))
        rgba.tofile(os.path.join(out, files["rgba"]))
        entry = dict(case)
        entry.update(input_ids=ids, skip=pipe._drop_idx, text_rows=int(embeds.shape[1]), tokens=tokens,
                     channels=channels, sigmas=sigmas, files=files)
        manifest["cases"].append(entry)
        print(f"{name}: {len(ids)} tokens ({pipe._drop_idx} dropped), {tokens} latent tokens, sigmas "
              f"{[round(s, 4) for s in sigmas]}, image {tuple(image.shape)}", flush=True)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-tiny", help="write a tiny random pipeline here")
    ap.add_argument("--release", help="the released pipeline whose processor and configs the tiny one copies")
    ap.add_argument("--model", help="a pipeline to run")
    ap.add_argument("--out", help="the fixtures' directory")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    args = ap.parse_args()
    if args.make_tiny:
        if not args.release:
            ap.error("--make-tiny needs --release")
        if os.path.exists(args.make_tiny):
            shutil.rmtree(args.make_tiny)
        make_tiny(args.make_tiny, args.release)
    if args.model:
        if not args.out:
            ap.error("--model needs --out")
        run_cases(args.model, args.out, args.device, args.dtype)


if __name__ == "__main__":
    main()
