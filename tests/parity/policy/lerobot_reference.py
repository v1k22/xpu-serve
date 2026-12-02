#!/usr/bin/env python3
"""Reference outputs for robot policies from LeRobot (test-only; needs lerobot installed, Python >= 3.12).

    python -I tests/parity/policy/lerobot_reference.py --policy-dir <lerobot checkpoint> --tokenizer <dir with
        tokenizer.json and tokenizer_config.json> [--vlm <dir>] [--out tests/fixtures/generated/<type>]

Policies: pi05 (PI05Policy) and smolvla (SmolVLAPolicy; --vlm: a local copy of SmolVLM2's config and processor
files, read in place of config.json's vlm_model_name, whose weights are the checkpoint's own).

Runs the policy in float32 on the CPU through LeRobot's own pipeline, as lerobot-eval does: the checkpoint's
preprocessor (normalization of the state, the state's bins in the prompt, the tokenizer), predict_action_chunk (which
resizes the cameras to the network's square) and the postprocessor (unnormalization of the actions). It feeds raw
inputs: images (uint8 HWC, as [0, 1] floats), the robot state in its own units, an instruction and fixed noise. Cases:
  * all_cameras: every camera at the size config.json declares,
  * one_camera:  the first camera alone (LeRobot pads the missing ones with masked images),
  * resized:     the first camera at 360 x 360 and the second at 320 x 240 (resize with padding), the rest as declared.
Per case it writes the images, the prompt token ids (BOS included, unpadded), the velocity of the first denoising
step (in the network's units) and the final actions [horizon, action dim] in the robot's units.

LeRobot's tokenizer step loads the tokenizer by name (PaliGemma's, SmolVLM2's); --tokenizer points it at a local copy
of the same tokenizer instead (PaliGemma's Hugging Face repository is gated).
"""

import argparse
import json
import os

import numpy as np
import torch


def synthetic_image(seed, height, width):
    """Smooth gradients plus seeded noise: structured enough that SigLIP features are not degenerate."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    y, x = y / height, x / width
    base = np.stack([np.sin(6.28 * (x + seed * 0.1)), np.cos(6.28 * y * (1 + seed)), x * y], axis=-1)
    img = (base * 0.5 + 0.5) * 200 + rng.integers(0, 55, size=(height, width, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def state_range(policy_dir, dim):
    """The state's 1st and 99th percentiles from the preprocessor's statistics (else its mean +- 2 std), or [-1, 1]
    without them."""
    path = os.path.join(policy_dir, "policy_preprocessor.json")
    if os.path.exists(path):
        from safetensors.numpy import load_file

        with open(path) as f:
            steps = json.load(f)["steps"]
        for step in steps:
            if step.get("registry_name") == "normalizer_processor" and step.get("state_file"):
                stats = load_file(os.path.join(policy_dir, step["state_file"]))
                if "observation.state.q01" in stats:
                    return stats["observation.state.q01"], stats["observation.state.q99"]
                if "observation.state.mean" in stats:
                    mean, std = stats["observation.state.mean"], stats["observation.state.std"]
                    return mean - 2 * std, mean + 2 * std
    return -np.ones(dim, np.float32), np.ones(dim, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-dir", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--vlm")
    ap.add_argument("--out")
    ap.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

    with open(os.path.join(args.policy_dir, "config.json")) as f:
        config = json.load(f)
    policy_type = config["type"]
    args.out = args.out or os.path.join("tests", "fixtures", "generated", policy_type)
    os.makedirs(args.out, exist_ok=True)

    policy_config = PreTrainedConfig.from_pretrained(args.policy_dir)
    policy_config.device = "cpu"
    policy_config.dtype = torch.float32  # a checkpoint trained in bfloat16 says so; the reference runs in float32
    policy_config.compile_model = False  # eager: torch.compile's CPU kernels are not the reference
    if policy_type == "smolvla":
        policy_config.load_vlm_weights = False  # the checkpoint holds the VLM's weights; its config and processor
        if args.vlm:
            policy_config.vlm_model_name = args.vlm
    policy = get_policy_class(policy_type).from_pretrained(args.policy_dir, config=policy_config)
    policy = policy.to(torch.float32)  # SmolVLA keeps its VLM in the checkpoint's bfloat16 otherwise
    policy.eval()
    cfg = policy.config
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=args.policy_dir,
        preprocessor_overrides={"device_processor": {"device": "cpu"},
                                "tokenizer_processor": {"tokenizer_name": args.tokenizer}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}})
    cameras = list(cfg.image_features)
    sizes = {cam: tuple(cfg.image_features[cam].shape[1:]) for cam in cameras}  # (H, W)

    # Record what the network sees: the velocity of every denoising step.
    velocities = []
    denoise_step = policy.model.denoise_step

    def denoise_step_hook(*a, **kw):
        out = denoise_step(*a, **kw)
        velocities.append(out.detach().clone())
        return out

    policy.model.denoise_step = denoise_step_hook

    rng = np.random.default_rng(7)
    state_dim = cfg.input_features[OBS_STATE].shape[0]
    low, high = state_range(args.policy_dir, state_dim)
    state = (low + (high - low) * rng.uniform(0.0, 1.0, size=state_dim)).astype(np.float32)
    instruction = "pick up the black bowl between the plate and the ramekin and place it on the plate"
    noise = torch.from_numpy(rng.standard_normal((1, cfg.chunk_size, cfg.max_action_dim)).astype(np.float32))

    manifest = {"policy_dir": os.path.abspath(args.policy_dir), "type": policy_type, "dtype": "float32",
                "cameras": cameras, "state": "state.bin", "noise": "noise.bin", "cases": []}
    state.tofile(os.path.join(args.out, "state.bin"))
    noise[0].numpy().tofile(os.path.join(args.out, "noise.bin"))

    resized = {cameras[0]: (360, 360)}
    if len(cameras) > 1:
        resized[cameras[1]] = (240, 320)
    cases = [("all_cameras", {cam: sizes[cam] for cam in cameras}),
             ("one_camera", {cameras[0]: sizes[cameras[0]]}),
             ("resized", {cam: resized.get(cam, sizes[cam]) for cam in cameras})]
    for name, present in cases:
        velocities.clear()
        batch = {OBS_STATE: torch.from_numpy(state)[None], "task": [instruction]}
        images = {}
        for i, (cam, (h, w)) in enumerate(present.items()):
            img = synthetic_image(i + 1, h, w)
            path = f"{name}.image_{cam}.bin"
            img.tofile(os.path.join(args.out, path))
            images[cam] = {"file": path, "width": w, "height": h}
            batch[cam] = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255.0
        processed = pre(batch)
        tokens, mask = processed[OBS_LANGUAGE_TOKENS], processed[OBS_LANGUAGE_ATTENTION_MASK]
        with torch.no_grad():
            chunk = policy.predict_action_chunk(processed, noise=noise.clone())
            actions = post(chunk)
        ids = tokens[0][mask[0].bool()].tolist()
        case = {"name": name, "cameras": list(present), "images": images, "instruction": instruction,
                "input_ids": ids, "steps": getattr(cfg, "num_inference_steps", None) or cfg.num_steps,
                "velocity0": f"{name}.velocity0.bin",
                "actions": f"{name}.actions.bin"}
        velocities[0][0].numpy().astype(np.float32).tofile(os.path.join(args.out, case["velocity0"]))
        actions[0].numpy().astype(np.float32).tofile(os.path.join(args.out, case["actions"]))
        manifest["cases"].append(case)
        print(f"{name}: {len(ids)} prompt tokens, actions {tuple(actions.shape)}, actions[0] = "
              f"{[round(v, 4) for v in actions[0, 0].tolist()]}", flush=True)

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
