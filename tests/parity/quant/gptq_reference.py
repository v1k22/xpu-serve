"""GPTQ (Frantar et al., 2022) in torch on the CPU, written into an xpu-serve q4 pack: the reference convert's GPTQ is
measured against (xpu-serve perplexity --kl-base), and a quick way to see what GPTQ reaches on a model.

The algorithm is the paper's reference code (IST-DASLab/gptq): per Linear, H = 2 X^T X over the calibration rows,
damped by 1% of its mean diagonal; columns in order (or by descending diag(H), --act-order, with the groups' scales
taken from the weight before any update), quantized one at a time with the error spread over the columns not yet
quantized through the upper Cholesky factor of H^-1, in blocks of 128. The quantizer is the pack's q4: per group of
--group columns an f16 scale and bias (bias = the group's minimum, scale = its range / 15, both from the weights the
group holds when its first column comes), codes 0..15.

Layers run in order on the calibration samples, each layer's Linears taking the inputs its quantized predecessors
give (the paper's sequential mode); the output layer takes the final norm's output.

Usage: python gptq_reference.py --model <checkpoint> --pack <q4 pack of it, the plan to fill> --out <new pack>
           --calib <text file> [--calib-tokens 32768] [--sample 2048] [--group from the pack] [--act-order]
The text is tokenized as it is (its special tokens as those tokens). Dense decoders whose layers are
model.model.layers (Qwen3, Llama); no experts.
"""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def q4_params(w, group):
    """Per-group bias (min) and scale ((max - min) / 15) of w [rows, cols], rounded to f16 as the pack stores them."""
    g = w.reshape(w.shape[0], -1, group)
    lo = g.amin(dim=2)
    hi = g.amax(dim=2)
    bias = lo.half().float()
    scale = ((hi - lo) / 15).half().float()
    return scale, bias


def q4_column(w, scale, bias):
    """Codes and values of one column w [rows] under per-row scale and bias."""
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    code = torch.where(scale > 0, torch.clamp(torch.round((w - bias) / safe), 0, 15), torch.zeros_like(w))
    return code, scale * code + bias


def gptq(weight, H, group, act_order, block=128, percdamp=0.01):
    assert block % group == 0
    """weight [rows, cols] f32, H [cols, cols] f64: codes [rows, cols] (uint8), scales and biases [rows, groups]."""
    W = weight.clone().float()
    rows, cols = W.shape
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    perm = None
    static = None
    if act_order:
        static = q4_params(W, group)  # the groups' scales from the weight as it is
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
    damp = percdamp * torch.mean(torch.diag(H))
    H[range(cols), range(cols)] += damp
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hinv, upper=True).float()

    codes = torch.zeros(rows, cols, dtype=torch.uint8)
    scales = torch.zeros(rows, cols // group)
    biases = torch.zeros(rows, cols // group)
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        for i in range(i2 - i1):
            col = i1 + i
            orig = perm[col].item() if perm is not None else col
            g = orig // group
            if static is not None:
                s, b = static[0][:, g], static[1][:, g]
            else:
                if orig % group == 0:  # the group's first column: its scale from the weights as they are now
                    s_all, b_all = q4_params(W1[:, i:i + group], group)  # blocks hold whole groups
                    scales[:, g], biases[:, g] = s_all[:, 0], b_all[:, 0]
                s, b = scales[:, g], biases[:, g]
            w = W1[:, i]
            d = U[col, col]
            code, q = q4_column(w, s, b)
            codes[:, orig] = code.to(torch.uint8)
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ U[col, i1 + i:i2].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ U[i1:i2, i2:]
    if static is not None:
        scales, biases = static
    return codes, scales, biases


def pack_codes(codes):
    """[rows, cols] codes 0..15 -> [rows, cols / 2] bytes, the even column in the low nibble."""
    c = codes.to(torch.uint8)
    return c[:, 0::2] | (c[:, 1::2] << 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--calib-tokens", type=int, default=32768)
    ap.add_argument("--sample", type=int, default=2048)
    ap.add_argument("--act-order", action="store_true")
    ap.add_argument("--threads", type=int, default=96)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    manifest = json.load(open(Path(args.pack) / "xpu_pack.json"))
    group = manifest["quant"]["group"]
    q4 = {n for n, t in manifest["tensors"].items() if t["format"] == "q4"}

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(open(args.calib).read(), add_special_tokens=False, return_tensors="pt").input_ids[0]
    n = min(args.calib_tokens, ids.numel()) // args.sample
    samples = [ids[i * args.sample:(i + 1) * args.sample].unsqueeze(0) for i in range(n)]
    print(f"calibration: {n} samples of {args.sample} tokens; group {group}; act order {args.act_order}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    layers = model.model.layers

    # The inputs of layer 0 and the keyword arguments the decoder passes every layer.
    inputs, kwargs = [], {}

    class Catcher(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x, **kw):
            inputs.append(x)
            kwargs.update(kw)
            raise ValueError

    layers[0] = Catcher(layers[0])
    with torch.no_grad():
        for s in samples:
            try:
                model(s)
            except ValueError:
                pass
    layers[0] = layers[0].layer
    kwargs.pop("past_key_values", None)
    kwargs["use_cache"] = False

    results = {}
    start = time.time()

    def quantize_linears(module_names, run):
        """Hessians of the named Linears' inputs over `run()`, then GPTQ of each."""
        mods = {name: model.get_submodule(name) for name in module_names}
        H = {name: torch.zeros(m.in_features, m.in_features, dtype=torch.float64) for name, m in mods.items()}
        hooks = []
        for name, m in mods.items():
            def hook(mod, inp, out, name=name):
                x = inp[0].reshape(-1, inp[0].shape[-1]).double()
                H[name] += 2 * x.T @ x
            hooks.append(m.register_forward_hook(hook))
        run()
        for h in hooks:
            h.remove()
        for name, m in mods.items():
            codes, scales, biases = gptq(m.weight.data, H[name], group, args.act_order)
            results[name + ".weight"] = (pack_codes(codes), scales.half(), biases.half())
            w = (scales.repeat_interleave(group, 1).float() * codes.float()
                 + biases.repeat_interleave(group, 1).float())
            m.weight.data = w  # later layers see the quantized weights

    with torch.no_grad():
        for li, layer in enumerate(layers):
            names = [f"model.layers.{li}.{n}" for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)]
            names = [n for n in names if n + ".weight" in q4]
            quantize_linears(names, lambda: [layer(x, **kwargs) for x in inputs])
            inputs = [layer(x, **kwargs) for x in inputs]
            inputs = [x[0] if isinstance(x, tuple) else x for x in inputs]
            print(f"layer {li}: {len(names)} weights, {time.time() - start:.0f} s", flush=True)
        if "lm_head.weight" in q4:
            normed = [model.model.norm(x) for x in inputs]
            quantize_linears(["lm_head"], lambda: [model.lm_head(x) for x in normed])
            print(f"lm_head, {time.time() - start:.0f} s", flush=True)

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(args.pack, out)
    index = json.load(open(out / "model.safetensors.index.json"))
    shards = sorted(set(index["weight_map"].values()))
    done = set()
    for shard in shards:
        t = load_file(out / shard)
        changed = False
        for name, (codes, scales, biases) in results.items():
            if name in t:
                assert t[name].shape == codes.shape, (name, t[name].shape, codes.shape)
                t[name] = codes.contiguous()
                t[name + ".scales"] = scales.contiguous()
                t[name + ".biases"] = biases.contiguous()
                done.add(name)
                changed = True
        if changed:
            save_file(t, out / shard, metadata={"format": "pt"})
    missing = set(results) - done
    assert not missing, missing
    m = json.load(open(out / "xpu_pack.json"))
    m["quant"]["method"] = "gptq-reference" + ("-act-order" if args.act_order else "")
    json.dump(m, open(out / "xpu_pack.json", "w"), indent=1)
    print(f"wrote {out}: {len(results)} weights by GPTQ in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
