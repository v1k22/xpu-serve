#!/usr/bin/env python3
"""Reference outputs for text models from Hugging Face transformers (test-only).

    python -I tests/parity/model/hf_reference.py --model-dir <hf dir> [--out tests/fixtures/generated/<model_type>]
        [--gen 32]

Runs the checkpoint in float32 on the CPU with eager attention (with the checkpoint's own modeling code when its
config names one: auto_map) and writes, per prompt:
  * the prompt token ids,
  * the full-vocabulary logits of the last prompt position (float32, <name>.last_logits.bin),
  * the top-5 token ids at every prompt position,
  * the greedy continuation (--gen tokens, stop tokens included if hit; plain argmax, whatever repetition penalty the
    checkpoint's generation config asks for),
  * with an MTP head (Qwen3.5 mtp.*, wired as vLLM's Qwen3.5 MTP; Qwen4's as llama.cpp's qwen4exp graph_mtp): its
    logits after the prompt's pairs and the first greedy token (<name>.mtp_logits.bin) and the 3 drafts it chains from
    there;
  * with --assistant <dir> (a Gemma 4 assistant checkpoint): the same for the assistant, as transformers'
    SinglePositionMultiTokenCandidateGenerator drafts after the prompt.

One deliberate deviation from a plain float32 load, for Gemma 4 only: the main embedding scale sqrt(hidden_size) is
rounded to bfloat16, as the checkpoint's own dtype does in transformers (and in the original JAX code). Without it a
float32 load would use 39.19 instead of 39.25 for E2B and every comparison would carry that 0.15% error.
"""

import argparse
import json
import math
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

CHAT_PROMPTS = {
    "chat_short": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
    "chat_system": [
        {"role": "system", "content": "You are a terse assistant who answers in exactly one sentence."},
        {"role": "user", "content": "Explain what a KV cache is in a transformer."},
    ],
    "chat_code": [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}],
    "chat_hindi": [{"role": "user", "content": "नमस्ते! भारत की राजधानी क्या है?"}],
}

# Longer than the 512-token sliding window, so sliding layers must mask and shared layers must reuse KV correctly.
LONG_TEXT = " ".join(
    f"Paragraph {i}: the engine reads weights, writes keys and values, and attends over a window of recent tokens."
    for i in range(70)
)


def build_qwen4_prompts(tok):
    """Qwen4: the prompts through the reference chat encoding (the checkpoint's tokenization_qwen4.py, which needs
    tiktoken): protocol tokens as ids, message text without special tokens; thinking at its default effort (high).
    One raw case carries an <|endoftext|> in the middle, where the n-gram embedding starts a new segment."""
    def flat(ids):  # the reference returns a batch of one
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return [int(i) for i in (ids[0] if ids and isinstance(ids[0], list) else ids)]

    def chat(messages):
        return flat(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            return_dict=True)["input_ids"])

    def raw(text):
        return flat(tok(text, add_special_tokens=False)["input_ids"])

    prompts = {name: chat(messages) for name, messages in CHAT_PROMPTS.items()}
    long_text = LONG_TEXT + "\n\nSummarize the text above in one sentence."
    prompts["chat_long"] = chat([{"role": "user", "content": long_text}])
    # Past the sparse attention's budget (2,048 tokens), so queries drop groups: run the model with a larger context.
    sparse_text = " ".join(f"Note {i}: entry {i * 7 % 50} links to entry {i * 11 % 50}." for i in range(185))
    prompts["chat_sparse"] = chat([{"role": "user", "content": sparse_text + "\n\nWhich entry does note 17 link to?"}])
    prompts["raw_text"] = raw("The theory of relativity")
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    prompts["raw_segments"] = raw("A first document ends here.") + [eos] + raw(" A second one starts and runs on")
    return prompts


def build_prompts(tok):
    prompts = {}
    for name, messages in CHAT_PROMPTS.items():
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts[name] = tok(text, add_special_tokens=False)["input_ids"]
    long_messages = [{"role": "user", "content": LONG_TEXT + "\n\nSummarize the text above in one sentence."}]
    text = tok.apply_chat_template(long_messages, tokenize=False, add_generation_prompt=True)
    prompts["chat_long"] = tok(text, add_special_tokens=False)["input_ids"]
    prompts["raw_text"] = tok((tok.bos_token or "") + "The theory of relativity", add_special_tokens=False)["input_ids"]
    return prompts


def read_mtp_weights(model_dir):
    """The checkpoint's mtp.* tensors in float32, without the prefix."""
    from safetensors import safe_open

    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    sd = {}
    for file in files:
        with safe_open(os.path.join(model_dir, file), "pt") as f:
            for name in f.keys():
                if name.startswith("mtp."):
                    sd[name[len("mtp."):]] = f.get_tensor(name).float()
    return sd


def load_mtp(model, model_dir):
    """The checkpoint's MTP head as (target, forward): target(ids) gives the rows the head reads of the target for a
    prompt [T, width]; forward(next tokens [T], those rows, positions [T] or [3, T] on three axes, and optionally the
    tokens' input rows [T, H] in place of their embeddings: an image's) gives (the head's rows a chained draft reads
    [T, width], last-row logits). Qwen3.5: vLLM's Qwen3.5 MTP, built from the target's own layer classes; Qwen4:
    load_qwen4_mtp. None when the checkpoint has no head."""
    import torch.nn as nn

    sd = read_mtp_weights(model_dir)
    if not sd:
        return None
    if model.config.model_type.startswith("qwen4"):
        return load_qwen4_mtp(model, sd)
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    cfg = model.config.text_config if hasattr(model.config, "text_config") else model.config
    hidden = cfg.hidden_size
    norm_cls = type(lm.norm)
    head = nn.ModuleDict({
        "layers": nn.ModuleList([type(lm.layers[0])(cfg, cfg.layer_types.index("full_attention"))]),
        "fc": nn.Linear(2 * hidden, hidden, bias=False),
        "pre_fc_norm_embedding": norm_cls(hidden, eps=cfg.rms_norm_eps),
        "pre_fc_norm_hidden": norm_cls(hidden, eps=cfg.rms_norm_eps),
        "norm": norm_cls(hidden, eps=cfg.rms_norm_eps),
    }).float().eval()
    head.load_state_dict(sd, strict=True)

    def forward(tokens, hidden_rows, positions, embeds=None):
        rows = lm.embed_tokens(tokens) if embeds is None else embeds
        x = torch.cat([head["pre_fc_norm_embedding"](rows[None]), head["pre_fc_norm_hidden"](hidden_rows[None])],
                      dim=-1)
        x = head["fc"](x)
        t = tokens.shape[0]
        mask = torch.full((t, t), float("-inf")).triu(1)[None, None]  # causal (eager attention takes no default)
        axes = positions.view(1, 1, -1).expand(3, 1, -1) if positions.dim() == 1 else positions.view(3, 1, -1)
        pe = lm.rotary_emb(x, axes)
        x = head["layers"][0](x, position_embeddings=pe, attention_mask=mask, position_ids=axes[0])
        out = head["norm"](x)[0]
        return out, model.lm_head(out[-1:]).float()[0]

    def target(ids):  # the state after the final norm
        return lm(input_ids=torch.tensor([ids])).last_hidden_state[0]

    return target, forward


def load_qwen4_mtp(model, sd):
    """Qwen4's MTP head (transformers has none), op for op as llama.cpp's qwen4exp graph_mtp computes it (with #33778:
    the hidden norm over the whole row, as vLLM's and SGLang's heads), on transformers' Qwen4 classes. It reads the
    target's last-layer streams h (t_h_nextn: [T, streams * hidden], before the final mix). hn = rmsnorm(h) (1 + hnorm)
    over the whole row, then per stream s: x_s = fc_embedding(rmsnorm(e) (1 + enorm)) + fc_hidden(hn_s), which is
    eh_proj over [e_norm; hn_s]; then the layer mtp.layers.0 inside those streams (Qwen4MoeTextDecoderLayer: the gated
    residual's two branches, sparse attention with its indexer, the experts), whose streams a chained draft reads as
    its h; then the head's own final mix (mtp.hyper_connection_mixer, a gated residual without the write) into
    lm_head. The layer runs over every pair of the sequence at once with transformers' compression mask, as the
    target's layers do."""
    import copy
    import torch.nn as nn
    from transformers.masking_utils import create_compression_mask
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    cfg = model.config.get_text_config()
    layer = copy.deepcopy(cfg)  # the head's layer: sparse attention (mtp.layer_types), no n-gram embedding
    layer.num_hidden_layers, layer.layer_types, layer.ple_layer_ids = 1, ["indexed_attention"], []
    hidden, streams = cfg.hidden_size, cfg.hc_count
    head = nn.ModuleDict({
        "layers": nn.ModuleList([q4.Qwen4MoeTextDecoderLayer(layer, 0)]),
        "fc_embedding": nn.Linear(hidden, hidden, bias=False),
        "fc_hidden": nn.Linear(hidden, hidden, bias=False),
        "pre_fc_norm_embedding": q4.Qwen4MoeTextRMSNorm(hidden, eps=cfg.rms_norm_eps),
        "pre_fc_norm_hidden": q4.Qwen4MoeTextRMSNorm(streams * hidden, eps=cfg.rms_norm_eps),
        "hyper_connection_mixer": q4.Qwen4MoeTextGatedResidual(layer, use_combine=False),
    }).float().eval()
    head.load_state_dict(sd, strict=True)

    captured = {}
    lm.hyper_connection_mixer.register_forward_pre_hook(lambda module, args: captured.update(streams=args[0]))

    def target(ids):  # t_h_nextn: the streams the final mix reads
        lm(input_ids=torch.tensor([ids]))
        return captured["streams"][0]

    def forward(tokens, hidden_rows, positions, embeds=None):
        t = tokens.shape[0]
        rows = lm.embed_tokens(tokens) if embeds is None else embeds
        e = head["fc_embedding"](head["pre_fc_norm_embedding"](rows))
        h = head["fc_hidden"](head["pre_fc_norm_hidden"](hidden_rows).view(t, streams, hidden))
        x = (e[:, None, :] + h).reshape(1, t, streams * hidden)
        axes = positions.view(1, 1, -1).expand(3, 1, -1) if positions.dim() == 1 else positions.view(3, 1, -1)
        pe = lm.rotary_emb(x, axes)
        mask = create_compression_mask(config=layer, inputs_embeds=x, attention_mask=None, cache=None)
        x = head["layers"][0](x, position_embeddings=pe, attention_mask=mask)
        mixed = head["hyper_connection_mixer"](x)[0]
        return x[0], model.lm_head(mixed[-1:]).float()[0]

    return target, forward


def mtp_case(target, mtp, ids, first, k=3):
    """The head over the prompt's pairs (h_i, token i + 1) with the first greedy token, then k chained drafts."""
    with torch.no_grad():
        hidden = target(ids)
        tokens = torch.tensor(ids[1:] + [first])
        positions = torch.arange(len(ids))
        drafts, logits0 = [], None
        for s in range(k):
            out, logits = mtp(tokens, hidden, positions)
            logits0 = logits if logits0 is None else logits0
            drafts.append(int(logits.argmax()))
            tokens = torch.cat([tokens, torch.tensor([drafts[-1]])])
            hidden = torch.cat([hidden, out[-1:]])
            positions = torch.cat([positions, torch.tensor([len(ids) + s])])
    return logits0.numpy().astype(np.float32), drafts


def patch_assistant_configs():
    """transformers 5.23's Gemma 4 text configs (gemma4_text, gemma4_unified_text) run no assistant: kv_sharing_modes
    refuses a model whose every layer reads the KV a target stored, which is an assistant's layout, and a target
    without shared layers (26B-A4B, 31B, 12B) stores none, though the config means its last layer of each kind to
    ("assistant models read them from the shared_kv_states returned by the target"). Patched: an assistant's layers
    all reuse, and such a target's last layer of each kind stores (what the engine's assistant reads). Call it before
    loading the target."""
    from transformers.models.gemma4 import configuration_gemma4
    from transformers.models.gemma4_unified import configuration_gemma4_unified

    for cls in (configuration_gemma4.Gemma4TextConfig, configuration_gemma4_unified.Gemma4UnifiedTextConfig):
        if getattr(cls, "_all_shared_patched", False):
            continue
        original = cls.kv_sharing_modes

        def modes(self, original=original):
            n = self.num_hidden_layers
            if self.num_kv_shared_layers == n:
                return ["reuse"] * n
            out = list(original.fget(self))
            if self.num_kv_shared_layers == 0:
                for kind in set(self.layer_types):
                    out[max(i for i, t in enumerate(self.layer_types) if t == kind)] = "store"
            return out

        cls.kv_sharing_modes = property(modes)
        cls._all_shared_patched = True


def load_assistant(path):
    """A Gemma 4 assistant checkpoint in float32 (patch_assistant_configs)."""
    patch_assistant_configs()
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager").eval()


def assistant_case(model, assistant, ids, first, k=3, inputs=None):
    """The assistant's first drafting round after the prompt: (the token after the prompt, the target's last hidden
    state) at the position of that token, reading the target's KV, k drafts chained on its own projected state.
    `inputs`: the target's own inputs for the prompt (an image's pixels with its ids), instead of the ids alone."""
    with torch.no_grad():
        inputs = inputs if inputs is not None else {"input_ids": torch.tensor([ids])}
        out = model(**inputs, output_hidden_states=True, return_shared_kv_states=True)
        hidden = out.hidden_states[-1][:, -1:]
        kv = out.shared_kv_states
        token = torch.tensor([[first]])
        position = torch.tensor([[len(ids)]])
        drafts, logits0 = [], None
        for _ in range(k):
            embeds = torch.cat([model.get_input_embeddings()(token), hidden], dim=-1)
            a = assistant(inputs_embeds=embeds, position_ids=position, shared_kv_states=kv, use_cache=False)
            logits = a.logits[0, -1].float()
            logits0 = logits if logits0 is None else logits0
            token = logits.argmax().view(1, 1)
            drafts.append(int(token))
            hidden = a.last_hidden_state
    return logits0.numpy().astype(np.float32), drafts


def bf16(x):
    return torch.tensor(x, dtype=torch.float32).to(torch.bfloat16).to(torch.float32).item()



def suppressed(model, logits):
    """The logits as the model gives them to sampling: generation_config's suppress_tokens at -inf (transformers'
    generate and vLLM's Gemma 4 rule them out; the engine does it in the graph)."""
    ids = getattr(model.generation_config, "suppress_tokens", None)
    if ids:
        logits[..., ids] = float("-inf")
    return logits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", help="default: tests/fixtures/generated/<model_type>")
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--assistant", help="a Gemma 4 assistant checkpoint to draft with")
    ap.add_argument("--only", help="these cases alone, comma-separated (e.g. chat_sparse)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    with open(os.path.join(args.model_dir, "config.json")) as f:
        config = json.load(f)
    model_type = config["model_type"]
    args.out = args.out or os.path.join("tests", "fixtures", "generated", model_type)
    os.makedirs(args.out, exist_ok=True)

    qwen4 = model_type.startswith("qwen4")  # its reference tokenizer is the checkpoint's code
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=qwen4)
    if args.assistant:
        patch_assistant_configs()  # before the target, whose layers read it
    auto = AutoModelForImageTextToText if "vision_config" in config else AutoModelForCausalLM  # text-only: tiny models
    model = auto.from_pretrained(args.model_dir, dtype=torch.float32, attn_implementation="eager",
                                 trust_remote_code="auto_map" in config)
    model.eval()
    if model_type.startswith("gemma4"):
        lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
        lm.embed_tokens.embed_scale.fill_(bf16(math.sqrt(model.config.get_text_config().hidden_size)))
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]

    mtp = load_mtp(model, args.model_dir)
    assistant = None
    if args.assistant:
        assistant = load_assistant(args.assistant)
    manifest = {"model_dir": os.path.abspath(args.model_dir), "model_type": model_type, "dtype": "float32", "cases": []}
    for name, ids in (build_qwen4_prompts(tok) if qwen4 else build_prompts(tok)).items():
        if args.only and name not in args.only.split(","):
            continue
        input_ids = torch.tensor([ids])
        with torch.no_grad():
            logits = suppressed(model, model(input_ids=input_ids).logits[0].float())
            out = model.generate(input_ids=input_ids, max_new_tokens=args.gen, do_sample=False, eos_token_id=eos,
                                 repetition_penalty=1.0)
        greedy = out[0, len(ids):].tolist()
        last = logits[-1].numpy().astype(np.float32)
        last.tofile(os.path.join(args.out, f"{name}.last_logits.bin"))
        top5 = torch.topk(logits, 5, dim=-1).indices.tolist()
        manifest["cases"].append({
            "name": name,
            "input_ids": ids,
            "last_logits": f"{name}.last_logits.bin",
            "top5": top5,
            "greedy": greedy,
            "greedy_text": tok.decode(greedy),
        })
        if mtp is not None:
            mtp_logits, drafts = mtp_case(*mtp, ids, greedy[0])
            mtp_logits.tofile(os.path.join(args.out, f"{name}.mtp_logits.bin"))
            manifest["cases"][-1].update({"mtp_logits": f"{name}.mtp_logits.bin", "mtp_drafts": drafts})
        if assistant is not None:
            draft_logits, drafts = assistant_case(model, assistant, ids, greedy[0])
            draft_logits.tofile(os.path.join(args.out, f"{name}.mtp_logits.bin"))
            manifest["cases"][-1].update({"mtp_logits": f"{name}.mtp_logits.bin", "mtp_drafts": drafts})
        print(f"{name}: {len(ids)} prompt tokens -> {tok.decode(greedy)!r}", flush=True)

    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
