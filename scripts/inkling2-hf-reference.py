"""Gate A reference for Inkling-2-Mini (`models/inkling_2.poem`): transformers'
`Inkling2LoopForCausalLM` logits, read straight from the release's
safetensors with transformers' conversions applied by hand (its NVFP4/MXFP8
experts dequantized by `Inkling2LoopDequantizeExperts`), for the whole model
(`--layers 24 --experts 128`, ~55 GB in bf16) or the catalog's miniature
`inkling2-mini-l12-e16` (the defaults).

usage: inkling2-hf-reference.py <ckpt dir> <out.npz> [--layers N --experts E] [--dtype bfloat16]
       IDS='[[1,2,3],[4,5]]' ... to give prompts as token ids.
Writes, per prompt `i`, `ids{i}` and the f32 logits at every position `logits{i}`.
Compare with `inkling2-gate-a.py`.
"""
import argparse
import json
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.core_model_loading import Inkling2LoopDequantizeExperts
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Water boils at a temperature of 100 degrees Celsius at sea level, but at higher altitudes",
    "<|message_user|><|content_text|>What is 17 times 23?<|end_message|><|message_model|><|content_text|>",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)

    cfg = json.load(open(f"{args.ckpt}/config.json"))["text_config"]
    L, E = args.layers, args.experts
    loop = dict(cfg["loop_config"])
    loop["core_end"] = min(loop["core_end"], L)
    cfg.update(num_hidden_layers=L, n_routed_experts=E, loop_config=loop)
    cfg["local_layer_ids"] = [i for i in cfg["local_layer_ids"] if i < L]
    config = Inkling2LoopTextConfig(**cfg)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    # Built under the run's dtype, so the params HF keeps f32 (queries,
    # gates, router, convs) stay f32 as a real load keeps them.
    torch.set_default_dtype(dtype)
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(config)

    f = safe_open(f"{args.ckpt}/model-00001-of-00001.safetensors", "pt")
    g = lambda k: f.get_tensor("model.llm." + k)
    sd = {}
    sd["lm_head.weight"] = g("unembed.weight")[: config.unpadded_vocab_size]
    sd["model.embed_tokens.weight"] = g("embed.weight")
    sd["model.embed_tokens.embed_norm.weight"] = g("embed_norm.weight")
    sd["model.norm.weight"] = g("norm.weight")
    sd["model.final_input.query"] = g("attn_res.output_query")
    ls, le = config.loop_layer_index_start, config.loop_layer_index_end
    nloop = le - ls
    q = g("middle_cycle_cross_pass_queries")[: 2 * nloop].unflatten(0, (-1, 2))
    kv = g("middle_cycle_cross_pass_kv_queries")[: 2 * nloop].unflatten(0, (-1, 2))
    sd["model.message_input.query"] = torch.cat([q[:, :1], kv, q[:, 1:]], dim=1)
    deq = Inkling2LoopDequantizeExperts()
    for l in range(L):
        p = f"model.layers.{l}."
        n = lambda leaf: g(f"layers.{l}.{leaf}")
        full = config.layer_types[l] != "hybrid_sliding"
        is_loop = ls <= l < le
        if l > 0:
            sd[p + "attention_input.query"] = g(f"attn_res.attn_queries.{l - 1}")
        sd[p + "mlp_input.query"] = g(f"attn_res.mlp_queries.{l}")
        a = p + "self_attn."
        sd[a + "q_proj.linear.weight"] = n("attn.wq_du.weight")
        sd[a + "q_proj.norm.scale"] = n("attn.q_l2_clip.scale")
        sd[a + "k_proj.linear.weight"] = n("attn.wk_dv.weight")
        sd[a + "v_proj.linear.weight"] = n("attn.wv_dv.weight")
        for kvn in ["k", "v"]:
            if full:
                sd[a + f"{kvn}_proj.sconv.static_weight"] = n(f"attn.{kvn}_sconv.static_w")
                sd[a + f"{kvn}_proj.sconv.weight_proj.weight"] = n(f"attn.{kvn}_sconv.weight_proj")
            else:
                sd[a + f"{kvn}_proj.sconv.conv1d.weight"] = n(f"attn.{kvn}_sconv.weight")
        sd[a + "relative_position_bias.linear.weight"] = n("attn.wr_du.weight")
        sd[a + "relative_position_bias.norm.scale"] = n("attn.rel_l2_clip.scale")
        sd[a + "relative_position_bias.proj"] = n("attn.rel_logits_proj.proj")
        sd[a + "o_proj.linear.weight"] = n("attn.wo_ud.weight")
        sd[a + "o_proj.gate_proj.weight"] = n("attn.gate_attn.weight")
        sd[a + "sink_proj.weight"] = n("attn.attn_sink_proj.weight")
        sd[p + "post_attention_convolution.conv1d.weight"] = n("attn_sconv.weight")
        sd[p + "post_mlp_convolution.conv1d.weight"] = n("mlp_sconv.weight")
        sd[p + "post_attention_layernorm.weight"] = n("mlp_norm.weight")
        if full:
            for x in "qkv":
                sd[p + f"{x}_input_layernorm.weight"] = n(f"{x}_input_norm.weight")
        else:
            sd[p + "input_layernorm.weight"] = n("attn_norm.weight")
        if is_loop:
            for src, dst in [("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")]:
                sd[p + f"{dst}_message_gate.down_proj.weight"] = n(f"controllers.{src}.down_weight")
                sd[p + f"{dst}_message_gate.forget_gate_proj.weight"] = n(f"controllers.{src}.forget_weight")
                sd[p + f"{dst}_message_gate.message_gate_proj.weight"] = n(f"controllers.{src}.gain_weight")
        sd[p + "mlp.gate.weight"] = n("mlp.gate.weight")[:E]
        sd[p + "mlp.gate.e_score_correction_bias"] = n("mlp.gate.bias")[:E]
        for stem, dst in [("w13", "gate_up_proj"), ("w2", "down_proj")]:
            base = f"layers.{l}.mlp.experts.{stem}_weight"
            pats = [base, base + "_scale", base + "_amax", base + "_outer_scale_denominator"]
            ins = {}
            for k in pats:
                try:
                    t = g(k)
                except Exception:
                    continue
                ins[k] = t[:E] if t.dim() >= 1 and t.shape[0] == 128 else t
            w = deq.convert(ins, pats, [dst])[dst]
            if stem == "w13":
                s = list(w.shape)
                w = w.reshape(s[0], s[1] // 2, 2, s[2]).transpose(1, 2).reshape(s)
            sd[p + "mlp.experts." + dst] = w

    want = {k: v.dtype for k, v in model.state_dict().items()}
    sd = {k: v.to(torch.float32 if want[k] == torch.float32 else dtype) for k, v in sd.items()}
    missing = model.load_state_dict(sd, strict=False, assign=True)
    print("missing", missing.missing_keys, "unexpected", missing.unexpected_keys, file=sys.stderr)
    assert not missing.missing_keys and not missing.unexpected_keys
    # Buffers the meta init left empty.
    for name, buf in model.named_buffers():
        if buf.is_meta:
            raise SystemExit(f"meta buffer {name}")
    model.eval()

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    out = {}
    with torch.no_grad():
        import os
        custom = json.loads(os.environ["IDS"]) if os.environ.get("IDS") else None
        for i, text in enumerate(custom or PROMPTS):
            ids = text if custom else tok(text, add_special_tokens=False)["input_ids"]
            x = torch.tensor([ids])
            logits = model(input_ids=x, use_cache=False).logits[0].float().numpy()
            out[f"ids{i}"] = np.array(ids, dtype=np.int64)
            out[f"logits{i}"] = logits
            top = logits[-1].argmax()
            print(i, len(ids), "last top1", top, repr(tok.decode([int(top)])), file=sys.stderr)
    np.savez(args.out, **out)


if __name__ == "__main__":
    main()
