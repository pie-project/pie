# How a release of Qwen2.5-VL is read onto the program `models/qwen25_vl.poem`
# makes: Qwen's safetensors, the decoder under `model.` and the ViT under
# `visual.`. Each weight is read under its canonical name, the path of its
# field in the model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_tensor", "read_weight")

def read_tower(b, t):
    """The tower `t` (None where the part is cut) from `visual.`."""
    v = lambda leaf: "visual." + leaf
    weight = lambda w, leaf: read_weight(b, w, v(leaf), part = "vision")
    tensor = lambda w, leaf: read_tensor(b, w, v(leaf), part = "vision")
    pick = lambda m, f: getattr(m, f) if m != None else None
    patch = v("patch_embed.proj.weight")
    pe = pick(t, "patch_embed")
    read_expr(b, pe, patch, lambda: flattened(patch, pe.shape), part = "vision")

    def biased(p, stem):
        weight(pick(p, "w"), stem + ".weight")
        tensor(pick(p, "bias"), stem + ".bias")

    for i, blk in enumerate(t.blocks if t != None else []):
        n = lambda leaf: "blocks.{}.{}".format(i, leaf)
        tensor(blk.norm1.w, n("norm1.weight"))
        biased(blk.qkv, n("attn.qkv"))
        biased(blk.proj, n("attn.proj"))
        tensor(blk.norm2.w, n("norm2.weight"))
        biased(blk.mlp.gate, n("mlp.gate_proj"))
        biased(blk.mlp.up, n("mlp.up_proj"))
        biased(blk.mlp.down, n("mlp.down_proj"))
    mg = pick(t, "merger")
    tensor(pick(pick(mg, "ln_q"), "w"), "merger.ln_q.weight")
    biased(pick(mg, "fc1"), "merger.mlp.0")
    biased(pick(mg, "fc2"), "merger.mlp.2")

def read_hf(b, s):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    b.read(s.final_norm.w, "model.norm.weight")
    if s.head != None:
        read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        b.read(w.attn_norm.w, n("input_layernorm.weight"))
        b.read(w.mlp_norm.w, n("post_attention_layernorm.weight"))
        for p, stem in [(w.attn.q_proj, "q_proj"), (w.attn.k_proj, "k_proj"), (w.attn.v_proj, "v_proj")]:
            read_weight(b, p.w, n("self_attn.{}.weight".format(stem)))
            b.read(p.bias, n("self_attn.{}.bias".format(stem)))
        read_weight(b, w.attn.o_proj, n("self_attn.o_proj.weight"))
        read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_weight(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))
    read_tower(b, s.tower)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.layers.0.self_attn.q_proj.bias") and has("visual.blocks.0.mlp.gate_proj.weight"),
            extra = read_hf,
        ),
    ]
