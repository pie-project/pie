# How a release of PaddleOCR-VL is read onto the program
# `models/paddleocr_vl.poem` makes: its safetensors, the ERNIE decoder under
# `model.`, the SigLIP tower under `visual.` and its projector under `mlp_AR.`.
# Each weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_tensor", "read_weight")

def read_tower(b, t):
    """The tower `t` (None where the part is cut): the SigLIP encoder under
    `visual.vision_model.`, the projector under `mlp_AR.`."""
    pick = lambda m, f: getattr(m, f) if m != None else None
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    weight = lambda w, name: read_weight(b, w, name, part = "vision")
    p = lambda leaf: "visual.vision_model." + leaf

    def biased(m, stem):
        weight(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def ln(m, stem):
        tensor(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    patch = p("embeddings.patch_embedding.weight")
    pe = pick(pick(t, "patch_embed"), "w")
    read_expr(b, pe, patch, lambda: flattened(patch, pe.shape), part = "vision")
    tensor(pick(pick(t, "patch_embed"), "bias"), p("embeddings.patch_embedding.bias"))
    tensor(pick(t, "pos_embed"), p("embeddings.position_embedding.weight"))
    for i, blk in enumerate(t.blocks if t != None else []):
        bn = lambda leaf: p("encoder.layers.{}.{}".format(i, leaf))
        ln(blk.norm1, bn("layer_norm1"))
        biased(blk.q_proj, bn("self_attn.q_proj"))
        biased(blk.k_proj, bn("self_attn.k_proj"))
        biased(blk.v_proj, bn("self_attn.v_proj"))
        biased(blk.out_proj, bn("self_attn.out_proj"))
        ln(blk.norm2, bn("layer_norm2"))
        biased(blk.fc1, bn("mlp.fc1"))
        biased(blk.fc2, bn("mlp.fc2"))
    ln(pick(t, "post_norm"), p("post_layernorm"))
    ln(pick(t, "pre_norm"), "mlp_AR.pre_norm")
    biased(pick(t, "linear_1"), "mlp_AR.linear_1")
    biased(pick(t, "linear_2"), "mlp_AR.linear_2")

def read_hf(b, s):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    b.read(s.final_norm.w, "model.norm.weight")
    read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        b.read(w.attn_norm.w, n("input_layernorm.weight"))
        b.read(w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.attn.q_proj, n("self_attn.q_proj.weight"))
        read_weight(b, w.attn.k_proj, n("self_attn.k_proj.weight"))
        read_weight(b, w.attn.v_proj, n("self_attn.v_proj.weight"))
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
            recognizes = lambda ckpt: has("model.embed_tokens.weight") and has("visual.vision_model.embeddings.patch_embedding.weight"),
            extra = read_hf,
        ),
    ]
