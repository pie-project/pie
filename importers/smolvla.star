# How a release of SmolVLA is read onto the program `models/smolvla.poem`
# makes: LeRobot's safetensors, the SmolVLM2 backbone and the action expert
# under `model.vlm_with_expert.`, the policy's projections beside. Each weight
# is read under its canonical name, the path of its field in the model's
# state.

load("./lib/codec.star", "flattened", "read_expr", "read_tensor", "read_weight")

def pick(m, f):
    return getattr(m, f) if m != None else None

def read_tower(b, t):
    """The tower `t` (None where the part is cut), from SmolVLM2's
    `vision_model.` and its connector."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    weight = lambda w, name: read_weight(b, w, name, part = "vision")
    vp = lambda leaf: "model.vlm_with_expert.vlm.model.vision_model." + leaf

    def ln(m, stem):
        tensor(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def biased(m, stem):
        weight(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    patch = pick(pick(t, "patch_embed"), "w")
    pkey = vp("embeddings.patch_embedding.weight")
    read_expr(b, patch, pkey, lambda: flattened(pkey, patch.shape), part = "vision")
    tensor(pick(pick(t, "patch_embed"), "bias"), vp("embeddings.patch_embedding.bias"))
    tensor(pick(t, "pos_embed"), vp("embeddings.position_embedding.weight"))
    ln(pick(t, "post_norm"), vp("post_layernorm"))
    weight(pick(t, "modality_proj"), "model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight")
    for l, blk in enumerate(t.blocks if t != None else []):
        bn = lambda leaf: vp("encoder.layers.{}.{}".format(l, leaf))
        ln(blk.norm1, bn("layer_norm1"))
        biased(blk.q_proj, bn("self_attn.q_proj"))
        biased(blk.k_proj, bn("self_attn.k_proj"))
        biased(blk.v_proj, bn("self_attn.v_proj"))
        biased(blk.out_proj, bn("self_attn.out_proj"))
        ln(blk.norm2, bn("layer_norm2"))
        biased(blk.fc1, bn("mlp.fc1"))
        biased(blk.fc2, bn("mlp.fc2"))

def read_hf(b, s):
    def biased(m, stem):
        read_weight(b, m.w, stem + ".weight")
        b.read(m.bias, stem + ".bias")

    v = s.vlm
    v_pfx = "model.vlm_with_expert.vlm.model.text_model."
    read_weight(b, v.embed, v_pfx + "embed_tokens.weight")
    read_weight(b, v.lm_head, "model.vlm_with_expert.vlm.lm_head.weight")
    biased(v.state_proj, "model.state_proj")
    b.read(v.norm.w, v_pfx + "norm.weight")
    for l, layer in enumerate(v.layers):
        n = lambda leaf: "{}layers.{}.{}".format(v_pfx, l, leaf)
        b.read(layer.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, layer.attn.q, n("self_attn.q_proj.weight"))
        read_weight(b, layer.attn.k, n("self_attn.k_proj.weight"))
        read_weight(b, layer.attn.v, n("self_attn.v_proj.weight"))
        read_weight(b, layer.attn.o, n("self_attn.o_proj.weight"))
        b.read(layer.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, layer.mlp.gate, n("mlp.gate_proj.weight"))
        read_weight(b, layer.mlp.up, n("mlp.up_proj.weight"))
        read_weight(b, layer.mlp.down, n("mlp.down_proj.weight"))
    read_tower(b, v.tower)

    e = s.expert
    e_pfx = "model.vlm_with_expert.lm_expert."
    biased(e.action_in_proj, "model.action_in_proj")
    biased(e.action_time_mlp_in, "model.action_time_mlp_in")
    biased(e.action_time_mlp_out, "model.action_time_mlp_out")
    biased(e.action_out_proj, "model.action_out_proj")
    b.read(e.norm.w, e_pfx + "norm.weight")
    for l, layer in enumerate(e.layers):
        en = lambda leaf: "{}layers.{}.{}".format(e_pfx, l, leaf)
        b.read(layer.attn_norm.w, en("input_layernorm.weight"))
        read_weight(b, layer.q, en("self_attn.q_proj.weight"))
        read_weight(b, layer.k, en("self_attn.k_proj.weight"))
        read_weight(b, layer.v, en("self_attn.v_proj.weight"))
        read_weight(b, layer.o, en("self_attn.o_proj.weight"))
        b.read(layer.mlp_norm.w, en("post_attention_layernorm.weight"))
        read_weight(b, layer.mlp.gate, en("mlp.gate_proj.weight"))
        read_weight(b, layer.mlp.up, en("mlp.up_proj.weight"))
        read_weight(b, layer.mlp.down, en("mlp.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.action_in_proj.weight"),
            extra = read_hf,
        ),
    ]
