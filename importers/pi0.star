# How a release of Pi0 is read onto the program `models/pi0.poem` makes:
# LeRobot's safetensors, the PaliGemma backbone and the Gemma action expert
# under `paligemma_with_expert.`, the policy's projections beside. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_tensor", "read_weight")

def pick(m, f):
    return getattr(m, f) if m != None else None

def read_tower(b, t):
    """The tower `t` (None where the part is cut), from PaliGemma's
    `vision_tower.vision_model.` and its projector."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    weight = lambda w, name: read_weight(b, w, name, part = "vision")
    vp = lambda leaf: "paligemma_with_expert.paligemma.model.vision_tower.vision_model." + leaf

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
    biased(pick(t, "mm_proj"), "paligemma_with_expert.paligemma.model.multi_modal_projector.linear")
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
    """LeRobot's release: `paligemma_with_expert.*` and the policy's
    projections beside. Its `lm_head` is the table, tied; where the table
    itself is left out of the safetensors, the head holds it. The expert's
    `lm_head`, an artifact of Gemma's instantiation, is not read."""
    def biased(m, stem):
        read_weight(b, m.w, stem + ".weight")
        b.read(m.bias, stem + ".bias")

    table = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    head = "paligemma_with_expert.paligemma.lm_head.weight"
    read_expr(b, s.embed, [table, head], lambda: src(table if has(table) else head))
    biased(s.state_proj, "state_proj")
    biased(s.action_in_proj, "action_in_proj")
    biased(s.action_time_mlp_in, "action_time_mlp_in")
    biased(s.action_time_mlp_out, "action_time_mlp_out")
    biased(s.action_out_proj, "action_out_proj")

    v_pfx = "paligemma_with_expert.paligemma.model.language_model."
    e_pfx = "paligemma_with_expert.gemma_expert.model."
    b.read(s.vlm_norm.w, v_pfx + "norm.weight")
    b.read(s.exp_norm.w, e_pfx + "norm.weight")
    for l, layer in enumerate(s.layers):
        vn = lambda leaf: "{}layers.{}.{}".format(v_pfx, l, leaf)
        b.read(layer.vlm_attn_norm.w, vn("input_layernorm.weight"))
        read_weight(b, layer.vlm_q, vn("self_attn.q_proj.weight"))
        read_weight(b, layer.vlm_k, vn("self_attn.k_proj.weight"))
        read_weight(b, layer.vlm_v, vn("self_attn.v_proj.weight"))
        read_weight(b, layer.vlm_o, vn("self_attn.o_proj.weight"))
        b.read(layer.vlm_mlp_norm.w, vn("post_attention_layernorm.weight"))
        read_weight(b, layer.vlm_mlp.gate, vn("mlp.gate_proj.weight"))
        read_weight(b, layer.vlm_mlp.up, vn("mlp.up_proj.weight"))
        read_weight(b, layer.vlm_mlp.down, vn("mlp.down_proj.weight"))

        en = lambda leaf: "{}layers.{}.{}".format(e_pfx, l, leaf)
        b.read(layer.exp_attn_norm.w, en("input_layernorm.weight"))
        read_weight(b, layer.exp_q, en("self_attn.q_proj.weight"))
        read_weight(b, layer.exp_k, en("self_attn.k_proj.weight"))
        read_weight(b, layer.exp_v, en("self_attn.v_proj.weight"))
        read_weight(b, layer.exp_o, en("self_attn.o_proj.weight"))
        b.read(layer.exp_mlp_norm.w, en("post_attention_layernorm.weight"))
        read_weight(b, layer.exp_mlp.gate, en("mlp.gate_proj.weight"))
        read_weight(b, layer.exp_mlp.up, en("mlp.up_proj.weight"))
        read_weight(b, layer.exp_mlp.down, en("mlp.down_proj.weight"))
    read_tower(b, s.tower)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("action_in_proj.weight"),
            extra = read_hf,
        ),
    ]

