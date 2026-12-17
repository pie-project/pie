# How a release of the Mistral 3 family is read onto the program
# `models/mistral3.poem` makes: Hugging Face safetensors, multimodal
# (`language_model.model.`, the tower `vision_tower.` or mlx_lm's
# `vision_tower.vision_model.`, and `multi_modal_projector.`) or text-only
# (`model.`). Each weight is read under its canonical name, the path of its
# field in the model's state.

load("./lib/codec.star", "flattened", "plain_decoder", "read_expr", "read_weight")

def at(x, path):
    """The field at `path` below `x`, None where a step is None."""
    for part in path.split("."):
        if x == None:
            return None
        x = x[int(part)] if part.isdigit() else getattr(x, part)
    return x

def tower_prefix():
    """Where the tower's own tensors are: `vision_tower.`, or (mlx_lm's)
    `vision_tower.vision_model.`."""
    return "vision_tower.vision_model." if has("vision_tower.vision_model.patch_conv.weight") else "vision_tower."

def read_tower(b, t, depth):
    """The tower under `vision_tower.` (or mlx_lm's `vision_tower.vision_model.`)
    and `multi_modal_projector.`, read as the part `vision`; `t` None where
    the part is cut."""
    tensor = lambda path, name: read_weight(b, at(t, path), name, part = "vision")
    tower = tower_prefix()
    patch = tower + "patch_conv.weight"
    w = at(t, "patch_conv")

    def patch_rows():
        flat = flattened(patch, w.shape)
        if tower == "vision_tower.":
            return flat
        # mlx_lm stores the conv channels last: each pixel's three channels
        # together, where the model reads each channel's pixels together.
        per = w.shape[1] // 3
        return flat.gather(1, [j * 3 + ch for ch in range(3) for j in range(per)])

    read_expr(b, w, patch, patch_rows, part = "vision")
    tensor("ln_pre.w", tower + "ln_pre.weight")
    tensor("proj_norm.w", "multi_modal_projector.norm.weight")
    tensor("patch_merger", "multi_modal_projector.patch_merger.merging_layer.weight")
    tensor("linear_1", "multi_modal_projector.linear_1.weight")
    tensor("linear_2", "multi_modal_projector.linear_2.weight")
    for l in range(depth):
        n = lambda leaf: "{}transformer.layers.{}.{}".format(tower, l, leaf)
        p = lambda leaf: "blocks.{}.{}".format(l, leaf)
        for path, name in [
            ("attn_norm.w", "attention_norm.weight"),
            ("q", "attention.q_proj.weight"),
            ("k", "attention.k_proj.weight"),
            ("v", "attention.v_proj.weight"),
            ("o", "attention.o_proj.weight"),
            ("ffn_norm.w", "ffn_norm.weight"),
            ("mlp.gate", "feed_forward.gate_proj.weight"),
            ("mlp.up", "feed_forward.up_proj.weight"),
            ("mlp.down", "feed_forward.down_proj.weight"),
        ]:
            tensor(p(path), n(name))

def read_safetensors(b, s, trunk, head_name, tower = None):
    read_weight(b, s.embed, trunk + "embed_tokens.weight")
    read_weight(b, s.final_norm.w, trunk + "norm.weight")
    read_weight(b, s.head, head_name)
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(trunk, l, leaf)
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, w.attn.q, n("self_attn.q_proj.weight"))
        read_weight(b, w.attn.k, n("self_attn.k_proj.weight"))
        read_weight(b, w.attn.v, n("self_attn.v_proj.weight"))
        read_weight(b, w.attn.o, n("self_attn.o_proj.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_weight(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))
    if tower != None:
        read_tower(b, getattr(s, "tower", None), tower.depth)

def checkpoints(b, s, m):
    """The formats a Mistral 3 release is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    t = getattr(m.dims, "vision", None)
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("language_model.model.embed_tokens.weight") and has(tower_prefix() + "patch_conv.weight"),
            extra = lambda b, s: read_safetensors(b, s, "language_model.model.", "language_model.lm_head.weight", tower = t),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: plain_decoder(),
            extra = lambda b, s: read_safetensors(b, s, "model.", "lm_head.weight"),
        ),
    ]
