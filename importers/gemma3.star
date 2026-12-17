# How a release of the Gemma 3 family is read onto the program
# `models/gemma3.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_tensor")

# A Gemma 3 checkpoint: Hugging Face safetensors under
# `model.` (1B, text only) or `language_model.model.` beside
# `vision_tower.vision_model.` and `multi_modal_projector.` (4B, 12B, 27B).

def read_tower(b, t):
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    v = lambda leaf: "vision_tower.vision_model." + leaf
    patch = v("embeddings.patch_embedding.weight")
    read_expr(b, t.patch_embed.w if t != None else None, patch, lambda: flattened(patch, t.patch_embed.w.shape), part = "vision")
    tensor(t.patch_embed.bias if t != None else None, v("embeddings.patch_embedding.bias"))
    tensor(t.pos_embed if t != None else None, v("embeddings.position_embedding.weight"))
    tensor(t.post_norm.w if t != None else None, v("post_layernorm.weight"))
    tensor(t.post_norm.bias if t != None else None, v("post_layernorm.bias"))
    tensor(t.mm_soft_emb_norm.w if t != None else None, "multi_modal_projector.mm_soft_emb_norm.weight")
    mm = "multi_modal_projector.mm_input_projection_weight"
    read_expr(
        b,
        t.mm_proj if t != None else None,
        mm,
        lambda: src(mm).permute([t.mm_proj.shape[1], t.mm_proj.shape[0]], [1, 0], stored(mm)),
        part = "vision",
    )
    for l, blk in enumerate(t.blocks if t != None else []):
        n = lambda leaf: v("encoder.layers.{}.{}".format(l, leaf))
        for w, name in [
            (blk.norm1.w, "layer_norm1.weight"),
            (blk.norm1.bias, "layer_norm1.bias"),
            (blk.q_proj.w, "self_attn.q_proj.weight"),
            (blk.q_proj.bias, "self_attn.q_proj.bias"),
            (blk.k_proj.w, "self_attn.k_proj.weight"),
            (blk.k_proj.bias, "self_attn.k_proj.bias"),
            (blk.v_proj.w, "self_attn.v_proj.weight"),
            (blk.v_proj.bias, "self_attn.v_proj.bias"),
            (blk.out_proj.w, "self_attn.out_proj.weight"),
            (blk.out_proj.bias, "self_attn.out_proj.bias"),
            (blk.norm2.w, "layer_norm2.weight"),
            (blk.norm2.bias, "layer_norm2.bias"),
            (blk.fc1.w, "mlp.fc1.weight"),
            (blk.fc1.bias, "mlp.fc1.bias"),
            (blk.fc2.w, "mlp.fc2.weight"),
            (blk.fc2.bias, "mlp.fc2.bias"),
        ]:
            tensor(w, n(name))

def read_hf(b, s, trunk, tower):
    read = lambda w, name: read_tensor(b, w, name)
    read(s.embed, trunk + "embed_tokens.weight")
    read(s.final_norm.w, trunk + "norm.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(trunk, l, leaf)
        read(w.attn_norm.w, n("input_layernorm.weight"))
        read(w.post_attn_norm.w, n("post_attention_layernorm.weight"))
        read(w.pre_ffw_norm.w, n("pre_feedforward_layernorm.weight"))
        read(w.post_ffw_norm.w, n("post_feedforward_layernorm.weight"))
        read(w.attn.q_norm.w, n("self_attn.q_norm.weight"))
        read(w.attn.k_norm.w, n("self_attn.k_norm.weight"))
        read(w.attn.q, n("self_attn.q_proj.weight"))
        read(w.attn.k, n("self_attn.k_proj.weight"))
        read(w.attn.v, n("self_attn.v_proj.weight"))
        read(w.attn.o, n("self_attn.o_proj.weight"))
        read(w.mlp.gate, n("mlp.gate_proj.weight"))
        read(w.mlp.up, n("mlp.up_proj.weight"))
        read(w.mlp.down, n("mlp.down_proj.weight"))

    # A format with a tower reads it as the part `vision`; the text-only one
    # serves without it.
    if tower and hasattr(s, "tower"):
        read_tower(b, s.tower)

def _ours(trunk):
    """Whether a checkpoint's `trunk` is Gemma 3's: normed around its
    feedforward, as Gemma 2 is, and over its queries, as Gemma 2 is not, with
    no layer scaled, as Gemma 4's are."""
    n = trunk + "layers.0."
    return (
        has(n + "pre_feedforward_layernorm.weight") and
        has(n + "self_attn.q_norm.weight") and
        not has(n + "layer_scalar")
    )

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.embed_tokens.weight") and _ours("model."),
            extra = lambda b, s: read_hf(b, s, "model.", False),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("language_model.model.embed_tokens.weight") and _ours("language_model.model."),
            extra = lambda b, s: read_hf(b, s, "language_model.model.", True),
        ),
    ]
