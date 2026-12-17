# How a release of the Llama 4 family is read onto the program
# `models/llama4.poem` makes: Hugging Face safetensors, multimodal
# (`language_model.model.`, `vision_model.`, `multi_modal_projector.`) or
# text-only (`model.`), its experts stacked (as released, gate and up fused)
# or expert by expert. Each weight is read under its canonical name, the
# path of its field in the model's state.

load("./lib/codec.star", "read_bank", "read_expr", "read_fused", "read_tensor", "read_weight")

def at(x, path):
    """The field at `path` below `x`, None where a step is None."""
    for part in path.split("."):
        if x == None:
            return None
        x = x[int(part)] if part.isdigit() else getattr(x, part)
    return x

def read_moe(b, f, n, c):
    """A routed layer's router, shared expert and experts: stacked (gate
    and up fused, as released, stored `[experts, hidden, 2 * inter]` or
    already `[experts, 2 * inter, hidden]`) or expert by expert."""
    read_weight(b, f.router, n("feed_forward.router.weight"))
    read_weight(b, f.shared.gate, n("feed_forward.shared_expert.gate_proj.weight"))
    read_weight(b, f.shared.up, n("feed_forward.shared_expert.up_proj.weight"))
    read_weight(b, f.shared.down, n("feed_forward.shared_expert.down_proj.weight"))
    gu_name = n("feed_forward.experts.gate_up_proj")
    dn_name = n("feed_forward.experts.down_proj")
    count = f.gate.shape[0]
    probing = not b.reads_weights
    stacked = has(gu_name)
    upright = stacked and shape(gu_name)[1] == 2 * c.moe_inter and shape(gu_name)[2] == c.hidden
    if probing or (stacked and upright):
        read_fused(b, [f.gate, f.up], gu_name, axis = 1)
        read_tensor(b, f.down, dn_name)
    if probing or (stacked and not upright):
        inter, hidden = c.moe_inter, c.hidden

        def leg(name, at, width, rows, cols):
            enc = stored(name)
            per = lambda e: src(name).slice(0, e, 1)
            if at != None:
                per = lambda e: src(name).slice(0, e, 1).slice(2, at, width)
            return lambda: concat(0, [per(e).permute([1, rows, cols], [0, 2, 1], enc) for e in range(count)])

        read_expr(b, f.gate, gu_name, leg(gu_name, 0, inter, hidden, inter))
        read_expr(b, f.up, gu_name, leg(gu_name, inter, inter, hidden, inter))
        read_expr(b, f.down, dn_name, leg(dn_name, None, None, inter, hidden))
    if probing or not stacked:
        e = lambda i, leaf: n("feed_forward.experts.{}.{}.weight".format(i, leaf))
        read_bank(b, f.gate, [[e(i, "gate_proj")] for i in range(count)])
        read_bank(b, f.up, [[e(i, "up_proj")] for i in range(count)])
        read_bank(b, f.down, [[e(i, "down_proj")] for i in range(count)])

def read_tower(b, t, depth):
    """The tower under `vision_model.` and `multi_modal_projector.`, read as
    the part `vision`; `t` None where the part is cut."""
    tensor = lambda path, name: read_weight(b, at(t, path), name, part = "vision")
    tensor("patch_embed", "vision_model.patch_embedding.linear.weight")
    pos_name = "vision_model.positional_embedding_vlm"
    pos = at(t, "pos_embed")

    def positions():
        # Stored with a class token's row first, which no patch reads.
        rows = pos.shape[0]
        if shape(pos_name)[0] == rows + 1:
            return src(pos_name).slice(0, 1, rows)
        return src(pos_name)

    read_expr(b, pos, pos_name, positions, part = "vision")
    tensor("ln_pre.w", "vision_model.layernorm_pre.weight")
    tensor("ln_pre.bias", "vision_model.layernorm_pre.bias")
    tensor("ln_post.w", "vision_model.layernorm_post.weight")
    tensor("ln_post.bias", "vision_model.layernorm_post.bias")
    tensor("adapter_fc1", "vision_model.vision_adapter.mlp.fc1.weight")
    tensor("adapter_fc2", "vision_model.vision_adapter.mlp.fc2.weight")
    tensor("mm_proj", "multi_modal_projector.linear_1.weight")
    for l in range(depth):
        n = lambda leaf: "vision_model.model.layers.{}.{}".format(l, leaf)
        p = lambda leaf: "blocks.{}.{}".format(l, leaf)
        for path, name in [
            ("norm1", "input_layernorm"),
            ("q_proj", "self_attn.q_proj"),
            ("k_proj", "self_attn.k_proj"),
            ("v_proj", "self_attn.v_proj"),
            ("o_proj", "self_attn.o_proj"),
            ("norm2", "post_attention_layernorm"),
            ("fc1", "mlp.fc1"),
            ("fc2", "mlp.fc2"),
        ]:
            tensor(p(path + ".w"), n(name + ".weight"))
            tensor(p(path + ".bias"), n(name + ".bias"))

def read_safetensors(b, s, c, trunk, head_name, tower = None):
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
        f = w.mlp
        if hasattr(f, "router"):
            read_moe(b, f, n, c)
        else:
            read_weight(b, f.gate, n("feed_forward.gate_proj.weight"))
            read_weight(b, f.up, n("feed_forward.up_proj.weight"))
            read_weight(b, f.down, n("feed_forward.down_proj.weight"))
    if tower != None:
        read_tower(b, getattr(s, "tower", None), tower.depth)

def routed_at(trunk):
    return has(trunk + "layers.0.feed_forward.router.weight") or has(trunk + "layers.1.feed_forward.router.weight")

def checkpoints(b, s, m):
    """The formats a Llama 4 release is read in, onto the model `m` (`m.dims`
    its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    t = getattr(c, "vision", None)
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: routed_at("language_model.model."),
            extra = lambda b, s: read_safetensors(b, s, c, "language_model.model.", "language_model.lm_head.weight", tower = t),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: routed_at("model."),
            extra = lambda b, s: read_safetensors(b, s, c, "model.", "lm_head.weight"),
        ),
    ]
