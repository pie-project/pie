# How a release of Tencent Hy4 is read onto the program
# `models/hunyuan4.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.
#
# A Hy4 checkpoint is laid out in transformers' names, the routed bank
# stacked on dim 0, the MTP head as `model.mtp_layers.0`. The checkpoint
# turns its rope dims in interleaved pairs: the reader moves each pair's
# halves apart so the attention turns them as halves, and moves the
# indexer's rope dims (the last of each head) first, where its kernels turn
# them. Hy4-preview-FP8 (modelopt's MXFP8) stores its projections and
# experts e4m3 beside `*.weight_scale` (`*_scale` beside a stacked bank),
# one e8m0 a 1x32 block of each row; a row gather takes each row's
# exponents with it.

load("./lib/codec.star", "kept", "land", "mx_widened", "read_expr", "read_stacked_bank", "read_tensor", "read_weight")

def halved(width):
    """The interleaved pairs of a `width`-wide rope part, as halves."""
    return [2 * i for i in range(width // 2)] + [2 * i + 1 for i in range(width // 2)]

def q_b_rows(c):
    """`q_b_proj`'s rows with each head's rope part as halves."""
    per = c.qk_nope_head_dim + c.qk_rope_head_dim
    rows = []
    for h in range(c.heads):
        base = h * per
        rows += [base + i for i in range(c.qk_nope_head_dim)]
        rows += [base + c.qk_nope_head_dim + j for j in halved(c.qk_rope_head_dim)]
    return rows

def kv_a_rows(c):
    """`kv_a_proj_with_mqa`'s rows with the rope part as halves."""
    return list(range(c.kv_lora_rank)) + [c.kv_lora_rank + j for j in halved(c.qk_rope_head_dim)]

def rope_first(heads, head_dim, rope_dim):
    """An indexer projection's rows with each head's rope dims first."""
    rows = []
    for h in range(heads):
        base = h * head_dim
        rows += [base + head_dim - rope_dim + i for i in range(rope_dim)]
        rows += [base + i for i in range(head_dim - rope_dim)]
    return rows

def read_mx(b, w, name, rows = None, part = None):
    """The weight `w` from the one tensor `name`, `rows` (if given) the rows
    it keeps, in order: as stored, or, where the FP8 release stores it MXFP8
    and `w` is held otherwise, each code times its block's exponent first
    (the importer's own read of the codes would leave the exponents behind)."""
    scale = name[:-len(".weight")] + ".weight_scale" if name.endswith(".weight") else name + "_scale"
    if not b.reads_weights or kept(w) or not has(scale):
        read_weight(b, w, [name], rows = rows, quantized = "read", part = part)
        return
    if w == None:
        return
    wide = mx_widened(b, name)
    land(b, w, wide.gather(0, rows) if rows != None else wide)

def read_attention(b, a, at, c, part):
    read_mx(b, a.q_a_proj, at("self_attn.q_a_proj.weight"), part = part)
    read_tensor(b, a.q_a_norm.w, at("self_attn.q_a_layernorm.weight"), part = part)
    read_mx(b, a.q_b_proj, at("self_attn.q_b_proj.weight"), rows = q_b_rows(c), part = part)
    read_mx(b, a.kv_a_proj, at("self_attn.kv_a_proj_with_mqa.weight"), rows = kv_a_rows(c), part = part)
    read_tensor(b, a.kv_a_norm.w, at("self_attn.kv_a_layernorm.weight"), part = part)
    kv_b = at("self_attn.kv_b_proj.weight")
    if not b.reads_weights:
        # No latent product reads a release's MXFP8: served as stored, held
        # bf16 whichever release stores it.
        b.reads_leaf(a.kv_b_proj, kv_b, yields = dtype.bf16)
        if part != None:
            b.reads_part(part, kv_b)
    elif a.kv_b_proj != None and has(at("self_attn.kv_b_proj.weight_scale")):
        land(b, a.kv_b_proj, mx_widened(b, kv_b))
    else:
        read_tensor(b, a.kv_b_proj, kv_b, part = part)
    read_tensor(b, a.gate, at("self_attn.linear_gate.weight"), part = part)
    read_mx(b, a.o_proj, at("self_attn.o_proj.weight"), part = part)
    read_tensor(b, a.sink, at("self_attn.learnable_sink_param"), part = part)
    ix = a.indexer
    if ix == None:
        return
    one = rope_first(1, c.index_head_dim, c.qk_rope_head_dim)
    read_mx(
        b,
        ix.wq_b,
        at("self_attn.indexer.wq_b.weight"),
        rows = rope_first(c.index_heads, c.index_head_dim, c.qk_rope_head_dim),
        part = part,
    )
    read_mx(b, ix.wk, at("self_attn.indexer.wk.weight"), rows = one, part = part)
    read_tensor(b, ix.weights_proj, at("self_attn.indexer.weights_proj.weight"), part = part)
    kn, kb = at("self_attn.indexer.k_norm.weight"), at("self_attn.indexer.k_norm.bias")
    read_expr(b, ix.k_norm.w, kn, lambda: src(kn).gather(0, one), part = part)
    read_expr(b, ix.k_norm.bias, kb, lambda: src(kb).gather(0, one), part = part)

def read_moe(b, f, at, part):
    read_tensor(b, f.router, at("mlp.gate.weight"), part = part)
    read_tensor(b, f.bias, at("mlp.gate.e_score_correction_bias"), part = part)
    for w, name in [(f.gate_up, at("mlp.experts.gate_up_proj")), (f.down, at("mlp.experts.down_proj"))]:
        if b.reads_weights and kept(w):
            read_stacked_bank(b, w, name, part = part)
        elif b.reads_weights and has(name + "_scale"):
            if w != None:
                land(b, w, mx_widened(b, name))
        else:
            read_tensor(b, w, name, part = part)
    for leg in ["gate", "up", "down"]:
        read_mx(b, getattr(f.shared, leg), at("mlp.shared_experts.{}_proj.weight".format(leg)), part = part)

def read_hf(b, s, c):
    read_tensor(b, s.embed, "model.embed_tokens.weight")
    read_tensor(b, s.final_norm.w, "model.norm.weight")
    read_tensor(b, s.head, "lm_head.weight")
    read_tensor(b, s.hc_head.dynamic, "model.hc_head.hc_head_fn")
    read_tensor(b, s.hc_head.scale, "model.hc_head.hc_head_scale")
    read_tensor(b, s.hc_head.base, "model.hc_head.hc_head_base")
    for l, layer in enumerate(s.layers):
        at = lambda tail: "model.layers.{}.{}".format(l, tail)
        for x, hc in [(layer.attn_mix, "hc_attn_layer"), (layer.mlp_mix, "hc_mlp_layer")]:
            read_tensor(b, x.dynamic, at(hc + ".hc_pre.hc_fn"))
            read_tensor(b, x.scale, at(hc + ".hc_pre.hc_scale"))
            read_tensor(b, x.base, at(hc + ".hc_pre.hc_base"))
        read_tensor(b, layer.attn_norm.w, at("input_layernorm.weight"))
        read_tensor(b, layer.mlp_norm.w, at("post_attention_layernorm.weight"))
        read_attention(b, layer.attn, at, c, None)
        f = layer.mlp
        if hasattr(f, "router"):
            read_moe(b, f, at, None)
        else:
            for leg in ["gate", "up", "down"]:
                read_mx(b, getattr(f, leg), at("mlp.{}_proj.weight".format(leg)))
    if getattr(s, "mtp", None) != None:
        read_mtp(b, s.mtp, c)

def read_mtp(b, mtp, c):
    """The draft head, the part `mtp`, under `model.mtp_layers.0.`."""
    part = "mtp"
    at = lambda tail: "model.mtp_layers.0." + tail
    read_tensor(b, mtp.pre_fc.embedding.w, at("enorm.weight"), part = part)
    read_tensor(b, mtp.pre_fc.hidden.w, at("hnorm.weight"), part = part)
    eh = at("eh_proj.weight")
    read_expr(b, mtp.fc_embed, eh, lambda: src(eh).slice(1, 0, c.hidden), part = part)
    read_expr(b, mtp.fc_hidden, eh, lambda: src(eh).slice(1, c.hidden, c.hidden), part = part)
    read_tensor(b, mtp.mixer_norm.w, at("input_layernorm.weight"), part = part)
    read_tensor(b, mtp.mlp_norm.w, at("post_attention_layernorm.weight"), part = part)
    read_tensor(b, mtp.norm.w, at("final_layernorm.weight"), part = part)
    read_attention(b, mtp.attn, at, c, part)
    read_moe(b, mtp.mlp, at, part)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            # Its hyper-connections' head is its own.
            recognizes = lambda ckpt: has("model.hc_head.hc_head_fn"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
