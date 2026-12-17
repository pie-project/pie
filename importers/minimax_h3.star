# How a release of MiniMax H3 is read onto the program
# `models/minimax_h3.poem` makes: a pipeline's components under `dit.` and
# `te.`, or (a miniature, which carries no text encoder) a bare transformer
# state_dict. Each weight is read under its canonical name, the path of its
# field in the model's state.

# A program's reads, staged, as `models/lib/staged.poem` stages them:
# `reads(b)` reads as `b`'s own reads do where weights are read, and only
# notes each weight's tensors where the reads are probed.

def reads(b):
    probing = not b.reads_weights

    def note(w, names):
        if probing and w != None and names != None:
            b.reads_leaf(w, names)
        return probing

    def read(w, name):
        if not note(w, name):
            b.read(w, name)

    def read_expr(w, expr, names = None):
        if not note(w, names):
            b.read_expr(w, expr)

    def read_over(w, name, over):
        if not note(w, name):
            b.read_over(w, name, over)

    def push(t, w = None, names = None):
        if not note(w, names):
            b.push(t)

    def extend(ts, w = None, names = None):
        if not note(w, names):
            b.extend(ts)

    return struct(
        probing = probing,
        note = note,
        read = read,
        read_expr = read_expr,
        read_over = read_over,
        push = push,
        extend = extend,
    )

def via(read):
    """A checkpoint's `extra`, `read(reads, s)` given the staged reads."""
    return lambda b, s: read(reads(b), s)

# How a MiniMax H3 checkpoint is laid out: a pipeline's components under
# `dit.` and `te.`, or (for the miniature, which carries no text encoder) a
# bare transformer state_dict. The fused qkv interleaves q, k and v head by
# head, and the adaLN projections' slices come in another order.

def checkpoints_of(c, m):

    def read_biased(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

    def adaln_order(slices):
        return {
            2: [1, 0],
            3: [1, 0, 2],
            6: [1, 0, 2, 4, 3, 5],
            9: [1, 0, 2, 4, 3, 5, 7, 6, 8],
        }[slices]

    def reordered(e, order, width, axis = 0):
        return concat(axis, [e.slice(axis, i * width, width) for i in order])

    def modulation(reads, w, stem, order, width):
        rows = lambda e: reordered(e, order, width)
        reads.read_over(w.w, stem + ".weight", rows)
        reads.read_over(w.bias, stem + ".bias", rows)

    def read_attention(reads, a, stem):
        name = stem + ".qkv_proj.weight"
        raw_dtype = stored(name).raw
        if raw_dtype == None:
            fail("`{}`: `{}` is stored {}; a fused qkv bank is a raw plane".format(a.qkv.name, name, stored(name)))
        heads = c.heads
        group = c.head_dim * c.dim
        want = a.qkv.shape

        def interleaved(e):
            grouped = e.transmute([3 * heads, group], raw(raw_dtype))
            return concat(0, [grouped.stride(0, which, heads, 3) for which in range(3)]).transmute(want, raw(raw_dtype))

        reads.read_over(a.qkv, name, interleaved)
        reads.read(a.q_norm.w, stem + ".q_norm.weight")
        reads.read(a.k_norm.w, stem + ".k_norm.weight")
        reads.read(a.out, stem + ".out_proj.weight")

    def read_block(reads, b, stem):
        reads.read(b.norm1.w, stem + ".norm1.weight")
        reads.read(b.norm2.w, stem + ".norm2.weight")
        read_attention(reads, b.attn, stem + ".attn")
        reads.read(b.mlp.fc1, stem + ".mlp.fc1.weight")
        reads.read(b.mlp.fc2, stem + ".mlp.fc2.weight")

    def read_te(reads, te, prefix):
        reads.read(te.embed, prefix + "embed_tokens.weight")
        for l, w in enumerate(te.layers):
            n = lambda s: "{}layers.{}.{}".format(prefix, l, s)
            reads.read(w.attn_norm.w, n("input_layernorm.weight"))
            reads.read(w.q, n("self_attn.q_proj.weight"))
            reads.read(w.k, n("self_attn.k_proj.weight"))
            reads.read(w.v, n("self_attn.v_proj.weight"))
            reads.read(w.o, n("self_attn.o_proj.weight"))
            reads.read(w.q_norm.w, n("self_attn.q_norm.weight"))
            reads.read(w.k_norm.w, n("self_attn.k_norm.weight"))
            reads.read(w.mlp_norm.w, n("post_attention_layernorm.weight"))
            reads.read(w.mlp.gate, n("mlp.gate_proj.weight"))
            reads.read(w.mlp.up, n("mlp.up_proj.weight"))
            reads.read(w.mlp.down, n("mlp.down_proj.weight"))

    def read(reads, m, prefix):
        dit = m.dit
        at = lambda tail: prefix + tail

        read_biased(reads, dit.video_patch, at("video_patch_proj"))
        if dit.audio_patch != None:
            read_biased(reads, dit.audio_patch, at("audio_patch_proj"))
        read_biased(reads, dit.condition, at("condition_proj"))
        read_biased(reads, dit.t_in, at("time_embedder.proj_in"))
        read_biased(reads, dit.t_out, at("time_embedder.proj_out"))

        for i, b in enumerate(dit.refine):
            read_block(reads, b, at("token_refiner.blocks.{}".format(i)))
        reads.read(dit.refine_norm.w, at("token_refiner.final_norm.weight"))

        for i, b in enumerate(dit.blocks):
            stem = at("blocks.{}".format(i))
            read_block(reads, b, stem)
            for k, w in enumerate(b.adaln):
                base = k * 6
                order = [base + s for s in adaln_order(6)]
                modulation(reads, w, stem + ".adaln_proj.linear", order, c.dim)

        reads.read(dit.final_norm.w, at("final_layer.norm.weight"))
        modulation(reads, dit.final_adaln, at("final_layer.adaln_proj.linear"), adaln_order(2), c.dim)
        read_biased(reads, dit.video_out, at("final_layer.video_out"))
        if dit.audio_out != None:
            read_biased(reads, dit.audio_out, at("final_layer.audio_out"))

        if m.te != None:
            read_te(reads, m.te, "te.model.language_model.")

    has_audio = m.dit.audio_patch != None
    matches_audio = lambda p: has(p + "audio_patch_proj.weight") if has_audio else (has(p + "video_patch_proj.weight") and not has(p + "audio_patch_proj.weight"))
    out = [checkpoint(
        "hf",
        recognizes = lambda checkpoint: has_prefix("dit.") and matches_audio("dit."),
        extra = via(lambda reads, m: read(reads, m, "dit.")),
    )]
    if m.te == None:
        out.append(checkpoint(
            "hf",
            recognizes = lambda checkpoint: not has_prefix("dit.") and matches_audio(""),
            extra = via(lambda reads, m: read(reads, m, "")),
        ))
    return out

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["te/tokenizer.json", "tokenizer/tokenizer.json"])
    return checkpoints_of(m.dims, s)
