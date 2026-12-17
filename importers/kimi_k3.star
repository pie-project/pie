# How a release of Kimi-K3 or Kimi-K3.1 is read onto the program
# `models/kimi_k3.poem` makes: transformers' names under `language_model.`,
# or under `model.` as a text-only cut flattens them, the routed experts
# compressed-tensors MXFP4 or bf16. A GGUF is refused by name: llama.cpp's
# spelling of it is not read. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "product", "squeezed")

# A program's reads, staged: `reads(b)` reads as `b`'s own methods do where
# weights are read, and only notes each weight's tensors where the reads are
# probed (`b.reads_weights` False). `note(w, names)` tells whether they are:
# a reader that reads nothing then returns.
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

def _lifted(w):
    """`w`'s shape, its cut axis left for the stack to fill."""
    dims = list(w.shape)
    if w.cut_axis != None:
        dims[w.cut_axis] = -1
    return dims

def _packed_bank(r, w, names):
    """A routed bank from compressed-tensors MXFP4 legs: each
    `*.weight_packed` is a `[rows, cols/2]` u8 plane of e2m1 nibble pairs with
    a `[rows, cols/32]` u8 e8m0 `*.weight_scale` beside it, stacked on the
    leading axis and re-read as the bank's `[experts, ...]` rectangle."""
    rows, cols = w.shape[1], w.shape[2]
    legs = len(names)
    per_leg = rows * w.shape[0] // legs
    codes = []
    scales = []
    for part in names:
        stem = part[:-len(".weight_packed")] if part.endswith(".weight_packed") else part
        scale = stem + ".weight_scale"
        if not has(scale):
            fail("`{}`: `{}` holds MXFP4 codes whose exponents are stored beside it as `{}`, and the checkpoint holds none".format(w.name, part, scale))
        codes.append(src(part).transmute([1, per_leg, cols], encoding(dtype.mxfp4)))
        scales.append(src(scale).transmute([1, per_leg, cols // 32], encoding(dtype.e8m0)))
    counted = scales_shape(w)
    codes = concat(0, codes)
    scales = concat(0, scales)

    # Two legs per expert (gate, up) stack to `[2E, inter, cols]`, which is
    # the declared `[E, 2*inter, cols]` rectangle byte for byte; one leg per
    # expert already is the declared shape.
    if [legs, per_leg, cols] != list(w.shape):
        codes = codes.transmute(w.shape, encoding(dtype.mxfp4))
        scales = scales.transmute(counted, encoding(dtype.e8m0))
    r.extend([
        tensor(w.name, codes, encoding(dtype.mxfp4)),
        tensor(scales_name(w.name), scales, encoding(dtype.e8m0), shape = counted, scaling = w),
    ])

def _read_expert_bank(r, w, names):
    if r.note(w, names):
        return
    if w.dtype == dtype.mxfp4 and names[0].endswith(".weight_packed"):
        _packed_bank(r, w, names)
        return
    if names[0].endswith(".weight_packed"):
        fail("`{}`: `{}` holds MXFP4 codes, which a bank served {} does not read".format(w.name, names[0], w.dtype))
    read = logical(stored(names[0]))
    r.read_expr(w, concat(0, [src(n) for n in names]).transmute(_lifted(w), raw(read)))

def _read_mla(r, n, a):
    for w, name in [
        (a.q_a_proj, n("self_attn.q_a_proj.weight")),
        (a.q_a_norm.w, n("self_attn.q_a_layernorm.weight")),
        (a.q_b_proj, n("self_attn.q_b_proj.weight")),
        (a.kv_a_proj, n("self_attn.kv_a_proj_with_mqa.weight")),
        (a.kv_a_norm.w, n("self_attn.kv_a_layernorm.weight")),
        (a.kv_b_proj, n("self_attn.kv_b_proj.weight")),
        (a.gate, n("self_attn.g_proj.weight")),
        (a.o_proj, n("self_attn.o_proj.weight")),
    ]:
        r.read(w, name)
    if a.indexer != None:
        ix = a.indexer
        r.read(ix.q_proj, n("self_attn.indexer.wq_b.weight"))
        r.read(ix.k_proj, n("self_attn.indexer.wk.weight"))
        r.read(ix.weights_proj, n("self_attn.indexer.weights_proj.weight"))
        r.read(ix.k_norm.w, n("self_attn.indexer.k_norm.weight"))
        r.read(ix.k_norm.bias, n("self_attn.indexer.k_norm.bias"))

def _read_kda(r, c, n, k):
    for w, p in zip([k.q, k.k, k.v], ["q", "k", "v"]):
        r.read(w, n("self_attn.{}_proj.weight".format(p)))
    convs = [n("self_attn.{}_conv1d.weight".format(p)) for p in ["q", "k", "v"]]
    if not r.note(k.conv.w, convs):
        r.read_expr(k.conv.w, concat(k.conv.w.cut_axis if k.conv.w.cut_axis != None else 0, [squeezed(name) for name in convs]))
    r.read(k.f_a, n("self_attn.f_a_proj.weight"))
    r.read(k.f_b, n("self_attn.f_b_proj.weight"))
    r.read(k.b, n("self_attn.b_proj.weight"))

    # stored flat `[heads * head_dim]`; read as the `[heads, head_dim]` plane
    dt = n("self_attn.dt_bias")
    if not r.note(k.dt_bias, dt):
        r.read_expr(k.dt_bias, src(dt).transmute(_lifted(k.dt_bias), raw(dtype.f32)))

    # The released Kimi-K3 stores `A_log` as `[128]` against 96 heads; the
    # reference's KDA gate loads one entry per head, so the first `heads`
    # entries are the decays and the tail is never read.
    a_log = n("self_attn.A_log")
    if not r.note(k.a_log, a_log):
        if has(a_log) and product(shape(a_log)) > c.kda_heads:
            r.read_expr(k.a_log, src(a_log).slice(0, 0, c.kda_heads))
        else:
            r.read(k.a_log, a_log)
    r.read(k.gate, n("self_attn.g_proj.weight"))
    r.read(k.o_norm, n("self_attn.o_norm.weight"))
    r.read(k.o_proj, n("self_attn.o_proj.weight"))

def _huggingface(r, c, m, trunk, head):
    r.read(m.embed, trunk + "embed_tokens.weight")
    r.read(m.final_norm.w, trunk + "norm.weight")
    r.read(m.head, head)
    for l, w in enumerate(m.layers):
        n = lambda leaf: "{}layers.{}.{}".format(trunk, l, leaf)
        r.read(w.mixer_norm.w, n("input_layernorm.weight"))
        r.read(w.mlp_norm.w, n("post_attention_layernorm.weight"))
        if w.res_blend != None:
            r.read(w.res_blend.norm, n("self_attention_res_norm.weight"))
            r.read(w.res_blend.proj, n("self_attention_res_proj.weight"))
        if w.mlp_res != None:
            r.read(w.mlp_res.norm, n("mlp_res_norm.weight"))
            r.read(w.mlp_res.proj, n("mlp_res_proj.weight"))
        if hasattr(w.mixer, "q_a_proj"):
            _read_mla(r, n, w.mixer)
        else:
            _read_kda(r, c, n, w.mixer)
        f = w.mlp
        if not hasattr(f, "router"):
            r.read(f.gate, n("mlp.gate_proj.weight"))
            r.read(f.up, n("mlp.up_proj.weight"))
            r.read(f.down, n("mlp.down_proj.weight"))
            continue
        r.read(f.router, n("block_sparse_moe.gate.weight"))
        if f.bias != None:
            r.read(f.bias, n("block_sparse_moe.gate.e_score_correction_bias"))
        lat = f.latent
        if lat != None:
            r.read(lat.down, n("block_sparse_moe.routed_expert_down_proj.weight"))
            if lat.norm != None:
                r.read(lat.norm.w, n("block_sparse_moe.routed_expert_norm.weight"))
            r.read(lat.up, n("block_sparse_moe.routed_expert_up_proj.weight"))

        # The released checkpoint stores every expert leg as
        # compressed-tensors MXFP4 (`w1.weight_packed` beside
        # `w1.weight_scale`); the fixture stores bf16 `w1.weight`.
        def leg(e, what):
            stem = n("block_sparse_moe.experts.{}.{}".format(e, what))
            return stem + ".weight_packed" if has(stem + ".weight_packed") else stem + ".weight"

        num_experts = f.gate.shape[0]
        _read_expert_bank(r, f.gate, [leg(e, "w1") for e in range(num_experts)])
        _read_expert_bank(r, f.up, [leg(e, "w3") for e in range(num_experts)])
        _read_expert_bank(r, f.down, [leg(e, "w2") for e in range(num_experts)])

        # one shared expert (`shared_expert.`) or several folded into one
        # wider MLP (`shared_experts.`)
        sh = f.shared
        many = has(n("block_sparse_moe.shared_experts.gate_proj.weight"))
        stem = "block_sparse_moe.shared_experts" if many else "block_sparse_moe.shared_expert"
        r.read(sh.gate, n(stem + ".gate_proj.weight"))
        r.read(sh.up, n(stem + ".up_proj.weight"))
        r.read(sh.down, n(stem + ".down_proj.weight"))
    o = m.output_res
    if o != None:
        r.read(o.norm, trunk + "output_attn_res_norm.weight")
        r.read(o.proj, trunk + "output_attn_res_proj.weight")

def unsupported_gguf():
    """llama.cpp's GGUF of K3: recognized, to be refused by name."""
    return checkpoint(
        "gguf",
        recognizes = lambda ckpt: text_attribute("general.architecture") == "kimi-k3",
        extra = lambda b, s: fail("Kimi-K3's GGUF format is not supported; import it from the safetensors release"),
    )

def checkpoints_of(c):
    has_dsa = getattr(c, "index_heads", None) != None
    first_mla_ix = "layers.{}.self_attn.indexer.wq_b.weight".format(c.full_attn_every - 1)
    # The release's first layer is a KDA one, as no other family's is.
    kda = "layers.0.self_attn.f_a_proj.weight"
    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: has("language_model.model." + kda) and (has("language_model.model." + first_mla_ix) == has_dsa),
            extra = lambda b, s: _huggingface(reads(b), c, s, "language_model.model.", "language_model.lm_head.weight"),
        ),
        checkpoint(
            "hf",
            recognizes = lambda chk: has("model." + kda) and (has("model." + first_mla_ix) == has_dsa),
            extra = lambda b, s: _huggingface(reads(b), c, s, "model.", "lm_head.weight"),
        ),
        unsupported_gguf(),
    ]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tiktoken.model"])
    return checkpoints_of(m.dims)
