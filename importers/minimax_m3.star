# How a release of MiniMax-M3 or M3.1-Flash is read onto the program
# `models/minimax_m3.poem` makes: the release's safetensors, the language
# model under `language_model.`, the vision tower beside it unread: as
# released (bf16), as MiniMax ships it in MXFP8 (e4m3 under an e8m0 exponent
# a 1x32 block, `*_scale_inv`), or as M3.1-Flash ships it (MXFP8 projections
# beside compressed-tensors NVFP4 experts). Each weight is read under its
# canonical name, the path of its field in the model's state.

load("./lib/codec.star", "bank", "kept", "land", "mx_widened", "nvfp4_packed_bank", "nvfp4_packed_widened", "read_weight")

def lifted(w):
    """`w`'s shape, its cut axis (where ranks cut it) left for the stack
    to fill."""
    dims = list(w.shape)
    if w.cut_axis != None:
        dims[w.cut_axis] = -1
    return dims

def read_experts(b, w, stems):
    """The routed bank `w` from each expert's leg `stems[e]`: compressed-tensors
    NVFP4 (M3.1-Flash's) where `w` keeps NVFP4; the release's MXFP8 where it
    keeps that; NVFP4 or MXFP8 legs widened where it keeps neither (an MXFP8
    code times its block's exponent); else the stored planes stacked as
    they are."""
    if not b.reads_weights:
        b.reads_leaf(w, [stem + ".weight" for stem in stems] + [stem + ".weight_packed" for stem in stems])
        return
    if w.dtype in [dtype.nvfp4, dtype.nvfp4a4]:
        nvfp4_packed_bank(b, w, [[stem] for stem in stems])
    elif kept(w):
        bank(b, w, [[stem + ".weight"] for stem in stems])
    elif has(stems[0] + ".weight_packed"):
        land(b, w, concat(0, [nvfp4_packed_widened(b, stem).transmute([1] + w.shape[1:], raw(dtype.bf16)) for stem in stems]))
    elif has(stems[0] + ".weight_scale_inv"):
        land(b, w, concat(0, [mx_widened(b, stem + ".weight").transmute([1] + w.shape[1:], raw(dtype.bf16)) for stem in stems]))
    else:
        names = [stem + ".weight" for stem in stems]
        read = logical(stored(names[0]))
        b.read_expr(w, concat(0, [src(n) for n in names]).transmute(lifted(w), raw(read)))

def read(b, s):
    at = lambda l, leaf: "language_model.model.layers.{}.{}".format(l, leaf)
    w = lambda leaf, name: read_weight(b, leaf, name, quantized = "widen")

    def read_mlp(f, n):
        w(f.gate, n("gate_proj.weight"))
        w(f.up, n("up_proj.weight"))
        w(f.down, n("down_proj.weight"))

    read_weight(b, s.embed, "language_model.model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "language_model.model.norm.weight")
    read_weight(b, s.head, "language_model.lm_head.weight")
    for l, layer in enumerate(s.layers):
        n = lambda leaf: at(l, leaf)
        read_weight(b, layer.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, layer.mlp_norm.w, n("post_attention_layernorm.weight"))
        a = layer.attn
        for p, name in [
            (a.q_proj, "q_proj"),
            (a.k_proj, "k_proj"),
            (a.v_proj, "v_proj"),
            (a.o_proj, "o_proj"),
            (a.q_norm.w, "q_norm"),
            (a.k_norm.w, "k_norm"),
        ]:
            w(p, n("self_attn.{}.weight".format(name)))
        ix = layer.indexer
        if ix != None:
            for p, name in [
                (ix.q_proj, "index_q_proj"),
                (ix.k_proj, "index_k_proj"),
                (ix.q_norm.w, "index_q_norm"),
                (ix.k_norm.w, "index_k_norm"),
            ]:
                w(p, n("self_attn.{}.weight".format(name)))
        if layer.dense != None:
            read_mlp(layer.dense, lambda leaf: n("mlp." + leaf))
            continue
        f = layer.mlp
        moe_at = lambda leaf: n("block_sparse_moe." + leaf)
        read_weight(b, f.router, moe_at("gate.weight"))
        read_weight(b, f.bias, moe_at("e_score_correction_bias"))
        for bk, x in [(f.gate, "w1"), (f.up, "w3"), (f.down, "w2")]:
            read_experts(b, bk, [moe_at("experts.{}.{}".format(e, x)) for e in range(bk.shape[0])])
        read_mlp(f.shared, lambda leaf: moe_at("shared_experts." + leaf))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [checkpoint(
        "hf",
        # Its first routed layer's router: every mlx conversion of a
        # multimodal release holds the table under this name.
        # Kimi K3's is there too, its first layer's attention unnormed.
        recognizes = lambda ckpt: (
            has("language_model.model.layers.{}.block_sparse_moe.gate.weight".format(c.dense_layers))
            and has("language_model.model.layers.0.self_attn.q_norm.weight")
        ),
        extra = read,
    )]
