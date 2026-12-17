# How a release of Ergo is read onto the program `models/ergo.poem`
# makes: each weight under its canonical name, the path of its field in
# the model's state.

load("./lib/codec.star", "read_expr", "read_fused", "read_weight")

# How an Ergo checkpoint is laid out (`Amazon-FMR/Ergo`): its own names, the
# attention's q, k and v fused, the router and the shared expert stored
# `[in, out]`, the routed experts stacked, MXFP4 codes beside their e8m0
# exponents (`_scale`) or bf16.

def read_mxfp4_bank(b, w, codes_name, scale_name):
    """The routed bank `w` from its stacked codes `codes_name`: MXFP4 codes
    and exponents as the release stores them, where `w` keeps them, else the
    tensor as stored."""
    if not b.reads_weights:
        b.reads_leaf(w, codes_name)
        return
    if w.dtype == dtype.mxfp4 and has(scale_name):
        b.extend([
            tensor(w.name, src(codes_name).transmute(w.shape, encoding(dtype.mxfp4)), encoding(dtype.mxfp4)),
            tensor(scales_name(w.name), src(scale_name).transmute(scales_shape(w), encoding(dtype.e8m0)), encoding(dtype.e8m0), shape = scales_shape(w), scaling = w),
        ])
    else:
        b.read(w, codes_name)

def transposed(name, dims):
    """The `[in, out]` tensor `name` read as the `[out, in]` weight it is."""
    return lambda: src(name).permute(dims, [1, 0], stored(name))

def read_ergo(b, s):
    read_weight(b, s.embed, "tok_embeddings.weight")
    read_weight(b, s.final_norm.w, "norm.weight")
    read_weight(b, s.head, "output.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "layers.{}.{}".format(l, leaf)
        read_weight(b, w.attn_norm.w, n("attention_norm.weight"))
        read_weight(b, w.post_attn_norm.w, n("post_attention_norm.weight"))
        read_weight(b, w.attn_res_scale, n("post_attention_residual.scale"))
        read_weight(b, w.ffn_norm.w, n("ffn_norm.weight"))
        read_weight(b, w.post_ffn_norm.w, n("post_ffn_norm.weight"))
        read_weight(b, w.ffn_res_scale, n("post_ffn_residual.scale"))
        a = w.attn
        read_fused(b, [a.q, a.k, a.v], n("attention.wqkv.weight"))
        read_weight(b, a.o, n("attention.wo.weight"))
        read_weight(b, a.q_norm.w, n("attention.q_norm.weight"))
        read_weight(b, a.k_norm.w, n("attention.k_norm.weight"))
        f = w.mlp
        if not hasattr(f, "router"):
            read_weight(b, f.up, n("feed_forward.up.weight"))
            read_weight(b, f.down, n("feed_forward.down.weight"))
            continue
        hidden, experts, shared = f.router.shape[1], f.router.shape[0], f.shared_up.shape[0]
        gate = n("feed_forward.gate_kernel")
        read_expr(b, f.router, gate, transposed(gate, [hidden, experts]))
        read_weight(b, f.bias, n("feed_forward.router_bias"))
        read_mxfp4_bank(b, f.up, n("feed_forward.up_proj"), n("feed_forward.up_proj_scale"))
        read_mxfp4_bank(b, f.down, n("feed_forward.down_proj"), n("feed_forward.down_proj_scale"))
        read_weight(b, f.expert_norm, n("feed_forward.expert_output_norm.scale"))
        up, down = n("feed_forward.shared_up_proj"), n("feed_forward.shared_down_proj")
        read_expr(b, f.shared_up, up, transposed(up, [hidden, shared]))
        read_expr(b, f.shared_down, down, transposed(down, [shared, hidden]))
        read_weight(b, f.shared_norm.w, n("feed_forward.shared_expert_output_norm.scale"))

def checkpoints(b, s, m):
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("tok_embeddings.weight") and has("layers.0.post_attention_residual.scale"),
            extra = read_ergo,
        ),
    ]
