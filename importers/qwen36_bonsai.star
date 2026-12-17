# How a release of Ternary-Bonsai is read onto the program
# `models/qwen36_bonsai.poem` makes. Each weight is read under its canonical
# name, the path of its field in the model's state.

load("./lib/codec.star", "fused", "read_expr", "read_tensor")

# How a Ternary-Bonsai checkpoint is read: Prism's GGUF, its three rotation
# sign diagonals decoded from `prism.hadamard.sign_{widths,values}`; or the
# MLX pack of the vendor runtime's loaded weights, the signs stored beside
# them.

BLOCK_SIZE_KEY = "prism.hadamard.block_size"
SIGN_MODE_KEY = "prism.hadamard.sign_mode"
SIGN_WIDTHS_KEY = "prism.hadamard.sign_widths"
SIGN_VALUES_KEY = "prism.hadamard.sign_values"
GDN_V_GROUPED_KEY = "prism.hadamard.gdn_v_grouped"

def read_over(b, w, name, over):
    """`w` from `over(src(name))`, as stored, then at `w`'s dtype: `b.read_over`,
    its tensor noted while the reads are probed."""
    if not b.reads_weights:
        b.reads_leaf(w, name)
        return
    b.read_over(w, name, over)

def read_fused(b, legs, name, rows = None):
    """The weights `legs` from the one tensor `name`: `codec.fused`, its
    tensor noted for each leg while the reads are probed."""
    if not b.reads_weights:
        for w in legs:
            b.reads_leaf(w, name)
        return
    fused(b, legs, name, rows = rows)

def spelled(names):
    for name in names:
        if has(name):
            return name
    return None

def held(names):
    name = spelled(names)
    if name == None:
        shape("` or `".join(names))
    return name

def v_head_reorder_rows(prefix, heads, width, k_heads, rep):
    idx = list(range(prefix))
    for p in range(heads):
        base = prefix + ((p % rep) * k_heads + p // rep) * width
        idx.extend(range(base, base + width))
    return idx

def decode_signs(block_size):
    mode = attribute_value(SIGN_MODE_KEY)
    if mode == "identity":
        return {}
    if mode not in [None, "explicit"]:
        fail("{} `{}` is not identity|explicit".format(SIGN_MODE_KEY, mode))
    block = attribute_value(BLOCK_SIZE_KEY)
    if block != block_size:
        fail("{} is {}, and the Bonsai rotation is {} wide".format(BLOCK_SIZE_KEY, block, block_size))
    widths = attribute_value(SIGN_WIDTHS_KEY)
    values = attribute_value(SIGN_VALUES_KEY)
    if type(widths) != "list" or type(values) != "list":
        fail("the Bonsai GGUF states no {} and {}".format(SIGN_WIDTHS_KEY, SIGN_VALUES_KEY))
    out = {}
    at = 0
    for width in widths:
        if width <= 0 or width % block != 0 or at + width > len(values):
            fail("prism.hadamard: invalid sign width {}".format(width))
        run = values[at:at + width]
        for k, v in enumerate(run):
            if v != 1 and v != -1:
                fail("prism.hadamard: sign {} of width {} is {}, not +/-1".format(k, width, v))
        out[width] = [float(v) for v in run]
        at += width
    if at != len(values):
        fail("prism.hadamard.sign_values length mismatch: widths consume {} of {}".format(at, len(values)))
    return out

def read_gguf(b, s, c):
    minus_one = lambda e: e.bias(-1.0)
    out_grouped = attribute_value(GDN_V_GROUPED_KEY) == True
    tiled = out_grouped or text_attribute("general.architecture") in ["qwen35", "qwen35moe"]

    read_tensor(b, s.embed, "token_embd.weight")
    read_over(b, s.final_norm.w, "output_norm.weight", minus_one)
    read_tensor(b, s.head, held(["output.weight", "token_embd.weight"]))

    k_w = 2 * c.k_heads * c.k_dim
    heads = c.v_heads
    width = c.v_dim
    rep = heads // c.k_heads
    untile = tiled and rep > 1
    sigma = lambda prefix, w: v_head_reorder_rows(prefix, heads, w, c.k_heads, rep)

    for l, w in enumerate(s.layers):
        n = lambda leaf: "blk.{}.{}".format(l, leaf)
        read_over(b, w.mixer_norm.w, n("attn_norm.weight"), minus_one)
        read_over(b, w.mlp_norm.w, held([n("ffn_norm.weight"), n("post_attention_norm.weight")]), minus_one)
        if w.attn != None:
            a = w.attn
            read_tensor(b, a.qg_proj, n("attn_q.weight"))
            read_tensor(b, a.k_proj, n("attn_k.weight"))
            read_tensor(b, a.v_proj, n("attn_v.weight"))
            read_tensor(b, a.o_proj, n("attn_output.weight"))
            read_over(b, a.q_norm.w, n("attn_q_norm.weight"), minus_one)
            read_over(b, a.k_norm.w, n("attn_k_norm.weight"), minus_one)
        else:
            g = w.gdn
            joined = spelled([n("ssm_in.weight")])
            z_base = k_w + heads * width
            if joined != None and untile:
                rows = sigma(k_w, width) + [z_base + i for i in sigma(0, width)]
                read_fused(b, [g.in_qkv, g.in_z], joined, rows = rows)
            elif joined != None:
                read_fused(b, [g.in_qkv, g.in_z], joined)
            elif untile:
                qkv, z = n("attn_qkv.weight"), n("attn_gate.weight")
                read_expr(b, g.in_qkv, qkv, lambda: src(qkv).gather(0, sigma(k_w, width)))
                read_expr(b, g.in_z, z, lambda: src(z).gather(0, sigma(0, width)))
            else:
                read_tensor(b, g.in_qkv, n("attn_qkv.weight"))
                read_tensor(b, g.in_z, n("attn_gate.weight"))

            joined = spelled([n("ssm_beta_alpha.weight")])
            idx = sigma(0, 1)
            if joined != None and untile:
                read_fused(b, [g.in_b, g.in_a], joined, rows = idx + [len(idx) + i for i in idx])
            elif joined != None:
                read_fused(b, [g.in_b, g.in_a], joined)
            else:
                for leg, name in [(g.in_b, n("ssm_beta.weight")), (g.in_a, n("ssm_alpha.weight"))]:
                    if untile:
                        read_expr(b, leg, name, lambda: src(name).gather(0, idx))
                    else:
                        read_tensor(b, leg, name)

            conv, dt = n("ssm_conv1d.weight"), n("ssm_dt.bias")
            if untile:
                read_expr(b, g.conv.w, conv, lambda: src(conv).gather(0, sigma(k_w, width)))
                read_expr(b, g.dt_bias, dt, lambda: src(dt).gather(0, sigma(0, 1)))
            else:
                read_tensor(b, g.conv.w, conv)
                read_tensor(b, g.dt_bias, dt)

            logarithm = spelled([n("ssm_a_log")])
            if logarithm != None and untile:
                read_expr(b, g.a_log, logarithm, lambda: src(logarithm).gather(0, sigma(0, 1)))
            elif logarithm != None:
                read_tensor(b, g.a_log, logarithm)
            elif has(n("ssm_a")):
                a_name = n("ssm_a")

                def a_log():
                    a = src(a_name)
                    if untile:
                        a = a.gather(0, sigma(0, 1))
                    return a.unary("neg_ln")

                read_expr(b, g.a_log, a_name, a_log)
            else:
                held([n("ssm_a_log")])

            read_tensor(b, g.norm, n("ssm_norm.weight"))
            out = n("ssm_out.weight")
            if untile and not out_grouped:
                read_expr(b, g.out_proj, out, lambda: src(out).gather(1, sigma(0, width)))
            else:
                read_tensor(b, g.out_proj, out)

        read_tensor(b, w.mlp.gate, n("ffn_gate.weight"))
        read_tensor(b, w.mlp.up, n("ffn_up.weight"))
        read_tensor(b, w.mlp.down, n("ffn_down.weight"))

    if not b.reads_weights:
        return
    signs = decode_signs(c.bonsai_block)
    for sign in [s.bonsai.hidden, s.bonsai.ssm, s.bonsai.ffn_down]:
        w_sign = sign.shape[1]
        if w_sign not in signs:
            fail("the Bonsai GGUF states no sign diagonal {} wide".format(w_sign))
        b.read_expr(sign, constant(sign.name, signs[w_sign], sign.shape, sign.dtype))

def read_mlx(b, s):
    # The pack is the vendor runtime's GGUF load saved whole: its plus-one
    # norms carry the GGUF's stored `1 + w`, not the HF `w`, so they take
    # the same `-1` the GGUF reader gives them (the GDN norm is plain).
    minus_one = lambda e: e.bias(-1.0)
    t = lambda leaf: "language_model.model." + leaf
    read_tensor(b, s.embed, t("embed_tokens.weight"))
    read_over(b, s.final_norm.w, t("norm.weight"), minus_one)
    read_tensor(b, s.head, "language_model.lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: t("layers.{}.{}".format(l, leaf))
        read_over(b, w.mixer_norm.w, n("input_layernorm.weight"), minus_one)
        read_over(b, w.mlp_norm.w, n("post_attention_layernorm.weight"), minus_one)
        if w.attn != None:
            a = w.attn
            read_tensor(b, a.qg_proj, n("self_attn.q_proj.weight"))
            read_tensor(b, a.k_proj, n("self_attn.k_proj.weight"))
            read_tensor(b, a.v_proj, n("self_attn.v_proj.weight"))
            read_tensor(b, a.o_proj, n("self_attn.o_proj.weight"))
            read_over(b, a.q_norm.w, n("self_attn.q_norm.weight"), minus_one)
            read_over(b, a.k_norm.w, n("self_attn.k_norm.weight"), minus_one)
        else:
            g = w.gdn
            read_tensor(b, g.in_qkv, n("linear_attn.in_proj_qkv.weight"))
            read_tensor(b, g.in_z, n("linear_attn.in_proj_z.weight"))
            read_tensor(b, g.in_b, n("linear_attn.in_proj_b.weight"))
            read_tensor(b, g.in_a, n("linear_attn.in_proj_a.weight"))
            conv = n("linear_attn.conv1d.weight")
            read_expr(b, g.conv.w, conv, lambda: src(conv).transmute(g.conv.w.shape, stored(conv)))
            read_tensor(b, g.dt_bias, n("linear_attn.dt_bias"))
            read_tensor(b, g.a_log, n("linear_attn.A_log"))
            read_tensor(b, g.norm, n("linear_attn.norm.weight"))
            read_tensor(b, g.out_proj, n("linear_attn.out_proj.weight"))
        read_tensor(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_tensor(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_tensor(b, w.mlp.down, n("mlp.down_proj.weight"))
    for sign, key in [
        (s.bonsai.hidden, t("layers.0.linear_attn.in_proj_qkv.signs")),
        (s.bonsai.ssm, t("layers.0.linear_attn.out_proj.signs")),
        (s.bonsai.ffn_down, t("layers.0.mlp.down_proj.signs")),
    ]:
        read_expr(b, sign, key, lambda: src(key).transmute(sign.shape, stored(key)))

def checkpoints(b, s, m):
    """The formats a release is read in, onto the model `m` (`m.dims` its
    dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json", "gguf:tokenizer.ggml"])
    return [
        checkpoint(
            "gguf",
            recognizes = lambda ckpt: attribute_value(SIGN_VALUES_KEY) != None,
            extra = lambda b, s: read_gguf(b, s, c),
        ),
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: has("language_model.model.layers.0.linear_attn.in_proj_qkv.signs"),
            extra = lambda b, s: read_mlx(b, s),
        ),
    ]
