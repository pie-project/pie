# How a release of the Qwen 3.5 / 3.6 family is read onto the program
# `models/qwen35.poem` makes: Hugging Face safetensors (multimodal or
# text-only), MLX (norms stored less one), ModelOpt's NVFP4 and FP8,
# Qwen3-Next's fused GDN projections, and llama.cpp's GGUF. Each weight is
# read under its canonical name, the path of its field in the model's state.

load("./lib/codec.star", "flattened", "held", "kept", "read_bank", "read_expr", "read_fused", "read_tensor", "read_weight", "spelled", "squeezed")
load("./lib/gguf.star", "v_head_order")

def read_attn(b, a, n, norm):
    read_weight(b, a.qg_proj, n("self_attn.q_proj.weight"), quantized = "read")
    read_weight(b, a.k_proj, n("self_attn.k_proj.weight"), quantized = "read")
    read_weight(b, a.v_proj, n("self_attn.v_proj.weight"), quantized = "read")
    read_weight(b, a.o_proj, n("self_attn.o_proj.weight"), quantized = "read")
    b.read_expr(a.q_norm.w, norm(n("self_attn.q_norm.weight")))
    b.read_expr(a.k_norm.w, norm(n("self_attn.k_norm.weight")))

def read_gdn(b, g, n):
    read_weight(b, g.in_qkv, n("linear_attn.in_proj_qkv.weight"), quantized = "read")
    read_weight(b, g.in_z, n("linear_attn.in_proj_z.weight"), quantized = "read")
    b.read(g.in_b, n("linear_attn.in_proj_b.weight"))
    b.read(g.in_a, n("linear_attn.in_proj_a.weight"))
    b.read_expr(g.conv.w, squeezed(n("linear_attn.conv1d.weight")))
    b.read(g.dt_bias, n("linear_attn.dt_bias"))
    b.read(g.a_log, n("linear_attn.A_log"))
    b.read(g.norm, n("linear_attn.norm.weight"))
    read_weight(b, g.out_proj, n("linear_attn.out_proj.weight"), quantized = "read")

def read_tower(b, t, prefix, channels_last):
    v = lambda leaf: prefix + leaf
    tensor = lambda w, leaf: read_tensor(b, w, v(leaf), part = "vision")
    patch = v("patch_embed.proj.weight")
    want = t.patch_embed.w.shape if t != None else None

    def patch_embed():
        flat = flattened(patch, want, broadcast = True)
        if channels_last:
            per = want[1] // 3
            flat = flat.gather(1, [j * 3 + ch for ch in range(3) for j in range(per)])
        return flat

    read_expr(b, t.patch_embed.w if t != None else None, patch, patch_embed, part = "vision")
    tensor(t.patch_embed.bias if t != None else None, "patch_embed.proj.bias")
    tensor(t.pos_embed if t != None else None, "pos_embed.weight")
    blocks = t.blocks if t != None else []
    for l, blk in enumerate(blocks):
        n = lambda leaf: "blocks.{}.{}".format(l, leaf)
        for w, name in [
            (blk.norm1.w, "norm1.weight"),
            (blk.norm1.bias, "norm1.bias"),
            (blk.qkv.w, "attn.qkv.weight"),
            (blk.qkv.bias, "attn.qkv.bias"),
            (blk.proj.w, "attn.proj.weight"),
            (blk.proj.bias, "attn.proj.bias"),
            (blk.norm2.w, "norm2.weight"),
            (blk.norm2.bias, "norm2.bias"),
            (blk.fc1.w, "mlp.linear_fc1.weight"),
            (blk.fc1.bias, "mlp.linear_fc1.bias"),
            (blk.fc2.w, "mlp.linear_fc2.weight"),
            (blk.fc2.bias, "mlp.linear_fc2.bias"),
        ]:
            tensor(w, n(name))
    mg = t.merger if t != None else None
    for w, name in [
        (mg.norm.w if mg != None else None, "merger.norm.weight"),
        (mg.norm.bias if mg != None else None, "merger.norm.bias"),
        (mg.fc1.w if mg != None else None, "merger.linear_fc1.weight"),
        (mg.fc1.bias if mg != None else None, "merger.linear_fc1.bias"),
        (mg.fc2.w if mg != None else None, "merger.linear_fc2.weight"),
        (mg.fc2.bias if mg != None else None, "merger.linear_fc2.bias"),
    ]:
        tensor(w, name)

def at(x, path):
    """The value at the dotted `path` below `x`, `None` where any step is."""
    for step in path.split("."):
        x = getattr(x, step, None)
    return x

def dflash_variants(c):
    """The DFlash-family block drafters `c.dflash` states: one, or a list of
    variants (`struct(name, config)`) of which a checkpoint holds one."""
    stated = getattr(c, "dflash", None)
    if stated == None:
        return []
    return stated if type(stated) == "list" else [stated]

def held_variant(variants):
    """The variant of `variants` whose head the checkpoint holds, told by
    what its blocks and readout store: a convolution, a candidate selector,
    a Markov head. The first where none is held; refused where another
    kind's is."""
    conv = has("aux.layers.0.attention_conv.base_kernel") or has("aux.layers.0.mlp_conv.base_kernel")
    selector = has("aux.candidate_selector.predecessor_codebook")
    markov = has("aux.markov_head.markov_w1.weight")

    def fits(d):
        kind = d.readout.kind if d.readout != None else None
        return (d.conv != None) == conv and (kind == "selector") == selector and (kind == "markov") == markov

    fitting = [v for v in variants if fits(v.config)]
    if len(fitting) > 1:
        fail("the block drafters {} store alike; a checkpoint tells none apart".format([v.name for v in fitting]))
    # A head of another block drafter's kind is none of these.
    if not fitting and (conv or selector or markov):
        fail("the checkpoint holds a block drafter other than {}".format([v.name for v in variants]))
    return fitting[0] if fitting else variants[0]

def read_dflash(b, s, hidden, variants):
    """A DFlash head, shipped apart and merged in under `aux.`: its norms
    stored as their multipliers, its fused `fc` one slice a tap; of several
    variants, the one the checkpoint holds."""
    if not variants or getattr(s, "dflash", None) == None:
        return
    part = held_variant(variants).name
    d = b.variant(s.dflash, part)
    if d == None:
        return
    tensor = lambda w, name: read_tensor(b, w, name, part = part)
    norm = lambda w, name: read_expr(b, w, name, lambda: src(name).bias(-1.0), part = part)
    norm(d.hidden_norm.w, "aux.hidden_norm.weight")
    for i, fc in enumerate(d.fc):
        read_expr(b, fc, "aux.fc.weight", lambda: src("aux.fc.weight").slice(1, hidden * i, hidden), part = part)
    for l, block in enumerate(d.blocks):
        n = lambda leaf: "aux.layers.{}.{}".format(l, leaf)
        a = block.attn
        norm(block.mixer_norm.w, n("input_layernorm.weight"))
        tensor(a.q_proj, n("self_attn.q_proj.weight"))
        tensor(a.k_proj, n("self_attn.k_proj.weight"))
        tensor(a.v_proj, n("self_attn.v_proj.weight"))
        tensor(a.o_proj, n("self_attn.o_proj.weight"))
        norm(a.q_norm.w, n("self_attn.q_norm.weight"))
        norm(a.k_norm.w, n("self_attn.k_norm.weight"))
        norm(block.mlp_norm.w, n("post_attention_layernorm.weight"))
        for cv, which in [(block.attn_conv, "attention_conv"), (block.mlp_conv, "mlp_conv")]:
            if cv != None:
                base = n("{}.base_kernel".format(which))
                read_expr(b, cv.base, base, lambda: flattened(base, cv.base.shape), part = part)
                tensor(cv.proj, n("{}.kernel_projection.weight".format(which)))
        tensor(block.mlp.gate, n("mlp.gate_proj.weight"))
        tensor(block.mlp.up, n("mlp.up_proj.weight"))
        tensor(block.mlp.down, n("mlp.down_proj.weight"))
    norm(d.norm.w, "aux.norm.weight")
    sel = d.selector
    if sel == None:
        return
    if sel.hidden_projection != None:
        tensor(sel.hidden_projection, "aux.candidate_selector.hidden_projection.weight")
        tensor(sel.pred, "aux.candidate_selector.predecessor_codebook")
        tensor(sel.succ, "aux.candidate_selector.successor_codebook")
    else:
        tensor(sel.pred, "aux.markov_head.markov_w1.weight")
        tensor(sel.succ, "aux.markov_head.markov_w2.weight")

def read_head(b, d, part, p, mtp, hidden):
    """A draft head read as the part `part` from the tensors under `p`:
    MTP's (`mtp`), with its pre-fc norms and final norm, or EAGLE's."""
    tensor = lambda path, name: read_tensor(b, at(d, path), name, part = part)
    if mtp:
        tensor("pre_fc.embedding.w", p + ".pre_fc_norm_embedding.weight")
        tensor("pre_fc.hidden.w", p + ".pre_fc_norm_hidden.weight")
    if has(p + ".fc_embed.weight"):
        tensor("fc_embed", p + ".fc_embed.weight")
        tensor("fc_hidden", p + ".fc_hidden.weight")
    else:
        fc = p + ".fc.weight"
        read_expr(b, at(d, "fc_embed"), fc, lambda: src(fc).slice(1, 0, hidden), part = part)
        read_expr(b, at(d, "fc_hidden"), fc, lambda: src(fc).slice(1, hidden, hidden), part = part)
    n = lambda leaf: "{}.layers.0.{}".format(p, leaf)
    for path, leaf in [
        ("mixer_norm.w", "input_layernorm.weight"),
        ("attn.qg_proj", "self_attn.q_proj.weight"),
        ("attn.k_proj", "self_attn.k_proj.weight"),
        ("attn.v_proj", "self_attn.v_proj.weight"),
        ("attn.o_proj", "self_attn.o_proj.weight"),
        ("attn.q_norm.w", "self_attn.q_norm.weight"),
        ("attn.k_norm.w", "self_attn.k_norm.weight"),
        ("mlp_norm.w", "post_attention_layernorm.weight"),
        ("mlp.gate", "mlp.gate_proj.weight"),
        ("mlp.up", "mlp.up_proj.weight"),
        ("mlp.down", "mlp.down_proj.weight"),
    ]:
        tensor(path, n(leaf))
    if mtp:
        tensor("norm.w", p + ".norm.weight")

def read_drafts(b, s, hidden, eagle):
    """The draft head a checkpoint holds: MTP's under `mtp.` (or `aux.`,
    where a head is shipped apart), EAGLE's under `aux.` where the model
    drafts by one (`eagle`). While the probe runs, each one's names are
    noted; an import reads the one its state holds, MTP's with its norms,
    EAGLE's without."""
    if not hasattr(s, "mtp"):
        return
    d = s.mtp
    # A DFlash head merged in under `aux.` holds the names an EAGLE head
    # does; its `hidden_norm` tells it apart.
    dflash = has("aux.hidden_norm.weight")
    aux = not dflash and (has("aux.fc.weight") or has("aux.fc_embed.weight"))
    probing = not b.reads_weights
    # A model drafting by EAGLE alone holds no MTP head to probe for.
    if (probing and (d == None or d.pre_fc != None)) or (d != None and d.pre_fc != None):
        read_head(b, d, "mtp", "aux" if aux else "mtp", True, hidden)
    if (probing and eagle and not dflash) or (d != None and d.pre_fc == None):
        read_head(b, d, "eagle", "aux", False, hidden)

def read_routed(b, f, n, is_mlx):
    """Routed experts and their shared one: MLX's stacked banks, a release's
    own encoding expert by expert (NVFP4, FP8), or Transformers' fused
    banks."""
    b.read(f.router, n("mlp.gate.weight"))
    if is_mlx:
        b.read(f.gate, n("mlp.switch_mlp.gate_proj.weight"))
        b.read(f.up, n("mlp.switch_mlp.up_proj.weight"))
        b.read(f.down, n("mlp.switch_mlp.down_proj.weight"))
    else:
        # While probed, both: the checkpoint holds one.
        probing = not b.reads_weights
        if probing or kept(f.gate):
            e = lambda i, leg: n("mlp.experts.{}.{}.weight".format(i, leg))
            count = f.gate.shape[0]
            read_bank(b, f.gate, [[e(i, "gate_proj")] for i in range(count)])
            read_bank(b, f.up, [[e(i, "up_proj")] for i in range(count)])
            read_bank(b, f.down, [[e(i, "down_proj")] for i in range(count)])
        if probing or not kept(f.gate):
            read_fused(b, [f.gate, f.up], n("mlp.experts.gate_up_proj"), axis = 1)
            read_tensor(b, f.down, n("mlp.experts.down_proj"))
    read_weight(b, f.shared.gate, n("mlp.shared_expert.gate_proj.weight"), quantized = "read")
    read_weight(b, f.shared.up, n("mlp.shared_expert.up_proj.weight"), quantized = "read")
    read_weight(b, f.shared.down, n("mlp.shared_expert.down_proj.weight"), quantized = "read")
    b.read(f.shared_gate, n("mlp.shared_expert_gate.weight"))

def read_safetensors(b, s, trunk, head_name, is_mlx, tower = None, variants = [], eagle = False):
    norm = (lambda key: src(key).bias(-1.0)) if is_mlx else (lambda key: src(key))
    b.read(s.embed, trunk + "embed_tokens.weight")
    b.read_expr(s.final_norm.w, norm(trunk + "norm.weight"))
    if s.head != None:
        b.read(s.head, head_name)
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(trunk, l, leaf)
        b.read_expr(w.mixer_norm.w, norm(n("input_layernorm.weight")))
        b.read_expr(w.mlp_norm.w, norm(n("post_attention_layernorm.weight")))
        if w.attn != None:
            read_attn(b, w.attn, n, norm)
        else:
            read_gdn(b, w.gdn, n)
        if hasattr(w.mlp, "router"):
            read_routed(b, w.mlp, n, is_mlx)
        else:
            b.read(w.mlp.gate, n("mlp.gate_proj.weight"))
            b.read(w.mlp.up, n("mlp.up_proj.weight"))
            b.read(w.mlp.down, n("mlp.down_proj.weight"))
    # A format with a tower reads it as the part `vision`; one without
    # (text-only) serves without it.
    if tower != None and hasattr(s, "tower"):
        read_tower(b, s.tower, tower, is_mlx)
    read_drafts(b, s, s.final_norm.w.shape[0], eagle)
    read_dflash(b, s, s.final_norm.w.shape[0], variants)

# A Qwen3-Next checkpoint fuses its GDN's q, k, v and z: another family's.
NEXT_QKVZ = "model.layers.0.linear_attn.in_proj_qkvz.weight"

def read_qwen3_next(b, s, c):
    """Qwen3-Next's release: each GDN's q, k, v and z fused head by head
    (`in_proj_qkvz`), and its beta and alpha (`in_proj_ba`), gathered apart
    into the scan's order; routed experts expert by expert. It ships no
    vision tower and no head drafting here: those parts are not read."""
    norm = lambda key: src(key)
    b.read(s.embed, "model.embed_tokens.weight")
    b.read_expr(s.final_norm.w, norm("model.norm.weight"))
    if s.head != None:
        b.read(s.head, "lm_head.weight")
    k_w = c.k_dim
    v_g = (c.v_heads // c.k_heads) * c.v_dim
    stride = 2 * k_w + 2 * v_g
    pick = lambda at, width: [h * stride + at + i for h in range(c.k_heads) for i in range(width)]
    per = c.v_heads // c.k_heads
    ba_pick = lambda at: [h * 2 * per + at + i for h in range(c.k_heads) for i in range(per)]
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        b.read_expr(w.mixer_norm.w, norm(n("input_layernorm.weight")))
        b.read_expr(w.mlp_norm.w, norm(n("post_attention_layernorm.weight")))
        if w.attn != None:
            read_attn(b, w.attn, n, norm)
        else:
            g = w.gdn
            qkvz = n("linear_attn.in_proj_qkvz.weight")
            read_weight(b, g.in_qkv, qkvz, rows = pick(0, k_w) + pick(k_w, k_w) + pick(2 * k_w, v_g), quantized = "read")
            read_weight(b, g.in_z, qkvz, rows = pick(2 * k_w + v_g, v_g), quantized = "read")
            ba = n("linear_attn.in_proj_ba.weight")
            b.read_expr(g.in_b, src(ba).gather(0, ba_pick(0)))
            b.read_expr(g.in_a, src(ba).gather(0, ba_pick(per)))
            b.read_expr(g.conv.w, squeezed(n("linear_attn.conv1d.weight")))
            b.read(g.dt_bias, n("linear_attn.dt_bias"))
            b.read(g.a_log, n("linear_attn.A_log"))
            b.read(g.norm, n("linear_attn.norm.weight"))
            read_weight(b, g.out_proj, n("linear_attn.out_proj.weight"), quantized = "read")
        f = w.mlp
        b.read(f.router, n("mlp.gate.weight"))
        e = lambda i, leaf: n("mlp.experts.{}.{}.weight".format(i, leaf))
        count = f.gate.shape[0]
        for leg, leaf in [(f.gate, "gate_proj"), (f.up, "up_proj"), (f.down, "down_proj")]:
            read_bank(b, leg, [[e(i, leaf)] for i in range(count)])
        read_weight(b, f.shared.gate, n("mlp.shared_expert.gate_proj.weight"), quantized = "read")
        read_weight(b, f.shared.up, n("mlp.shared_expert.up_proj.weight"), quantized = "read")
        read_weight(b, f.shared.down, n("mlp.shared_expert.down_proj.weight"), quantized = "read")
        b.read(f.shared_gate, n("mlp.shared_expert_gate.weight"))

def read_gguf(b, s, c):
    """A GGUF, as llama.cpp's converters spell the family: its norms stored
    `1 + w` (read less one), its GDN's v-heads tiled where the architecture
    is `qwen35` or `qwen35moe` (or a v-grouped output says so), each reordered
    to the scan's blocks. No GGUF spelling of a tower or an MTP head is
    settled: those parts are not read, and serving one from a GGUF is
    refused."""
    less_one = lambda e: e.bias(-1.0)
    out_grouped = attribute_value("prism.hadamard.gdn_v_grouped") == True
    tiled = out_grouped or text_attribute("general.architecture") in ["qwen35", "qwen35moe"]

    b.read(s.embed, "token_embd.weight")
    b.read_over(s.final_norm.w, "output_norm.weight", less_one)
    if s.head != None:
        b.read(s.head, held(["output.weight", "token_embd.weight"]))

    k_w = 2 * c.k_heads * c.k_dim
    heads = c.v_heads
    width = c.v_dim
    rep = heads // c.k_heads
    untile = tiled and rep > 1
    sigma = lambda prefix, w: v_head_order(prefix, heads, w, c.k_heads, rep)

    for l, w in enumerate(s.layers):
        n = lambda leaf: "blk.{}.{}".format(l, leaf)
        b.read_over(w.mixer_norm.w, n("attn_norm.weight"), less_one)
        b.read_over(w.mlp_norm.w, held([n("ffn_norm.weight"), n("post_attention_norm.weight")]), less_one)
        if w.attn != None:
            a = w.attn
            b.read(a.qg_proj, n("attn_q.weight"))
            b.read(a.k_proj, n("attn_k.weight"))
            b.read(a.v_proj, n("attn_v.weight"))
            b.read(a.o_proj, n("attn_output.weight"))
            b.read_over(a.q_norm.w, n("attn_q_norm.weight"), less_one)
            b.read_over(a.k_norm.w, n("attn_k_norm.weight"), less_one)
        else:
            g = w.gdn
            fused = spelled([n("ssm_in.weight")])
            z_base = k_w + heads * width
            if fused != None and untile:
                rows = sigma(k_w, width) + [z_base + i for i in sigma(0, width)]
                read_fused(b, [g.in_qkv, g.in_z], fused, rows = rows)
            elif fused != None:
                read_fused(b, [g.in_qkv, g.in_z], fused)
            elif untile:
                b.read_expr(g.in_qkv, src(n("attn_qkv.weight")).gather(0, sigma(k_w, width)))
                b.read_expr(g.in_z, src(n("attn_gate.weight")).gather(0, sigma(0, width)))
            else:
                b.read(g.in_qkv, n("attn_qkv.weight"))
                b.read(g.in_z, n("attn_gate.weight"))

            fused = spelled([n("ssm_beta_alpha.weight")])
            by_head = spelled([n("ssm_ba.weight")])
            idx = sigma(0, 1)
            if by_head != None:
                # Qwen3-Next's, as its release stores it: each key head's
                # betas, then its alphas.
                at = lambda leg: [(2 * h + leg) * rep + i for h in range(c.k_heads) for i in range(rep)]
                read_fused(b, [g.in_b, g.in_a], by_head, rows = at(0) + at(1))
            elif fused != None and untile:
                read_fused(b, [g.in_b, g.in_a], fused, rows = idx + [len(idx) + i for i in idx])
            elif fused != None:
                read_fused(b, [g.in_b, g.in_a], fused)
            else:
                for leg, name in [(g.in_b, n("ssm_beta.weight")), (g.in_a, n("ssm_alpha.weight"))]:
                    if untile:
                        b.read_expr(leg, src(name).gather(0, idx))
                    else:
                        b.read(leg, name)

            if untile:
                b.read_expr(g.conv.w, src(n("ssm_conv1d.weight")).gather(0, sigma(k_w, width)))
                b.read_expr(g.dt_bias, src(n("ssm_dt.bias")).gather(0, sigma(0, 1)))
            else:
                b.read(g.conv.w, n("ssm_conv1d.weight"))
                b.read(g.dt_bias, n("ssm_dt.bias"))

            logarithm = spelled([n("ssm_a_log")])
            if logarithm != None and untile:
                b.read_expr(g.a_log, src(logarithm).gather(0, sigma(0, 1)))
            elif logarithm != None:
                b.read(g.a_log, logarithm)
            elif has(n("ssm_a")):
                a_ = src(n("ssm_a"))
                if untile:
                    a_ = a_.gather(0, sigma(0, 1))
                b.read_expr(g.a_log, a_.unary("neg_ln"))
            else:
                held([n("ssm_a_log")])

            b.read(g.norm, n("ssm_norm.weight"))
            if untile and not out_grouped:
                b.read_expr(g.out_proj, src(n("ssm_out.weight")).gather(1, sigma(0, width)))
            else:
                b.read(g.out_proj, n("ssm_out.weight"))

        f = w.mlp
        if hasattr(f, "router"):
            b.read(f.router, n("ffn_gate_inp.weight"))
            b.read(f.gate, n("ffn_gate_exps.weight"))
            b.read(f.up, n("ffn_up_exps.weight"))
            b.read(f.down, n("ffn_down_exps.weight"))
            b.read(f.shared.gate, n("ffn_gate_shexp.weight"))
            b.read(f.shared.up, n("ffn_up_shexp.weight"))
            b.read(f.shared.down, n("ffn_down_shexp.weight"))
            b.read(f.shared_gate, n("ffn_gate_inp_shexp.weight"))
        else:
            b.read(f.gate, n("ffn_gate.weight"))
            b.read(f.up, n("ffn_up.weight"))
            b.read(f.down, n("ffn_down.weight"))

def recurs(trunk):
    """Whether the first layer under `trunk` is the family's gated delta net,
    its q, k and v fused apart from its z: many families hold the table."""
    return has(trunk + "layers.0.linear_attn.norm.weight") and not has(NEXT_QKVZ)

# What the family's GGUF releases state they are: Qwen 3.5's to 3.8's dense
# and routed sizes, and Qwen3-Next.
GGUF_ARCHITECTURES = ["qwen35", "qwen35moe", "qwen3next"]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions; the block drafters of which it may hold one,
    those `m.dims.dflash` states)."""
    c = m.dims
    variants = dflash_variants(c)
    b.read_tokenizer(s.tokenizer, ["tokenizer.json", "gguf:tokenizer.ggml"])
    eagle = "eagle" in getattr(c, "drafters", [])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: recurs("model.language_model."),
            extra = lambda b, s: read_safetensors(b, s, "model.language_model.", "lm_head.weight", False, tower = "model.visual.", variants = variants, eagle = eagle),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: recurs("model."),
            extra = lambda b, s: read_safetensors(b, s, "model.", "lm_head.weight", False, variants = variants, eagle = eagle),
        ),
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: recurs("language_model.model."),
            extra = lambda b, s: read_safetensors(b, s, "language_model.model.", "language_model.lm_head.weight", True, tower = "vision_tower.", variants = variants, eagle = eagle),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has(NEXT_QKVZ),
            extra = lambda b, s: read_qwen3_next(b, s, c),
        ),
        checkpoint(
            "gguf",
            # A Bonsai GGUF is Hadamard-rotated (`prism.hadamard.*`): read
            # plainly it serves noise, so its own package reads it.
            recognizes = lambda ckpt: text_attribute("general.architecture") in GGUF_ARCHITECTURES and attribute_value("prism.hadamard.sign_values") == None,
            extra = lambda b, s: read_gguf(b, s, c),
        ),
    ]
