# How a release of the Gemma 4 family is read onto the program
# `models/gemma4.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened", "read_bank", "read_expr", "read_fused", "read_tensor")

# A Gemma 4 checkpoint: Hugging Face (`transformers`) and MLX
# (`mlx_lm`) safetensors, and GGUF. A drafter shipped apart is merged in
# under `aux.`.

HF = struct(
    trunk = "model.language_model.",
    vision = "model.vision_tower.",
    embed_vision = "model.embed_vision.embedding_projection.weight",
)

MLX = struct(
    trunk = "language_model.model.",
    vision = "vision_tower.",
    embed_vision = "embed_vision.embedding_projection.weight",
)

def read_routed(b, x, n, hidden):
    """Routed experts: modelopt's NVFP4 export expert by expert,
    Transformers' fused banks (plain or quantized), or MLX's `switch_glu`."""
    read = lambda w, name: read_tensor(b, w, name)
    count = x.gate.shape[0]
    b.read_expr(x.router_norm.w, src(n("router.scale")).scale(powf32(hidden, -0.5)))
    read(x.router, n("router.proj.weight"))
    read(x.per_expert_scale, n("router.per_expert_scale"))
    read(x.pre_ffw_norm_2.w, n("pre_feedforward_layernorm_2.weight"))
    read(x.post_ffw_norm_1.w, n("post_feedforward_layernorm_1.weight"))
    read(x.post_ffw_norm_2.w, n("post_feedforward_layernorm_2.weight"))
    fused = n("experts.gate_up_proj")
    fused_quantized = n("experts.gate_up_proj.weight")
    modelopt = has(n("experts.0.gate_proj.weight_scale"))
    # While probed, every spelling: the checkpoint holds one.
    probing = not b.reads_weights
    if probing or modelopt:
        e = lambda i, leg: n("experts.{}.{}_proj.weight".format(i, leg))
        for w, leg in [(x.gate, "gate"), (x.up, "up"), (x.down, "down")]:
            read_bank(b, w, [[e(i, leg)] for i in range(count)])
    if probing or (not modelopt and has(fused)):
        read_fused(b, [x.gate, x.up], fused, axis = 1)
        read(x.down, n("experts.down_proj"))
    if probing or (not modelopt and not has(fused) and has(fused_quantized)):
        read_fused(b, [x.gate, x.up], fused_quantized, axis = 1)
        read(x.down, n("experts.down_proj.weight"))
    if probing or (not modelopt and not has(fused) and not has(fused_quantized)):
        read(x.gate, n("experts.switch_glu.gate_proj.weight"))
        read(x.up, n("experts.switch_glu.up_proj.weight"))
        read(x.down, n("experts.switch_glu.down_proj.weight"))

def read_tower(b, t, layout):
    """The vision tower, as the part `vision`."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    flat = lambda w, name: read_expr(b, w, name, lambda: flattened(name, w.shape, broadcast = True), part = "vision")
    v = lambda leaf: layout.vision + leaf
    tensor(t.patch_embed if t != None else None, v("patch_embedder.input_proj.weight"))
    flat(t.pos_embed if t != None else None, v("patch_embedder.position_embedding_table"))
    tensor(t.projection if t != None else None, layout.embed_vision)
    if t != None and t.std != None:
        tensor(t.std.bias, v("std_bias"))
        tensor(t.std.scale, v("std_scale"))
    for l, blk in enumerate(t.blocks if t != None else []):
        n = lambda leaf: v("encoder.layers.{}.{}".format(l, leaf))
        for w, name in [
            (blk.attn_norm.w, n("input_layernorm.weight")),
            (blk.post_attn_norm.w, n("post_attention_layernorm.weight")),
            (blk.pre_ffw_norm.w, n("pre_feedforward_layernorm.weight")),
            (blk.post_ffw_norm.w, n("post_feedforward_layernorm.weight")),
            (blk.q_norm.w, n("self_attn.q_norm.weight")),
            (blk.k_norm.w, n("self_attn.k_norm.weight")),
        ]:
            tensor(w, name)
        for cl, stem in [
            (blk.q, n("self_attn.q_proj")),
            (blk.k, n("self_attn.k_proj")),
            (blk.v, n("self_attn.v_proj")),
            (blk.o, n("self_attn.o_proj")),
            (blk.gate, n("mlp.gate_proj")),
            (blk.up, n("mlp.up_proj")),
            (blk.down, n("mlp.down_proj")),
        ]:
            tensor(cl.bank, stem + ".linear.weight")
            if cl.clip != None:
                k = cl.clip
                for w, suffix in [
                    (k.in_lo, "input_min"),
                    (k.in_hi, "input_max"),
                    (k.out_lo, "output_min"),
                    (k.out_hi, "output_max"),
                ]:
                    flat(w, stem + "." + suffix)

def read_eagle(b, a):
    """E4B's EAGLE head under `aux.`, as the part `eagle`."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "eagle")
    fc = "aux.fc.weight"
    half = lambda: a.fc_embed.shape[1]
    read_expr(b, a.fc_embed if a != None else None, fc, lambda: src(fc).slice(1, 0, half()), part = "eagle")
    read_expr(b, a.fc_hidden if a != None else None, fc, lambda: src(fc).slice(1, half(), half()), part = "eagle")
    n = lambda leaf: "aux.layers.0." + leaf
    at = lambda f: f(a) if a != None else None
    for w, name in [
        (at(lambda a: a.attn_norm.w), n("input_layernorm.weight")),
        (at(lambda a: a.post_attn_norm.w), n("post_attention_layernorm.weight")),
        (at(lambda a: a.pre_ffw_norm.w), n("pre_feedforward_layernorm.weight")),
        (at(lambda a: a.post_ffw_norm.w), n("post_feedforward_layernorm.weight")),
        (at(lambda a: a.attn.q_norm.w), n("self_attn.q_norm.weight")),
        (at(lambda a: a.attn.k_norm.w), n("self_attn.k_norm.weight")),
        (at(lambda a: a.attn.q), n("self_attn.q_proj.weight")),
        (at(lambda a: a.attn.k), n("self_attn.k_proj.weight")),
        (at(lambda a: a.attn.v), n("self_attn.v_proj.weight")),
        (at(lambda a: a.attn.o), n("self_attn.o_proj.weight")),
        (at(lambda a: a.mlp.gate), n("mlp.gate_proj.weight")),
        (at(lambda a: a.mlp.up), n("mlp.up_proj.weight")),
        (at(lambda a: a.mlp.down), n("mlp.down_proj.weight")),
    ]:
        tensor(w, name)

def read_assistant(b, a, readings):
    """The MTP assistant under `aux.`, as the part `mtp`: its pre-projection
    one tensor or two (its embedding's and its hidden state's)."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "mtp")
    at = lambda f: f(a) if a != None else None
    split = has("aux.pre_projection_embed.weight")
    probing = not b.reads_weights
    names = ["aux.pre_projection_embed.weight", "aux.pre_projection_hidden.weight"]
    if probing or split:
        read_expr(b, at(lambda a: a.pre), names, lambda: concat(1, [src(x) for x in names]), part = "mtp")
    if probing or not split:
        tensor(at(lambda a: a.pre), "aux.pre_projection.weight")
    tensor(at(lambda a: a.post), "aux.post_projection.weight")
    tensor(at(lambda a: a.embed), "aux.model.embed_tokens.weight")
    tensor(at(lambda a: a.norm.w), "aux.model.norm.weight")
    for l in range(len(readings)):
        w = a.layers[l] if a != None else None
        n = lambda leaf: "aux.model.layers.{}.{}".format(l, leaf)
        wt = lambda f: f(w) if w != None else None
        for leaf, name in [
            (wt(lambda w: w.attn_norm.w), n("input_layernorm.weight")),
            (wt(lambda w: w.post_attn_norm.w), n("post_attention_layernorm.weight")),
            (wt(lambda w: w.pre_ffw_norm.w), n("pre_feedforward_layernorm.weight")),
            (wt(lambda w: w.post_ffw_norm.w), n("post_feedforward_layernorm.weight")),
            (wt(lambda w: w.attn.q_norm.w), n("self_attn.q_norm.weight")),
            (wt(lambda w: w.attn.q), n("self_attn.q_proj.weight")),
            (wt(lambda w: w.attn.o), n("self_attn.o_proj.weight")),
            (wt(lambda w: w.scalar), n("layer_scalar")),
            (wt(lambda w: w.mlp.gate), n("mlp.gate_proj.weight")),
            (wt(lambda w: w.mlp.up), n("mlp.up_proj.weight")),
            (wt(lambda w: w.mlp.down), n("mlp.down_proj.weight")),
        ]:
            tensor(leaf, name)

def read_dflash(b, d, taps, windows):
    """The DFlash head under `aux.`, as the part `dflash`: its norms stored
    as their multipliers, its fused `fc` one slice a tap."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "dflash")
    norm = lambda w, name: read_expr(b, w, name, lambda: src(name).bias(-1.0), part = "dflash")
    at = lambda f: f(d) if d != None else None
    norm(at(lambda d: d.hidden_norm.w), "aux.hidden_norm.weight")
    for i in range(taps):
        fc = at(lambda d: d.fc[i])
        read_expr(b, fc, "aux.fc.weight", lambda: src("aux.fc.weight").slice(1, fc.shape[1] * i, fc.shape[1]), part = "dflash")
    for l in range(windows):
        block = d.blocks[l] if d != None else None
        n = lambda leaf: "aux.layers.{}.{}".format(l, leaf)
        bt = lambda f: f(block) if block != None else None
        norm(bt(lambda k: k.mixer_norm.w), n("input_layernorm.weight"))
        tensor(bt(lambda k: k.attn.q_proj), n("self_attn.q_proj.weight"))
        tensor(bt(lambda k: k.attn.k_proj), n("self_attn.k_proj.weight"))
        tensor(bt(lambda k: k.attn.v_proj), n("self_attn.v_proj.weight"))
        tensor(bt(lambda k: k.attn.o_proj), n("self_attn.o_proj.weight"))
        norm(bt(lambda k: k.attn.q_norm.w), n("self_attn.q_norm.weight"))
        norm(bt(lambda k: k.attn.k_norm.w), n("self_attn.k_norm.weight"))
        norm(bt(lambda k: k.mlp_norm.w), n("post_attention_layernorm.weight"))
        tensor(bt(lambda k: k.mlp.gate), n("mlp.gate_proj.weight"))
        tensor(bt(lambda k: k.mlp.up), n("mlp.up_proj.weight"))
        tensor(bt(lambda k: k.mlp.down), n("mlp.down_proj.weight"))
    norm(at(lambda d: d.norm.w), "aux.norm.weight")

def read_safetensors(b, s, c, layout):
    read = lambda w, name: read_tensor(b, w, name)
    at = lambda leaf: layout.trunk + leaf
    read(s.embed, at("embed_tokens.weight"))
    read(s.final_norm.w, at("norm.weight"))

    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(layout.trunk, l, leaf)
        read(w.attn_norm.w, n("input_layernorm.weight"))
        read(w.post_attn_norm.w, n("post_attention_layernorm.weight"))
        read(w.pre_ffw_norm.w, n("pre_feedforward_layernorm.weight"))
        read(w.post_ffw_norm.w, n("post_feedforward_layernorm.weight"))
        read(w.attn.q_norm.w, n("self_attn.q_norm.weight"))
        read(w.attn.q, n("self_attn.q_proj.weight"))
        if hasattr(w.attn, "k"):
            read(w.attn.k_norm.w, n("self_attn.k_norm.weight"))
            k = n("self_attn.k_proj.weight")
            v = n("self_attn.v_proj.weight")
            read(w.attn.k, k)
            # A layer whose values are its keys stores no `v_proj`.
            probing = not b.reads_weights
            if probing or has(v):
                read(w.attn.v, v)
            if probing or not has(v):
                read(w.attn.v, k)
        read(w.attn.o, n("self_attn.o_proj.weight"))
        read(w.mlp.gate, n("mlp.gate_proj.weight"))
        read(w.mlp.up, n("mlp.up_proj.weight"))
        read(w.mlp.down, n("mlp.down_proj.weight"))
        if w.moe != None:
            read_routed(b, w.moe, n, c.hidden)
        if w.scalar != None:
            read(w.scalar, n("layer_scalar"))

    if s.ple != None:
        ple = s.ple
        rows = ple.model_proj.shape[0]
        name = at("per_layer_model_projection.weight")
        # A miniature reads the first of its release's layers' rows.
        if b.reads_weights and has(name) and shape(name)[0] != rows:
            b.read_expr(ple.model_proj, src(name).slice(0, 0, rows))
        else:
            read(ple.model_proj, name)
        read(ple.model_norm.w, at("per_layer_projection_norm.weight"))
        for l, p in enumerate(ple.per_layer):
            n = lambda leaf: "{}layers.{}.{}".format(layout.trunk, l, leaf)
            b.read_columns(p.table, at("embed_tokens_per_layer.weight"), l * c.ple_dim, c.ple_dim)
            read(p.gate, n("per_layer_input_gate.weight"))
            read(p.proj, n("per_layer_projection.weight"))
            read(p.norm.w, n("post_per_layer_input_norm.weight"))
            read(p.scalar, n("layer_scalar"))

    if hasattr(s, "tower"):
        read_tower(b, s.tower, layout)
    if hasattr(s, "draft"):
        read_eagle(b, s.draft)
    if hasattr(s, "assistant"):
        read_assistant(b, s.assistant, c.assistant.readings)
    if hasattr(s, "dflash"):
        read_dflash(b, s.dflash, len(c.dflash.taps), len(c.dflash.windows))

def read_gguf(b, s, c):
    """A GGUF's trunk: no tower, no drafter, no routed experts (no GGUF
    spelling of those is settled)."""
    read = lambda w, name: read_tensor(b, w, name)
    for w in s.layers:
        if w.moe != None:
            fail("this model routes its feedforward through experts and no GGUF spelling of gemma 4's `experts.switch_glu.*` or `router.*` is settled; import it from the safetensors checkpoint")
    table = "per_layer_token_embd.weight"
    if s.ple != None and b.reads_weights and has(table) and stored(table).raw == None:
        fail("`{}` is stored quantized, and each layer's columns are cut from it as plain values alone; import a bf16 GGUF or the safetensors release".format(table))
    read(s.embed, "token_embd.weight")
    read(s.final_norm.w, "output_norm.weight")
    for l, w in enumerate(s.layers):
        blk = lambda leaf: "blk.{}.{}".format(l, leaf)
        read(w.attn_norm.w, blk("attn_norm.weight"))
        read(w.post_attn_norm.w, blk("post_attention_norm.weight"))
        read(w.pre_ffw_norm.w, blk("ffn_norm.weight"))
        read(w.post_ffw_norm.w, blk("post_ffw_norm.weight"))
        read(w.attn.q_norm.w, blk("attn_q_norm.weight"))
        read(w.attn.q, blk("attn_q.weight"))
        if hasattr(w.attn, "k"):
            read(w.attn.k_norm.w, blk("attn_k_norm.weight"))
            read(w.attn.k, blk("attn_k.weight"))
            # A layer whose values are its keys stores no `attn_v`.
            v = blk("attn_v.weight")
            probing = not b.reads_weights
            if probing or has(v):
                read(w.attn.v, v)
            if probing or not has(v):
                read(w.attn.v, blk("attn_k.weight"))
        read(w.attn.o, blk("attn_output.weight"))
        read(w.mlp.gate, blk("ffn_gate.weight"))
        read(w.mlp.up, blk("ffn_up.weight"))
        read(w.mlp.down, blk("ffn_down.weight"))
        if w.scalar != None:
            read(w.scalar, blk("layer_output_scale.weight"))
    if s.ple != None:
        ple = s.ple
        read(ple.model_proj, "per_layer_model_proj.weight")
        read(ple.model_norm.w, "per_layer_proj_norm.weight")
        for l, p in enumerate(ple.per_layer):
            read_expr(b, p.table, table, lambda: src(table).slice(1, l * c.ple_dim, c.ple_dim))
            read(p.gate, "blk.{}.inp_gate.weight".format(l))
            read(p.proj, "blk.{}.proj.weight".format(l))
            read(p.norm.w, "blk.{}.post_norm.weight".format(l))
            read(p.scalar, "blk.{}.layer_output_scale.weight".format(l))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json", "gguf:tokenizer.ggml"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has(HF.trunk + "layers.0.layer_scalar"),
            extra = lambda b, s: read_safetensors(b, s, c, HF),
        ),
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: has(MLX.trunk + "layers.0.layer_scalar"),
            extra = lambda b, s: read_safetensors(b, s, c, MLX),
        ),
        checkpoint(
            "gguf",
            recognizes = lambda ckpt: text_attribute("general.architecture") == "gemma4",
            extra = lambda b, s: read_gguf(b, s, c),
        ),
    ]
