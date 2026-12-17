# How a release of Unlimited-OCR or Unlimited-SVG is read onto the program
# `models/unlimited_ocr.poem` makes: Baidu's safetensors, the DeepSeek-V2
# trunk under `model.`, the DeepEncoder's SAM and CLIP towers and its projector
# beside. Each weight is read under its canonical name, the path of its field
# in the model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_tensor", "read_weight")

def pick(m, f):
    return getattr(m, f) if m != None else None

def per_head(name, heads):
    """A relative-position table `[rel, hd]` as the block-diagonal
    `[heads * rel, heads * hd]` that scores each head's query against it."""
    rel, hd = shape(name)
    enc = stored(name)
    rows = []
    for h in range(heads):
        parts = [src(name)]
        if h > 0:
            parts = [fill(0.0, [rel, h * hd], enc)] + parts
        if h < heads - 1:
            parts = parts + [fill(0.0, [rel, (heads - 1 - h) * hd], enc)]
        rows.append(concat(1, parts))
    return concat(0, rows)

def on_grid(name, grid, block):
    """CLIP's `[1 + n * n, width]` position table as a `grid * grid` one
    each patch row reads at its own position: a block's first row the entry
    of its block, every other row the class entry."""
    side = grid // block
    at = []
    for h in range(grid):
        for w in range(grid):
            first = h % block == 0 and w % block == 0
            at.append(1 + (h // block) * side + w // block if first else 0)
    return src(name).gather(0, at)

def read_tower(b, t, v):
    """The tower `t` (None where the part is cut): SAM under
    `model.sam_model.`, CLIP under `model.vision_model.`, the projector and
    the newline and separator rows beside."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    weight = lambda w, name: read_weight(b, w, name, part = "vision")
    expr = lambda w, name, e: read_expr(b, w, name, e, part = "vision")
    sam = lambda leaf: "model.sam_model." + leaf
    clip = lambda leaf: "model.vision_model." + leaf

    def ln(m, stem):
        tensor(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def biased(m, stem):
        weight(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def flat(w, name):
        expr(w, name, lambda: flattened(name, w.shape))

    flat(pick(pick(t, "patch_embed"), "w"), sam("patch_embed.proj.weight"))
    tensor(pick(pick(t, "patch_embed"), "bias"), sam("patch_embed.proj.bias"))
    flat(pick(t, "sam_pos"), sam("pos_embed"))
    blocks = t.sam_blocks if t != None else []
    for i, blk in enumerate(blocks):
        bn = lambda leaf: sam("blocks.{}.{}".format(i, leaf))
        ln(blk.norm1, bn("norm1"))
        biased(blk.qkv, bn("attn.qkv"))
        if blk.k_bias != None:
            qkv_bias = bn("attn.qkv.bias")
            expr(blk.k_bias, qkv_bias, lambda: src(qkv_bias).slice(0, v.sam_hidden, v.sam_hidden))
            expr(blk.v_bias, qkv_bias, lambda: src(qkv_bias).slice(0, 2 * v.sam_hidden, v.sam_hidden))
        rel_h, rel_w = bn("attn.rel_pos_h"), bn("attn.rel_pos_w")
        expr(blk.rel_h, rel_h, lambda: per_head(rel_h, v.sam_heads))
        expr(blk.rel_w, rel_w, lambda: per_head(rel_w, v.sam_heads))
        biased(blk.out, bn("attn.proj"))
        ln(blk.norm2, bn("norm2"))
        biased(blk.fc1, bn("mlp.lin1"))
        biased(blk.fc2, bn("mlp.lin2"))
    flat(pick(t, "neck0"), sam("neck.0.weight"))
    ln(pick(t, "neck1"), sam("neck.1"))
    flat(pick(t, "neck2"), sam("neck.2.weight"))
    ln(pick(t, "neck3"), sam("neck.3"))
    flat(pick(t, "net2"), sam("net_2.weight"))
    flat(pick(t, "net3"), sam("net_3.weight"))
    tensor(pick(t, "cls"), clip("embeddings.class_embedding"))
    pos = clip("embeddings.position_embedding.weight")
    expr(pick(t, "clip_pos"), pos, lambda: on_grid(pos, v.grid, v.block))
    ln(pick(t, "pre_norm"), clip("pre_layrnorm"))
    for i, blk in enumerate(t.clip_blocks if t != None else []):
        bn = lambda leaf: clip("transformer.layers.{}.{}".format(i, leaf))
        ln(blk.norm1, bn("layer_norm1"))
        biased(blk.qkv, bn("self_attn.qkv_proj"))
        biased(blk.out, bn("self_attn.out_proj"))
        ln(blk.norm2, bn("layer_norm2"))
        biased(blk.fc1, bn("mlp.fc1"))
        biased(blk.fc2, bn("mlp.fc2"))
    biased(pick(t, "projector"), "model.projector.layers")
    tensor(pick(t, "newline"), "model.image_newline")
    tensor(pick(t, "separator"), "model.view_seperator")

def read_hf(b, s, c):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    b.read(s.final_norm.w, "model.norm.weight")
    read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        b.read(w.attn_norm.w, n("input_layernorm.weight"))
        b.read(w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.attn.q_proj, n("self_attn.q_proj.weight"))
        read_weight(b, w.attn.k_proj, n("self_attn.k_proj.weight"))
        read_weight(b, w.attn.v_proj, n("self_attn.v_proj.weight"))
        read_weight(b, w.attn.o_proj, n("self_attn.o_proj.weight"))
        f = w.mlp
        if not hasattr(f, "router"):
            read_weight(b, f.gate, n("mlp.gate_proj.weight"))
            read_weight(b, f.up, n("mlp.up_proj.weight"))
            read_weight(b, f.down, n("mlp.down_proj.weight"))
        else:
            read_weight(b, f.router, n("mlp.gate.weight"))
            experts = f.gate.shape[0]
            for bank, leaf in [(f.gate, "gate_proj"), (f.up, "up_proj"), (f.down, "down_proj")]:
                # Each expert's leg joined on the rows, read at the stored
                # encoding and laid as the bank: as the older package reads it.
                names = [n("mlp.experts.{}.{}.weight".format(e, leaf)) for e in range(experts)]
                read_expr(b, bank, names, lambda: concat(0, [src(k) for k in names]).transmute(list(bank.shape), stored(names[0])))
            read_weight(b, f.shared.gate, n("mlp.shared_experts.gate_proj.weight"))
            read_weight(b, f.shared.up, n("mlp.shared_experts.up_proj.weight"))
            read_weight(b, f.shared.down, n("mlp.shared_experts.down_proj.weight"))
    read_tower(b, s.tower, c.vision)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.embed_tokens.weight") and has("model.sam_model.neck.0.weight"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
