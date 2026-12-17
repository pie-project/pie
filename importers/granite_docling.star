# How a release of Granite-Docling-v2 is read onto the program
# `models/granite_docling.poem` makes: its safetensors, the text model under
# `model.text_model.`, the SigLIP tower and its DeepStack mergers, and the MTP
# head under `mtp.` where the program drafts by it. Each weight is read under
# its canonical name, the path of its field in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor", "read_weight")

def pick(m, f):
    return getattr(m, f) if m != None else None

def read_tower(b, t):
    """The tower `t` (None where the part is cut) from `model.vision_model.`."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    weight = lambda w, name: read_weight(b, w, name, part = "vision")
    p = lambda leaf: "model.vision_model." + leaf

    def biased(m, stem):
        weight(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def ln(m, stem):
        tensor(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    patch = p("embeddings.patch_embedding.weight")
    pe = pick(pick(t, "patch_embed"), "w")
    read_expr(b, pe, patch, lambda: src(patch).transmute(pe.shape, stored(patch)), part = "vision")
    tensor(pick(pick(t, "patch_embed"), "bias"), p("embeddings.patch_embedding.bias"))
    tensor(pick(t, "pos_embed"), p("embeddings.position_embedding.weight"))
    for i, blk in enumerate(t.blocks if t != None else []):
        bn = lambda leaf: p("encoder.layers.{}.{}".format(i, leaf))
        ln(blk.norm1, bn("layer_norm1"))
        biased(blk.q_proj, bn("self_attn.q_proj"))
        biased(blk.k_proj, bn("self_attn.k_proj"))
        biased(blk.v_proj, bn("self_attn.v_proj"))
        biased(blk.out_proj, bn("self_attn.out_proj"))
        ln(blk.norm2, bn("layer_norm2"))
        biased(blk.fc1, bn("mlp.fc1"))
        biased(blk.fc2, bn("mlp.fc2"))
    for i, dm in enumerate(t.deepstack if t != None else []):
        dn = lambda leaf: p("connector.coarse.deepstack_mergers.{}.{}".format(i, leaf))
        ln(dm.norm, dn("layer_norm"))
        biased(dm.linear_1, dn("linear_1"))
        biased(dm.linear_2, dn("linear_2"))
    ln(pick(t, "post_norm"), p("post_layernorm"))
    ln(pick(t, "ln_in"), p("connector.ln_in"))
    weight(pick(t, "coarse_proj"), p("connector.coarse.projection.weight"))
    ln(pick(t, "ln_mid"), p("connector.ln_mid"))
    weight(pick(t, "mlp_fc2"), p("connector.mlp_fc2.weight"))
    ln(pick(t, "ln_out"), p("connector.ln_out"))

def read_mtp(b, layers):
    """The MTP head's `layers` (None where the part is cut) from `mtp.`."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "mtp")
    weight = lambda w, name: read_weight(b, w, name, part = "mtp")
    for i, ml in enumerate(layers if layers != None else []):
        mn = lambda leaf: "mtp.layers.{}.{}".format(i, leaf)
        tensor(ml.enorm.w, mn("enorm.weight"))
        tensor(ml.hnorm.w, mn("hnorm.weight"))
        weight(ml.eh_proj, mn("eh_proj.weight"))
        tensor(ml.attn_norm.w, mn("input_layernorm.weight"))
        weight(ml.attn.q_proj, mn("self_attn.q_proj.weight"))
        weight(ml.attn.k_proj, mn("self_attn.k_proj.weight"))
        weight(ml.attn.v_proj, mn("self_attn.v_proj.weight"))
        weight(ml.attn.o_proj, mn("self_attn.o_proj.weight"))
        tensor(ml.mlp_norm.w, mn("post_attention_layernorm.weight"))
        weight(ml.mlp.gate, mn("mlp.gate_proj.weight"))
        weight(ml.mlp.up, mn("mlp.up_proj.weight"))
        weight(ml.mlp.down, mn("mlp.down_proj.weight"))
        tensor(ml.post_norm.w, mn("post_norm.weight"))

def read_hf(b, s):
    read_weight(b, s.embed, "model.text_model.embed_tokens.weight")
    b.read(s.final_norm.w, "model.text_model.norm.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.text_model.layers.{}.{}".format(l, leaf)
        b.read(w.attn_norm.w, n("input_layernorm.weight"))
        b.read(w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.attn.q_proj, n("self_attn.q_proj.weight"))
        read_weight(b, w.attn.k_proj, n("self_attn.k_proj.weight"))
        read_weight(b, w.attn.v_proj, n("self_attn.v_proj.weight"))
        read_weight(b, w.attn.o_proj, n("self_attn.o_proj.weight"))
        read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_weight(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))
    read_tower(b, s.tower)
    read_mtp(b, s.mtp)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.text_model.embed_tokens.weight"),
            extra = read_hf,
        ),
    ]
