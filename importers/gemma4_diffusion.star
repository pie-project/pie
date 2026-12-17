# How a release of DiffusionGemma is read onto the program
# `models/gemma4_diffusion.poem` makes. Its routed experts are read as Gemma
# 4's are (`./lib/experts.star`).

load("./lib/codec.star", "read_tensor")
load("./lib/experts.star", "read_routed")

# A DiffusionGemma checkpoint is laid out as Hugging Face safetensors under
# `model.decoder.`.

TRUNK = "model.decoder."

def read_hf(b, s, c):
    read = lambda w, name: read_tensor(b, w, name)
    at = lambda leaf: TRUNK + leaf
    read(s.embed, at("embed_tokens.weight"))
    read(s.final_norm.w, at("norm.weight"))
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}layers.{}.{}".format(TRUNK, l, leaf)
        read(w.attn_norm.w, n("input_layernorm.weight"))
        read(w.post_attn_norm.w, n("post_attention_layernorm.weight"))
        read(w.pre_ffw_norm.w, n("pre_feedforward_layernorm.weight"))
        read(w.post_ffw_norm.w, n("post_feedforward_layernorm.weight"))
        read(w.attn.q_norm.w, n("self_attn.q_norm.weight"))
        read(w.attn.k_norm.w, n("self_attn.k_norm.weight"))
        k = n("self_attn.k_proj.weight")
        v = n("self_attn.v_proj.weight")
        read(w.attn.q, n("self_attn.q_proj.weight"))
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
        read_routed(b, w.moe, n, c.hidden)
        read(w.scalar, n("layer_scalar"))
    sc = s.self_cond
    read(sc.pre_norm.w, at("self_conditioning.pre_norm.weight"))
    read(sc.mlp.gate, at("self_conditioning.gate_proj.weight"))
    read(sc.mlp.up, at("self_conditioning.up_proj.weight"))
    read(sc.mlp.down, at("self_conditioning.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has(TRUNK + "self_conditioning.pre_norm.weight"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
