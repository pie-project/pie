# How a release of the Falcon 1/2 family is read onto the program
# `models/falcon.poem` makes: Transformers' FalconForCausalLM safetensors
# under `transformer.`, whose fused QKV is `[Q | K | V]` (Falcon-7B) or
# grouped kv head by kv head (`c.new_decoder_architecture`), regathered into
# `[Q | K | V]`. Each weight is read under its canonical name, the path of its
# field in the model's state.

load("./lib/codec.star", "read_expr", "read_weight")

def read_ln(b, ln, stem):
    read_weight(b, ln.w, stem + ".weight")
    read_weight(b, ln.bias, stem + ".bias")

def grouped_qkv(c, name):
    """The fused QKV `name` stored kv head by kv head (`[kv_heads, q_per_kv
    + 2, head_dim, hidden]`), regathered into `[Q | K | V]`."""
    hd = c.head_dim
    q_per_kv = c.q_heads // c.kv_heads
    grp = (q_per_kv + 2) * hd
    q_slices = [src(name).slice(0, g * grp, q_per_kv * hd) for g in range(c.kv_heads)]
    k_slices = [src(name).slice(0, g * grp + q_per_kv * hd, hd) for g in range(c.kv_heads)]
    v_slices = [src(name).slice(0, g * grp + (q_per_kv + 1) * hd, hd) for g in range(c.kv_heads)]
    return concat(0, q_slices + k_slices + v_slices)

def read_hf(b, s, c):
    """Transformers' FalconForCausalLM, under `transformer.`."""
    read_weight(b, s.embed, "transformer.word_embeddings.weight")
    read_ln(b, s.ln_f, "transformer.ln_f")
    if s.head != None:
        read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "transformer.h.{}.{}".format(l, leaf)
        if c.single_ln:
            read_ln(b, w.input_layernorm, n("input_layernorm"))
        else:
            read_ln(b, w.ln_attn, n("ln_attn"))
            read_ln(b, w.ln_mlp, n("ln_mlp"))
        qkv = n("self_attention.query_key_value.weight")
        if c.new_decoder_architecture:
            read_expr(b, w.attn.qkv, qkv, lambda: grouped_qkv(c, qkv))
        else:
            read_weight(b, w.attn.qkv, qkv)
        read_weight(b, w.attn.dense, n("self_attention.dense.weight"))
        read_weight(b, w.mlp.dense_h_to_4h, n("mlp.dense_h_to_4h.weight"))
        read_weight(b, w.mlp.dense_4h_to_h, n("mlp.dense_4h_to_h.weight"))

def checkpoints(b, s, m):
    """The formats a Falcon release is read in, onto the model `m`."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("transformer.word_embeddings.weight")
                and has("transformer.h.0.self_attention.query_key_value.weight")
                and (
                    has("transformer.h.0.input_layernorm.weight")
                    if c.single_ln
                    else has("transformer.h.0.ln_attn.weight")
                )
                and (has("lm_head.weight") if not c.tied else True)
            ),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
