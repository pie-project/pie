# How a release of the Qwen 3 dense family is read onto the program
# `models/qwen3.poem` makes: Transformers' safetensors under `model.`,
# recognized by its per-head q norm and no experts (as released in bf16, as
# Qwen releases it in block FP8, as compressed-tensors stores it in
# per-channel FP8, as ModelOpt exports it in NVFP4; an AWQ or GPTQ int4
# export's codes moved as they are under a u4g64 import), and its MTP head,
# where shipped, under `mtp.`. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "plain_decoder", "read_tensor", "read_weight")

def read_mtp(b, d):
    tensor = lambda w, name: read_tensor(b, w, "mtp.{}.weight".format(name), part = "mtp")
    at = lambda leaf: getattr(d, leaf) if d != None else None
    tensor(at("embed"), "embed")
    for i in range(3):
        tensor(d.fc[i] if d != None else None, "fc.{}".format(i))
    for k in ["input_norm", "hidden_norm", "mlp_norm", "norm"]:
        tensor(at(k).w if d != None else None, k)
    for k in ["q_embed", "q_hidden", "k_embed", "k_hidden", "v_embed", "v_hidden", "o", "head"]:
        tensor(at(k), k)
    for k in ["gate", "up", "down"]:
        tensor(getattr(d.mlp, k) if d != None else None, k)

def read_hf(b, s):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    if s.head != None:
        read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, w.attn.q, n("self_attn.q_proj.weight"))
        read_weight(b, w.attn.k, n("self_attn.k_proj.weight"))
        read_weight(b, w.attn.v, n("self_attn.v_proj.weight"))
        read_weight(b, w.attn.o, n("self_attn.o_proj.weight"))
        read_weight(b, w.attn.q_norm.w, n("self_attn.q_norm.weight"))
        read_weight(b, w.attn.k_norm.w, n("self_attn.k_norm.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_weight(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))
    if hasattr(s, "mtp"):
        read_mtp(b, s.mtp)

def turns_at(theta):
    """What a Qwen configuration states of a rope turning at `theta`, under
    the key of Transformers 4 and that of 5: no weight's shape shows it."""
    return {"rope_theta": theta, "rope_parameters.rope_theta": theta}

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: plain_decoder(normed = True),
            states = turns_at(m.dims.theta),
            extra = read_hf,
        ),
    ]
