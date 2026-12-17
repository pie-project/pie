# How a release of the Llama 3.1 / 3.2 / 3.3 family is read onto the
# program `models/llama3.poem` makes: Transformers' LlamaForCausalLM
# safetensors, as released (bf16) or as NVIDIA ModelOpt exports them (FP8 a
# tensor, NVFP4), and the MTP head a checkpoint may hold beside it under
# `mtp.`. Each weight is read under its canonical name, the path of its
# field in the model's state.

load("./lib/codec.star", "plain_decoder", "read_weight")

def read_mtp(b, d):
    """The MTP head under `mtp.`, read as the part `mtp`."""
    m = lambda leaf: "mtp.{}.weight".format(leaf)
    read_weight(b, d and d.embed, m("embed"), part = "mtp")
    for i in range(3):
        read_weight(b, d and d.fc[i], m("fc.{}".format(i)), part = "mtp")
    for k in ["input_norm", "hidden_norm", "mlp_norm", "norm"]:
        read_weight(b, d and getattr(d, k).w, m(k), part = "mtp")
    for k in ["q_embed", "q_hidden", "k_embed", "k_hidden", "v_embed", "v_hidden", "o", "head"]:
        read_weight(b, d and getattr(d, k), m(k), part = "mtp")
    for k in ["gate", "up", "down"]:
        read_weight(b, d and getattr(d.mlp, k), m(k), part = "mtp")

def read_hf(b, s):
    """Transformers' LlamaForCausalLM, under `model.`: as released, or as
    ModelOpt quantizes its projections (the codec reads their scales)."""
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
        read_weight(b, w.attn.o.base, n("self_attn.o_proj.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"))
        read_weight(b, w.mlp.up, n("mlp.up_proj.weight"))
        read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))
    if hasattr(s, "mtp"):
        read_mtp(b, s.mtp)

def checkpoints(b, s, m):
    """The formats a Llama 3 release is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: plain_decoder(),
            extra = read_hf,
        ),
    ]
