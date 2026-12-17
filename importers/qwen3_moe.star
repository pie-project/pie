# How a release of Qwen 3 MoE is read onto the program `models/qwen3_moe.poem`
# makes: under `model.`, recognized by its per-head q norm and its first
# expert (Transformers' safetensors, each expert apart: as released in bf16,
# as Qwen releases it in block FP8, as ModelOpt exports it in NVFP4) or its
# stacked `switch_mlp` (mlx_lm's). A miniature reads the first layers and
# experts. Each weight is read under its canonical name, the path of its
# field in the model's state.

load("./lib/codec.star", "read_bank", "read_weight")
load("./lib/rope.star", "turns_at")

def read_trunk(b, s, n):
    read_weight(b, s.attn_norm.w, n("input_layernorm.weight"))
    read_weight(b, s.attn.q, n("self_attn.q_proj.weight"))
    read_weight(b, s.attn.k, n("self_attn.k_proj.weight"))
    read_weight(b, s.attn.v, n("self_attn.v_proj.weight"))
    read_weight(b, s.attn.o, n("self_attn.o_proj.weight"))
    read_weight(b, s.attn.q_norm.w, n("self_attn.q_norm.weight"))
    read_weight(b, s.attn.k_norm.w, n("self_attn.k_norm.weight"))
    read_weight(b, s.mlp_norm.w, n("post_attention_layernorm.weight"))
    read_weight(b, s.router, n("mlp.gate.weight"))

def read_hf(b, s, mlx):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_trunk(b, w, n)
        if mlx:
            for leg, name in [(w.gate, "gate_proj"), (w.up, "up_proj"), (w.down, "down_proj")]:
                b.read(leg, n("mlp.switch_mlp.{}.weight".format(name)))
        else:
            e = lambda i, leaf: n("mlp.experts.{}.{}.weight".format(i, leaf))
            count = w.gate.shape[0]
            for leg, name in [(w.gate, "gate_proj"), (w.up, "up_proj"), (w.down, "down_proj")]:
                read_bank(b, leg, [[e(i, name)] for i in range(count)])

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.layers.0.self_attn.q_norm.weight") and has("model.layers.0.mlp.experts.0.down_proj.weight"),
            states = turns_at(m.dims.theta),
            extra = lambda b, s: read_hf(b, s, False),
        ),
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: has("model.layers.0.self_attn.q_norm.weight") and has("model.layers.0.mlp.switch_mlp.down_proj.weight"),
            states = turns_at(m.dims.theta),
            extra = lambda b, s: read_hf(b, s, True),
        ),
    ]
