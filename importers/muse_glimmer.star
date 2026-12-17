# How a release of Muse Glimmer is read onto the program
# `models/muse_glimmer.poem` makes: Hugging Face's names (the text model
# under `model.language_model.`) or MLX's (under `language_model.model.`,
# its projections as stored). Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "read_weight")

def read_glimmer(b, s, trunk, lm_head):
    t = lambda leaf: trunk + leaf
    rd = lambda w, name: read_weight(b, w, name, quantized = "read")
    rd(s.embed, t("embed_tokens.weight"))
    rd(s.final_norm.w, t("norm.weight"))
    rd(s.lm_head, lm_head)
    for l, w in enumerate(s.layers):
        n = lambda leaf: t("layers.{}.{}".format(l, leaf))
        rd(w.attn_norm.w, n("input_layernorm.weight"))
        rd(w.post_attn_norm.w, n("post_attention_layernorm.weight"))
        rd(w.pre_ffw_norm.w, n("pre_feedforward_layernorm.weight"))
        rd(w.post_ffw_norm.w, n("post_feedforward_layernorm.weight"))
        rd(w.q, n("self_attn.q_proj.weight"))
        rd(w.k, n("self_attn.k_proj.weight"))
        rd(w.v, n("self_attn.v_proj.weight"))
        rd(w.gate, n("self_attn.gate_proj.weight"))
        rd(w.o_proj, n("self_attn.o_proj.weight"))
        rd(w.mlp.gate, n("mlp.gate_proj.weight"))
        rd(w.mlp.up, n("mlp.up_proj.weight"))
        rd(w.mlp.down, n("mlp.down_proj.weight"))

def gated(trunk):
    """Whether the first layer under `trunk` gates its attention beside a
    dense MLP: Muse Spark's gates it beside experts, and every multimodal
    release under these prefixes holds the table."""
    first = trunk + "layers.0."
    return has(first + "self_attn.gate_proj.weight") and has(first + "mlp.gate_proj.weight")

def checkpoints(b, s, m):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: gated("model.language_model."),
            extra = lambda b, s: read_glimmer(b, s, "model.language_model.", "lm_head.weight"),
        ),
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: gated("language_model.model."),
            extra = lambda b, s: read_glimmer(b, s, "language_model.model.", "language_model.lm_head.weight"),
        ),
    ]
