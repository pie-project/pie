# How a release of MiniMax-M2.5 or M2.7 is read onto the program
# `models/minimax_m2.poem` makes: the release's safetensors under `model.`, as
# MiniMax ships it (128-square block FP8) or as NVIDIA's ModelOpt exports it
# (NVFP4 experts). Its experts are kept as the release stores them, never
# read otherwise. Each weight is read under its canonical name, the path of
# its field in the model's state.

load("./lib/codec.star", "kept", "read_bank", "read_weight")

def read(b, s):
    """The release's names under `model.`: each expert's `w1` (gate), `w3`
    (up) and `w2` (down) apart, kept as the release stores them."""
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        a = w.attn
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        for p, name in [(a.q, "q_proj"), (a.k, "k_proj"), (a.v, "v_proj"), (a.o, "o_proj")]:
            read_weight(b, p, n("self_attn.{}.weight".format(name)))
        read_weight(b, a.q_norm.w, n("self_attn.q_norm.weight"))
        read_weight(b, a.k_norm.w, n("self_attn.k_norm.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        read_weight(b, w.router, n("block_sparse_moe.gate.weight"))
        read_weight(b, w.bias, n("block_sparse_moe.e_score_correction_bias"))
        e = lambda i, leg: n("block_sparse_moe.experts.{}.{}.weight".format(i, leg))
        for bank, leg in [(w.gate, "w1"), (w.up, "w3"), (w.down, "w2")]:
            if b.reads_weights and not kept(bank):
                fail("`{}`: MiniMax-M2 is released FP8 and exported NVFP4; this deployment reads its experts as {}".format(bank.name, bank.dtype))
            read_bank(b, bank, [[e(i, leg)] for i in range(bank.shape[0])])

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [checkpoint(
        "hf",
        recognizes = lambda ckpt: has("model.layers.0.block_sparse_moe.e_score_correction_bias"),
        extra = read,
    )]
