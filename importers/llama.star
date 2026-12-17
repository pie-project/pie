# How a release of the Llama family is read onto the program
# `models/llama.poem` makes: Transformers' LlamaForCausalLM,
# MistralForCausalLM and MixtralForCausalLM safetensors. Each weight is read
# under its canonical name, the path of its field in the model's state.

load("./lib/codec.star", "plain_decoder", "read_bank", "read_weight")

def read_hf(b, s):
    """Transformers' LlamaForCausalLM / MistralForCausalLM, under `model.`;
    stored `self_attn.rotary_emb.inv_freq` buffers are not read."""
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.final_norm.w, "model.norm.weight")
    read_weight(b, s.head, "lm_head.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_weight(b, w.attn_norm.w, n("input_layernorm.weight"))
        read_weight(b, w.attn.q, n("self_attn.q_proj.weight"))
        read_weight(b, w.attn.k, n("self_attn.k_proj.weight"))
        read_weight(b, w.attn.v, n("self_attn.v_proj.weight"))
        read_weight(b, w.attn.o, n("self_attn.o_proj.weight"))
        read_weight(b, w.mlp_norm.w, n("post_attention_layernorm.weight"))
        if hasattr(w.mlp, "router"):
            # Each expert's `w1` the gate, `w3` the up, `w2` the down.
            read_weight(b, w.mlp.router, n("block_sparse_moe.gate.weight"))
            e = lambda i, leg: n("block_sparse_moe.experts.{}.{}.weight".format(i, leg))
            count = w.mlp.gate.shape[0]
            for bank, leg in [(w.mlp.gate, "w1"), (w.mlp.up, "w3"), (w.mlp.down, "w2")]:
                read_bank(b, bank, [[e(i, leg)] for i in range(count)])
        else:
            read_weight(b, w.mlp.gate, n("mlp.gate_proj.weight"))
            read_weight(b, w.mlp.up, n("mlp.up_proj.weight"))
            read_weight(b, w.mlp.down, n("mlp.down_proj.weight"))

def checkpoints(b, s, m):
    """The formats a Llama-family release is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    if hasattr(s.layers[0].mlp, "router"):
        return [
            checkpoint(
                "hf",
                recognizes = lambda ckpt: (
                    has("model.embed_tokens.weight")
                    and has("model.layers.0.block_sparse_moe.gate.weight")
                    and has("model.layers.0.block_sparse_moe.experts.0.w1.weight")
                    # MiniMax M2 stores its experts so too.
                    and not has("model.layers.0.block_sparse_moe.e_score_correction_bias")
                ),
                extra = read_hf,
            ),
        ]
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: plain_decoder(),
            extra = read_hf,
        ),
    ]
