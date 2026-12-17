# How a release of the Phi-2 family is read onto the program `models/phi2.poem`
# makes: Transformers' PhiForCausalLM safetensors. Each weight is read under
# its canonical name, the path of its field in the model's state.

load("./lib/codec.star", "read_weight")

def read_linear(b, w, stem):
    read_weight(b, w.w, stem + ".weight")
    read_weight(b, w.bias, stem + ".bias")

def read_hf(b, s):
    """Transformers' PhiForCausalLM, under `model.` and `lm_head.`."""
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_linear(b, s.final_layernorm, "model.final_layernorm")
    read_linear(b, s.head, "lm_head")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.layers.{}.{}".format(l, leaf)
        read_linear(b, w.input_layernorm, n("input_layernorm"))
        read_linear(b, w.attn.q, n("self_attn.q_proj"))
        read_linear(b, w.attn.k, n("self_attn.k_proj"))
        read_linear(b, w.attn.v, n("self_attn.v_proj"))
        read_linear(b, w.attn.dense, n("self_attn.dense"))
        read_linear(b, w.mlp.fc1, n("mlp.fc1"))
        read_linear(b, w.mlp.fc2, n("mlp.fc2"))

def checkpoints(b, s, m):
    """The formats a Phi-2 release is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("model.embed_tokens.weight")
                and has("model.final_layernorm.weight")
                and has("model.layers.0.self_attn.dense.weight")
                and has("lm_head.bias")
            ),
            extra = read_hf,
        ),
    ]

