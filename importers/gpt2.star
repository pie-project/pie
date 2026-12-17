# How a release of the GPT-2 family is read onto the program
# `models/gpt2.poem` makes: Hugging Face safetensors, whose Conv1D
# projections are stored `[in, out]`, under bare (`h.{l}.*`) or
# `transformer.` names. Each weight is read under its canonical name, the
# path of its field in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor")

def read_ln(b, ln, stem):
    read_tensor(b, ln.w, stem + ".weight")
    read_tensor(b, ln.bias, stem + ".bias")

def read_conv1d(b, proj, stem):
    """A Conv1D projection, stored `[in, out]`, read turned to `[out, in]`."""
    name = stem + ".weight"
    in_d, out_d = proj.w.shape[1], proj.w.shape[0]
    read_expr(b, proj.w, name, lambda: src(name).permute([in_d, out_d], [1, 0], stored(name)))
    read_tensor(b, proj.bias, stem + ".bias")

def read_hf(b, s, pfx):
    read_tensor(b, s.wte, pfx + "wte.weight")
    read_tensor(b, s.wpe, pfx + "wpe.weight")
    read_ln(b, s.ln_f, pfx + "ln_f")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "{}h.{}.{}".format(pfx, l, leaf)
        read_ln(b, w.ln_1, n("ln_1"))
        read_conv1d(b, w.attn.c_attn, n("attn.c_attn"))
        read_conv1d(b, w.attn.c_proj, n("attn.c_proj"))
        read_ln(b, w.ln_2, n("ln_2"))
        read_conv1d(b, w.mlp.c_fc, n("mlp.c_fc"))
        read_conv1d(b, w.mlp.c_proj, n("mlp.c_proj"))

def checkpoints(b, s, m):
    """Hugging Face's safetensors, bare or under `transformer.`, onto the
    model `m`."""
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("wte.weight") and has("wpe.weight") and has("h.0.attn.c_attn.weight"),
            extra = lambda b, s: read_hf(b, s, ""),
        ),
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("transformer.wte.weight") and has("transformer.wpe.weight") and
                has("transformer.h.0.attn.c_attn.weight") and not has("wte.weight")
            ),
            extra = lambda b, s: read_hf(b, s, "transformer."),
        ),
    ]
