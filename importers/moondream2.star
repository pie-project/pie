# How a release of Moondream 2 is read onto the program `models/moondream2.poem`
# makes: its safetensors under `model.`, the SigLIP tower and its projection
# beside the Phi decoder, and the tokenizer it speaks, which is not the one
# beside its weights. Each weight is read under its canonical name, the path of
# its field in the model's state.

load("./lib/codec.star", "flattened", "read_expr", "read_tensor", "read_weight")

# Where the weights' directory holds the tokenizer: never `tokenizer.json`,
# the name of the one the weights do not speak.
TOKENIZER_FILE = "starmie-v1.json"

def pick(m, f):
    return getattr(m, f) if m != None else None

def read_tower(b, t):
    """The tower `t` (None where the part is cut) from `model.vision.`."""
    tensor = lambda w, name: read_tensor(b, w, name, part = "vision")
    weight = lambda w, name: read_weight(b, w, name, part = "vision")

    def ln(m, stem):
        tensor(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    def biased(m, stem):
        weight(pick(m, "w"), stem + ".weight")
        tensor(pick(m, "bias"), stem + ".bias")

    biased(pick(t, "patch_emb"), "model.vision.patch_emb")
    pos = pick(t, "pos_emb")
    read_expr(b, pos, "model.vision.pos_emb", lambda: flattened("model.vision.pos_emb", pos.shape), part = "vision")
    for i, blk in enumerate(t.blocks if t != None else []):
        bn = lambda leaf: "model.vision.blocks.{}.{}".format(i, leaf)
        ln(blk.ln1, bn("ln1"))
        biased(blk.qkv, bn("attn.qkv"))
        biased(blk.proj, bn("attn.proj"))
        ln(blk.ln2, bn("ln2"))
        biased(blk.fc1, bn("mlp.fc1"))
        biased(blk.fc2, bn("mlp.fc2"))
    ln(pick(t, "post_ln"), "model.vision.post_ln")
    biased(pick(t, "proj_fc1"), "model.vision.proj_mlp.fc1")
    biased(pick(t, "proj_fc2"), "model.vision.proj_mlp.fc2")

def read_hf(b, s):
    def ln(m, stem):
        b.read(m.w, stem + ".weight")
        b.read(m.bias, stem + ".bias")

    def biased(m, stem):
        read_weight(b, m.w, stem + ".weight")
        b.read(m.bias, stem + ".bias")

    read_weight(b, s.embed, "model.text.wte")
    ln(s.post_ln, "model.text.post_ln")
    biased(s.head, "model.text.lm_head")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "model.text.blocks.{}.{}".format(l, leaf)
        ln(w.ln, n("ln"))
        biased(w.attn.qkv, n("attn.qkv"))
        biased(w.attn.proj, n("attn.proj"))
        biased(w.fc1, n("mlp.fc1"))
        biased(w.fc2, n("mlp.fc2"))
    read_tower(b, s.tower)

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, [TOKENIZER_FILE])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("model.text.wte"),
            extra = read_hf,
        ),
    ]
