# How a release of the Qwen3-ASR family is read onto the program
# `models/qwen3_asr.poem` makes: Transformers' safetensors, the encoder under
# `thinker.audio_tower.`, the language model under `thinker.model.`, its head
# at `thinker.lm_head`.

load("./lib/codec.star", "mapped", "read_expr")

TOWER = "thinker.audio_tower."

ENCODER_ROWS = [
    ("ln_post.weight", "norm_out.w"),
    ("ln_post.bias", "norm_out.bias"),
    ("proj1.weight", "proj1.w"),
    ("proj1.bias", "proj1.bias"),
    ("proj2.weight", "proj2.w"),
    ("proj2.bias", "proj2.bias"),
    ("layers.{l}.self_attn_layer_norm.weight", "layers.{l}.attn_norm.w"),
    ("layers.{l}.self_attn_layer_norm.bias", "layers.{l}.attn_norm.bias"),
    ("layers.{l}.self_attn.q_proj.weight", "layers.{l}.q.w"),
    ("layers.{l}.self_attn.q_proj.bias", "layers.{l}.q.bias"),
    ("layers.{l}.self_attn.k_proj.weight", "layers.{l}.k.w"),
    ("layers.{l}.self_attn.k_proj.bias", "layers.{l}.k.bias"),
    ("layers.{l}.self_attn.v_proj.weight", "layers.{l}.v.w"),
    ("layers.{l}.self_attn.v_proj.bias", "layers.{l}.v.bias"),
    ("layers.{l}.self_attn.out_proj.bias", "layers.{l}.out_bias"),
    ("layers.{l}.final_layer_norm.weight", "layers.{l}.mlp_norm.w"),
    ("layers.{l}.final_layer_norm.bias", "layers.{l}.mlp_norm.bias"),
    ("layers.{l}.fc1.weight", "layers.{l}.fc1.w"),
    ("layers.{l}.fc1.bias", "layers.{l}.fc1.bias"),
    ("layers.{l}.fc2.weight", "layers.{l}.fc2.w"),
    ("layers.{l}.fc2.bias", "layers.{l}.fc2.bias"),
]

THINKER_ROWS = [
    ("model.embed_tokens.weight", "embed"),
    ("model.norm.weight", "norm.w"),
    ("lm_head.weight", "head"),
    ("model.layers.{l}.input_layernorm.weight", "layers.{l}.attn_norm.w"),
    ("model.layers.{l}.self_attn.q_proj.weight", "layers.{l}.q"),
    ("model.layers.{l}.self_attn.k_proj.weight", "layers.{l}.k"),
    ("model.layers.{l}.self_attn.v_proj.weight", "layers.{l}.v"),
    ("model.layers.{l}.self_attn.o_proj.weight", "layers.{l}.o"),
    ("model.layers.{l}.self_attn.q_norm.weight", "layers.{l}.q_norm.w"),
    ("model.layers.{l}.self_attn.k_norm.weight", "layers.{l}.k_norm.w"),
    ("model.layers.{l}.post_attention_layernorm.weight", "layers.{l}.mlp_norm.w"),
    ("model.layers.{l}.mlp.gate_proj.weight", "layers.{l}.mlp.gate"),
    ("model.layers.{l}.mlp.up_proj.weight", "layers.{l}.mlp.up"),
    ("model.layers.{l}.mlp.down_proj.weight", "layers.{l}.mlp.down"),
]

def under(prefix, rows):
    return [(prefix + names, path) for names, path in rows]

def read_hf(b, s, c):
    a = s.audio
    for i, conv_mod in enumerate([a.conv.conv1, a.conv.conv2, a.conv.conv3]):
        stem = TOWER + "conv2d{}".format(i + 1)
        name = stem + ".weight"
        read_expr(b, conv_mod.w, name, lambda: src(name).transmute(conv_mod.w.shape, stored(name)))
        b.read(conv_mod.bias, stem + ".bias")
    b.read(a.conv.conv_out, TOWER + "conv_out.weight")
    mapped(b, a.encoder, under(TOWER, ENCODER_ROWS))
    hd = c.audio_width // c.audio_heads
    for l, w in enumerate(a.encoder.layers):
        out = TOWER + "layers.{}.self_attn.out_proj.weight".format(l)
        for h, part in enumerate(w.out):
            read_expr(b, part, out, lambda: src(out).slice(1, h * hd, hd))
    mapped(b, s.text, under("thinker.", THINKER_ROWS))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json", "vocab.json+merges.txt"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has(TOWER + "conv_out.weight"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
