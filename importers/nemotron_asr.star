# How a release of the Nemotron-3.5 ASR Streaming family is read onto the
# program `models/nemotron_asr.poem` makes: Transformers' safetensors.

load("./lib/conformer.star", "ATTN_HF", "read_biased", "read_conformer_layer", "read_subsampler")

# The subsampler's convolutions, by the field names
# `models/nemotron_asr.poem`'s `NAMES` gives them.
NAMES = ["conv_in", "dw0", "pw0", "dw1", "pw1"]

def read_prompt(b, p, c):
    """Transformers' `prompt_projector.`: `linear_1` [ffn, enc_dim + prompts]
    cut into the rows' columns and the prompt's column."""
    name = "prompt_projector.linear_1.weight"
    b.read_over(p.linear_1, name, lambda x: x.slice(1, 0, c.enc_dim))
    b.read_over(p.prompt_1, name, lambda x: x.slice(1, c.enc_dim + c.prompt, 1).transmute([c.prompt_ffn], stored(name)))
    b.read_over(p.bias_1, "prompt_projector.linear_1.bias", lambda x: x)
    read_biased(b, p.linear_2, "prompt_projector.linear_2")

def read_hf(b, s, c):
    stems = ["conv_in", "layers.0.depthwise_conv", "layers.0.pointwise_conv", "layers.1.depthwise_conv", "layers.1.pointwise_conv"]
    read_subsampler(b, s.conv, ["encoder.subsampling." + stem for stem in stems], names = NAMES)
    read_biased(b, s.conv.out, "encoder.subsampling.linear")
    for l, layer in enumerate(s.encoder.layers):
        p = lambda leaf: "encoder.layers.{}.{}".format(l, leaf)
        read_conformer_layer(b, layer, p, ATTN_HF, "conv.norm")
    read_prompt(b, s.encoder.prompt, c)
    read_biased(b, s.encoder.proj, "encoder_projector")
    b.read(s.decoder.embed, "decoder.embedding.weight")
    for i, cell in enumerate(s.decoder.cells):
        b.read(cell.ih.w, "decoder.lstm.weight_ih_l{}".format(i))
        b.read(cell.ih.bias, "decoder.lstm.bias_ih_l{}".format(i))
        b.read(cell.hh.w, "decoder.lstm.weight_hh_l{}".format(i))
        b.read(cell.hh.bias, "decoder.lstm.bias_hh_l{}".format(i))
    read_biased(b, s.decoder.dec_proj, "decoder.decoder_projector")
    read_biased(b, s.decoder.joint_head, "joint.head")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    c = m.dims
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("prompt_projector.linear_1.weight") and has("joint.head.weight") and has("decoder.lstm.weight_ih_l0"),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
