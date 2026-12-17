# How a release of the Parakeet TDT family is read onto the program
# `models/parakeet.poem` makes: Transformers' `ParakeetForTDT` safetensors,
# or mlx-community's repack of NeMo's own names.

load("./lib/conformer.star", "ATTN_HF", "ATTN_NEMO", "read_biased", "read_conformer_layer", "read_zero_bias", "read_subsampler")

def read_hf(b, s):
    """NeMo's names as Transformers' `ParakeetForTDT` keeps them."""
    read_subsampler(b, s.conv, ["encoder.subsampling.layers.{}".format(i) for i in [0, 2, 3, 5, 6]])
    read_biased(b, s.conv.out, "encoder.subsampling.linear")
    for l, layer in enumerate(s.encoder.layers):
        p = lambda leaf: "encoder.layers.{}.{}".format(l, leaf)
        read_conformer_layer(b, layer, p, ATTN_HF, "conv.norm")
    read_biased(b, s.encoder.proj, "encoder_projector")
    b.read(s.decoder.embed, "decoder.embedding.weight")
    for i, cell in enumerate(s.decoder.cells):
        b.read(cell.ih.w, "decoder.lstm.weight_ih_l{}".format(i))
        b.read(cell.ih.bias, "decoder.lstm.bias_ih_l{}".format(i))
        b.read(cell.hh.w, "decoder.lstm.weight_hh_l{}".format(i))
        b.read(cell.hh.bias, "decoder.lstm.bias_hh_l{}".format(i))
    read_biased(b, s.decoder.dec_proj, "decoder.decoder_projector")
    read_biased(b, s.decoder.joint_head, "joint.head")

def read_mlx(b, s):
    """NeMo's own names as mlx-community's repack stores them, each
    convolution channels last; its LSTMs hold one bias, the second zero."""
    read_subsampler(b, s.conv, ["encoder.pre_encode.conv.{}".format(i) for i in [0, 2, 3, 5, 6]], channels_last = True)
    read_biased(b, s.conv.out, "encoder.pre_encode.out")
    for l, layer in enumerate(s.encoder.layers):
        p = lambda leaf: "encoder.layers.{}.{}".format(l, leaf)
        read_conformer_layer(b, layer, p, ATTN_NEMO, "conv.batch_norm")
    read_biased(b, s.encoder.proj, "joint.enc")
    b.read(s.decoder.embed, "decoder.prediction.embed.weight")
    for i, cell in enumerate(s.decoder.cells):
        stem = "decoder.prediction.dec_rnn.lstm.{}".format(i)
        b.read(cell.ih.w, stem + ".Wx")
        b.read(cell.ih.bias, stem + ".bias")
        b.read(cell.hh.w, stem + ".Wh")
        read_zero_bias(b, cell.hh.bias)
    read_biased(b, s.decoder.dec_proj, "joint.pred")
    read_biased(b, s.decoder.joint_head, "joint.joint_net.2")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("encoder.subsampling.layers.0.weight") and has("joint.head.weight") and has("decoder.lstm.weight_ih_l0"),
            extra = read_hf,
        ),
        checkpoint(
            "mlx",
            recognizes = lambda ckpt: has("encoder.pre_encode.conv.0.weight") and has("joint.joint_net.2.weight") and has("decoder.prediction.dec_rnn.lstm.0.Wx"),
            extra = read_mlx,
        ),
    ]
