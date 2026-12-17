# How a release of the Cohere Transcribe family is read onto the program
# `models/cohere_transcribe.poem` makes: its safetensors under NeMo's names.

load("./lib/conformer.star", "ATTN_NEMO", "read_biased", "read_conformer_layer", "read_subsampler")

# The subsampler's convolutions, by the field names
# `models/cohere_transcribe.poem`'s `NAMES` gives them.
NAMES = ["conv0", "conv2", "conv3", "conv5", "conv6"]

def read_hf(b, s):
    """NeMo's names, as the release stores them."""
    read_subsampler(b, s.conv, ["encoder.pre_encode.conv.{}".format(i) for i in [0, 2, 3, 5, 6]], names = NAMES)
    read_biased(b, s.conv.out, "encoder.pre_encode.out")
    for l, layer in enumerate(s.encoder.layers):
        p = lambda leaf: "encoder.layers.{}.{}".format(l, leaf)
        read_conformer_layer(b, layer, p, ATTN_NEMO, "conv.batch_norm", biased = True)
    read_biased(b, s.encoder.proj, "encoder_decoder_proj")
    d = s.decoder
    b.read(d.tok_embed, "transf_decoder._embedding.token_embedding.weight")
    b.read(d.pos_embed, "transf_decoder._embedding.position_embedding.pos_enc")
    read_biased(b, d.emb_norm, "transf_decoder._embedding.layer_norm")
    for l, layer in enumerate(d.layers):
        p = lambda leaf: "transf_decoder._decoder.layers.{}.{}".format(l, leaf)
        for w, stem in [
            (layer.ln1, "layer_norm_1"),
            (layer.self_q, "first_sub_layer.query_net"),
            (layer.self_k, "first_sub_layer.key_net"),
            (layer.self_v, "first_sub_layer.value_net"),
            (layer.self_o, "first_sub_layer.out_projection"),
            (layer.ln2, "layer_norm_2"),
            (layer.cross_q, "second_sub_layer.query_net"),
            (layer.cross_k, "second_sub_layer.key_net"),
            (layer.cross_v, "second_sub_layer.value_net"),
            (layer.cross_o, "second_sub_layer.out_projection"),
            (layer.ln3, "layer_norm_3"),
            (layer.ff1, "third_sub_layer.dense_in"),
            (layer.ff2, "third_sub_layer.dense_out"),
        ]:
            read_biased(b, w, p(stem))
    read_biased(b, d.final_norm, "transf_decoder._decoder.final_layer_norm")
    read_biased(b, d.head, "log_softmax.mlp.layer0")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    if s.tokenizer != None:
        b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: has("encoder_decoder_proj.weight") and has("transf_decoder._embedding.token_embedding.weight"),
            extra = read_hf,
        ),
    ]
