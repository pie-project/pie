# How a release of VoxCPM2 is read onto the program `models/voxcpm2.poem`
# makes: the release's base and residual LMs, feature encoder and decoder.
# Each weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/codec.star", "read_expr", "read_tensor")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])

    def read_b(reads, proj, stem):
        read_tensor(reads, proj.w, stem + ".weight")
        read_tensor(reads, proj.bias, stem + ".bias")

    def read_stack(reads, layers, norm, pfx):
        for l, layer in enumerate(layers):
            p = lambda leaf: "{}layers.{}.{}".format(pfx, l, leaf)
            read_tensor(reads, layer.attn_norm.w, p("input_layernorm.weight"))
            read_tensor(reads, layer.q, p("self_attn.q_proj.weight"))
            read_tensor(reads, layer.k, p("self_attn.k_proj.weight"))
            read_tensor(reads, layer.v, p("self_attn.v_proj.weight"))
            read_tensor(reads, layer.o, p("self_attn.o_proj.weight"))
            read_tensor(reads, layer.mlp_norm.w, p("post_attention_layernorm.weight"))
            read_tensor(reads, layer.mlp.gate, p("mlp.gate_proj.weight"))
            read_tensor(reads, layer.mlp.up, p("mlp.up_proj.weight"))
            read_tensor(reads, layer.mlp.down, p("mlp.down_proj.weight"))
        read_tensor(reads, norm.w, pfx + "norm.weight")

    def read(reads, m):
        read_tensor(reads, m.base.embed, "base_lm.embed_tokens.weight")
        read_b(reads, m.base.enc_to_lm, "enc_to_lm_proj")
        read_stack(reads, m.base.layers, m.base.norm, "base_lm.")
        read_b(reads, m.base.fsq_in, "fsq_layer.in_proj")
        read_b(reads, m.base.fsq_out, "fsq_layer.out_proj")
        read_b(reads, m.base.stop_proj, "stop_proj")
        read_tensor(reads, m.base.stop_head, "stop_head.weight")
        read_b(reads, m.base.lm_to_dit, "lm_to_dit_proj")

        read_b(reads, m.res.fusion, "fusion_concat_proj")
        read_stack(reads, m.res.layers, m.res.norm, "residual_lm.")
        read_b(reads, m.res.res_to_dit, "res_to_dit_proj")

        read_b(reads, m.enc.in_proj, "feat_encoder.in_proj")
        st = "feat_encoder.special_token"
        read_expr(reads, m.enc.special_token, st, lambda: src(st).transmute([1, c.dit_dim], stored(st)))
        read_stack(reads, m.enc.layers, m.enc.norm, "feat_encoder.encoder.")

        read_b(reads, m.dec.in_proj, "feat_decoder.estimator.in_proj")
        read_b(reads, m.dec.cond_proj, "feat_decoder.estimator.cond_proj")
        read_b(reads, m.dec.time_mlp.linear_1, "feat_decoder.estimator.time_mlp.linear_1")
        read_b(reads, m.dec.time_mlp.linear_2, "feat_decoder.estimator.time_mlp.linear_2")
        read_b(reads, m.dec.delta_time_mlp.linear_1, "feat_decoder.estimator.delta_time_mlp.linear_1")
        read_b(reads, m.dec.delta_time_mlp.linear_2, "feat_decoder.estimator.delta_time_mlp.linear_2")
        read_stack(reads, m.dec.layers, m.dec.norm, "feat_decoder.estimator.decoder.")
        read_b(reads, m.dec.out_proj, "feat_decoder.estimator.out_proj")

    return [
        checkpoint(
            "hf",
            recognizes = lambda chk: has("base_lm.embed_tokens.weight") and has("feat_decoder.estimator.out_proj.weight") and has("residual_lm.norm.weight"),
            extra = lambda b, s: read(b, s),
        ),
    ]
