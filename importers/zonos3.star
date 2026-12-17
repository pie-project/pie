# How a release of ZONOS3 is read onto the program `models/zonos3.poem`
# makes: a GGUF (`general.architecture=zonos3`), its attention-residual
# queries one tensor of rows. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "read_expr", "read_tensor")

def read_q(b, w, row):
    read_expr(b, w, "attnres_q.weight", lambda: src("attnres_q.weight").slice(0, row, 1).transmute(w.shape, stored("attnres_q.weight")))

def read_gguf(b, s):
    t = lambda w, name: read_tensor(b, w, name)
    t(s.embed, "text_embd.weight")
    t(s.final_norm.w, "output_norm.weight")
    t(s.head, "output.weight")
    for l, w in enumerate(s.layers):
        n = lambda leaf: "blk.{}.{}".format(l, leaf)
        read_q(b, w.attn_q, 2 * l)
        read_q(b, w.mlp_q, 2 * l + 1)
        t(w.attn_norm.w, n("attn_norm.weight"))
        t(w.mlp_norm.w, n("ffn_norm.weight"))
        mx = w.mixer
        if hasattr(mx, "q_proj"):
            t(mx.q_proj, n("attn_q.weight"))
            t(mx.k_proj, n("attn_k.weight"))
            t(mx.v_proj, n("attn_v.weight"))
            t(mx.temp, n("attn_temp"))
            t(mx.gate, n("attn_gate.weight"))
            t(mx.o_proj, n("attn_output.weight"))
        else:
            t(mx.gdn_in, n("gdn_in.weight"))
            t(mx.conv.w, n("gdn_conv.weight"))
            t(mx.dt_bias, n("gdn_dt_bias"))
            t(mx.a_log, n("gdn_A_log"))
            t(mx.norm, n("gdn_norm.weight"))
            t(mx.out_proj, n("attn_output.weight"))
        f = w.mlp
        if not hasattr(f, "router"):
            t(f.gate, n("ffn_gate.weight"))
            t(f.up, n("ffn_up.weight"))
            t(f.down, n("ffn_down.weight"))
        else:
            t(f.router_norm.w, n("router_norm.weight"))
            t(f.router, n("router.weight"))
            t(f.bias, n("router_bias"))
            t(f.latent_down, n("ffn_latent_down.weight"))
            t(f.latent_up, n("ffn_latent_up.weight"))
            t(f.gate, n("ffn_gate_exps.weight"))
            t(f.up, n("ffn_up_exps.weight"))
            t(f.down, n("ffn_down_exps.weight"))
    read_q(b, s.final_q, 2 * len(s.layers))
    ai = s.audio_in
    if ai != None:
        a = lambda w, name: read_tensor(b, w, name, part = "audio")
        for i, ae in enumerate(ai.audio_embd):
            a(ae, "audio_embd.{}.weight".format(i))
        a(ai.speaker_proj.w, "speaker_proj.weight")
        a(ai.speaker_proj.bias, "speaker_proj.bias")
        for i, ce in enumerate(ai.cond_embd):
            a(ce, "cond_embd.{}.weight".format(i))

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`."""
    b.read_tokenizer(s.tokenizer, ["gguf-json:zonos3.tokenizer.json"])
    return [
        checkpoint(
            "gguf",
            recognizes = lambda ckpt: has("text_embd.weight") and has("attnres_q.weight"),
            extra = read_gguf,
        ),
    ]
