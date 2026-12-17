# How a release is read onto the program `models/hunyuan3_image.poem` makes. Each
# weight is read under its canonical name, the path of its field in the
# model's state.

load("./lib/staged.star", "via")

def checkpoints_of(c):

    def rope_channels(head_dim):
        q = head_dim // 4
        h = head_dim // 2
        return ([2 * j for j in range(q)] + [2 * j + h for j in range(q)] +
                [2 * j + 1 for j in range(q)] + [2 * j + 1 + h for j in range(q)])

    def head_permutation(heads, head_dim):
        channels = rope_channels(head_dim)
        return [h * head_dim + ch for h in range(heads) for ch in channels]

    def qkv_rows(kv_heads, groups, head_dim, q_perm, k_perm):
        stride = (groups + 2) * head_dim
        rows = []
        for q in q_perm:
            head, ch = q // head_dim, q % head_dim
            g, j = head // groups, head % groups
            rows.append(g * stride + j * head_dim + ch)
        for k in k_perm:
            head, ch = k // head_dim, k % head_dim
            rows.append(head * stride + groups * head_dim + ch)
        for g in range(kv_heads):
            for ch in range(head_dim):
                rows.append(g * stride + (groups + 1) * head_dim + ch)
        return rows

    def swap_halves(e, inter):
        return concat(0, [e.slice(0, inter, inter), e.slice(0, 0, inter)])

    def doubled(e):
        return concat(0, [e, e])

    def read_biased(reads, proj, stem):
        reads.read(proj.w, stem + ".weight")
        reads.read(proj.bias, stem + ".bias")

    def read_conv(reads, conv_mod, stem):
        name = stem + ".weight"
        reads.read_expr(conv_mod.w, src(name).transmute(conv_mod.w.shape, stored(name)), names = name)
        reads.read(conv_mod.bias, stem + ".bias")

    def read_group_norm(reads, n, stem):
        reads.read(n.w, stem + ".weight")
        reads.read(n.bias, stem + ".bias")

    def read_embedder(reads, e, prefix):
        read_biased(reads, e.mlp_in, prefix + ".mlp.0")
        read_biased(reads, e.mlp_out, prefix + ".mlp.2")

    def read_resblock(reads, r, prefix):
        read_group_norm(reads, r.norm_in, prefix + ".in_layers.0")
        read_conv(reads, r.conv_in, prefix + ".in_layers.2")
        read_biased(reads, r.emb, prefix + ".emb_layers.1")
        read_group_norm(reads, r.norm_out, prefix + ".out_layers.0")
        read_conv(reads, r.conv_out, prefix + ".out_layers.3")
        if r.skip != None:
            read_conv(reads, r.skip, prefix + ".skip_connection")

    def read_rest(reads, m):
        hd = c.head_dim
        groups = c.q_heads // c.kv_heads
        q_perm = head_permutation(c.q_heads, hd)
        k_perm = head_permutation(c.kv_heads, hd)
        rope_perm = rope_channels(hd)
        qkv = qkv_rows(c.kv_heads, groups, hd, q_perm, k_perm)

        for l, w in enumerate(m.trunk.layers):
            at = lambda tail: "model.layers.{}.{}".format(l, tail)
            reads.read(w.attn_norm.w, at("input_layernorm.weight"))
            reads.read(w.mlp_norm.w, at("post_attention_layernorm.weight"))
            reads.read_expr(w.qkv, src(at("self_attn.qkv_proj.weight")).gather(0, qkv), names = at("self_attn.qkv_proj.weight"))
            reads.read_expr(w.q_norm.w, src(at("self_attn.query_layernorm.weight")).gather(0, rope_perm), names = at("self_attn.query_layernorm.weight"))
            reads.read_expr(w.k_norm.w, src(at("self_attn.key_layernorm.weight")).gather(0, rope_perm), names = at("self_attn.key_layernorm.weight"))
            reads.read(w.o_proj, at("self_attn.o_proj.weight"))
            reads.read(w.mlp.router, at("mlp.gate.wg.weight"))

            inter = c.moe_inter
            hidden = c.hidden
            # The release stores the shared expert's up rows, then its gate rows.
            shared = src(at("mlp.shared_mlp.gate_and_up_proj.weight"))
            reads.read_expr(w.mlp.shared.gate, shared.slice(0, c.shared_inter, c.shared_inter), names = at("mlp.shared_mlp.gate_and_up_proj.weight"))
            reads.read_expr(w.mlp.shared.up, shared.slice(0, 0, c.shared_inter), names = at("mlp.shared_mlp.gate_and_up_proj.weight"))
            reads.read(w.mlp.shared.down, at("mlp.shared_mlp.down_proj.weight"))

            held = stored(at("mlp.experts.0.down_proj.weight"))
            expert = lambda e, leaf: src(at("mlp.experts.{}.{}.weight".format(e, leaf)))
            reads.read_expr(w.mlp.experts_gate_up, concat(0, [
                swap_halves(expert(e, "gate_and_up_proj"), inter).transmute([1, 2 * inter, hidden], held)
                for e in range(c.experts)
            ]), names = [at("mlp.experts.{}.gate_and_up_proj.weight".format(e)) for e in range(c.experts)])
            reads.read_expr(w.mlp.experts_down, concat(0, [
                expert(e, "down_proj").transmute([1, hidden, inter], held)
                for e in range(c.experts)
            ]), names = [at("mlp.experts.{}.down_proj.weight".format(e)) for e in range(c.experts)])

        read_biased(reads, m.trunk.canvas.timestep_emb.mlp_in, "timestep_emb.mlp.0")
        reads.read_expr(m.trunk.canvas.timestep_emb.mlp_out.w, doubled(src("timestep_emb.mlp.2.weight")), names = "timestep_emb.mlp.2.weight")
        reads.read_expr(m.trunk.canvas.timestep_emb.mlp_out.bias, doubled(src("timestep_emb.mlp.2.bias")), names = "timestep_emb.mlp.2.bias")
        read_embedder(reads, m.image_in.time_embed, "time_embed")
        read_embedder(reads, m.image_out.time_embed, "time_embed_2")

        read_conv(reads, m.image_in.conv_in, "patch_embed.model.0")
        read_resblock(reads, m.image_in.res, "patch_embed.model.1")
        read_resblock(reads, m.image_out.res, "final_layer.model.0")
        read_group_norm(reads, m.image_out.norm_out, "final_layer.model.1.0")
        read_conv(reads, m.image_out.conv_out, "final_layer.model.1.2")

    def read(reads, m):
        reads.read(m.trunk.embed, "model.wte.weight")
        reads.read(m.trunk.head, "lm_head.weight")
        reads.read(m.trunk.final_norm.w, "model.ln_f.weight")
        read_rest(reads, m)

    return [checkpoint("hf", recognizes = lambda checkpoint: has("model.wte.weight"), extra = via(read))]

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return checkpoints_of(c)
