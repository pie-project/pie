# How a release of the sam2 family is read onto the program
# `models/sam2.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened")

def read_ln(b, ln, stem):
    b.read(ln.w, stem + ".weight")
    b.read(ln.bias, stem + ".bias")

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_conv(b, cv, stem):
    w = stem + ".weight"
    b.read_expr(cv.w, src(w).transmute(cv.w.shape, stored(w)))
    b.read(cv.bias, stem + ".bias")

def read_deconv(b, ct, stem, in_ch, out_ch, factor):
    w = stem + ".weight"
    b.read_expr(
        ct.proj,
        src(w).permute([in_ch, out_ch, factor, factor], [1, 2, 3, 0], stored(w)).transmute([out_ch * factor * factor, in_ch], stored(w)),
    )
    b.read(ct.bias, stem + ".bias")

def read_mlp3(b, mp, stem):
    read_b(b, mp.proj_in, stem + ".proj_in")
    read_b(b, mp.mid, stem + ".layers.0")
    read_b(b, mp.proj_out, stem + ".proj_out")

def read_tw_attn(b, a, stem):
    read_b(b, a.q, stem + ".q_proj")
    read_b(b, a.k, stem + ".k_proj")
    read_b(b, a.v, stem + ".v_proj")
    read_b(b, a.o, stem + ".o_proj")

def read_pos_embed(b, table, stem, dim, side, window):
    """Hiera's position embedding at a `side x side` stage-0 grid: its
    background (`pos_embed`) resized bicubically to it, plus its window's
    (`pos_embed_window`, `window x window`) tiled over it, `[C, side, side]`
    flat. The tiling is a per-block bias: the grid read as `[C, side /
    window, window, side / window, window]`, the window's `[C, 1, window, 1,
    window]` addends each block one cell of every window."""
    win = stem + "pos_embed_window"
    n = side // window
    f32 = raw(dtype.f32)
    resized, tiled, summed = [table.name + "." + part for part in ["background", "window", "sum"]]
    b.push(tensor(resized, src(stem + "pos_embed").resize_bicubic([side, side]), f32, internal = True))
    b.push(tensor(tiled, src(win).transmute([dim, 1, window, 1, window], stored(win)), stored(win), internal = True))
    b.push(tensor(summed, out(resized).transmute([dim, n, window, n, window], f32).bias_by(out(tiled)), f32, internal = True))
    flat = out(summed).transmute([dim * side * side, 1], f32)
    want = encoding(table.dtype)
    b.push(tensor(table.name, flat if table.dtype == dtype.f32 else flat.cast(want), want, shape = table.shape))

def read_hf(b, s, c):
    """Hugging Face's `Sam2VideoModel`: `vision_encoder`, `mask_decoder`,
    `prompt_encoder`, `memory_attention`, `memory_encoder`,
    `object_pointer_proj`."""
    v = s.vision
    read_conv(b, v.patch_embed, "vision_encoder.backbone.patch_embed.projection")
    read_pos_embed(b, v.pos_embed, "vision_encoder.backbone.", c.dims[0], c.image_size // 4, c.window[0])
    flat_idx = 0
    for stage in v.stages:
        for blk in stage:
            bp = "vision_encoder.backbone.blocks.{}.".format(flat_idx)
            read_ln(b, blk.ln1, bp + "layer_norm1")
            if blk.proj != None:
                read_b(b, blk.proj, bp + "proj")
            read_b(b, blk.qkv, bp + "attn.qkv")
            read_b(b, blk.attn_proj, bp + "attn.proj")
            read_ln(b, blk.ln2, bp + "layer_norm2")
            read_b(b, blk.fc1, bp + "mlp.proj_in")
            read_b(b, blk.fc2, bp + "mlp.proj_out")
            flat_idx += 1
    for i in range(4):
        read_conv(b, v.neck_convs[i], "vision_encoder.neck.convs.{}".format(i))
    read_conv(b, v.conv_s0, "mask_decoder.conv_s0")
    read_conv(b, v.conv_s1, "mask_decoder.conv_s1")

    d = c.dec_dim
    up = s.mask_up
    read_deconv(b, up.up1, "mask_decoder.upscale_conv1", d, d // 4, 2)
    read_ln(b, up.up_ln, "mask_decoder.upscale_layer_norm")
    read_deconv(b, up.up2, "mask_decoder.upscale_conv2", d // 4, d // 8, 2)

    md = s.mask_dec
    b.read_expr(md.obj_score_token, flattened("mask_decoder.obj_score_token.weight", [d]))
    b.read_expr(md.iou_token, flattened("mask_decoder.iou_token.weight", [d]))
    b.read(md.mask_tokens, "mask_decoder.mask_tokens.weight")
    b.read(md.point_embed, "prompt_encoder.point_embed.weight")
    b.read_expr(md.not_a_point_embed, flattened("prompt_encoder.not_a_point_embed.weight", [d]))
    b.read_expr(md.no_mask_embed, flattened("prompt_encoder.no_mask_embed.weight", [d]))
    for i, l in enumerate(md.layers):
        lp = "mask_decoder.transformer.layers.{}.".format(i)
        read_tw_attn(b, l.self_attn, lp + "self_attn")
        read_ln(b, l.ln1, lp + "layer_norm1")
        read_tw_attn(b, l.t2i, lp + "cross_attn_token_to_image")
        read_ln(b, l.ln2, lp + "layer_norm2")
        read_b(b, l.mlp_in, lp + "mlp.proj_in")
        read_b(b, l.mlp_out, lp + "mlp.proj_out")
        read_ln(b, l.ln3, lp + "layer_norm3")
        read_tw_attn(b, l.i2t, lp + "cross_attn_image_to_token")
        read_ln(b, l.ln4, lp + "layer_norm4")
    read_tw_attn(b, md.final_t2i, "mask_decoder.transformer.final_attn_token_to_image")
    read_ln(b, md.final_ln, "mask_decoder.transformer.layer_norm_final_attn")
    for i, hm in enumerate(md.hyper_mlps):
        read_mlp3(b, hm, "mask_decoder.output_hypernetworks_mlps.{}".format(i))
    read_mlp3(b, md.iou_head, "mask_decoder.iou_prediction_head")
    read_mlp3(b, md.obj_score_head, "mask_decoder.pred_obj_score_head")
    read_mlp3(b, md.obj_pointer_proj, "object_pointer_proj")

    ma = s.mem_attn
    for i, l in enumerate(ma.layers):
        lp = "memory_attention.layers.{}.".format(i)
        read_ln(b, l.ln1, lp + "layer_norm1")
        read_b(b, l.self_q, lp + "self_attn.q_proj")
        read_b(b, l.self_k, lp + "self_attn.k_proj")
        read_b(b, l.self_v, lp + "self_attn.v_proj")
        read_b(b, l.self_o, lp + "self_attn.o_proj")
        read_ln(b, l.ln2, lp + "layer_norm2")
        read_b(b, l.cross_q, lp + "cross_attn_image.q_proj")
        read_b(b, l.cross_k, lp + "cross_attn_image.k_proj")
        read_b(b, l.cross_v, lp + "cross_attn_image.v_proj")
        read_b(b, l.cross_o, lp + "cross_attn_image.o_proj")
        read_ln(b, l.ln3, lp + "layer_norm3")
        read_b(b, l.linear1, lp + "linear1")
        read_b(b, l.linear2, lp + "linear2")
    read_ln(b, ma.norm, "memory_attention.layer_norm")

    me = s.mem_enc
    for i in range(4):
        read_conv(b, me.down_convs[i], "memory_encoder.mask_downsampler.layers.{}.conv".format(i))
        read_ln(b, me.down_lns[i], "memory_encoder.mask_downsampler.layers.{}.layer_norm".format(i))
    read_conv(b, me.down_final, "memory_encoder.mask_downsampler.final_conv")
    read_conv(b, me.feat_proj, "memory_encoder.feature_projection")
    for i, fb in enumerate(me.fuser):
        fp = "memory_encoder.memory_fuser.layers.{}.".format(i)
        read_conv(b, fb.dw, fp + "depthwise_conv")
        read_ln(b, fb.ln, fp + "layer_norm")
        read_b(b, fb.pw1, fp + "pointwise_conv1")
        read_b(b, fb.pw2, fp + "pointwise_conv2")
        b.read(fb.scale, fp + "scale")
    read_conv(b, me.out_proj, "memory_encoder.projection")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("vision_encoder.backbone.patch_embed.projection.weight")
                and has("mask_decoder.transformer.final_attn_token_to_image.q_proj.weight")
                and has("memory_encoder.projection.weight")
            ),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
