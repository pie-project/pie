# How a release of the vggt family is read onto the program
# `models/vggt.poem` makes. Each weight is read under its canonical name,
# the path of its field in the model's state.

load("./lib/codec.star", "flattened")

def read_ln(b, ln, stem):
    b.read(ln.w, stem + ".weight")
    b.read(ln.bias, stem + ".bias")

def read_b(b, proj, stem):
    b.read(proj.w, stem + ".weight")
    b.read(proj.bias, stem + ".bias")

def read_conv(b, cv, stem, has_bias = True):
    name = stem + ".weight"
    b.read_expr(cv.w, src(name).transmute(cv.w.shape, stored(name)))
    if has_bias:
        b.read(cv.bias, stem + ".bias")

def read_agg_block(b, blk, stem):
    read_ln(b, blk.norm1, stem + ".norm1")
    read_b(b, blk.qkv, stem + ".attn.qkv")
    if blk.q_norm != None:
        read_ln(b, blk.q_norm, stem + ".attn.q_norm")
        read_ln(b, blk.k_norm, stem + ".attn.k_norm")
    read_b(b, blk.proj, stem + ".attn.proj")
    b.read(blk.ls1, stem + ".ls1.gamma")
    read_ln(b, blk.norm2, stem + ".norm2")
    read_b(b, blk.fc1, stem + ".mlp.fc1")
    read_b(b, blk.fc2, stem + ".mlp.fc2")
    b.read(blk.ls2, stem + ".ls2.gamma")

def read_rcu(b, unit, stem):
    read_conv(b, unit.conv1, stem + ".conv1")
    read_conv(b, unit.conv2, stem + ".conv2")

def read_refine(b, ref, stem):
    if ref.rcu1 != None:
        read_rcu(b, ref.rcu1, stem + ".resConfUnit1")
    read_rcu(b, ref.rcu2, stem + ".resConfUnit2")
    read_conv(b, ref.out_conv, stem + ".out_conv")

def read_dpt(b, head, prefix, c):
    read_ln(b, head.norm, prefix + ".norm")
    for i, pr in enumerate([head.proj0, head.proj1, head.proj2, head.proj3]):
        b.read_expr(pr.w, flattened("{}.projects.{}.weight".format(prefix, i), pr.w.shape))
        b.read(pr.bias, "{}.projects.{}.bias".format(prefix, i))

    # A ConvTranspose2d `[in, out, k, k]` as the linear `[out * k * k, in]`:
    # channel-major, as `pixel_shuffle` takes its columns.
    u0_w = prefix + ".resize_layers.0.weight"
    c0 = c.dpt_dims[0]
    b.read_expr(
        head.up0,
        src(u0_w).permute([c0, c0, 4, 4], [1, 2, 3, 0], stored(u0_w)).transmute([c0 * 16, c0], stored(u0_w)),
    )
    b.read(head.up0_bias, prefix + ".resize_layers.0.bias")

    u1_w = prefix + ".resize_layers.1.weight"
    c1 = c.dpt_dims[1]
    b.read_expr(
        head.up1,
        src(u1_w).permute([c1, c1, 2, 2], [1, 2, 3, 0], stored(u1_w)).transmute([c1 * 4, c1], stored(u1_w)),
    )
    b.read(head.up1_bias, prefix + ".resize_layers.1.bias")

    read_conv(b, head.down3, prefix + ".resize_layers.3")
    read_conv(b, head.rn1, prefix + ".scratch.layer1_rn", has_bias = False)
    read_conv(b, head.rn2, prefix + ".scratch.layer2_rn", has_bias = False)
    read_conv(b, head.rn3, prefix + ".scratch.layer3_rn", has_bias = False)
    read_conv(b, head.rn4, prefix + ".scratch.layer4_rn", has_bias = False)
    read_refine(b, head.ref4, prefix + ".scratch.refinenet4")
    read_refine(b, head.ref3, prefix + ".scratch.refinenet3")
    read_refine(b, head.ref2, prefix + ".scratch.refinenet2")
    read_refine(b, head.ref1, prefix + ".scratch.refinenet1")
    read_conv(b, head.out_conv1, prefix + ".scratch.output_conv1")
    if head.out_conv2_0 != None:
        read_conv(b, head.out_conv2_0, prefix + ".scratch.output_conv2.0")
        read_conv(b, head.out_conv2_2, prefix + ".scratch.output_conv2.2")

def read_tracker_self(b, blk, stem):
    read_ln(b, blk.norm1, stem + ".norm1")
    b.read(blk.qkv.w, stem + ".attn.in_proj_weight")
    b.read(blk.qkv.bias, stem + ".attn.in_proj_bias")
    read_b(b, blk.out, stem + ".attn.out_proj")
    read_ln(b, blk.norm2, stem + ".norm2")
    read_b(b, blk.fc1, stem + ".mlp.fc1")
    read_b(b, blk.fc2, stem + ".mlp.fc2")

def read_tracker_cross(b, blk, stem, c):
    td = c.track_dim
    read_ln(b, blk.norm1, stem + ".norm1")
    read_ln(b, blk.norm_ctx, stem + ".norm_context")
    w_name = stem + ".cross_attn.in_proj_weight"
    b_name = stem + ".cross_attn.in_proj_bias"
    b.read_expr(blk.q.w, src(w_name).slice(0, 0, td))
    b.read_expr(blk.q.bias, src(b_name).slice(0, 0, td))
    b.read_expr(blk.kv.w, src(w_name).slice(0, td, 2 * td))
    b.read_expr(blk.kv.bias, src(b_name).slice(0, td, 2 * td))
    read_b(b, blk.out, stem + ".cross_attn.out_proj")
    read_ln(b, blk.norm2, stem + ".norm2")
    read_b(b, blk.fc1, stem + ".mlp.fc1")
    read_b(b, blk.fc2, stem + ".mlp.fc2")

def read_hf(b, s, c):
    """Hugging Face's `facebook/VGGT-1B`: `aggregator`, `camera_head`,
    `depth_head`, `point_head`, `track_head`."""
    a = s.aggregator
    pw = "aggregator.patch_embed.patch_embed.proj.weight"
    b.read_expr(
        a.patch_proj.w,
        # Patchify lays a patch out channel-major, as the conv stores it.
        src(pw).transmute([c.embed_dim, 3 * c.patch_size * c.patch_size], stored(pw)),
    )
    b.read(a.patch_proj.bias, "aggregator.patch_embed.patch_embed.proj.bias")
    b.read_expr(a.cls_token, flattened("aggregator.patch_embed.cls_token", [c.embed_dim]))
    b.read_expr(a.mask_token, flattened("aggregator.patch_embed.mask_token", [c.embed_dim]))
    b.read_expr(a.patch_reg_tokens, flattened("aggregator.patch_embed.register_tokens", [4, c.embed_dim]))
    pos_w = "aggregator.patch_embed.pos_embed"
    n_patches = c.grid_side * c.grid_side
    b.read_expr(a.cls_pos_embed, src(pos_w).slice(1, 0, 1).transmute([c.embed_dim], stored(pos_w)))
    b.read_expr(a.pos_embed, src(pos_w).slice(1, 1, n_patches).transmute([n_patches, c.embed_dim], stored(pos_w)))
    for l, blk in enumerate(a.patch_blocks):
        read_agg_block(b, blk, "aggregator.patch_embed.blocks.{}".format(l))
    read_ln(b, a.patch_norm, "aggregator.patch_embed.norm")
    b.read_expr(a.camera_token, flattened("aggregator.camera_token", [2, c.embed_dim]))
    b.read_expr(a.register_token, flattened("aggregator.register_token", [8, c.embed_dim]))
    for l, blk in enumerate(a.frame_blocks):
        read_agg_block(b, blk, "aggregator.frame_blocks.{}".format(l))
    for l, blk in enumerate(a.global_blocks):
        read_agg_block(b, blk, "aggregator.global_blocks.{}".format(l))

    cam = s.camera
    read_ln(b, cam.token_norm, "camera_head.token_norm")
    b.read_expr(cam.empty_pose, flattened("camera_head.empty_pose_tokens", [9]))
    read_b(b, cam.embed_pose, "camera_head.embed_pose")
    read_b(b, cam.pose_mod, "camera_head.poseLN_modulation.1")
    for l, blk in enumerate(cam.trunk):
        read_agg_block(b, blk, "camera_head.trunk.{}".format(l))
    read_ln(b, cam.trunk_norm, "camera_head.trunk_norm")
    read_b(b, cam.pose_fc1, "camera_head.pose_branch.fc1")
    read_b(b, cam.pose_fc2, "camera_head.pose_branch.fc2")

    read_dpt(b, s.depth, "depth_head", c)
    read_dpt(b, s.point, "point_head", c)
    read_dpt(b, s.track_feat, "track_head.feature_extractor", c)

    tr = s.tracker
    read_ln(b, tr.fmap_norm, "track_head.tracker.fmap_norm")
    read_ln(b, tr.ffeat_norm, "track_head.tracker.ffeat_norm")
    read_b(b, tr.ffeat_updater, "track_head.tracker.ffeat_updater.0")
    read_b(b, tr.corr_fc1, "track_head.tracker.corr_mlp.fc1")
    read_b(b, tr.corr_fc2, "track_head.tracker.corr_mlp.fc2")
    read_b(b, tr.conf_pred, "track_head.tracker.conf_predictor.0")
    read_b(b, tr.vis_pred, "track_head.tracker.vis_predictor.0")
    b.read_expr(tr.query_ref_token, flattened("track_head.tracker.query_ref_token", [2, c.track_in]))
    # Upstream VGGT checkpoint preserves the exact typo `virual_tracks`.
    b.read_expr(
        tr.virtual_tracks,
        flattened("track_head.tracker.updateformer.virual_tracks", [c.track_virtual, c.track_dim]),
    )
    read_ln(b, tr.input_norm, "track_head.tracker.updateformer.input_norm")
    read_b(b, tr.input_transform, "track_head.tracker.updateformer.input_transform")
    for l in range(len(tr.time_blocks)):
        up = "track_head.tracker.updateformer."
        read_tracker_self(b, tr.time_blocks[l], up + "time_blocks.{}".format(l))
        read_tracker_cross(b, tr.p2v_blocks[l], up + "space_point2virtual_blocks.{}".format(l), c)
        read_tracker_self(b, tr.sv_blocks[l], up + "space_virtual_blocks.{}".format(l))
        read_tracker_cross(b, tr.v2p_blocks[l], up + "space_virtual2point_blocks.{}".format(l), c)
    read_ln(b, tr.output_norm, "track_head.tracker.updateformer.output_norm")
    read_b(b, tr.flow_head, "track_head.tracker.updateformer.flow_head")

def checkpoints(b, s, m):
    """The formats a release of the family is read in, onto the model `m`
    (`m.dims` its dimensions)."""
    c = m.dims
    return [
        checkpoint(
            "hf",
            recognizes = lambda ckpt: (
                has("aggregator.camera_token")
                and has("camera_head.empty_pose_tokens")
                and has("depth_head.norm.weight")
            ),
            extra = lambda b, s: read_hf(b, s, c),
        ),
    ]
