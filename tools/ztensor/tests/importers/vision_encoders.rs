//! The vision encoders, dense predictors, video and 3D families: each read
//! whole from a release of its miniature, named as its published release
//! (Transformers', or timm's) names its tensors.

use crate::common::{Dtype, Tensors, reads_whole};

/// These families release f32.
fn tensors() -> Tensors {
    Tensors::new("").at(Dtype::F32)
}

/// A convolution's `.weight` `shape` and, with `bias`, its `.bias`.
fn conv(t: &mut Tensors, stem: &str, shape: &[usize], bias: bool) {
    t.put(format!("{stem}.weight"), shape);
    if bias {
        t.put(format!("{stem}.bias"), &[shape[0]]);
    }
}

#[test]
fn vit() {
    // `vit(size=base)` two layers deep, as a bare `ViTModel` beside its classifier.
    let (layers, h, inter, patch, side, classes) = (2, 768, 3072, 16, 14, 1000);
    let mut t = tensors();
    conv(
        &mut t,
        "embeddings.patch_embeddings.projection",
        &[h, 3, patch, patch],
        true,
    );
    t.put("embeddings.cls_token", &[1, 1, h]);
    t.put("embeddings.position_embeddings", &[1, 1 + side * side, h]);
    for l in 0..layers {
        let n = |leaf: &str| format!("encoder.layer.{l}.{leaf}");
        t.norm(n("layernorm_before"), h);
        for qkv in ["query", "key", "value"] {
            t.biased(n(&format!("attention.attention.{qkv}")), h, h);
        }
        t.biased(n("attention.output.dense"), h, h);
        t.norm(n("layernorm_after"), h);
        t.biased(n("intermediate.dense"), inter, h);
        t.biased(n("output.dense"), h, inter);
    }
    t.norm("layernorm", h);
    t.biased("classifier", classes, h);
    reads_whole("vit.poem", &["size=base", "layers=2"], &t.release());
}

#[test]
fn dino2() {
    // `dino2(size=registers_small)` two layers deep: four registers, a GELU
    // MLP, under `dinov2.`.
    let (layers, h, inter, patch, side, registers) = (2, 384, 1536, 14, 37, 4);
    let mut t = tensors();
    let e = |leaf: &str| format!("dinov2.embeddings.{leaf}");
    conv(
        &mut t,
        &e("patch_embeddings.projection"),
        &[h, 3, patch, patch],
        true,
    );
    t.put(e("cls_token"), &[1, 1, h]);
    // (The release's `embeddings.mask_token`, for masked pretraining, is
    // left out: no forward reads it, so no importer does.)
    t.put(e("register_tokens"), &[1, registers, h]);
    t.put(e("position_embeddings"), &[1, 1 + side * side, h]);
    for l in 0..layers {
        let n = |leaf: &str| format!("dinov2.encoder.layer.{l}.{leaf}");
        t.norm(n("norm1"), h);
        for qkv in ["query", "key", "value"] {
            t.biased(n(&format!("attention.attention.{qkv}")), h, h);
        }
        t.biased(n("attention.output.dense"), h, h);
        t.put(n("layer_scale1.lambda1"), &[h]);
        t.norm(n("norm2"), h);
        t.biased(n("mlp.fc1"), inter, h);
        t.biased(n("mlp.fc2"), h, inter);
        t.put(n("layer_scale2.lambda1"), &[h]);
    }
    t.norm("dinov2.layernorm", h);
    reads_whole(
        "dino2.poem",
        &["size=registers_small", "layers=2"],
        &t.release(),
    );
}

#[test]
fn dino3() {
    // `dino3(size=small)` two layers deep as timm stores it: four registers,
    // a GELU MLP.
    let (layers, h, inter, registers) = (2, 384, 1536, 4);
    let mut t = tensors();
    conv(&mut t, "patch_embed.proj", &[h, 3, 16, 16], true);
    t.put("cls_token", &[1, 1, h]);
    t.put("reg_token", &[1, registers, h]);
    for l in 0..layers {
        let n = |leaf: &str| format!("blocks.{l}.{leaf}");
        t.norm(n("norm1"), h);
        t.put(n("attn.qkv.weight"), &[3 * h, h]);
        t.biased(n("attn.proj"), h, h);
        t.put(n("gamma_1"), &[h]);
        t.norm(n("norm2"), h);
        t.biased(n("mlp.fc1"), inter, h);
        t.biased(n("mlp.fc2"), h, inter);
        t.put(n("gamma_2"), &[h]);
    }
    t.norm("norm", h);
    reads_whole("dino3.poem", &["size=small", "layers=2"], &t.release());
}

#[test]
fn convnext() {
    // `convnext(size=tiny)` as Transformers' `ConvNextForImageClassification`.
    let (depths, d, classes) = ([3, 3, 9, 3], [96, 192, 384, 768], 1000);
    let mut t = tensors();
    let p = "convnext.";
    conv(
        &mut t,
        &format!("{p}embeddings.patch_embeddings"),
        &[d[0], 3, 4, 4],
        true,
    );
    t.norm(format!("{p}embeddings.layernorm"), d[0]);
    for s in 0..4 {
        let dim = d[s];
        if s > 0 {
            let down = |i: usize| format!("{p}encoder.stages.{s}.downsampling_layer.{i}");
            t.norm(down(0), d[s - 1]);
            conv(&mut t, &down(1), &[dim, d[s - 1], 2, 2], true);
        }
        for b in 0..depths[s] {
            let n = |leaf: &str| format!("{p}encoder.stages.{s}.layers.{b}.{leaf}");
            conv(&mut t, &n("dwconv"), &[dim, 1, 7, 7], true);
            t.norm(n("layernorm"), dim);
            t.biased(n("pwconv1"), 4 * dim, dim);
            t.biased(n("pwconv2"), dim, 4 * dim);
            t.put(n("layer_scale_parameter"), &[dim]);
        }
    }
    t.norm(format!("{p}layernorm"), d[3]);
    t.biased("classifier", classes, d[3]);
    reads_whole("convnext.poem", &["size=tiny"], &t.release());
}

#[test]
fn sam2() {
    // `sam2(size=tiny)` as Transformers' `Sam2VideoModel`; its background
    // position table 7 cells a side, as the released sizes' but base-plus.
    let dims = [96, 192, 384, 768];
    let blocks = [1, 2, 7, 2];
    let (window, background, fpn, d) = (8, 7, 256, 256);
    let (dec_layers, dec_mlp) = (2, 2048);
    let (m, mem_kv, mem_layers, mem_ffn) = (256, 64, 4, 2048);
    let (e, mem_out, fuser_layers, fuser_inter) = (256, 64, 2, 1024);
    let mut t = tensors();
    let square = |t: &mut Tensors, stem: &str, out: usize, inp: usize, k: usize| {
        conv(t, stem, &[out, inp, k, k], true);
    };

    // The Hiera backbone and its FPN neck.
    square(
        &mut t,
        "vision_encoder.backbone.patch_embed.projection",
        dims[0],
        3,
        7,
    );
    t.put(
        "vision_encoder.backbone.pos_embed",
        &[1, dims[0], background, background],
    );
    t.put(
        "vision_encoder.backbone.pos_embed_window",
        &[1, dims[0], window, window],
    );
    let (mut flat, mut prev) = (0, dims[0]);
    for (stage, &dim) in dims.iter().enumerate() {
        for _ in 0..blocks[stage] {
            let n = |leaf: &str| format!("vision_encoder.backbone.blocks.{flat}.{leaf}");
            t.norm(n("layer_norm1"), prev);
            if prev != dim {
                t.biased(n("proj"), dim, prev);
            }
            t.biased(n("attn.qkv"), 3 * dim, prev);
            t.biased(n("attn.proj"), dim, dim);
            t.norm(n("layer_norm2"), dim);
            t.biased(n("mlp.proj_in"), 4 * dim, dim);
            t.biased(n("mlp.proj_out"), dim, 4 * dim);
            (flat, prev) = (flat + 1, dim);
        }
    }
    for i in 0..4 {
        square(
            &mut t,
            &format!("vision_encoder.neck.convs.{i}"),
            fpn,
            dims[3 - i],
            1,
        );
    }
    square(&mut t, "mask_decoder.conv_s0", d / 8, fpn, 1);
    square(&mut t, "mask_decoder.conv_s1", d / 4, fpn, 1);

    // The mask upscaler: ConvTranspose2d weights `[in, out, 2, 2]`.
    for (stem, inp, out) in [("upscale_conv1", d, d / 4), ("upscale_conv2", d / 4, d / 8)] {
        t.put(format!("mask_decoder.{stem}.weight"), &[inp, out, 2, 2]);
        t.put(format!("mask_decoder.{stem}.bias"), &[out]);
    }
    t.norm("mask_decoder.upscale_layer_norm", d / 4);

    // The Two-Way mask decoder and its prompt embeddings.
    t.put("mask_decoder.obj_score_token.weight", &[1, d]);
    t.put("mask_decoder.iou_token.weight", &[1, d]);
    t.put("mask_decoder.mask_tokens.weight", &[4, d]);
    t.put("prompt_encoder.point_embed.weight", &[4, d]);
    t.put("prompt_encoder.not_a_point_embed.weight", &[1, d]);
    t.put("prompt_encoder.no_mask_embed.weight", &[1, d]);
    let attn = |t: &mut Tensors, stem: &str, inner: usize| {
        for p in ["q_proj", "k_proj", "v_proj"] {
            t.biased(format!("{stem}.{p}"), inner, d);
        }
        t.biased(format!("{stem}.o_proj"), d, inner);
    };
    for l in 0..dec_layers {
        let n = |leaf: &str| format!("mask_decoder.transformer.layers.{l}.{leaf}");
        attn(&mut t, &n("self_attn"), d);
        attn(&mut t, &n("cross_attn_token_to_image"), d / 2);
        attn(&mut t, &n("cross_attn_image_to_token"), d / 2);
        for i in 1..=4 {
            t.norm(n(&format!("layer_norm{i}")), d);
        }
        t.biased(n("mlp.proj_in"), dec_mlp, d);
        t.biased(n("mlp.proj_out"), d, dec_mlp);
    }
    attn(
        &mut t,
        "mask_decoder.transformer.final_attn_token_to_image",
        d / 2,
    );
    t.norm("mask_decoder.transformer.layer_norm_final_attn", d);
    let mlp3 = |t: &mut Tensors, stem: &str, out: usize| {
        t.biased(format!("{stem}.proj_in"), d, d);
        t.biased(format!("{stem}.layers.0"), d, d);
        t.biased(format!("{stem}.proj_out"), out, d);
    };
    for i in 0..4 {
        mlp3(
            &mut t,
            &format!("mask_decoder.output_hypernetworks_mlps.{i}"),
            d / 8,
        );
    }
    mlp3(&mut t, "mask_decoder.iou_prediction_head", 4);
    mlp3(&mut t, "mask_decoder.pred_obj_score_head", 1);
    mlp3(&mut t, "object_pointer_proj", d);

    // Memory attention.
    for l in 0..mem_layers {
        let n = |leaf: &str| format!("memory_attention.layers.{l}.{leaf}");
        for i in 1..=3 {
            t.norm(n(&format!("layer_norm{i}")), m);
        }
        for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            t.biased(n(&format!("self_attn.{p}")), m, m);
        }
        t.biased(n("cross_attn_image.q_proj"), m, m);
        t.biased(n("cross_attn_image.k_proj"), m, mem_kv);
        t.biased(n("cross_attn_image.v_proj"), m, mem_kv);
        t.biased(n("cross_attn_image.o_proj"), m, m);
        t.biased(n("linear1"), mem_ffn, m);
        t.biased(n("linear2"), m, mem_ffn);
    }
    t.norm("memory_attention.layer_norm", m);

    // The memory encoder.
    let chs = [1, 4, 16, 64, e];
    for i in 0..4 {
        let stem = format!("memory_encoder.mask_downsampler.layers.{i}");
        square(&mut t, &format!("{stem}.conv"), chs[i + 1], chs[i], 3);
        t.norm(format!("{stem}.layer_norm"), chs[i + 1]);
    }
    square(
        &mut t,
        "memory_encoder.mask_downsampler.final_conv",
        e,
        e,
        1,
    );
    square(&mut t, "memory_encoder.feature_projection", e, e, 1);
    for l in 0..fuser_layers {
        let n = |leaf: &str| format!("memory_encoder.memory_fuser.layers.{l}.{leaf}");
        square(&mut t, &n("depthwise_conv"), e, 1, 7);
        t.norm(n("layer_norm"), e);
        t.biased(n("pointwise_conv1"), fuser_inter, e);
        t.biased(n("pointwise_conv2"), e, fuser_inter);
        t.put(n("scale"), &[e]);
    }
    square(&mut t, "memory_encoder.projection", mem_out, e, 1);
    reads_whole("sam2.poem", &["size=tiny"], &t.release());
}

#[test]
fn depth_anything2() {
    // `depth_anything2(size=small)` as Transformers'
    // `DepthAnythingForDepthEstimation`.
    let (layers, h, inter, side) = (12, 384, 1536, 37);
    let (neck, fh, head) = ([48, 96, 192, 384], 64, 32);
    let mut t = tensors();
    t.put("backbone.embeddings.cls_token", &[1, 1, h]);
    // (The release's `backbone.embeddings.mask_token`, for DINOv2's masked
    // pretraining, is left out: no forward reads it, so no importer does.)
    t.put(
        "backbone.embeddings.position_embeddings",
        &[1, 1 + side * side, h],
    );
    conv(
        &mut t,
        "backbone.embeddings.patch_embeddings.projection",
        &[h, 3, 14, 14],
        true,
    );
    for l in 0..layers {
        let n = |leaf: &str| format!("backbone.encoder.layer.{l}.{leaf}");
        t.norm(n("norm1"), h);
        for qkv in ["query", "key", "value"] {
            t.biased(n(&format!("attention.attention.{qkv}")), h, h);
        }
        t.biased(n("attention.output.dense"), h, h);
        t.put(n("layer_scale1.lambda1"), &[h]);
        t.norm(n("norm2"), h);
        t.biased(n("mlp.fc1"), inter, h);
        t.biased(n("mlp.fc2"), h, inter);
        t.put(n("layer_scale2.lambda1"), &[h]);
    }
    t.norm("backbone.layernorm", h);
    let r = |i: usize, leaf: &str| format!("neck.reassemble_stage.layers.{i}.{leaf}");
    for (i, &n) in neck.iter().enumerate() {
        conv(&mut t, &r(i, "projection"), &[n, h, 1, 1], true);
        conv(&mut t, &format!("neck.convs.{i}"), &[fh, n, 3, 3], false);
    }
    // ConvTranspose2d weights `[in, out, k, k]`.
    conv(&mut t, &r(0, "resize"), &[neck[0], neck[0], 4, 4], true);
    conv(&mut t, &r(1, "resize"), &[neck[1], neck[1], 2, 2], true);
    conv(&mut t, &r(3, "resize"), &[neck[3], neck[3], 3, 3], true);
    for i in 0..4 {
        let f = |leaf: &str| format!("neck.fusion_stage.layers.{i}.{leaf}");
        // (The first fusion layer has no deeper level to add: its release's
        // `residual_layer1`, which nothing reads, is left out.)
        let units: &[&str] = if i == 0 {
            &["residual_layer2"]
        } else {
            &["residual_layer1", "residual_layer2"]
        };
        for unit in units {
            for which in ["convolution1", "convolution2"] {
                conv(
                    &mut t,
                    &f(&format!("{unit}.{which}")),
                    &[fh, fh, 3, 3],
                    true,
                );
            }
        }
        conv(&mut t, &f("projection"), &[fh, fh, 1, 1], true);
    }
    conv(&mut t, "head.conv1", &[fh / 2, fh, 3, 3], true);
    conv(&mut t, "head.conv2", &[head, fh / 2, 3, 3], true);
    conv(&mut t, "head.conv3", &[1, head, 1, 1], true);
    reads_whole("depth_anything2.poem", &["size=small"], &t.release());
}

/// A VGGT's dimensions.
struct Vggt {
    layers: usize,
    cam_layers: usize,
    dim: usize,
    head_dim: usize,
    patch: usize,
    grid_side: usize,
    dpt: [usize; 4],
    dpt_feat: usize,
    dpt_mid1: usize,
    dpt_mid2: usize,
    track_feat: usize,
    track_dim: usize,
    track_layers: usize,
    track_in: usize,
    track_corr_in: usize,
    track_flow_out: usize,
    track_virtual: usize,
}

/// A VGGT block under `stem`, `dim` wide.
fn vggt_block(t: &mut Tensors, c: &Vggt, stem: &str, dim: usize, qk_norm: bool) {
    t.norm(format!("{stem}.norm1"), dim);
    t.biased(format!("{stem}.attn.qkv"), 3 * dim, dim);
    if qk_norm {
        t.norm(format!("{stem}.attn.q_norm"), c.head_dim);
        t.norm(format!("{stem}.attn.k_norm"), c.head_dim);
    }
    t.biased(format!("{stem}.attn.proj"), dim, dim);
    t.put(format!("{stem}.ls1.gamma"), &[dim]);
    t.norm(format!("{stem}.norm2"), dim);
    t.biased(format!("{stem}.mlp.fc1"), 4 * dim, dim);
    t.biased(format!("{stem}.mlp.fc2"), dim, 4 * dim);
    t.put(format!("{stem}.ls2.gamma"), &[dim]);
}

/// A DPT head under `p`: features `feat` wide, its first output convolution
/// `mid1` wide, and its last two where `out` states them.
fn vggt_dpt(
    t: &mut Tensors,
    c: &Vggt,
    p: &str,
    feat: usize,
    mid1: usize,
    out: Option<(usize, usize)>,
) {
    let d2 = 2 * c.dim;
    let square = |t: &mut Tensors, stem: &str, out: usize, inp: usize, k: usize, bias: bool| {
        conv(t, stem, &[out, inp, k, k], bias);
    };
    t.norm(format!("{p}.norm"), d2);
    for (i, &ch) in c.dpt.iter().enumerate() {
        square(t, &format!("{p}.projects.{i}"), ch, d2, 1, true);
    }
    // ConvTranspose2d weights `[in, out, k, k]`.
    conv(
        t,
        &format!("{p}.resize_layers.0"),
        &[c.dpt[0], c.dpt[0], 4, 4],
        true,
    );
    conv(
        t,
        &format!("{p}.resize_layers.1"),
        &[c.dpt[1], c.dpt[1], 2, 2],
        true,
    );
    square(
        t,
        &format!("{p}.resize_layers.3"),
        c.dpt[3],
        c.dpt[3],
        3,
        true,
    );
    for (i, &ch) in c.dpt.iter().enumerate() {
        square(
            t,
            &format!("{p}.scratch.layer{}_rn", i + 1),
            feat,
            ch,
            3,
            false,
        );
    }
    for r in 1..=4 {
        let stem = format!("{p}.scratch.refinenet{r}");
        let units: &[usize] = if r == 4 { &[2] } else { &[1, 2] };
        for u in units {
            for which in ["conv1", "conv2"] {
                square(
                    t,
                    &format!("{stem}.resConfUnit{u}.{which}"),
                    feat,
                    feat,
                    3,
                    true,
                );
            }
        }
        square(t, &format!("{stem}.out_conv"), feat, feat, 1, true);
    }
    square(t, &format!("{p}.scratch.output_conv1"), mid1, feat, 3, true);
    if let Some((mid2, out)) = out {
        square(
            t,
            &format!("{p}.scratch.output_conv2.0"),
            mid2,
            mid1,
            3,
            true,
        );
        square(
            t,
            &format!("{p}.scratch.output_conv2.2"),
            out,
            mid2,
            1,
            true,
        );
    }
}

#[test]
fn vggt() {
    // `facebook/VGGT-1B` cut to two layers of each stack.
    let c = Vggt {
        layers: 2,
        cam_layers: 2,
        dim: 1024,
        head_dim: 64,
        patch: 14,
        grid_side: 37,
        dpt: [256, 512, 1024, 1024],
        dpt_feat: 256,
        dpt_mid1: 128,
        dpt_mid2: 32,
        track_feat: 128,
        track_dim: 384,
        track_layers: 2,
        track_in: 388,
        track_corr_in: 567,
        track_flow_out: 130,
        track_virtual: 64,
    };
    let mut t = tensors();

    // The aggregator.
    let d = c.dim;
    conv(
        &mut t,
        "aggregator.patch_embed.patch_embed.proj",
        &[d, 3, c.patch, c.patch],
        true,
    );
    t.put("aggregator.patch_embed.cls_token", &[1, 1, d]);
    t.put("aggregator.patch_embed.mask_token", &[1, d]);
    t.put("aggregator.patch_embed.register_tokens", &[1, 4, d]);
    t.put(
        "aggregator.patch_embed.pos_embed",
        &[1, 1 + c.grid_side * c.grid_side, d],
    );
    for l in 0..c.layers {
        vggt_block(
            &mut t,
            &c,
            &format!("aggregator.patch_embed.blocks.{l}"),
            d,
            false,
        );
    }
    t.norm("aggregator.patch_embed.norm", d);
    t.put("aggregator.camera_token", &[1, 2, 1, d]);
    t.put("aggregator.register_token", &[1, 2, 4, d]);
    for l in 0..c.layers {
        vggt_block(&mut t, &c, &format!("aggregator.frame_blocks.{l}"), d, true);
        vggt_block(
            &mut t,
            &c,
            &format!("aggregator.global_blocks.{l}"),
            d,
            true,
        );
    }

    // The camera head.
    let d2 = 2 * d;
    t.norm("camera_head.token_norm", d2);
    t.put("camera_head.empty_pose_tokens", &[1, 1, 9]);
    t.biased("camera_head.embed_pose", d2, 9);
    t.biased("camera_head.poseLN_modulation.1", 3 * d2, d2);
    for l in 0..c.cam_layers {
        vggt_block(&mut t, &c, &format!("camera_head.trunk.{l}"), d2, false);
    }
    t.norm("camera_head.trunk_norm", d2);
    t.biased("camera_head.pose_branch.fc1", d, d2);
    t.biased("camera_head.pose_branch.fc2", 9, d);

    // The DPT heads.
    let (feat, mid1, mid2) = (c.dpt_feat, c.dpt_mid1, c.dpt_mid2);
    vggt_dpt(&mut t, &c, "depth_head", feat, mid1, Some((mid2, 2)));
    vggt_dpt(&mut t, &c, "point_head", feat, mid1, Some((mid2, 4)));
    let tf = c.track_feat;
    vggt_dpt(&mut t, &c, "track_head.feature_extractor", tf, tf, None);

    // The tracker.
    let td = c.track_dim;
    let tr = "track_head.tracker";
    t.norm(format!("{tr}.fmap_norm"), tf);
    t.norm(format!("{tr}.ffeat_norm"), tf);
    t.biased(format!("{tr}.ffeat_updater.0"), tf, tf);
    t.biased(format!("{tr}.corr_mlp.fc1"), td, c.track_corr_in);
    t.biased(format!("{tr}.corr_mlp.fc2"), tf, td);
    t.biased(format!("{tr}.conf_predictor.0"), 1, tf);
    t.biased(format!("{tr}.vis_predictor.0"), 1, tf);
    t.put(format!("{tr}.query_ref_token"), &[1, 2, c.track_in]);
    let up = format!("{tr}.updateformer");
    // The release's own spelling.
    t.put(format!("{up}.virual_tracks"), &[1, c.track_virtual, 1, td]);
    t.norm(format!("{up}.input_norm"), c.track_in);
    t.biased(format!("{up}.input_transform"), td, c.track_in);
    for l in 0..c.track_layers {
        for (blocks, attn) in [
            ("time_blocks", "attn"),
            ("space_virtual_blocks", "attn"),
            ("space_point2virtual_blocks", "cross_attn"),
            ("space_virtual2point_blocks", "cross_attn"),
        ] {
            let stem = format!("{up}.{blocks}.{l}");
            t.norm(format!("{stem}.norm1"), td);
            t.norm(format!("{stem}.norm2"), td);
            t.biased(format!("{stem}.mlp.fc1"), 4 * td, td);
            t.biased(format!("{stem}.mlp.fc2"), td, 4 * td);
            if attn == "cross_attn" {
                t.norm(format!("{stem}.norm_context"), td);
            }
            t.put(format!("{stem}.{attn}.in_proj_weight"), &[3 * td, td]);
            t.put(format!("{stem}.{attn}.in_proj_bias"), &[3 * td]);
            t.biased(format!("{stem}.{attn}.out_proj"), td, td);
        }
    }
    t.norm(format!("{up}.output_norm"), td);
    t.biased(format!("{up}.flow_head"), c.track_flow_out, td);
    reads_whole("vggt.poem", &["layers=2", "size=1b"], &t.release());
}

#[test]
fn vjepa2() {
    // `vjepa2(size=vitl)` as Transformers' `VJEPA2Model`, cut to two layers
    // of each stack.
    let (layers, h, inter) = (2, 1024, 4096);
    let (pred_layers, ph, pred_inter, mask_tokens) = (2, 384, 1536, 10);
    let mut t = tensors();
    let block = |t: &mut Tensors, stem: &str, h: usize, inter: usize| {
        t.norm(format!("{stem}.norm1"), h);
        for proj in ["query", "key", "value", "proj"] {
            t.biased(format!("{stem}.attention.{proj}"), h, h);
        }
        t.norm(format!("{stem}.norm2"), h);
        t.biased(format!("{stem}.mlp.fc1"), inter, h);
        t.biased(format!("{stem}.mlp.fc2"), h, inter);
    };
    conv(
        &mut t,
        "encoder.embeddings.patch_embeddings.proj",
        &[h, 3, 2, 16, 16],
        true,
    );
    for l in 0..layers {
        block(&mut t, &format!("encoder.layer.{l}"), h, inter);
    }
    t.norm("encoder.layernorm", h);
    t.put("predictor.embeddings.mask_tokens", &[mask_tokens, 1, 1, ph]);
    t.biased("predictor.embeddings.predictor_embeddings", ph, h);
    for l in 0..pred_layers {
        block(&mut t, &format!("predictor.layer.{l}"), ph, pred_inter);
    }
    t.norm("predictor.layernorm", ph);
    t.biased("predictor.proj", h, ph);
    reads_whole("vjepa2.poem", &["layers=2", "size=vitl"], &t.release());
}
