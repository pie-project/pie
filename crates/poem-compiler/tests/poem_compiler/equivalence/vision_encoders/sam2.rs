//! SAM 2.1: Hugging Face's `Sam2VideoModel`.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A SAM 2.1's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Sam2 {
    pub dims: [u64; 4],
    pub blocks: [u64; 4],
    /// Stage 0's attention window, the side of `pos_embed_window`.
    pub window: u64,
    /// The side of the position embedding's background, `pos_embed`.
    pub background: u64,
    pub fpn: u64,
    pub dec: u64,
    pub dec_layers: u64,
    pub dec_mlp: u64,
    pub mem: u64,
    pub mem_kv: u64,
    pub mem_layers: u64,
    pub mem_ffn: u64,
    pub mem_enc: u64,
    pub mem_out: u64,
    pub fuser_layers: u64,
    pub fuser_inter: u64,
}

/// A SAM 2.1 checkpoint of dimensions `c` stored at `stored`, its tensors
/// edited by `edit`.
pub fn sam2_checkpoint_with(
    dir: &Path,
    c: &Sam2,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new(stored);
    let conv = |t: &mut Tensors, stem: &str, out: u64, input: u64, k: u64| {
        t.put(format!("{stem}.weight"), &[out, input, k, k]);
        t.put(format!("{stem}.bias"), &[out]);
    };

    // The Hiera backbone and its FPN neck.
    conv(
        &mut t,
        "vision_encoder.backbone.patch_embed.projection",
        c.dims[0],
        3,
        7,
    );
    let d0 = c.dims[0];
    let (bkg, win) = (c.background, c.window);
    t.put("vision_encoder.backbone.pos_embed", &[1, d0, bkg, bkg]);
    t.put(
        "vision_encoder.backbone.pos_embed_window",
        &[1, d0, win, win],
    );
    let (mut flat, mut prev) = (0, c.dims[0]);
    for (stage, &dim) in c.dims.iter().enumerate() {
        for _ in 0..c.blocks[stage] {
            let n = |leaf: &str| format!("vision_encoder.backbone.blocks.{flat}.{leaf}");
            t.norm(&n("layer_norm1"), prev);
            if prev != dim {
                t.linear(&n("proj"), prev, dim);
            }
            t.linear(&n("attn.qkv"), prev, 3 * dim);
            t.linear(&n("attn.proj"), dim, dim);
            t.norm(&n("layer_norm2"), dim);
            t.linear(&n("mlp.proj_in"), dim, 4 * dim);
            t.linear(&n("mlp.proj_out"), 4 * dim, dim);
            (flat, prev) = (flat + 1, dim);
        }
    }
    for i in 0..4 {
        conv(
            &mut t,
            &format!("vision_encoder.neck.convs.{i}"),
            c.fpn,
            c.dims[3 - i],
            1,
        );
    }
    conv(&mut t, "mask_decoder.conv_s0", c.dec / 8, c.fpn, 1);
    conv(&mut t, "mask_decoder.conv_s1", c.dec / 4, c.fpn, 1);

    // The mask upscaler: ConvTranspose2d weights `[in, out, 2, 2]`.
    let d = c.dec;
    for (stem, input, out) in [("upscale_conv1", d, d / 4), ("upscale_conv2", d / 4, d / 8)] {
        t.put(format!("mask_decoder.{stem}.weight"), &[input, out, 2, 2]);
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
    let attn = |t: &mut Tensors, stem: &str, inner: u64| {
        for p in ["q_proj", "k_proj", "v_proj"] {
            t.linear(&format!("{stem}.{p}"), d, inner);
        }
        t.linear(&format!("{stem}.o_proj"), inner, d);
    };
    for l in 0..c.dec_layers {
        let n = |leaf: &str| format!("mask_decoder.transformer.layers.{l}.{leaf}");
        attn(&mut t, &n("self_attn"), d);
        attn(&mut t, &n("cross_attn_token_to_image"), d / 2);
        attn(&mut t, &n("cross_attn_image_to_token"), d / 2);
        for i in 1..=4 {
            t.norm(&n(&format!("layer_norm{i}")), d);
        }
        t.linear(&n("mlp.proj_in"), d, c.dec_mlp);
        t.linear(&n("mlp.proj_out"), c.dec_mlp, d);
    }
    attn(
        &mut t,
        "mask_decoder.transformer.final_attn_token_to_image",
        d / 2,
    );
    t.norm("mask_decoder.transformer.layer_norm_final_attn", d);
    let mlp3 = |t: &mut Tensors, stem: &str, out: u64| {
        t.linear(&format!("{stem}.proj_in"), d, d);
        t.linear(&format!("{stem}.layers.0"), d, d);
        t.linear(&format!("{stem}.proj_out"), d, out);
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
    let m = c.mem;
    for l in 0..c.mem_layers {
        let n = |leaf: &str| format!("memory_attention.layers.{l}.{leaf}");
        for i in 1..=3 {
            t.norm(&n(&format!("layer_norm{i}")), m);
        }
        for p in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            t.linear(&n(&format!("self_attn.{p}")), m, m);
        }
        t.linear(&n("cross_attn_image.q_proj"), m, m);
        t.linear(&n("cross_attn_image.k_proj"), c.mem_kv, m);
        t.linear(&n("cross_attn_image.v_proj"), c.mem_kv, m);
        t.linear(&n("cross_attn_image.o_proj"), m, m);
        t.linear(&n("linear1"), m, c.mem_ffn);
        t.linear(&n("linear2"), c.mem_ffn, m);
    }
    t.norm("memory_attention.layer_norm", m);

    // The memory encoder.
    let e = c.mem_enc;
    let chs = [1, 4, 16, 64, e];
    for i in 0..4 {
        let stem = format!("memory_encoder.mask_downsampler.layers.{i}");
        conv(&mut t, &format!("{stem}.conv"), chs[i + 1], chs[i], 3);
        t.norm(&format!("{stem}.layer_norm"), chs[i + 1]);
    }
    conv(
        &mut t,
        "memory_encoder.mask_downsampler.final_conv",
        e,
        e,
        1,
    );
    conv(&mut t, "memory_encoder.feature_projection", e, e, 1);
    for l in 0..c.fuser_layers {
        let n = |leaf: &str| format!("memory_encoder.memory_fuser.layers.{l}.{leaf}");
        conv(&mut t, &n("depthwise_conv"), e, 1, 7);
        t.norm(&n("layer_norm"), e);
        t.linear(&n("pointwise_conv1"), e, c.fuser_inter);
        t.linear(&n("pointwise_conv2"), c.fuser_inter, e);
        t.put(n("scale"), &[e]);
    }
    conv(&mut t, "memory_encoder.projection", c.mem_out, e, 1);
    t.written(dir, edit)
}

/// [`sam2_checkpoint_with`], unedited.
pub fn sam2_checkpoint(dir: &Path, c: &Sam2, stored: Stored) -> ztensor::Source {
    sam2_checkpoint_with(dir, c, stored, |_| {})
}
