//! VGGT: Hugging Face's `facebook/VGGT-1B`.

use std::path::Path;

use super::{Stored, Tensors};
use crate::equivalence::Held;

/// A VGGT's dimensions, as its spec and its entry state them.
#[derive(Clone, Copy, Debug)]
pub struct Vggt {
    pub layers: u64,
    pub cam_layers: u64,
    pub dim: u64,
    pub head_dim: u64,
    pub patch: u64,
    pub grid_side: u64,
    pub dpt: [u64; 4],
    pub dpt_feat: u64,
    pub dpt_mid1: u64,
    pub dpt_mid2: u64,
    pub track_feat: u64,
    pub track_dim: u64,
    pub track_layers: u64,
    pub track_in: u64,
    pub track_corr_in: u64,
    pub track_flow_out: u64,
    pub track_virtual: u64,
}

/// A VGGT checkpoint of dimensions `c` stored at `stored`, its tensors
/// edited by `edit`.
pub fn vggt_checkpoint_with(
    dir: &Path,
    c: &Vggt,
    stored: Stored,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mut t = Tensors::new(stored);
    let conv = |t: &mut Tensors, stem: &str, out: u64, input: u64, k: u64, bias: bool| {
        t.put(format!("{stem}.weight"), &[out, input, k, k]);
        if bias {
            t.put(format!("{stem}.bias"), &[out]);
        }
    };
    let block = |t: &mut Tensors, stem: &str, dim: u64, qk_norm: bool| {
        t.norm(&format!("{stem}.norm1"), dim);
        t.linear(&format!("{stem}.attn.qkv"), dim, 3 * dim);
        if qk_norm {
            t.norm(&format!("{stem}.attn.q_norm"), c.head_dim);
            t.norm(&format!("{stem}.attn.k_norm"), c.head_dim);
        }
        t.linear(&format!("{stem}.attn.proj"), dim, dim);
        t.put(format!("{stem}.ls1.gamma"), &[dim]);
        t.norm(&format!("{stem}.norm2"), dim);
        t.linear(&format!("{stem}.mlp.fc1"), dim, 4 * dim);
        t.linear(&format!("{stem}.mlp.fc2"), 4 * dim, dim);
        t.put(format!("{stem}.ls2.gamma"), &[dim]);
    };

    // The aggregator.
    let d = c.dim;
    conv(
        &mut t,
        "aggregator.patch_embed.patch_embed.proj",
        d,
        3,
        c.patch,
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
        block(
            &mut t,
            &format!("aggregator.patch_embed.blocks.{l}"),
            d,
            false,
        );
    }
    t.norm("aggregator.patch_embed.norm", d);
    t.put("aggregator.camera_token", &[1, 2, 1, d]);
    t.put("aggregator.register_token", &[1, 2, 4, d]);
    for l in 0..c.layers {
        block(&mut t, &format!("aggregator.frame_blocks.{l}"), d, true);
        block(&mut t, &format!("aggregator.global_blocks.{l}"), d, true);
    }

    // The camera head.
    let d2 = 2 * d;
    t.norm("camera_head.token_norm", d2);
    t.put("camera_head.empty_pose_tokens", &[1, 1, 9]);
    t.linear("camera_head.embed_pose", 9, d2);
    t.linear("camera_head.poseLN_modulation.1", d2, 3 * d2);
    for l in 0..c.cam_layers {
        block(&mut t, &format!("camera_head.trunk.{l}"), d2, false);
    }
    t.norm("camera_head.trunk_norm", d2);
    t.linear("camera_head.pose_branch.fc1", d2, d);
    t.linear("camera_head.pose_branch.fc2", d, 9);

    // The DPT heads.
    let dpt = |t: &mut Tensors, p: &str, feat: u64, mid1: u64, out: Option<(u64, u64)>| {
        t.norm(&format!("{p}.norm"), d2);
        for (i, &ch) in c.dpt.iter().enumerate() {
            conv(t, &format!("{p}.projects.{i}"), ch, d2, 1, true);
        }
        t.put(
            format!("{p}.resize_layers.0.weight"),
            &[c.dpt[0], c.dpt[0], 4, 4],
        );
        t.put(format!("{p}.resize_layers.0.bias"), &[c.dpt[0]]);
        t.put(
            format!("{p}.resize_layers.1.weight"),
            &[c.dpt[1], c.dpt[1], 2, 2],
        );
        t.put(format!("{p}.resize_layers.1.bias"), &[c.dpt[1]]);
        conv(
            t,
            &format!("{p}.resize_layers.3"),
            c.dpt[3],
            c.dpt[3],
            3,
            true,
        );
        for (i, &ch) in c.dpt.iter().enumerate() {
            conv(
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
            let units: &[u64] = if r == 4 { &[2] } else { &[1, 2] };
            for u in units {
                conv(
                    t,
                    &format!("{stem}.resConfUnit{u}.conv1"),
                    feat,
                    feat,
                    3,
                    true,
                );
                conv(
                    t,
                    &format!("{stem}.resConfUnit{u}.conv2"),
                    feat,
                    feat,
                    3,
                    true,
                );
            }
            conv(t, &format!("{stem}.out_conv"), feat, feat, 1, true);
        }
        conv(t, &format!("{p}.scratch.output_conv1"), mid1, feat, 3, true);
        if let Some((mid2, out)) = out {
            conv(
                t,
                &format!("{p}.scratch.output_conv2.0"),
                mid2,
                mid1,
                3,
                true,
            );
            conv(
                t,
                &format!("{p}.scratch.output_conv2.2"),
                out,
                mid2,
                1,
                true,
            );
        }
    };
    dpt(
        &mut t,
        "depth_head",
        c.dpt_feat,
        c.dpt_mid1,
        Some((c.dpt_mid2, 2)),
    );
    dpt(
        &mut t,
        "point_head",
        c.dpt_feat,
        c.dpt_mid1,
        Some((c.dpt_mid2, 4)),
    );
    dpt(
        &mut t,
        "track_head.feature_extractor",
        c.track_feat,
        c.track_feat,
        None,
    );

    // The tracker.
    let (tf, td) = (c.track_feat, c.track_dim);
    let tr = "track_head.tracker";
    t.norm(&format!("{tr}.fmap_norm"), tf);
    t.norm(&format!("{tr}.ffeat_norm"), tf);
    t.linear(&format!("{tr}.ffeat_updater.0"), tf, tf);
    t.linear(&format!("{tr}.corr_mlp.fc1"), c.track_corr_in, td);
    t.linear(&format!("{tr}.corr_mlp.fc2"), td, tf);
    t.linear(&format!("{tr}.conf_predictor.0"), tf, 1);
    t.linear(&format!("{tr}.vis_predictor.0"), tf, 1);
    t.put(format!("{tr}.query_ref_token"), &[1, 2, c.track_in]);
    let up = format!("{tr}.updateformer");
    // The release's own spelling.
    t.put(format!("{up}.virual_tracks"), &[1, c.track_virtual, 1, td]);
    t.norm(&format!("{up}.input_norm"), c.track_in);
    t.linear(&format!("{up}.input_transform"), c.track_in, td);
    let mlp = |t: &mut Tensors, stem: &str| {
        t.norm(&format!("{stem}.norm1"), td);
        t.norm(&format!("{stem}.norm2"), td);
        t.linear(&format!("{stem}.mlp.fc1"), td, 4 * td);
        t.linear(&format!("{stem}.mlp.fc2"), 4 * td, td);
    };
    for l in 0..c.track_layers {
        for (blocks, attn) in [
            ("time_blocks", "attn"),
            ("space_virtual_blocks", "attn"),
            ("space_point2virtual_blocks", "cross_attn"),
            ("space_virtual2point_blocks", "cross_attn"),
        ] {
            let stem = format!("{up}.{blocks}.{l}");
            mlp(&mut t, &stem);
            if attn == "cross_attn" {
                t.norm(&format!("{stem}.norm_context"), td);
            }
            t.put(format!("{stem}.{attn}.in_proj_weight"), &[3 * td, td]);
            t.put(format!("{stem}.{attn}.in_proj_bias"), &[3 * td]);
            t.linear(&format!("{stem}.{attn}.out_proj"), td, td);
        }
    }
    t.norm(&format!("{up}.output_norm"), td);
    t.linear(&format!("{up}.flow_head"), td, c.track_flow_out);
    t.written(dir, edit)
}

/// [`vggt_checkpoint_with`], unedited.
pub fn vggt_checkpoint(dir: &Path, c: &Vggt, stored: Stored) -> ztensor::Source {
    vggt_checkpoint_with(dir, c, stored, |_| {})
}
