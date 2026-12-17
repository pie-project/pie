//! Qwen3-VL-30B-A3B-Instruct-FP8 stores each layer's routed experts fused
//! and transposed, as Transformers lays them: `experts.gate_up_proj`
//! `[experts, hidden, 2 * inter]` and `experts.down_proj` `[experts, inter,
//! hidden]`, e4m3 codes each beside `_scale_inv` f32 factors a 128-square
//! block (`[experts, hidden / 128, 2 * inter / 128]`). Each leg of each
//! expert must land as its `[rows, cols]` transpose: imported as stored,
//! its codes and its block factors each transposed; at bf16 (gate and up
//! joined), each code times its block's factor. Checked on the release's
//! first layer, its gate, up and down banks given values, sixteen experts
//! wide (the entry's miniature), each expert at the release's widths.

use std::path::Path;

use crate::release_values::{
    Held, Scratch, bf16, bytes, e4m3, imported, imported_as_stored, plane, seed, seed_e4m3,
    write_sparse,
};

const ENTRY: &str = "qwen3_vl(experts=16,size=30b_a3b).poem";
const VOCAB: u64 = 151_936;
const HIDDEN: usize = 2048;
const INTER: usize = 768;
const EXPERTS: usize = 16;
const HEADS: u64 = 32;
const KV_HEADS: u64 = 4;
const HEAD: u64 = 128;

/// The header of the release's first layer and what it is recognized by.
fn release() -> Vec<Held> {
    let (h, i, e) = (HIDDEN as u64, INTER as u64, EXPERTS as u64);
    let lm = |leaf: &str| format!("model.language_model.{leaf}");
    let at = |leaf: &str| lm(&format!("layers.0.{leaf}"));
    let mut t: Vec<Held> = vec![
        (lm("embed_tokens.weight"), vec![VOCAB, h], "BF16"),
        (lm("norm.weight"), vec![h], "BF16"),
        ("lm_head.weight".into(), vec![VOCAB, h], "BF16"),
        (
            "model.visual.patch_embed.proj.weight".into(),
            vec![1152, 3, 2, 16, 16],
            "BF16",
        ),
        (at("input_layernorm.weight"), vec![h], "BF16"),
        (at("post_attention_layernorm.weight"), vec![h], "BF16"),
        (at("self_attn.q_norm.weight"), vec![HEAD], "BF16"),
        (at("self_attn.k_norm.weight"), vec![HEAD], "BF16"),
        (at("mlp.gate.weight"), vec![e, h], "BF16"),
        (at("mlp.experts.gate_up_proj"), vec![e, h, 2 * i], "F8_E4M3"),
        (
            at("mlp.experts.gate_up_proj_scale_inv"),
            vec![e, h / 128, 2 * i / 128],
            "F32",
        ),
        (at("mlp.experts.down_proj"), vec![e, i, h], "F8_E4M3"),
        (
            at("mlp.experts.down_proj_scale_inv"),
            vec![e, i / 128, h / 128],
            "F32",
        ),
    ];
    // The vision tower, which an import as stored reads beside the trunk.
    let v = |leaf: &str| format!("model.visual.{leaf}");
    t.push((v("patch_embed.proj.bias"), vec![1152], "BF16"));
    t.push((v("pos_embed.weight"), vec![2304, 1152], "BF16"));
    for b in 0..27 {
        for (leaf, shape) in [
            ("attn.proj", vec![1152, 1152]),
            ("attn.qkv", vec![3456, 1152]),
            ("mlp.linear_fc1", vec![4304, 1152]),
            ("mlp.linear_fc2", vec![1152, 4304]),
        ] {
            t.push((
                v(&format!("blocks.{b}.{leaf}.bias")),
                vec![shape[0]],
                "BF16",
            ));
            t.push((v(&format!("blocks.{b}.{leaf}.weight")), shape, "BF16"));
        }
        for norm in ["norm1", "norm2"] {
            for leaf in ["weight", "bias"] {
                t.push((v(&format!("blocks.{b}.{norm}.{leaf}")), vec![1152], "BF16"));
            }
        }
    }
    let mergers = (0..3)
        .map(|m| format!("deepstack_merger_list.{m}"))
        .chain(std::iter::once("merger".to_string()));
    for (at, merger) in mergers.enumerate() {
        let norm = if at < 3 { 4608 } else { 1152 };
        t.push((
            v(&format!("{merger}.linear_fc1.weight")),
            vec![4608, 4608],
            "BF16",
        ));
        t.push((v(&format!("{merger}.linear_fc1.bias")), vec![4608], "BF16"));
        t.push((
            v(&format!("{merger}.linear_fc2.weight")),
            vec![h, 4608],
            "BF16",
        ));
        t.push((v(&format!("{merger}.linear_fc2.bias")), vec![h], "BF16"));
        t.push((v(&format!("{merger}.norm.weight")), vec![norm], "BF16"));
        t.push((v(&format!("{merger}.norm.bias")), vec![norm], "BF16"));
    }
    for (proj, rows, cols) in [
        ("q_proj", HEADS * HEAD, h),
        ("k_proj", KV_HEADS * HEAD, h),
        ("v_proj", KV_HEADS * HEAD, h),
        ("o_proj", h, HEADS * HEAD),
    ] {
        t.push((
            at(&format!("self_attn.{proj}.weight")),
            vec![rows, cols],
            "F8_E4M3",
        ));
        t.push((
            at(&format!("self_attn.{proj}.weight_scale_inv")),
            vec![rows / 128, cols / 128],
            "F32",
        ));
    }
    t
}

/// Writes f32 powers of two, `2^-3` to `2^3`, element by element.
fn seed_factors(path: &Path, name: &str) {
    seed(path, name, |i| {
        let k = i32::try_from((i / 4).wrapping_mul(40_503) >> 3).unwrap_or(0) % 7 - 3;
        2f32.powi(k).to_le_bytes()[i % 4]
    });
}

fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}

/// The stored release's first layer, its expert banks given values.
fn seeded(dir: &Scratch) -> std::path::PathBuf {
    let path = dir.0.join("model.safetensors");
    write_sparse(&path, &release());
    let at = |leaf: &str| format!("model.language_model.layers.0.mlp.experts.{leaf}");
    seed_e4m3(&path, &at("gate_up_proj"));
    seed_e4m3(&path, &at("down_proj"));
    seed_factors(&path, &at("gate_up_proj_scale_inv"));
    seed_factors(&path, &at("down_proj_scale_inv"));
    path
}

/// Each leg: its plane, the stored tensor, the column it starts at in the
/// stored tensor's last axis, its `[rows, cols]` as the bank lays it, and
/// the stored tensor's last axis.
const LEGS: [(&str, &str, usize, usize, usize, usize); 3] = [
    ("gate", "gate_up_proj", 0, INTER, HIDDEN, 2 * INTER),
    ("up", "gate_up_proj", INTER, INTER, HIDDEN, 2 * INTER),
    ("down", "down_proj", 0, HIDDEN, INTER, HIDDEN),
];

/// The experts checked whole; the rest by a stride through every value.
fn checked(e: usize, r: usize, c: usize) -> bool {
    matches!(e, 0 | 1 | 9 | 15) || (e * 7 + r * 13 + c).is_multiple_of(97)
}

#[test]
fn a_fused_fp8_bank_lands_as_stored_each_leg_transposed() {
    let dir = Scratch::new("qwen3-vl-fused-fp8");
    let path = seeded(&dir);
    let planes = LEGS.map(|(leg, ..)| format!("layers.0.mlp.{leg}"));
    let scales = LEGS.map(|(leg, ..)| format!("layers.0.mlp.{leg}.scales"));
    let planes: Vec<&str> = planes.iter().chain(&scales).map(String::as_str).collect();
    let sink = imported_as_stored(ENTRY, 1, &dir.0, &planes);
    let stem = "model.language_model.layers.0.mlp.experts.";
    for (leg, name, at, rows, cols, width) in LEGS {
        let codes = bytes(&path, &format!("{stem}{name}"));
        let factors = bytes(&path, &format!("{stem}{name}_scale_inv"));
        let got = plane(&sink, &format!("layers.0.mlp.{leg}"));
        let got_factors = plane(&sink, &format!("layers.0.mlp.{leg}.scales"));
        assert_eq!(got.len(), EXPERTS * rows * cols, "`{leg}`'s codes");
        assert_eq!(
            got_factors.len(),
            4 * EXPERTS * (rows / 128) * (cols / 128),
            "`{leg}`'s factors"
        );
        for e in 0..EXPERTS {
            for r in 0..rows {
                for c in 0..cols {
                    if !checked(e, r, c) {
                        continue;
                    }
                    // the bank's `[e, r, c]` is the release's `[e, c, at + r]`
                    let want = codes[(e * cols + c) * width + at + r];
                    assert_eq!(
                        got[(e * rows + r) * cols + c],
                        want,
                        "`{leg}` [{e}, {r}, {c}]"
                    );
                }
            }
            let (rb, cb, wb) = (rows / 128, cols / 128, width / 128);
            for r in 0..rb {
                for c in 0..cb {
                    let want = f32_at(&factors, (e * cb + c) * wb + at / 128 + r);
                    assert_eq!(
                        f32_at(got_factors, (e * rb + r) * cb + c),
                        want,
                        "`{leg}`'s factor [{e}, {r}, {c}]"
                    );
                }
            }
        }
    }
}

#[test]
fn a_fused_fp8_bank_at_bf16_widens_each_code_by_its_block_s_factor() {
    let dir = Scratch::new("qwen3-vl-fused-fp8-bf16");
    let path = seeded(&dir);
    let sink = imported(
        ENTRY,
        poem::Dtype::Bf16,
        1,
        &dir.0,
        &["layers.0.mlp.gate_up", "layers.0.mlp.down"],
    );
    let stem = "model.language_model.layers.0.mlp.experts.";
    for (leg, name, at, rows, cols, width) in LEGS {
        let codes = bytes(&path, &format!("{stem}{name}"));
        let factors = bytes(&path, &format!("{stem}{name}_scale_inv"));
        // The deployment joins gate and up, an expert's gate rows then its
        // up rows: each leg is its rows of the join.
        let (got, held) = if leg == "down" {
            (plane(&sink, "layers.0.mlp.down"), rows)
        } else {
            (plane(&sink, "layers.0.mlp.gate_up"), 2 * rows)
        };
        assert_eq!(got.len(), 2 * EXPERTS * held * cols, "`{leg}`");
        let wb = width / 128;
        for e in 0..EXPERTS {
            for r in 0..rows {
                for c in 0..cols {
                    if !checked(e, r, c) {
                        continue;
                    }
                    let code = codes[(e * cols + c) * width + at + r];
                    let factor =
                        f32_at(&factors, (e * (cols / 128) + c / 128) * wb + (at + r) / 128);
                    // a power of two: the product is exact in bf16
                    let want = e4m3(code) * factor;
                    let have = bf16(got, (e * held + at + r) * cols + c);
                    assert!(have == want, "`{leg}` [{e}, {r}, {c}]: {have} for {want}");
                }
            }
        }
    }
}
