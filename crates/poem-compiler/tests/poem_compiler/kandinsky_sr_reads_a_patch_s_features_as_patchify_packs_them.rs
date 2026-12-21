//! Kandinsky ImageSR's release orders a patch's features `(pt, ph, pw, c)`
//! in its input projection; `conv.patchify` packs them `(c, pt, ph, pw)`.
//! Each column must land at the place patchify puts its feature: checked on
//! a bare transformer's first block, the projection's every column given
//! its own index.

use crate::release_values::{Held, Scratch, bf16, imported_of, plane, seed, write_sparse};

const DIM: u64 = 2560;
const FF: u64 = 10240;
const TIME: u64 = 512;
const BAKED: u64 = 26;
const LATENT: usize = 16;
const CELLS: usize = 4;

/// The header of a bare transformer's first block: name, shape, dtype.
fn release() -> Vec<Held> {
    let in_cols = (LATENT * CELLS) as u64;
    let mut t: Vec<Held> = vec![
        ("time_embed_table".into(), vec![BAKED, TIME], "F32"),
        (
            "visual_embeddings.in_layer.weight".into(),
            vec![DIM, in_cols],
            "BF16",
        ),
        ("visual_embeddings.in_layer.bias".into(), vec![DIM], "BF16"),
        (
            "out_layer.modulation.out_layer.weight".into(),
            vec![2 * DIM, TIME],
            "F32",
        ),
        (
            "out_layer.modulation.out_layer.bias".into(),
            vec![2 * DIM],
            "F32",
        ),
        (
            "out_layer.out_layer.weight".into(),
            vec![in_cols, DIM],
            "BF16",
        ),
        ("out_layer.out_layer.bias".into(), vec![in_cols], "BF16"),
    ];
    let at = |leaf: &str| format!("visual_transformer_blocks.0.{leaf}");
    t.push((at("visual_modulation_table"), vec![BAKED, 6 * DIM], "BF16"));
    t.push((at("xattn_bias_table"), vec![BAKED, DIM], "F32"));
    for proj in ["to_query", "to_key", "to_value", "out_layer"] {
        t.push((
            at(&format!("self_attention.{proj}.weight")),
            vec![DIM, DIM],
            "BF16",
        ));
        t.push((
            at(&format!("self_attention.{proj}.bias")),
            vec![DIM],
            "BF16",
        ));
    }
    t.push((at("self_attention.query_norm.weight"), vec![128], "BF16"));
    t.push((at("self_attention.key_norm.weight"), vec![128], "BF16"));
    t.push((at("feed_forward.in_layer.weight"), vec![FF, DIM], "BF16"));
    t.push((at("feed_forward.out_layer.weight"), vec![DIM, FF], "BF16"));
    t.sort_by(|a, b| a.0.cmp(&b.0));
    t
}

#[test]
fn kandinsky_sr_reads_a_patch_s_features_as_patchify_packs_them() {
    let scratch = Scratch::new("kandinsky-sr-patch");
    let file = scratch.0.join("model.safetensors");
    write_sparse(&file, &release());
    // Every row's column `j` is `j`, exact in bf16.
    let cols = LATENT * CELLS;
    seed(&file, "visual_embeddings.in_layer.weight", |i| {
        let bits = ((((i / 2) % cols) as f32).to_bits() >> 16) as u16;
        bits.to_le_bytes()[i % 2]
    });
    let sink = imported_of(
        crate::programs::program("kandinsky_sr(size=2p0, layers=1)"),
        poem::Dtype::Bf16,
        &scratch.0,
        &["dit.vis_in.w"],
    );
    let got = plane(&sink, "dit.vis_in.w");
    for row in [0, DIM as usize - 1] {
        for (packed, (ch, cell)) in (0..LATENT)
            .flat_map(|ch| (0..CELLS).map(move |cell| (ch, cell)))
            .enumerate()
        {
            let released = cell * LATENT + ch;
            assert_eq!(
                bf16(got, row * cols + packed),
                released as f32,
                "row {row}: patchify's column {packed} (channel {ch}, cell {cell}) reads the release's {released}"
            );
        }
    }
}
