//! An MXFP8 transformer as ComfyUI releases it (Krea-2's): each projection's
//! e4m3 codes beside one exponent a 1x32 block of each row, stored `U8`
//! (`.weight_scale`) in cuBLAS's tiled order, a 128-row by 4-block tile at a
//! time, the edge tiles padded whole; the file's `_quantization_metadata`
//! states each layer it quantized so. Imported as stored, a projection must
//! land its codes byte for byte and its exponents in row order, its padding
//! dropped, whatever another file of the release states of itself (here one
//! read first, stating it quantized nothing).

use crate::release_values::{
    Held, Scratch, bytes, imported_as_stored, plane, seed_e4m3, seed_exponents,
    write_sparse_stating,
};

// Krea-2's layout at the least width that still tiles each projection more
// than once each way (a tile 128 rows by 4 blocks of 32).
const DIM: u64 = 256;
const INTER: u64 = 512;
const TF_DIM: u64 = 256;
const MOD: u64 = 6 * DIM;
const BLOCKS: u64 = 1;
const SMALL: &str =
    "size=12b,dim=256,heads=2,kv_heads=1,inter=512,dit_layers=1,tf_dim=256,tf_heads=2";

/// `n` rounded up to whole `to`s.
fn whole(n: u64, to: u64) -> u64 {
    n.div_ceil(to) * to
}

/// The transformer's header (name, shape, dtype) with its text fusion's
/// MLP `tf_inter` wide, and the layers it states MXFP8.
fn release(tf_inter: u64) -> (Vec<Held>, Vec<String>) {
    let mut t: Vec<Held> = Vec::new();
    let mut bf16 = |name: &str, shape: &[u64]| t.push((name.into(), shape.to_vec(), "BF16"));
    bf16("first.weight", &[DIM, 64]);
    bf16("first.bias", &[DIM]);
    for (at, cols) in [(0, 256), (2, DIM)] {
        bf16(&format!("tmlp.{at}.weight"), &[DIM, cols]);
        bf16(&format!("tmlp.{at}.bias"), &[DIM]);
    }
    bf16("tproj.1.weight", &[MOD, DIM]);
    bf16("tproj.1.bias", &[MOD]);
    bf16("txtfusion.projector.weight", &[1, 12]);
    bf16("txtmlp.0.scale", &[TF_DIM]);
    for (at, cols) in [(1, TF_DIM), (3, DIM)] {
        bf16(&format!("txtmlp.{at}.weight"), &[DIM, cols]);
        bf16(&format!("txtmlp.{at}.bias"), &[DIM]);
    }
    bf16("last.linear.weight", &[64, DIM]);
    bf16("last.linear.bias", &[64]);
    bf16("last.modulation.lin", &[2, DIM]);
    bf16("last.norm.scale", &[DIM]);
    let mut blocks = Vec::new();
    for kind in ["layerwise_blocks", "refiner_blocks"] {
        for n in 0..2 {
            blocks.push((format!("txtfusion.{kind}.{n}"), TF_DIM, TF_DIM, tf_inter));
        }
    }
    for n in 0..BLOCKS {
        blocks.push((format!("blocks.{n}"), DIM, DIM / 2, INTER));
    }
    let mut layers = Vec::new();
    for (at, dim, kv, inter) in blocks {
        let mut mx = |leaf: &str, rows: u64, cols: u64| {
            t.push((format!("{at}.{leaf}.weight"), vec![rows, cols], "F8_E4M3"));
            let tiled = vec![whole(rows, 128), whole(cols / 32, 4)];
            t.push((format!("{at}.{leaf}.weight_scale"), tiled, "U8"));
            layers.push(format!("{at}.{leaf}"));
        };
        mx("attn.wq", dim, dim);
        mx("attn.wk", kv, dim);
        mx("attn.wv", kv, dim);
        mx("attn.gate", dim, dim);
        mx("attn.wo", dim, dim);
        mx("mlp.gate", inter, dim);
        mx("mlp.up", inter, dim);
        mx("mlp.down", dim, inter);
        for leaf in ["attn.qknorm.qnorm.scale", "attn.qknorm.knorm.scale"] {
            t.push((format!("{at}.{leaf}"), vec![128], "BF16"));
        }
        for leaf in ["prenorm.scale", "postnorm.scale"] {
            t.push((format!("{at}.{leaf}"), vec![dim], "BF16"));
        }
        if at.starts_with("blocks.") {
            t.push((format!("{at}.mod.lin"), vec![MOD], "BF16"));
        }
    }
    (t, layers)
}

/// The `rows` by `blocks` exponents in row order of `tiled`, cuBLAS's tiles
/// of them padded whole.
fn untiled(tiled: &[u8], rows: usize, blocks: usize) -> Vec<u8> {
    let across = blocks.div_ceil(4);
    let mut want = vec![0u8; rows * blocks];
    for (r, row) in want.chunks_mut(blocks).enumerate() {
        let (tile, within) = (r / 128, r % 128);
        for (j, e) in row.iter_mut().enumerate() {
            let at = (((tile * across + j / 4) * 32 + within % 32) * 4 + within / 32) * 4 + j % 4;
            *e = tiled[at];
        }
    }
    want
}

/// Imports Krea-2 (`entry`) over its Comfy release with the text fusion's
/// MLP `tf_inter` wide, and checks the first layerwise block's `legs` (its
/// release leaf, its program plane, its rows and columns).
fn lands(entry: &str, tf_inter: u64, legs: &[(&str, &str, u64, u64)]) {
    let dir = Scratch::new(&format!("comfy-mxfp8-{tf_inter}"));
    let file = dir.0.join("model.safetensors");
    let (held, layers) = release(tf_inter);
    let stated = serde_json::json!({
        "layers": (layers.iter())
            .map(|l| (l.clone(), serde_json::json!({"format": "mxfp8"})))
            .collect::<serde_json::Map<_, _>>(),
    })
    .to_string();
    let (apart, held): (Vec<Held>, Vec<Held>) = held
        .into_iter()
        .partition(|(name, ..)| name == "last.norm.scale");
    write_sparse_stating(&file, &held, &[("_quantization_metadata", &stated)]);
    write_sparse_stating(
        &dir.0.join("a_norm.safetensors"),
        &apart,
        &[("_quantization_metadata", r#"{"layers": {}}"#)],
    );
    let mut planes = Vec::new();
    for &(leaf, at, _, _) in legs {
        let name = format!("txtfusion.layerwise_blocks.0.{leaf}");
        seed_e4m3(&file, &format!("{name}.weight"));
        seed_exponents(&file, &format!("{name}.weight_scale"));
        planes.push(format!("dit.txtfusion.layerwise.0.{at}"));
        planes.push(poem::scales_name(&format!(
            "dit.txtfusion.layerwise.0.{at}"
        )));
    }
    let named: Vec<&str> = planes.iter().map(String::as_str).collect();
    let sink = imported_as_stored(entry, None, &dir.0, &named);
    for (&(leaf, _, rows, cols), pair) in legs.iter().zip(planes.chunks(2)) {
        let name = format!("txtfusion.layerwise_blocks.0.{leaf}");
        assert_eq!(
            plane(&sink, &pair[0]),
            bytes(&file, &format!("{name}.weight"))
        );
        let tiled = bytes(&file, &format!("{name}.weight_scale"));
        let want = untiled(&tiled, rows as usize, cols as usize / 32);
        assert_eq!(plane(&sink, &pair[1]), want, "{leaf}'s exponents");
    }
}

#[test]
fn a_comfy_mxfp8_release_lands_its_tiled_exponents_in_row_order() {
    lands(
        &format!("krea2({SMALL},tf_inter=512).poem"),
        512,
        &[("attn.wq", "wq", TF_DIM, TF_DIM)],
    );
}

#[test]
fn a_ragged_comfy_mxfp8_projection_drops_its_tiles_padding() {
    // 416 rows tile as 512 (4 tiles, the last 96 rows short); 13 blocks of
    // a row as 16.
    lands(
        &format!("krea2({SMALL},tf_inter=416).poem"),
        416,
        &[
            ("mlp.gate", "mlp.gate", 416, TF_DIM),
            ("mlp.down", "mlp.down", TF_DIM, 416),
        ],
    );
}
