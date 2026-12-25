//! Moondream 2's release (vikhyatk/moondream2 @5d6c926f, `model.safetensors`)
//! holds its region model under `model.region.` (weights.py:211-250): the
//! coordinate's frequencies `[1, 128]`, the size's `[2, 256]` (a row a
//! column of `(w, h)`), and an encoder and a two-layer decoder each. Imported,
//! each lands under its program's name as stored, the size's frequencies a
//! row each, the two decoders' first layers (which read one row) as one
//! projection. Checked byte for byte, each seeded tensor's every byte its own.

use crate::release_values::{Held, Scratch, bytes, imported_of_parts, plane, seed, write_sparse};

const TEXT: u64 = 2048;
const VOCAB: u64 = 51_200;
const TOWER: u64 = 1152;
const INNER: u64 = 8192;

fn release() -> Vec<Held> {
    let mut t: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| t.push((name, shape, "BF16"));
    let biased = |put: &mut dyn FnMut(String, Vec<u64>), stem: &str, rows: u64, cols: u64| {
        put(format!("{stem}.weight"), vec![rows, cols]);
        put(format!("{stem}.bias"), vec![rows]);
    };
    put("model.text.wte".into(), vec![VOCAB, TEXT]);
    biased(&mut put, "model.text.lm_head", VOCAB, TEXT);
    for leaf in ["weight", "bias"] {
        put(format!("model.text.post_ln.{leaf}"), vec![TEXT]);
        put(format!("model.vision.post_ln.{leaf}"), vec![TOWER]);
    }
    for l in 0..24 {
        let n = |leaf: &str| format!("model.text.blocks.{l}.{leaf}");
        put(n("ln.weight"), vec![TEXT]);
        put(n("ln.bias"), vec![TEXT]);
        biased(&mut put, &n("attn.qkv"), 3 * TEXT, TEXT);
        biased(&mut put, &n("attn.proj"), TEXT, TEXT);
        biased(&mut put, &n("mlp.fc1"), INNER, TEXT);
        biased(&mut put, &n("mlp.fc2"), TEXT, INNER);
    }
    biased(&mut put, "model.vision.patch_emb", TOWER, 588);
    put("model.vision.pos_emb".into(), vec![1, 729, TOWER]);
    for b in 0..27 {
        let n = |leaf: &str| format!("model.vision.blocks.{b}.{leaf}");
        for ln in ["ln1", "ln2"] {
            put(n(&format!("{ln}.weight")), vec![TOWER]);
            put(n(&format!("{ln}.bias")), vec![TOWER]);
        }
        biased(&mut put, &n("attn.qkv"), 3 * TOWER, TOWER);
        biased(&mut put, &n("attn.proj"), TOWER, TOWER);
        biased(&mut put, &n("mlp.fc1"), 4304, TOWER);
        biased(&mut put, &n("mlp.fc2"), TOWER, 4304);
    }
    biased(&mut put, "model.vision.proj_mlp.fc1", INNER, 2 * TOWER);
    biased(&mut put, "model.vision.proj_mlp.fc2", TEXT, INNER);
    let r = |leaf: &str| format!("model.region.{leaf}");
    put(r("coord_features"), vec![1, 128]);
    put(r("size_features"), vec![2, 256]);
    biased(&mut put, &r("coord_encoder"), TEXT, 256);
    biased(&mut put, &r("coord_decoder.fc1"), INNER, TEXT);
    biased(&mut put, &r("coord_decoder.fc2"), 1024, INNER);
    biased(&mut put, &r("size_encoder"), TEXT, 512);
    biased(&mut put, &r("size_decoder.fc1"), INNER, TEXT);
    biased(&mut put, &r("size_decoder.fc2"), 2048, INNER);
    t
}

#[test]
fn moondream2_s_region_model_lands_as_its_release_stores_it() {
    let dir = Scratch::new("moondream2-region");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release());
    std::fs::write(dir.0.join("starmie-v1.json"), b"{}").unwrap();
    let landed = [
        ("coord_features", "region.coord_features"),
        ("coord_encoder.weight", "region.coord_encoder.w"),
        ("coord_encoder.bias", "region.coord_encoder.bias"),
        ("coord_decoder.fc2.weight", "region.coord_fc2.w"),
        ("size_encoder.weight", "region.size_encoder.w"),
        ("size_decoder.fc2.bias", "region.size_fc2.bias"),
    ];
    let stored = |leaf: &str| format!("model.region.{leaf}");
    for (n, (leaf, _)) in landed.iter().enumerate() {
        seed(&file, &stored(leaf), |i| ((i + 37 * n) % 251) as u8);
    }
    seed(&file, &stored("size_features"), |i| (i % 241) as u8);
    let fc1 = ["coord_decoder.fc1.weight", "size_decoder.fc1.weight"];
    for (n, leaf) in fc1.iter().enumerate() {
        seed(&file, &stored(leaf), |i| ((i + 101 * n) % 239) as u8);
    }
    let program = crate::programs::program("moondream2(layers=1).poem");
    let mut planes: Vec<&str> = landed.iter().map(|(_, p)| *p).collect();
    planes.extend([
        "region.size_features.0",
        "region.size_features.1",
        "region.coord_fc1_size_fc1.w",
    ]);
    let sink = imported_of_parts(
        program,
        poem::Dtype::Bf16,
        &["vision", "region"],
        &dir.0,
        &planes,
    );
    for (leaf, at) in landed {
        assert!(
            plane(&sink, at) == bytes(&file, &stored(leaf)).as_slice(),
            "`{leaf}` lands as `{at}`, as stored"
        );
    }
    let size = bytes(&file, &stored("size_features"));
    let (w, h) = size.split_at(size.len() / 2);
    assert!(
        plane(&sink, "region.size_features.0") == w,
        "the width's frequencies land as the first row"
    );
    assert!(
        plane(&sink, "region.size_features.1") == h,
        "the height's as the second"
    );
    // Both decoders read the one hidden row: their first layers land as one
    // projection, the coordinate's rows then the size's.
    let joined = [bytes(&file, &stored(fc1[0])), bytes(&file, &stored(fc1[1]))].concat();
    assert!(
        plane(&sink, "region.coord_fc1_size_fc1.w") == joined.as_slice(),
        "the decoders' first layers land side by side, the coordinate's first"
    );
}
