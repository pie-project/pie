//! GLM-4.5-Air-FP8 imported as stored: compressed-tensors stores
//! each projection and expert e4m3 beside one f32 `.weight_scale` a row,
//! which the program holds as that row's factor once every 128 along it. A
//! routed bank at the release's width (128 experts of 1408 rows, 32 spans a
//! row) is millions of spread factors, and must still plan; on the
//! miniature, a bank lands each expert's codes as stored and each row's
//! scale over every span of its row. Deployed at the release's precision
//! (`--weights e4m3g128a8`), it reads the release as an import naming none.

use crate::release_values::{
    Held, Scratch, bytes, contract_as_stored, contract_at, imported_as_stored, plane,
    planned_as_stored, seed, seed_e4m3, write_sparse,
};

const VOCAB: u64 = 151_552;
const HIDDEN: u64 = 4096;
const Q: u64 = 96 * 128;
const KV: u64 = 8 * 128;
const DENSE_INTER: u64 = 10944;
const INTER: u64 = 1408;
const SHARED_INTER: u64 = 1408;

/// `name` stored per-channel FP8: e4m3 codes beside an f32 scale a row.
fn channel(t: &mut Vec<Held>, name: String, shape: Vec<u64>) {
    t.push((format!("{}_scale", name), vec![shape[0], 1], "F32"));
    t.push((name, shape, "F8_E4M3"));
}

/// The header of GLM-4.5-Air-FP8's first two layers (the dense one, the
/// first routed one), `experts` routed experts wide, and the score bias of
/// the last of the `depth` its entry is read by (which the entry knows the
/// release by).
fn release(experts: u64, depth: u64) -> Vec<Held> {
    let h = HIDDEN;
    let mut t: Vec<Held> = vec![
        ("model.embed_tokens.weight".into(), vec![VOCAB, h], "BF16"),
        ("model.norm.weight".into(), vec![h], "BF16"),
        ("lm_head.weight".into(), vec![VOCAB, h], "BF16"),
        (
            format!(
                "model.layers.{}.mlp.gate.e_score_correction_bias",
                depth - 1
            ),
            vec![experts],
            "F32",
        ),
    ];
    for l in 0..2 {
        let n = |leaf: &str| format!("model.layers.{l}.{leaf}");
        t.push((n("input_layernorm.weight"), vec![h], "BF16"));
        t.push((n("post_attention_layernorm.weight"), vec![h], "BF16"));
        for (proj, rows) in [("q_proj", Q), ("k_proj", KV), ("v_proj", KV)] {
            channel(
                &mut t,
                n(&format!("self_attn.{proj}.weight")),
                vec![rows, h],
            );
            t.push((n(&format!("self_attn.{proj}.bias")), vec![rows], "BF16"));
        }
        channel(&mut t, n("self_attn.o_proj.weight"), vec![h, Q]);
        let mlp = |t: &mut Vec<Held>, at: String, inter: u64| {
            channel(t, format!("{at}.gate_proj.weight"), vec![inter, h]);
            channel(t, format!("{at}.up_proj.weight"), vec![inter, h]);
            channel(t, format!("{at}.down_proj.weight"), vec![h, inter]);
        };
        if l == 0 {
            mlp(&mut t, n("mlp"), DENSE_INTER);
            continue;
        }
        t.push((n("mlp.gate.weight"), vec![experts, h], "BF16"));
        t.push((n("mlp.gate.e_score_correction_bias"), vec![experts], "F32"));
        mlp(&mut t, n("mlp.shared_experts"), SHARED_INTER);
        for e in 0..experts {
            mlp(&mut t, n(&format!("mlp.experts.{e}")), INTER);
        }
    }
    t
}

#[test]
fn a_routed_bank_at_the_release_s_width_plans() {
    let dir = Scratch::new("glm45-air-fp8-plans");
    write_sparse(&dir.0.join("model.safetensors"), &release(128, 46));
    if let Err(why) = planned_as_stored("glm4(size=v4p5_air)", 2, &dir.0) {
        panic!("GLM-4.5-Air-FP8 imported as stored does not plan: {why}");
    }
}

#[test]
fn a_routed_bank_holds_each_row_s_scale_over_its_spans() {
    const EXPERTS: usize = 16;
    let dir = Scratch::new("glm45-air-fp8-values");
    let file = dir.0.join("model.safetensors");
    write_sparse(&file, &release(EXPERTS as u64, 4));
    let leg = |e: usize| format!("model.layers.1.mlp.experts.{e}.gate_proj.weight");
    for e in 0..EXPERTS {
        seed_e4m3(&file, &leg(e));
        // Each row its own power of two, f32 little-endian.
        seed(&file, &format!("{}_scale", leg(e)), |i| {
            let row = i / 4;
            let value = 2f32.powi(i32::try_from((row * 7 + e * 3) % 23).unwrap() - 11);
            value.to_le_bytes()[i % 4]
        });
    }
    let sink = imported_as_stored(
        "glm4(experts=16,layers=4,size=v4p5_air)",
        2,
        &dir.0,
        &["layers.1.mlp.gate", "layers.1.mlp.gate.scales"],
    );
    let (rows, cols) = (
        usize::try_from(INTER).unwrap(),
        usize::try_from(HIDDEN).unwrap(),
    );
    let spans = cols / 128;
    let codes = plane(&sink, "layers.1.mlp.gate");
    let scales = plane(&sink, "layers.1.mlp.gate.scales");
    assert_eq!(codes.len(), EXPERTS * rows * cols, "the bank's codes");
    assert_eq!(
        scales.len(),
        4 * EXPERTS * rows * spans,
        "the bank's factors"
    );
    for e in 0..EXPERTS {
        let stored = bytes(&file, &leg(e));
        let at = e * rows * cols;
        assert!(
            codes[at..at + rows * cols] == stored[..],
            "expert {e}'s codes land as stored"
        );
        let scale = bytes(&file, &format!("{}_scale", leg(e)));
        for r in 0..rows {
            let want = &scale[4 * r..4 * r + 4];
            for s in 0..spans {
                let i = 4 * ((e * rows + r) * spans + s);
                assert!(
                    &scales[i..i + 4] == want,
                    "expert {e} row {r} span {s}: {:?} for {want:?}",
                    &scales[i..i + 4]
                );
            }
        }
    }
}

#[test]
fn a_deployment_at_the_release_s_precision_reads_it_as_stored() {
    let dir = Scratch::new("glm45-air-fp8-target");
    write_sparse(&dir.0.join("model.safetensors"), &release(16, 4));
    let entry = "glm4(experts=16,layers=4,size=v4p5_air)";
    let stored = contract_as_stored(entry, 2, &dir.0).unwrap_or_else(|e| panic!("{e}"));
    let target = contract_at(entry, poem::Dtype::E4m3g128, 2, &dir.0)
        .unwrap_or_else(|e| panic!("GLM-4.5-Air-FP8 deployed at e4m3g128 does not import: {e}"));
    let held = |c: &checkpoint::contract::ModelContract| {
        c.tensors
            .iter()
            .map(|t| (t.name.clone(), format!("{:?}", t.encoding)))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let (stored, target) = (held(&stored), held(&target));
    // A deployment joins a projection's legs (`qkv`, `gate_up`): each joined
    // plane holds the encoding of every leg it joins.
    let legs = |name: &str| -> Vec<String> {
        if name.contains(".qkv.") {
            ["q", "k", "v"]
                .map(|leg| name.replace(".qkv.", &format!(".{leg}.")))
                .to_vec()
        } else if name.contains("gate_up") {
            ["gate", "up"]
                .map(|leg| name.replace("gate_up", leg))
                .to_vec()
        } else {
            vec![name.to_string()]
        }
    };
    let mut read = std::collections::BTreeSet::new();
    for (name, encoding) in &target {
        for leg in legs(name) {
            assert_eq!(
                stored.get(&leg),
                Some(encoding),
                "`{name}` is {encoding} where the stored import holds `{leg}` as {:?}",
                stored.get(&leg)
            );
            read.insert(leg);
        }
    }
    let unread: Vec<_> = stored.keys().filter(|name| !read.contains(*name)).collect();
    assert!(unread.is_empty(), "the deployment leaves {unread:?} unread");
}
