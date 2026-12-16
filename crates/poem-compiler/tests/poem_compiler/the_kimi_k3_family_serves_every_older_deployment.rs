//! The Kimi-K3 family's closure: every older deployment of the `kimi_k3`
//! package is served by the program of its size, gated weight by weight
//! (`gate`). Every deployment states two dtypes (bf16 weights beside its
//! experts'), so none imports to one target (`gate_by_target`). The
//! miniatures and fixtures read their releases: transformers' names with
//! compressed-tensors MXFP4 experts served as stored by the MXFP4
//! deployments (their activations quantized as the deployment states), bf16
//! experts by the bf16 one, and `kimik3`'s llama.cpp GGUF.

use crate::equivalence::gemma::Ggml;
use crate::equivalence::kimi_k3::{
    BF16, FLAT, RELEASE, kimi_checkpoint, kimi_checkpoint_with, kimi_gguf,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 7] = [
    ("kimik3-2.8t", "kimi_k3_2p8t.poem"),
    ("kimik3-mini", "kimi_k3_mini.poem"),
    ("kimik3-l4", "kimi_k3_l4.poem"),
    ("kimik3", "kimi_k3_fixture.poem"),
    ("kimik3-tiny", "kimi_k3_tiny.poem"),
    ("kimik31-pro", "kimi_k31_pro.poem"),
    ("kimik31-pro-mini", "kimi_k31_pro_mini.poem"),
];

/// The sizes whose release a fixture spells (the released 2.8T sizes are
/// gated without one).
const FIXTURED: [&str; 5] = [
    "kimik3-mini",
    "kimik3-l4",
    "kimik3",
    "kimik3-tiny",
    "kimik31-pro-mini",
];

const MINI: &str = "kimik3-mini-bf16-mxfp4-kv-bf16";
const MINI_A8: &str = "kimik3-mini-bf16-mxfp4a8-kv-bf16";
const FIXTURE: &str = "kimik3-bf16-mxfp4-kv-bf16";

fn entry_of(id: &str) -> &'static str {
    MOVED
        .iter()
        .find(|(m, _)| *m == id)
        .map(|(_, e)| *e)
        .unwrap_or_else(|| panic!("no program serves `{id}`"))
}

/// Whether the deployment `d` keeps its experts MXFP4 (with or without its
/// activations quantized), as the release stores them.
fn mxfp4_experts(d: &poem_compiler::catalog::Deployment) -> bool {
    d.deploy
        .weights
        .iter()
        .any(|w| w.dtype == poem::Dtype::Mxfp4)
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored, mut refused) = (0, 0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "kimi_k3"))
    {
        let id = d.model.id.as_str();
        let entry = entry_of(id);
        gate(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            gate_by_target(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
        if !FIXTURED.contains(&id) {
            continue;
        }
        // The release: MXFP4 experts, read and served as stored by the
        // deployments keeping them so; its bf16 twin, read by every
        // deployment and served as stored by the bf16 one.
        for layout in [RELEASE, BF16] {
            let dir = Scratch::new("kimi-k3");
            let src = kimi_checkpoint(dir.path(), &d.name, layout);
            if layout.packed && !mxfp4_experts(d) {
                // The older package read the codes as bf16 bytes, which no
                // load plans; the program refuses them.
                let why = gate(&d.name, entry, Some(&src), None).unwrap_err();
                assert!(why.contains("holds MXFP4 codes"), "{}: {why}", d.name);
                refused += 1;
                continue;
            }
            let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            if layout.packed == mxfp4_experts(d) {
                let alike =
                    gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
                assert!(alike.contract, "{}: {alike:?}", d.name);
                stored += 1;
            }
        }
    }
    // Ten deployments over seven sizes; eight of the ten a fixtured size's.
    assert_eq!((weighed, targeted, stored, refused), (10, 0, 8, 1));
}

#[test]
fn a_text_only_cut_reads_as_the_release_does() {
    let dir = Scratch::new("kimi-k3-flat");
    let src = kimi_checkpoint(dir.path(), MINI, FLAT);
    let alike = gate(MINI, "kimi_k3_mini.poem", Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
}

#[test]
fn the_released_a_log_s_unread_tail_is_cut() {
    // 96 heads, `A_log` stored `[128]`: the first 96 entries are read.
    let dir = Scratch::new("kimi-k3-a-log");
    let src = kimi_checkpoint_with(dir.path(), MINI, RELEASE, |t| {
        for t in t.iter_mut().filter(|t| t.0.ends_with("self_attn.A_log")) {
            t.1 = vec![128];
        }
    });
    gate_as_stored(MINI, "kimi_k3_mini.poem", &src, None).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_gguf_reads_as_the_older_deployment_reads_it() {
    for experts in [Ggml::Mxfp4, Ggml::Bf16] {
        let dir = Scratch::new("kimi-k3-gguf");
        let src = kimi_gguf(dir.path(), FIXTURE, experts, |_| {});
        let alike = gate(FIXTURE, "kimi_k3_fixture.poem", Some(&src), None)
            .unwrap_or_else(|e| panic!("{experts:?}: {e}"));
        assert!(alike.contract, "{alike:?}");
        if experts == Ggml::Mxfp4 {
            let alike = gate_as_stored(FIXTURE, "kimi_k3_fixture.poem", &src, None)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{alike:?}");
        } else {
            // bf16 experts are no MXFP4 deployment as stored.
            gate_as_stored(FIXTURE, "kimi_k3_fixture.poem", &src, None).unwrap_err();
        }
    }
}

#[test]
fn a_k3_program_against_a_k3_1_deployment_is_caught() {
    // No indexer where the deployment ranks its keys.
    let why = gate(
        "kimik31-pro-mini-bf16-mxfp4-kv-bf16",
        "kimi_k3_mini.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("kimi_k3_mini.poem"), "{why}");
}

#[test]
fn a_width_stored_otherwise_is_caught_naming_the_tensor() {
    let dir = Scratch::new("kimi-k3-misshapen");
    let name = "language_model.model.layers.1.self_attn.f_a_proj.weight";
    let src = kimi_checkpoint_with(dir.path(), MINI, RELEASE, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![64, 7168];
    });
    let why = gate(MINI, "kimi_k3_mini.poem", Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn an_expert_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("kimi-k3-expert");
    let name = "language_model.model.layers.1.block_sparse_moe.experts.3.w2.weight_packed";
    let src = kimi_checkpoint_with(dir.path(), MINI, RELEASE, |t| {
        let at = t.iter_mut().find(|t| t.0 == name).unwrap();
        at.1[0] /= 2;
    });
    let why = gate_as_stored(MINI, "kimi_k3_mini.poem", &src, None).unwrap_err();
    assert!(
        why.contains("layers.1.mlp.down") || why.contains(name),
        "{why}"
    );
}

#[test]
fn a_release_missing_a_weight_is_refused() {
    let dir = Scratch::new("kimi-k3-missing");
    let name = "language_model.model.layers.3.self_attn.kv_b_proj.weight";
    let src = kimi_checkpoint_with(dir.path(), MINI, RELEASE, |t| t.retain(|t| t.0 != name));
    let why = gate(MINI, "kimi_k3_mini.poem", Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn mxfp4_codes_without_their_exponents_are_refused() {
    let dir = Scratch::new("kimi-k3-unscaled");
    let name = "language_model.model.layers.2.block_sparse_moe.experts.0.w1.weight_scale";
    let src = kimi_checkpoint_with(dir.path(), MINI, RELEASE, |t| t.retain(|t| t.0 != name));
    let why = gate(MINI, "kimi_k3_mini.poem", Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn legs_of_one_bank_stored_at_two_dtypes_are_refused() {
    let dir = Scratch::new("kimi-k3-two-dtypes");
    let stem = "language_model.model.layers.1.block_sparse_moe.experts.5.w3";
    let src = kimi_checkpoint_with(dir.path(), MINI, RELEASE, |t| {
        let packed = format!("{stem}.weight_packed");
        let scale = format!("{stem}.weight_scale");
        let shape = t.iter().find(|t| t.0 == packed).unwrap().1.clone();
        t.retain(|t| t.0 != packed && t.0 != scale);
        t.push((
            format!("{stem}.weight"),
            vec![shape[0], shape[1] * 2],
            "BF16",
        ));
    });
    gate(MINI, "kimi_k3_mini.poem", Some(&src), None).unwrap_err();
}

#[test]
fn experts_quantized_otherwise_than_the_deployment_are_caught() {
    let dir = Scratch::new("kimi-k3-act");
    let src = kimi_checkpoint(dir.path(), MINI_A8, RELEASE);
    let why = gate_with(MINI_A8, "kimi_k3_mini.poem", Some(&src), None, |knobs| {
        knobs.act.get_or_insert_default().remove("experts");
    })
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_bf16_release_is_no_mxfp4_deployment_as_stored() {
    let dir = Scratch::new("kimi-k3-bf16");
    let src = kimi_checkpoint(dir.path(), MINI, BF16);
    let why = gate_as_stored(MINI, "kimi_k3_mini.poem", &src, None).unwrap_err();
    assert!(why.contains("kimi_k3_mini.poem"), "{why}");
}

#[test]
fn an_indexed_model_s_gguf_is_recognized_by_no_format() {
    let dir = Scratch::new("kimi-k3-gguf-dsa");
    let src = kimi_gguf(dir.path(), FIXTURE, Ggml::Bf16, |_| {});
    let why = gate(
        "kimik31-pro-mini-bf16-bf16-kv-bf16",
        "kimi_k31_pro_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    // The older package refuses it first, as the program does.
    assert!(why.contains("no format of `kimi_k3` recognizes"), "{why}");
}

#[test]
fn the_routed_banks_are_the_one_group() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "kimi_k31_pro_mini.poem",
    )
    .unwrap();
    let groups = program.groups();
    for banked in ["layers.1.mlp.gate", "layers.1.mlp.up", "layers.3.mlp.down"] {
        assert_eq!(groups[banked], "experts", "{banked}");
    }
    assert!(groups.values().all(|g| g == "experts"), "{groups:?}");
}
