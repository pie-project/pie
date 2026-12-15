//! The Gemma 4 family's closure: every older deployment of the `gemma4`
//! package is served by the program of its size, gated weight by weight
//! (`gate`), imported to its one dtype as its target (`gate_by_target`), and
//! read from a release as stored (`gate_as_stored`) where it serves the
//! release's bf16 or ModelOpt's NVFP4 mix; its tower and drafters parts a
//! deployment may serve without; and a program that differs is caught.

use std::collections::BTreeMap;

use crate::equivalence::gemma::{
    Aux, Gemma4, Gemma4Layout, gemma4_checkpoint, gemma4_checkpoint_with,
};
use crate::equivalence::{
    Scratch, added_tokens, gate, gate_as_stored, gate_by_target, gate_with, models,
};

const BIG_TOWER: Option<(u64, u64, u64, u64, u64, bool, bool)> =
    Some((27, 1152, 4304, 16, 10240, false, true));
const E_TOWER: Option<(u64, u64, u64, u64, u64, bool, bool)> =
    Some((16, 768, 3072, 12, 10240, true, false));
const ASSISTANT: Aux = Aux::Assistant(1024, 8192);
const DFLASH: Aux = Aux::Dflash(6, 5, 32, 8, 128, 5632);

pub(crate) const A4B: Gemma4 = Gemma4 {
    vocab: 262_144,
    hidden: 2816,
    layers: 30,
    q_heads: 16,
    kv_heads: 8,
    global_kv_heads: 2,
    inter: 2112,
    full_every: 6,
    release_layers: 30,
    shared_tail: None,
    ple_dim: None,
    wide_tail: false,
    moe: Some((128, 704)),
    vision: BIG_TOWER,
    aux: None,
};

const D31B: Gemma4 = Gemma4 {
    hidden: 5376,
    layers: 60,
    q_heads: 32,
    kv_heads: 16,
    global_kv_heads: 4,
    inter: 21504,
    release_layers: 60,
    moe: None,
    ..A4B
};

const D12B: Gemma4 = Gemma4 {
    hidden: 3840,
    layers: 48,
    q_heads: 16,
    kv_heads: 8,
    global_kv_heads: 1,
    inter: 15360,
    release_layers: 48,
    moe: None,
    vision: None,
    ..A4B
};

const E2B: Gemma4 = Gemma4 {
    vocab: 262_144,
    hidden: 1536,
    layers: 35,
    q_heads: 8,
    kv_heads: 1,
    global_kv_heads: 1,
    inter: 6144,
    full_every: 5,
    release_layers: 35,
    shared_tail: Some(20),
    ple_dim: Some(256),
    wide_tail: true,
    moe: None,
    vision: E_TOWER,
    aux: None,
};

pub(crate) const E4B: Gemma4 = Gemma4 {
    hidden: 2560,
    layers: 42,
    kv_heads: 2,
    global_kv_heads: 2,
    inter: 10240,
    full_every: 6,
    release_layers: 42,
    shared_tail: Some(18),
    wide_tail: false,
    ..E2B
};

const SIM: Gemma4 = Gemma4 {
    vocab: 512,
    hidden: 256,
    layers: 2,
    q_heads: 2,
    kv_heads: 1,
    global_kv_heads: 1,
    inter: 256,
    release_layers: 2,
    shared_tail: None,
    vision: None,
    ..E2B
};

/// Each size's model id, the entry serving it, and its checkpoint's
/// dimensions (a miniature's, its release's first layers).
const SIZES: [(&str, &str, Gemma4); 13] = [
    ("gemma4-26b-a4b", "gemma4_26b_a4b.poem", A4B),
    ("gemma4-31b", "gemma4_31b.poem", D31B),
    (
        "gemma4-26b-a4b-mini-e64",
        "gemma4_26b_a4b_mini_e64.poem",
        Gemma4 {
            moe: Some((64, 704)),
            vision: None,
            ..A4B
        },
    ),
    (
        "gemma4-31b-mini-l30",
        "gemma4_31b_mini_l30.poem",
        Gemma4 {
            layers: 30,
            vision: None,
            ..D31B
        },
    ),
    ("gemma4-12b", "gemma4_12b.poem", D12B),
    ("gemma4-e2b", "gemma4_e2b.poem", E2B),
    ("gemma4-sim", "gemma4_sim.poem", SIM),
    ("gemma4-e4b", "gemma4_e4b.poem", E4B),
    (
        "gemma4-e4b-mini-l1",
        "gemma4_e4b_mini_l1.poem",
        Gemma4 {
            layers: 1,
            vision: None,
            ..E4B
        },
    ),
    (
        "gemma4-e4b-mini-l6",
        "gemma4_e4b_mini_l6.poem",
        Gemma4 {
            layers: 6,
            vision: None,
            ..E4B
        },
    ),
    (
        "gemma4-e4b-mini-l24",
        "gemma4_e4b_mini_l24.poem",
        Gemma4 {
            layers: 24,
            vision: None,
            ..E4B
        },
    ),
    (
        "gemma4-e4b-mini-l30",
        "gemma4_e4b_mini_l30.poem",
        Gemma4 {
            layers: 30,
            vision: None,
            ..E4B
        },
    ),
    (
        "gemma4-e4b-mini-l36",
        "gemma4_e4b_mini_l36.poem",
        Gemma4 {
            layers: 36,
            vision: None,
            ..E4B
        },
    ),
];

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(&poem::star::Source::dir(models()), entry).unwrap()
}

/// The checkpoint a deployment drafting by `drafter` reads: its drafter
/// merged in under `aux.`.
fn holding(c: Gemma4, drafter: Option<&str>) -> Gemma4 {
    let aux = match drafter {
        None => None,
        Some("mtp") => Some(ASSISTANT),
        Some("eagle") => Some(Aux::Eagle),
        Some("dflash") => Some(DFLASH),
        Some(other) => panic!("no fixture holds a `{other}` drafter"),
    };
    Gemma4 { aux, ..c }
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let ids = added_tokens("gemma4_added_tokens");
    let sizes: BTreeMap<&str, (&str, Gemma4)> = SIZES
        .iter()
        .map(|(id, entry, c)| (*id, (*entry, *c)))
        .collect();
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "gemma4"))
    {
        let id = d.model.id.as_str();
        let (entry, c) = sizes
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let c = holding(*c, d.deploy.drafter.as_deref());
        let mixed = d.deploy.weights.len() > 1;
        let layout = if mixed {
            Gemma4Layout::ModelOpt
        } else {
            Gemma4Layout::Hf
        };
        let dir = Scratch::new("gemma4");
        let src = gemma4_checkpoint(dir.path(), &c, layout);
        let alike = gate(&d.name, entry, Some(&src), Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        weighed += 1;
        if !mixed {
            let alike = gate_by_target(&d.name, entry, Some(&src), Some(&ids))
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            targeted += 1;
        }
        if mixed || d.deploy.weights[0].dtype == poem::Dtype::Bf16 {
            gate_as_stored(&d.name, entry, &src, Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
            stored += 1;
        }
    }
    // The older package's 42 deployments; ModelOpt's five mixes served as
    // stored, not imported to a target.
    assert_eq!((weighed, targeted, stored), (42, 37, STORED));
}

/// The deployments serving a release as stored: bf16 ones and ModelOpt's.
const STORED: usize = 26;

#[test]
fn an_mlx_checkpoint_reads_as_the_older_deployments_read_it() {
    let ids = added_tokens("gemma4_added_tokens");
    for (deployment, entry, c) in [
        ("gemma4-26b-a4b-bf16-kv-bf16", "gemma4_26b_a4b.poem", A4B),
        ("gemma4-e4b-vision-bf16-kv-bf16", "gemma4_e4b.poem", E4B),
    ] {
        let dir = Scratch::new("gemma4-mlx");
        let src = gemma4_checkpoint(dir.path(), &c, Gemma4Layout::Mlx);
        let alike =
            gate(deployment, entry, Some(&src), Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn the_drafters_are_parts_served_one_at_most() {
    let p = program("gemma4_26b_a4b.poem");
    assert_eq!(p.exclusive(), [vec!["mtp", "dflash"]]);
    let dir = Scratch::new("gemma4-parts");
    let src = gemma4_checkpoint(dir.path(), &holding(A4B, Some("dflash")), Gemma4Layout::Hf);
    let live = p.live_parts(&src).unwrap();
    assert_eq!(live.into_iter().collect::<Vec<_>>(), ["dflash", "vision"]);
    // Half a drafter is refused.
    let dir = Scratch::new("gemma4-half");
    let half = gemma4_checkpoint_with(
        dir.path(),
        &holding(A4B, Some("mtp")),
        Gemma4Layout::Hf,
        |t| {
            t.retain(|t| !t.0.starts_with("aux.model.layers.2."));
        },
    );
    let why = p.live_parts(&half).unwrap_err();
    assert!(format!("{why:#}").contains("mtp"), "{why:#}");
}

#[test]
fn a_program_drafting_otherwise_than_its_deployment_is_caught() {
    let why = gate_with(
        "gemma4-26b-a4b-mtp-u4g64-kv-bf16",
        "gemma4_26b_a4b.poem",
        None,
        None,
        |knobs| {
            let parts = knobs.parts.get_or_insert_with(Default::default);
            parts.remove("mtp");
            parts.insert("dflash".to_string());
        },
    )
    .unwrap_err();
    assert!(why.contains("switches"), "{why}");
}

#[test]
fn a_drafter_beside_the_tower_is_refused() {
    let knobs = poem::star::Knobs {
        parts: Some(["vision", "mtp"].map(str::to_string).into_iter().collect()),
        ..poem::star::Knobs::default()
    };
    let Err(why) = program("gemma4_31b.poem").trace("m", poem::Platform::Cuda, &knobs) else {
        panic!("vision beside MTP is refused");
    };
    assert!(
        format!("{why:#}").contains("drafts over text alone"),
        "{why:#}"
    );
}

#[test]
fn experts_quantized_otherwise_than_the_deployment_are_caught() {
    // The NVFP4 experts served against bf16 rows where the deployment
    // quantizes their activations.
    let dir = Scratch::new("gemma4-act");
    let src = gemma4_checkpoint(dir.path(), &A4B, Gemma4Layout::ModelOpt);
    let why = gate_with(
        "gemma4-26b-a4b-bf16-nvfp4a4-kv-bf16",
        "gemma4_26b_a4b.poem",
        Some(&src),
        None,
        |knobs| {
            knobs.act.remove("experts");
        },
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
    let groups = program("gemma4_26b_a4b.poem");
    assert_eq!(groups.groups()["layers.0.moe.gate"], "experts");
}

#[test]
fn a_bf16_release_served_as_a_u4g64_deployment_is_caught() {
    let dir = Scratch::new("gemma4-stored");
    let src = gemma4_checkpoint(dir.path(), &D12B, Gemma4Layout::Hf);
    let why =
        gate_as_stored("gemma4-12b-u4g64-kv-bf16", "gemma4_12b.poem", &src, None).unwrap_err();
    assert!(why.contains("gemma4_12b.poem"), "{why}");
}

#[test]
fn an_expert_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("gemma4-extent");
    let name = "model.language_model.layers.0.experts.3.up_proj.weight";
    let src = gemma4_checkpoint_with(dir.path(), &A4B, Gemma4Layout::ModelOpt, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![704, 2816 / 4];
    });
    let why = gate(
        "gemma4-26b-a4b-bf16-nvfp4-kv-e4m3",
        "gemma4_26b_a4b.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    // Refused where the load is planned, by the bank the leg would fill.
    assert!(why.contains("'layers.0.moe.up'"), "{why}");
}

#[test]
fn an_expert_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("gemma4-two");
    let leg = "model.language_model.layers.0.experts.3.up_proj";
    let src = gemma4_checkpoint_with(dir.path(), &A4B, Gemma4Layout::ModelOpt, |t| {
        t.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        t.push((format!("{leg}.weight"), vec![704, 2816], "BF16"));
    });
    let why = program("gemma4_26b_a4b.poem")
        .stored_precisions(&src)
        .unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}

#[test]
fn a_size_stated_a_width_off_is_caught() {
    let why = gate(
        "gemma4-12b-bf16-kv-bf16",
        "gemma4_31b_mini_l30.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
