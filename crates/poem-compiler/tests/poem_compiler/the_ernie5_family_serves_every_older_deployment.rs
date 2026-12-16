//! The ERNIE 5.5 family's closure: every older deployment of the `ernie5`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) on a fixture of the checkpoint it was made for: bf16 for the
//! bf16 ones, the release's layout (block FP8, MXFP4 experts) for those
//! keeping MXFP4 experts, its block FP8 under DeepSeek's e8m0 scales for
//! the fp8b128 one. Each is imported to the target whose recipe it is
//! (`precisions(target)`: bf16, or the quantized dtype it lays on its
//! projections, else on its experts), and the bf16 ones are served as their
//! fixture stores them (`gate_as_stored`).
//!
//! Where the program reads what the release means and the older package
//! drops, it diverges from the older deployments on purpose; each such
//! divergence is a model fact its entries state (`FIDELITY`). The older
//! deployments are gated against the entries with every one of them taken
//! out, and each is shown the only way the program differs from them by
//! gating with every other taken out, which fails.

use poem::Platform;
use poem::star::{Program, Source};

use crate::equivalence::altered::{altered_gate, altered_models};
use crate::equivalence::ernie5::{
    ernie5_checkpoint, ernie5_checkpoint_e8m0, ernie55_flash, ernie55_flash_mini,
};
use crate::equivalence::{
    Scratch, acts_by_group, gate, gate_as_stored, gate_by_target, gate_with, models, within,
};

const ENTRY: &str = "ernie55_flash.poem";
const MINI: &str = "ernie55_flash_mini.poem";

/// The target whose recipe a deployment of `weights` is: the one dtype, or
/// of a mix the quantized dtype it lays on its projections (else on its
/// experts).
fn target(weights: &[poem::Dtype]) -> poem::Dtype {
    match weights {
        [one] => *one,
        [poem::Dtype::Bf16, experts] => *experts,
        [proj, _] => *proj,
        _ => panic!("{weights:?}"),
    }
}

/// What the release means and the older package does not read, each the
/// line of an entry stating it and that line with it taken out:
///
/// - `multimax`: the learned multimax over the logits
///   (`model.lm_head.multimax_ranges`, `multimax_ts`);
/// - `split_routing`: the second router each expert is scored by
///   (`gate.weight_1`);
/// - `learned_scaling`: each expert's own scale on its routed weight
///   (`gate.routed_scaling_factor_param`), not one for all;
/// - `vha_rank`: the post-mix of every attention's heads
///   (`self_attn.vha_postmix_U`, `vha_postmix_V`).
const FIDELITY: [(&str, &str); 4] = [
    ("multimax = True", "multimax = False"),
    ("split_routing = True", "split_routing = False"),
    ("learned_scaling = True", "learned_scaling = False"),
    ("vha_rank = 16", "vha_rank = 0"),
];

/// A models directory whose ERNIE entries state none of [`FIDELITY`] but
/// `kept`: what the older package serves.
fn older_but(kept: Option<&str>) -> Scratch {
    let edits: Vec<(&str, &str, &str)> = [ENTRY, MINI]
        .into_iter()
        .flat_map(|entry| {
            FIDELITY
                .iter()
                .filter(move |(is, _)| Some(*is) != kept)
                .map(move |&(is, was)| (entry, is, was))
        })
        .collect();
    altered_models(&[ENTRY, MINI], &edits)
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let older = older_but(None);
    within(older.path(), every_older_deployment_gated);
}

/// Each of [`FIDELITY`] alone sets the program apart from an older
/// deployment: its graph, not its lanes' count, differs.
#[test]
fn each_intended_divergence_is_one() {
    for (fact, _) in FIDELITY {
        let older = older_but(Some(fact));
        let why = within(older.path(), || {
            gate("ernie55-flash-mini-bf16-kv-bf16", MINI, None, None)
        })
        .expect_err(fact);
        assert!(
            why.contains(MINI) && !why.contains("does not open") && !why.contains("does not trace"),
            "{fact}: {why}"
        );
    }
}

/// The entries as committed import the release's layout, the tensors the
/// older package drops among them, and plan its load.
#[test]
fn the_entries_read_what_the_older_package_drops() {
    for (deployment, entry, c, release) in [
        (
            "ernie55-flash-mini-bf16-kv-bf16",
            MINI,
            ernie55_flash_mini(),
            false,
        ),
        (
            "ernie55-flash-mini-bf16-mxfp4-kv-bf16",
            MINI,
            ernie55_flash_mini(),
            true,
        ),
    ] {
        let dir = Scratch::new("ernie5-fidelity");
        let src = ernie5_checkpoint(dir.path(), &c, release, |_| {});
        let is = imported(deployment, entry, &src);
        let names: Vec<String> = serde_json::to_value(&is).unwrap()["tensors"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str().map(str::to_string))
            .collect();
        for drop in [
            "multimax_ranges",
            "multimax_ts",
            ".router_1",
            ".gain",
            ".vha_u",
            ".vha_v",
        ] {
            assert!(
                names.iter().any(|n| n.contains(drop)),
                "{deployment}: no {drop} in {names:?}"
            );
        }
    }
}

/// The committed `entry`'s import contract of `src` under `deployment`'s
/// knobs, its load planned over the checkpoint.
fn imported(
    deployment: &str,
    entry: &str,
    src: &ztensor::Source,
) -> checkpoint::contract::ModelContract {
    let d = crate::equivalence::retired::older(deployment).unwrap();
    let program = Program::open(&Source::dir(models()), entry).unwrap();
    let mut knobs = d.knobs().unwrap();
    acts_by_group(&mut knobs, program.groups()).unwrap();
    let is = program
        .import(src, Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    let held = checkpoint::file::zt::describe(src).unwrap();
    checkpoint::plan::build::build(&held, &is, checkpoint::plan::StorageTarget::default())
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
    is
}

fn every_older_deployment_gated() {
    let mut gated = (0, 0, 0);
    for d in crate::equivalence::retired::older_of("ernie5") {
        let (entry, c) = match d.model.id.as_str() {
            "ernie55-flash" => (ENTRY, ernie55_flash()),
            "ernie55-flash-mini" => (MINI, ernie55_flash_mini()),
            id => panic!("`{}`: no program serves `{id}`", d.name),
        };
        let weights: Vec<poem::Dtype> = d.deploy.weights.iter().map(|w| w.dtype).collect();
        let release = weights.len() == 2;
        let dir = Scratch::new("ernie5");
        // An fp8b128 deployment reads the release's block FP8 with
        // DeepSeek's e8m0 scales.
        let src = if weights[0] == poem::Dtype::Fp8b128 {
            ernie5_checkpoint_e8m0(dir.path(), &c, |_| {})
        } else {
            ernie5_checkpoint(dir.path(), &c, release, |_| {})
        };
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.0 += 1;
        let alike = if release {
            gate_with(&d.name, entry, Some(&src), None, |knobs| {
                knobs.precisions.clear();
                knobs.weights = Some(target(&weights));
            })
        } else {
            gate_by_target(&d.name, entry, Some(&src), None)
        }
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        gated.1 += 1;
        // The release's FP8 projections are what an FP8 deployment serves,
        // but for `kv_b_proj` and the grouped output, stored FP8 and held
        // bf16 by both.
        if !release || weights[0] != poem::Dtype::Bf16 {
            let alike =
                gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            gated.2 += 1;
        }
    }
    // The older package's six deployments; the two bf16 ones and the two
    // FP8 ones as stored.
    assert_eq!(gated, (6, 6, 4));
}

#[test]
fn a_width_other_than_the_release_s_is_caught() {
    let older = older_but(None);
    within(older.path(), || {
        let why = altered_gate("ernie55-flash-mini-bf16-kv-bf16", MINI, |text| {
            text.replace("moe_latent = 1024", "moe_latent = 2048")
        })
        .unwrap_err();
        assert!(why.contains(MINI), "{why}");
    });
}

#[test]
fn mla_layers_other_than_the_release_s_are_caught() {
    let older = older_but(None);
    within(older.path(), || {
        let why = altered_gate("ernie55-flash-mini-bf16-kv-bf16", MINI, |text| {
            text.replace("mla_layers = [3]", "mla_layers = [2]")
        })
        .unwrap_err();
        assert!(why.contains(MINI), "{why}");
    });
}

#[test]
fn mxfp4_on_the_projections_is_caught() {
    let older = older_but(None);
    within(older.path(), || {
        let why = gate_with(
            "ernie55-flash-mini-bf16-mxfp4-kv-bf16",
            MINI,
            None,
            None,
            |knobs| {
                for p in knobs.precisions.values_mut() {
                    if p.dtype == poem::Dtype::Bf16 {
                        p.dtype = poem::Dtype::Mxfp4;
                    }
                }
            },
        )
        .unwrap_err();
        assert!(why.contains(MINI), "{why}");
    });
}

#[test]
fn a_checkpoint_stored_at_other_extents_is_caught() {
    let older = older_but(None);
    within(older.path(), || {
        for (name, shape) in [
            (
                "model.layers.1.block_sparse_moe.experts.2.w1.weight",
                vec![256, 1024],
            ),
            ("model.mhc_contract.hc_head_fn", vec![4096, 4]),
        ] {
            let dir = Scratch::new("ernie5-misshapen");
            let src = ernie5_checkpoint(dir.path(), &ernie55_flash_mini(), false, |tensors| {
                tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
            });
            let why =
                gate("ernie55-flash-mini-bf16-kv-bf16", MINI, Some(&src), None).expect_err(name);
            assert!(
                why.contains("does not import") || why.contains("does not plan"),
                "{name}: {why}"
            );
        }
    });
}

#[test]
fn a_release_served_as_bf16_is_caught() {
    let older = older_but(None);
    within(older.path(), || {
        let dir = Scratch::new("ernie5-stored-otherwise");
        let src = ernie5_checkpoint(dir.path(), &ernie55_flash_mini(), true, |_| {});
        let why = gate_as_stored("ernie55-flash-mini-bf16-kv-bf16", MINI, &src, None).unwrap_err();
        assert!(why.contains(MINI), "{why}");
    });
}

/// The intended divergence over the release at a target other than MXFP4:
/// its routed experts widened by their exponents, where the library before
/// stacked their packed codes as they are stored. This edit takes the
/// widening out; its values are checked by
/// `ernie5_s_mxfp4_experts_at_bf16_widen_each_block_by_its_exponent`.
const WIDENED: [(&str, &str, &str); 1] = [(
    "lib/ernie5.poem",
    "    elif has(sc_names[0]):",
    "    elif False:",
)];

/// The bf16 miniature over the release, which no older deployment was
/// pinned over: as committed it reads the release otherwise than with
/// [`WIDENED`] taken out in the routed banks alone (and the planes their
/// widening reads through), every other tensor read alike.
#[test]
fn over_the_release_the_bf16_miniature_differs_by_the_widening_alone() {
    let dir = Scratch::new("ernie5-release-widened");
    let src = ernie5_checkpoint(dir.path(), &ernie55_flash_mini(), true, |_| {});
    let contract = |models: &std::path::Path| {
        let program = Program::open(&Source::dir(models), MINI).unwrap();
        let c = poem_compiler::catalog::Deployment::of_target(
            program,
            poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16),
        )
        .unwrap_or_else(|e| panic!("{e}"))
        .contract(&src, Platform::Cuda)
        .unwrap_or_else(|e| panic!("{e}"));
        let tensors = serde_json::to_value(&c).unwrap()["tensors"]
            .as_array()
            .unwrap()
            .clone();
        (tensors.into_iter())
            .map(|t| (t["name"].as_str().unwrap().to_string(), t))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let older = altered_models(&[MINI, "lib/ernie5.poem"], &WIDENED);
    let (now, was) = (
        contract(&crate::equivalence::models()),
        contract(older.path()),
    );
    let differ: std::collections::BTreeSet<&String> = (now.keys().chain(was.keys()))
        .filter(|n| now.get(*n) != was.get(*n))
        .collect();
    assert!(!differ.is_empty());
    for name in differ {
        let bank = name.starts_with("layers.")
            && [".mlp.gate", ".mlp.up", ".mlp.down"]
                .iter()
                .any(|s| name.ends_with(s));
        let widening = name.contains(".block_sparse_moe.experts.")
            && [".e8m0", ".exps", ".bf16"]
                .iter()
                .any(|s| name.ends_with(s));
        assert!(bank || widening, "`{name}` is read otherwise");
    }
}
