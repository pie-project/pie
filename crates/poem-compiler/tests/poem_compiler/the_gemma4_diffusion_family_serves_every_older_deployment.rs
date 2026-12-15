//! DiffusionGemma's closure: every older deployment of the
//! `gemma4_diffusion` package is served by its program, gated weight by
//! weight (`gate`), imported to its one dtype as its target
//! (`gate_by_target`), and read from MLX's affine codes as stored
//! (`gate_as_stored`).
//!
//! The older package's part `selfcond` changes no graph: it only lets the
//! self-conditioning MLP be stored at a third dtype. The program declares
//! no such part (that MLP is its own group, `selfcond`), so its gate drops
//! the knob, and `selfcond_is_only_the_self_conditioning_mlp_s_precision`
//! proves the drop changes nothing else.

use poem::Dtype;

use crate::equivalence::gemma::{DiffusionGemma, diffusion_checkpoint};
use crate::equivalence::{Scratch, gate_by_target, gate_with, knobs, models};

const ENTRY: &str = "gemma4_diffusion_26b_a4b.poem";

const A4B: DiffusionGemma = DiffusionGemma {
    vocab: 262_144,
    hidden: 2816,
    layers: 30,
    q_heads: 16,
    kv_heads: 8,
    global_kv_heads: 2,
    inter: 2112,
    full_every: 6,
    experts: 128,
    moe_inter: 704,
};

fn program() -> poem::star::Program {
    poem::star::Program::open(&poem::star::Source::dir(models()), ENTRY).unwrap()
}

/// The program's knobs for an older deployment: its own, the part
/// `selfcond` (a dtype's slot, no part of the program) dropped.
fn dropped(k: &mut poem::star::Knobs) {
    if let Some(parts) = k.parts.as_mut() {
        parts.remove("selfcond");
    }
}

fn bits(dtype: Dtype) -> Option<u64> {
    match dtype {
        Dtype::U4g64 => Some(4),
        Dtype::U8g64 => Some(8),
        Dtype::Bf16 => None,
        other => panic!("no fixture stores {other:?}"),
    }
}

/// A checkpoint as MLX stores a deployment of weights `[w, experts,
/// selfcond]`: the attentions and dense MLPs at `w`, the router 8-bit where
/// `w` is 4-bit, the experts and the self-conditioning MLP each at theirs,
/// the table bf16.
fn stored_as(dir: &Scratch, weights: &[Dtype]) -> ztensor::Source {
    let w = weights[0];
    let xw = *weights.get(1).unwrap_or(&w);
    let sw = *weights.get(2).unwrap_or(&w);
    diffusion_checkpoint(dir.path(), &A4B, move |name| {
        if name.contains("self_conditioning.") && name.ends_with("_proj.weight") {
            bits(sw)
        } else if name.contains("experts.") {
            bits(xw)
        } else if name.ends_with("router.proj.weight") {
            bits(if w == Dtype::U4g64 { Dtype::U8g64 } else { w })
        } else if name.ends_with("_proj.weight") {
            bits(w)
        } else {
            None
        }
    })
}

#[test]
fn every_older_deployment_is_served_by_its_program() {
    let dir = Scratch::new("diffusion-hf");
    let hf = diffusion_checkpoint(dir.path(), &A4B, |_| None);
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "gemma4_diffusion"))
    {
        let alike =
            gate_with(&d.name, ENTRY, Some(&hf), None, dropped).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            let alike =
                gate_by_target(&d.name, ENTRY, Some(&hf), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            targeted += 1;
        }
        let weights: Vec<Dtype> = d.deploy.weights.iter().map(|w| w.dtype).collect();
        let dir = Scratch::new("diffusion-stored");
        let src = stored_as(&dir, &weights);
        let alike =
            crate::equivalence::gemma::gate_as_stored_with(&d.name, ENTRY, &src, None, dropped)
                .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        stored += 1;
    }
    assert_eq!((weighed, targeted, stored), (6, 2, 6));
}

#[test]
fn selfcond_is_only_the_self_conditioning_mlp_s_precision() {
    let catalog = poem_compiler::catalog::repository();
    let with = catalog
        .deployment("diffusiongemma-26b-a4b-selfcond-u8g64-u4g64-u4g64-kv-bf16")
        .unwrap();
    let without = catalog
        .deployment("diffusiongemma-26b-a4b-u8g64-u4g64-kv-bf16")
        .unwrap();
    assert!(with.deploy.parts.iter().any(|p| p == "selfcond"));
    assert!(without.deploy.parts.is_empty());
    // The deployment without the part, its self-conditioning MLP's weights
    // held at the selfcond deployment's dtype: the program traces the
    // selfcond deployment's graph exactly.
    let selfcond = knobs(with).unwrap();
    let mut k = knobs(without).unwrap();
    let moved: Vec<String> = selfcond
        .precisions
        .iter()
        .filter(|(name, p)| k.precisions.get(*name) != Some(p))
        .map(|(name, _)| name.clone())
        .collect();
    assert!(!moved.is_empty());
    assert!(
        moved.iter().all(|n| n.starts_with("self_cond.")),
        "the part `selfcond` moves weights outside the self-conditioning MLP: {moved:?}"
    );
    for name in &moved {
        k.precisions.insert(name.clone(), selfcond.precisions[name]);
    }
    let old = with
        .package()
        .unwrap()
        .trace(
            &with.model.id,
            &with.deploy,
            &with.name,
            poem::Platform::Cuda,
        )
        .unwrap();
    let new = program()
        .trace(&with.name, poem::Platform::Cuda, &k)
        .unwrap();
    poem::star::same_lanes(&old, &new).unwrap();
    assert_eq!(poem_ir::canon::difference(&old, &new), None);
}

#[test]
fn a_drafter_or_tower_is_no_part_of_the_program() {
    assert_eq!(program().parts().count(), 0);
}

#[test]
fn experts_stored_otherwise_than_the_deployment_are_caught() {
    // u8 experts where the deployment serves them 4-bit.
    let dir = Scratch::new("diffusion-otherwise");
    let src = stored_as(&dir, &[Dtype::U8g64, Dtype::U8g64]);
    let why = crate::equivalence::gemma::gate_as_stored_with(
        "diffusiongemma-26b-a4b-u8g64-u4g64-kv-bf16",
        ENTRY,
        &src,
        None,
        dropped,
    )
    .unwrap_err();
    assert!(why.contains(ENTRY), "{why}");
}
