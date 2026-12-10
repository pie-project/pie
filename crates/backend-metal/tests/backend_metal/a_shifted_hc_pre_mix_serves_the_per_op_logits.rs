#![cfg(target_vendor = "apple")]

//! DeepSeek-V4.1-Flash's miniature (its first layer: its MLP's pre-mix is
//! a Single-Pass one, past the attention's fold) forms
//! `fused.hc_fold_pre_shifted` (and under it `fused.hc_pre_shifted`, what
//! runs where the fold's cover declines), and serves, bit for bit, the
//! logits the per-op kernels serve with both turned off by the device
//! profile (`fuse.*`): a prompt (more rows than the fused ops take, so the
//! per-op kernels' in both loads) and greedy decodes on the fused ops. (The
//! second layer, an Engram one, makes a fixture past what a test's disk
//! holds.)

use std::collections::BTreeMap;

use backend_metal::serve::Seated;
use backend_metal::{Lane, Shell};
use poem_ir::{Dtype, Platform, Trace};

use super::a_scattered_pool_serves_the_same_logits::{
    Fixture, Profiles, argmax, deployed_fixture_of, load_stored, same, word,
};

const CONTEXT: u32 = 256;
const PROMPT: u32 = 80;
const STEPS: usize = 6;
const SHIFTED: [&str; 2] = ["fused.hc_fold_pre_shifted", "fused.hc_pre_shifted"];

/// Every logit row of a prompt and `STEPS` greedy decodes on seat 0.
fn serve(shell: &mut Shell, fixture: &Fixture) -> Vec<Vec<f32>> {
    let mut fed: Vec<u32> = (0..PROMPT).map(|at| (at * 37 + 11) % 256).collect();
    let mut held = 0u32;
    let mut rows = Vec::new();
    for _ in 0..=STEPS {
        let got = shell
            .fire_seated(&[Seated {
                replay_stated: None,
                held: Some(held),
                ..Seated::of(Lane {
                    slot: 0,
                    word: word(&fixture.trace, fed.len() as u32),
                    tokens: &fed,
                })
            }])
            .expect("the fire lands");
        held += fed.len() as u32;
        fed = vec![argmax(&got[0])];
        rows.extend(got);
    }
    rows
}

/// How many covers of `trace`, annotated as a load under the device
/// profile `profiles` holds annotates it, bind `symbol`.
fn formed(trace: &Trace, profiles: &Profiles, symbol: &str) -> usize {
    let device = backend_metal::device::Context::bind().expect("the device");
    let facts = backend_metal::chip::measured(&device, backend_metal::chip::perf_cores());
    let (chip, _) =
        backend_metal::chip::resolve_keyed(device.name(), &facts, Some(&profiles.path()));
    let catalog = poem_compiler::fuse::flags::on(&chip, &backend_metal::catalog());
    let covered =
        poem_compiler::fuse::select::annotate_specs(trace.clone(), &catalog, &BTreeMap::new());
    covered
        .covers
        .iter()
        .filter(|cover| {
            cover
                .candidates
                .iter()
                .any(|cand| cand.call.as_ref().is_some_and(|call| call.symbol == symbol))
        })
        .count()
}

/// Turns the Single-Pass pre-mixes off in the device profile `profiles`
/// holds.
fn turn_off(profiles: &Profiles) {
    let device = backend_metal::device::Context::bind().expect("the device");
    let path = backend_metal::chip::user_path(&profiles.path(), device.name());
    let mut text = std::fs::read_to_string(&path).unwrap_or_else(|_| "api = 1\n".to_owned());
    assert!(!text.contains("[fuse]"), "the profile states no fusion yet");
    text.push_str("\n[fuse]\n");
    for symbol in SHIFTED {
        text.push_str(&format!(
            "{} = false\n",
            symbol.trim_start_matches("fused.")
        ));
    }
    std::fs::create_dir_all(path.parent().expect("a parent")).expect("the profile dir");
    std::fs::write(&path, text).expect("the profile writes");
}

#[test]
fn a_shifted_hc_pre_mix_serves_the_per_op_logits() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    // The miniature's first layer, its dense planes bf16 and its experts
    // MXFP4.
    let model = "dsv41-flash-mini";
    let deploy = poem::star::Deploy {
        weights: vec![Dtype::Bf16.into(), Dtype::Mxfp4.into()],
        layers: Some(1),
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let trace = poem_compiler::catalog::package_of(model)
        .expect("the model is listed")
        .trace(model, &deploy, model, Platform::Metal)
        .unwrap_or_else(|why| panic!("`{model}` traces one layer: {why:#}"));
    let fixture = deployed_fixture_of(trace, "dsv41-flash-mini-l1-bf16-mxfp4");

    let profiles = Profiles::new("shifted-hc-pre-mix");
    let mut shell = load_stored(&fixture, CONTEXT, None, &profiles);
    let fused = serve(&mut shell, &fixture);
    drop(shell);
    // The MLP's: past the attention's fold, over the pre-mix alone too (what
    // runs where the fold's cover declines). The attention's pre-mix has no
    // previous mixes.
    let counts = |profiles: &Profiles| SHIFTED.map(|s| formed(&fixture.trace, profiles, s));
    assert_eq!(counts(&profiles), [1, 1], "the fused load's pre-mixes");

    turn_off(&profiles);
    assert_eq!(counts(&profiles), [0, 0], "the per-op load's pre-mixes");
    let mut shell = load_stored(&fixture, CONTEXT, None, &profiles);
    let per_op = serve(&mut shell, &fixture);
    drop(shell);

    same(
        "the Single-Pass pre-mixes fused against per op",
        &fused,
        &per_op,
    );
}
