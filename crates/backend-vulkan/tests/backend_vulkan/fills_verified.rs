//! A load that verifies its fills (`DeviceBoot::verify_fills`) holds every
//! fill a lay-only pass lays (the arm walk's, a capturing fire's among them,
//! and the unwalked lengths' at serving) and every fill an arm derives from
//! the first's to the fire's own walk, byte for byte.

use crate::backend::DeviceBoot;
use crate::model_logits::{CONTEXT, DENSE, PAGE, fixture, load_on};
use crate::runtime::laid_lengths::serve;

#[test]
fn every_laid_or_derived_fill_is_the_fires_own_walks() {
    let fixture = fixture(DENSE, None);
    let device = DeviceBoot {
        verify_fills: true,
        ..crate::gpu::device_boot()
    };
    // Two arms: the second derives the first's fills.
    let runahead = engine::runahead::Runahead {
        frames_in_flight: 2,
    };
    let residency = engine::load::Residency::default();
    let Some(mut shell) = load_on(&fixture, PAGE, CONTEXT, &device, residency, runahead) else {
        return;
    };
    shell.record_bodies(None).expect("the load arms its bodies");
    let armed = shell.shelf.verified();
    eprintln!("the arm walk verified {armed:?}");
    assert!(armed.laid > 0, "the arm walk held no laid fill to a walk");
    assert!(
        armed.derived > 0,
        "the arm walk held no derived fill to a walk"
    );
    shell.serving = true;
    serve(&mut shell, &fixture.trace);
    let served = shell.shelf.verified();
    eprintln!("and serving, {served:?}");
    assert!(
        served.laid > armed.laid,
        "no unwalked length's laid fill was held to a walk"
    );
    assert_eq!(
        served.mismatched, 0,
        "a laid or derived fill is not its walk's"
    );
}

/// A quantized bank's matmuls take their row count as a pushed scalar, not
/// from the fire block: an armed load answers a prompt of every length, the
/// ones its arm walk laid by picks among them, as an eager load does.
#[test]
fn an_armed_bank_answers_every_prompt_length_as_an_eager_walk() {
    use crate::backend::{Lane, Seated};
    use crate::model_logits::{fixture_deployed, load, near, word};
    use poem::Dtype;
    let deploy = poem::star::Deploy {
        layers: Some(2),
        ..poem_compiler::catalog::one_rank(Dtype::U4g32, Dtype::Bf16)
    };
    let fixture = fixture_deployed(None, "qwen3", &deploy, "");
    let Some(mut eager) = load(&fixture, CONTEXT) else {
        return;
    };
    let runahead = engine::runahead::Runahead {
        frames_in_flight: 2,
    };
    let residency = engine::load::Residency::default();
    let device = crate::gpu::device_boot();
    let Some(mut armed) = load_on(&fixture, PAGE, CONTEXT, &device, residency, runahead) else {
        return;
    };
    armed.record_bodies(None).expect("the load arms its bodies");
    armed.serving = true;
    for rows in (1..=9u32).chain([17, 19, 23, 27]) {
        let tokens: Vec<u32> = (0..rows).map(|at| (at * 37 + 11) % 256).collect();
        let lane = [Seated {
            held: Some(0),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, rows),
                tokens: &tokens,
            })
        }];
        let got = armed.fire_seated(&lane).expect("the armed prompt lands");
        let want = eager.fire_seated(&lane).expect("the eager prompt lands");
        near(&format!("{rows} rows"), &got, &want);
    }
}

/// A routed MoE whose experts stage between a fire's segments (a miniature
/// of 16 experts a layer, which a suite load seats none of): each prompt
/// answers as an eager load does and none walks unstated, a prompt that
/// reads out otherwise than the arm walk's lanes among them, and prompts
/// whose stages read other routes.
#[test]
fn a_staged_moe_replays_each_prompt_as_an_eager_walk() {
    use crate::backend::{Lane, Seated};
    use crate::model_logits::{fixture_in, load, near, word};
    const ENTRY: &str = r#"
load("./qwen3_moe.poem", moe = "model")

def model():
    return moe(size = "30b_a3b", layers = 2, experts = 16, vocab = 512)
"#;
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.push(("qwen3_moe_mini.poem".to_string(), ENTRY.to_string()));
    let source = poem::star::Source::files(files).expect("the files are held");
    let program = poem::star::Program::open(&source, "qwen3_moe_mini.poem")
        .unwrap_or_else(|why| panic!("the miniature opens: {why:#}"));
    let fixture = fixture_in(Some(&program), "qwen3_moe_mini", None, "");
    let Some(mut eager) = load(&fixture, CONTEXT) else {
        return;
    };
    let runahead = engine::runahead::Runahead {
        frames_in_flight: 2,
    };
    let residency = engine::load::Residency::default();
    let device = crate::gpu::device_boot();
    let Some(mut armed) = load_on(&fixture, PAGE, CONTEXT, &device, residency, runahead) else {
        return;
    };
    armed.record_bodies(None).expect("the load arms its bodies");
    armed.serving = true;
    for rows in [1u32, 9] {
        let tokens: Vec<u32> = (0..rows).map(|at| (at * 37 + 11) % 256).collect();
        let lane = [Seated {
            held: Some(0),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, rows),
                tokens: &tokens,
            })
        }];
        let got = armed.fire_seated(&lane).expect("the armed prompt lands");
        let want = eager.fire_seated(&lane).expect("the eager prompt lands");
        near(&format!("{rows} rows"), &got, &want);
    }
    assert_eq!(
        armed.unkept_serving(),
        0,
        "every prompt replayed an armed body or walked as the load stated"
    );
}
