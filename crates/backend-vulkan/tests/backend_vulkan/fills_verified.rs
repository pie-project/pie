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

/// A miniature routed MoE: two layers of 16 experts.
fn mini_moe() -> crate::model_logits::Fixture {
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
    crate::model_logits::fixture_in(Some(&program), "qwen3_moe_mini", None, "")
}

/// The experts of `shell` the runtime places.
fn placed_experts(shell: &crate::backend::Shell) -> engine::chunk::WeightShape {
    let mut shapes = shell.pool_chunk_facts().weights.into_iter();
    (shapes.find(|shape| shape.kind == engine::chunk::WeightKind::Expert))
        .expect("the experts the runtime places")
}

/// Fires a prompt of `rows` rows on both shells: the same answer.
pub(crate) fn answer_alike(
    fixture: &crate::model_logits::Fixture,
    what: &str,
    rows: u32,
    [shell, eager]: [&mut crate::backend::Shell; 2],
) {
    use crate::backend::{Lane, Seated};
    let tokens: Vec<u32> = (0..rows).map(|at| (at * 37 + 11) % 256).collect();
    let lane = [Seated {
        held: Some(0),
        ..Seated::of(Lane {
            slot: 0,
            word: crate::model_logits::word(&fixture.trace, rows),
            tokens: &tokens,
        })
    }];
    let want = eager.fire_seated(&lane).expect("the eager prompt lands");
    let got = shell.fire_seated(&lane).expect("the prompt lands");
    crate::model_logits::near(&format!("{rows} rows, {what}"), &got, &want);
}

/// A routed MoE whose experts stage between a fire's segments (a miniature
/// of 16 experts a layer, which a suite load seats none of): each prompt
/// answers as an eager load does and none walks unstated, a prompt that
/// reads out otherwise than the arm walk's lanes among them, and prompts
/// whose stages read other routes.
#[test]
fn a_staged_moe_replays_each_prompt_as_an_eager_walk() {
    use crate::backend::{Lane, Seated};
    use crate::model_logits::{load, near, word};
    let fixture = mini_moe();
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

/// A layer's experts on the device outside the pool. Of the other layer's,
/// slots take all, others elsewhere, then none (state took them back), once
/// every body is recorded; one in no slot is staged, or read from the copy
/// the device reads. Each prompt answers as an eager load's.
#[test]
fn experts_beside_the_pool_answer_as_staged_ones() {
    use crate::model_logits::load;
    let fixture = mini_moe();
    let Some(mut eager) = load(&fixture, CONTEXT) else {
        return;
    };
    for copied in [0, 1] {
        let Some(mut spread) = load(&fixture, CONTEXT) else {
            return;
        };
        let shape = placed_experts(&spread);
        let layer = shape.slot_bytes * 16;
        (spread.spread_experts(layer, copied * layer)).expect("the experts are laid");
        let left = placed_experts(&spread);
        assert_eq!((left.count, left.reclaimable), (16, true));
        spread
            .record_bodies(None)
            .expect("the load arms its bodies");
        spread.serving = true;
        let (layout, per) = (spread.pool_layout(), shape.slots_per_chunk.max(1));
        let first = 1 + layout.seat_chunks();
        let segments = (first + 2 * 16).div_ceil(layout.segment_chunks);
        (spread.commit_segments(segments)).expect("the slots are backed");
        for (rows, named, from) in [
            (1, 0..16, 0),
            (9, 5..12, 16),
            (1, 0..0, 0),
            (9, 0..16, 0),
            (1, 5..12, 16),
            (9, 0..0, 0),
        ] {
            let resident = named
                .map(|atom| engine::chunk::ResidentWeight {
                    atom: engine::chunk::WeightAtom {
                        shape: shape.id,
                        atom,
                    },
                    slot: (first + from) * per + atom,
                })
                .collect();
            let told = engine::chunk::WeightResidency {
                resident,
                ..Default::default()
            };
            (spread.weight_residency(&told)).expect("the residency lands");
            answer_alike(&fixture, "beside the pool", rows, [&mut spread, &mut eager]);
        }
        assert_eq!(spread.unkept_serving(), 0, "every prompt replayed");
    }
}

/// On a device that binds less than a layer's experts an op stages its own
/// planes of them in passes: each prompt answers as an unbound load's, eager
/// and recorded, one shape between two fires of another.
#[test]
fn experts_past_one_binding_stage_in_passes() {
    use crate::model_logits::load;
    const BINDING: u64 = 40 << 20;
    let fixture = mini_moe();
    let narrow = DeviceBoot {
        max_buffer: Some(BINDING),
        ..crate::gpu::device_boot()
    };
    let residency = engine::load::Residency::default();
    let runahead = engine::runahead::Runahead::F1;
    let (Some(mut eager), Some(mut passes)) = (
        load(&fixture, CONTEXT),
        load_on(&fixture, PAGE, CONTEXT, &narrow, residency, runahead),
    ) else {
        return;
    };
    let op = placed_experts(&passes).slot_bytes * 16 / 3;
    assert!(op > BINDING, "an op's planes of a layer fit one binding");
    for recorded in [false, true] {
        if recorded {
            passes
                .record_bodies(None)
                .expect("the load arms its bodies");
            passes.serving = true;
            // The eager fires before are no fire served.
            passes.unkept_serving();
        }
        for rows in [9, 1, 40, 9, 1] {
            answer_alike(&fixture, "in passes", rows, [&mut passes, &mut eager]);
        }
    }
    assert_eq!(passes.unkept_serving(), 0, "every prompt replayed");
}
