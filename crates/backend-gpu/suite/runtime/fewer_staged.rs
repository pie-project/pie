//! A load whose device holds no usable fire top beside a whole stage of
//! routed experts stages fewer at once, in more passes, and answers alike.

use crate::backend::{self, DeviceBoot, Lane, Seated};
use crate::model_logits::{CONTEXT, PAGE, cut_to, fixture_in, load_on, word};

/// One layer's sixteen experts of 12 MiB each, all of which a prompt names.
const ARGS: &str = "size=30b_a3b,layers=2,experts=16,hidden=256,inter=8192,vocab=2048,q_heads=4,\
                    kv_heads=2";

/// Less than the stage of a layer's experts takes with a fire beside it.
const SHORT: u64 = 200 << 20;

#[test]
fn a_load_short_of_room_stages_fewer_experts_and_answers_alike() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let fixture = fixture_in(Some(&cut_to("qwen3_moe", ARGS)), "fewer-staged", None, "");
    // (its rates say nothing here)
    let device = DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    let tokens: Vec<u32> = (0..64).map(|at| (at * 37 + 5) % 512).collect();
    let answer = |device_share: engine::Allowance| {
        let residency = engine::load::Residency {
            device: device_share,
            ..engine::load::Residency::default()
        };
        let runahead = engine::runahead::Runahead::F1;
        let mut shell = load_on(&fixture, PAGE, CONTEXT, &device, residency, runahead)
            .expect("a device is bound");
        let top = shell.budget().max_tokens;
        assert!(top >= 64, "{}: a top of {top}", backend::NAME);
        shell.open(0).expect("the slot opens");
        let rows = shell.fire_seated(&[Seated {
            held: Some(0),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, 64),
                tokens: &tokens,
            })
        }]);
        let rows = rows.expect("the fire lands");
        rows.last().expect("a row is read out").clone()
    };
    let whole = answer(crate::gpu::share());
    let short = answer(engine::Allowance {
        budget: Some(SHORT),
    });
    let size = whole.iter().fold(0f32, |most, v| most.max(v.abs()));
    assert!(size > 0.0, "the logits are of something");
    let off = (whole.iter().zip(&short)).fold(0f32, |most, (a, b)| most.max((a - b).abs()));
    assert!(off <= 0.03 * size, "{off} apart, of {size}");
}
