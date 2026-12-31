#![cfg(feature = "device")]

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use backend_cuda::{Boot, Lane, Shell};
use checkpoint::contract::ModelContract;
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_compiler::testing;
use poem_ir::Trace;

const TOP_K: u32 = 4;
const WIDE: u32 = 16_400;

const BOTH: u32 = 8_192;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn serialized() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().expect("one at a time lock poisoned")
}

const PAGE: u32 = 16;
struct Text {
    name: &'static str,
    ceiling: u32,
}

fn traced(id: &str) -> Trace {
    poem_compiler::catalog::trace_of(id, Dtype::Bf16, Dtype::Bf16, Platform::Cuda)
}

const MICRO: Text = Text {
    name: "qwen35(experts=32,layers=4,size=a3b)",
    ceiling: WIDE,
};

fn finite(logits: &[f32], what: &str) {
    assert!(!logits.is_empty(), "{what} produced no logits at all");
    for (at, value) in logits.iter().enumerate() {
        assert!(value.is_finite(), "{what}: logit {at} is {value}");
    }
    let spread = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - logits.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(
        spread > 1e-3,
        "{what} logits span {spread}, which is a rectangle nothing wrote"
    );
}

struct Fixture {
    text: Text,
    trace: Trace,
    contract: ModelContract,
    container: PathBuf,
    _dir: tempfile::TempDir,
}

fn fixture(text: Text) -> Fixture {
    let trace = traced(text.name);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let container = dir.path().join("micro.zt");
    crate::common::write_planes(&container, &trace);
    let source = ztensor::Source::open(&container).expect("the fixture opens");
    let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("a container of the plan's own planes is read by the plan's own names");
    drop(source);
    Fixture {
        text,
        trace,
        contract,
        container,
        _dir: dir,
    }
}

/// The routed matmul's leg: the grouped tcgen05 GEMM (CUDA, where the
/// device has it), hipBLASLt's grouped GEMM (ROCm), or the leg below them:
/// on CUDA the one its select prices cheapest, on ROCm one GEMV a route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Leg {
    #[cfg(not(feature = "rocm"))]
    Tcgen05,
    #[cfg(feature = "rocm")]
    Grouped,
    Below,
}

/// The grouped leg this build has.
#[cfg(not(feature = "rocm"))]
const GROUPED: [Leg; 1] = [Leg::Tcgen05];
#[cfg(feature = "rocm")]
const GROUPED: [Leg; 1] = [Leg::Grouped];

fn load(fixture: &Fixture, leg: Leg) -> backend_cuda::Result<Shell> {
    let grouped = leg != Leg::Below;
    let knob = if cfg!(feature = "rocm") {
        "moe.grouped"
    } else {
        "moe.tc5"
    };
    let chip = backend_cuda::chip::profile(&format!("[kernel]\n{knob} = {grouped}\n"));
    Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            chip: Some(chip),
            // The fire this proves is one of the ceiling's rows: the load
            // lays its rungs to them, not to the top the estimate would
            // choose for serving (which chunks a prompt below it).
            every_rung: Some(backend_cuda::EveryRung::To(fixture.text.ceiling)),
            pin: Some((backend_cuda::Graphs::Off, None)),
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(
            fixture.trace.clone(),
            &fixture.contract,
            &fixture.container,
            Budget::new(1, fixture.text.ceiling),
            fixture.text.ceiling.next_multiple_of(PAGE),
            2,
        )
    })
}

fn fire_at(fixture: &Fixture, tokens: u32, leg: Leg) -> backend_cuda::Result<Vec<Vec<f32>>> {
    let mut shell = load(fixture, leg)?;
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");
    let prompt: Vec<u32> = (0..tokens).map(|t| (t * 7 + 11) % 2048).collect();
    let word = fixture.trace.facts.word(&Request::new(tokens, false));
    shell.fire(&[Lane {
        slot: 0,
        word,
        tokens: &prompt,
    }])?;
    shell.fire(&[Lane {
        slot: 1,
        word,
        tokens: &prompt,
    }])
}

#[test]
fn a_prefill_past_the_gemvs_grid_is_served_every_case() {
    a_prefill_past_the_gemvs_grid_is_served();
    the_two_legs_answer_the_same_model();
}

fn a_prefill_past_the_gemvs_grid_is_served() {
    let _one = serialized();
    if !crate::common::require_device() {
        return;
    }
    let fixture = fixture(MICRO);
    const {
        assert!(
            WIDE * TOP_K > 65_535,
            "the fixture's route run has to pass the GEMV's grid ceiling or this proves nothing"
        )
    };

    for leg in GROUPED {
        let logits = fire_at(&fixture, WIDE, leg).unwrap_or_else(|why| {
            panic!(
                "a prefill of 65600 routes fires on the {leg:?} leg — if this refused, the \
                 engine never reached it and the routed matmul is still one GEMV per route: \
                 {why}"
            )
        });
        finite(&logits[0], "the wide prefill");
    }

    // The leg below grouping serves the fire too: CUDA's priced select, and
    // ROCm's GEMV, which lays the routes along x, whose ceiling is 2^31-1.
    let logits = fire_at(&fixture, WIDE, Leg::Below).unwrap_or_else(|why| {
        panic!("a prefill of 65600 routes fires on the leg below grouping: {why}")
    });
    finite(&logits[0], "the wide prefill below grouping");
}

fn the_two_legs_answer_the_same_model() {
    let _one = serialized();
    if !crate::common::require_device() {
        return;
    }
    let fixture = fixture(MICRO);

    let gemv = fire_at(&fixture, BOTH, Leg::Below).expect("the leg below fires");
    finite(&gemv[0], "below");
    for leg in GROUPED {
        let grouped = fire_at(&fixture, BOTH, leg).expect("the grouped leg fires");
        finite(&grouped[0], "grouped");
        agree(&grouped, &gemv);
    }
}

/// A grouped leg's logits against the leg below's: a reordered sum moves the
/// tail, not the middle.
fn agree(grouped: &[Vec<f32>], gemv: &[Vec<f32>]) {
    assert_eq!(
        grouped[0].len(),
        gemv[0].len(),
        "the two legs read out different vocabularies"
    );
    let spread = gemv[0].iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - gemv[0].iter().copied().fold(f32::INFINITY, f32::min);
    let worst = testing::worst(&grouped[0], &gemv[0]);

    let gaps: Vec<f32> = grouped[0]
        .iter()
        .zip(&gemv[0])
        .map(|(a, b)| (a - b).abs())
        .collect();
    let mean = gaps.iter().sum::<f32>() / gaps.len() as f32;
    assert!(
        mean <= 0.01 * spread,
        "the two legs answer differently in the MEAN: {mean} over a spread of {spread}. \
         A reordered sum moves the tail, not the middle"
    );
    assert!(
        worst <= 0.05 * spread,
        "one logit differs by {worst} over a spread of {spread}, which is more than a \
         near-tie rounding the other way"
    );
}
