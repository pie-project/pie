//! A load whose lanes leave no rung room for the model's largest still
//! carries fewer lanes in a fire, as many as let one hold it.

use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, trace_hybrid};
use poem_compiler::Budget;

use crate::backend::{self, Boot, Shell};

/// The most a binding of the suite's device holds here.
const BINDING: u64 = 64 << 20;
/// A readout row's columns, past the width a row is laid for every token at:
/// [`LANES`] rows of them alone fill [`BINDING`].
const WIDE: u64 = BINDING / 2 / LANES as u64;
const LANES: u32 = 512;
/// A still's rows, past half of [`LANES`]: the one rung of its rows is theirs.
const STILL: u32 = 300;

/// A program whose every lane reads out a wide row.
struct WideReadout;

impl ForwardHybrid for WideReadout {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("rows", Dtype::Bf16, InputAxis::Row, 64, None);
        let mut y = gather::gather_rows(&elemwise::add(&x, &x), &inputs.readout_rows());
        // (its last step from an eighth: a row nearly as wide is laid for
        // every token, and would leave the lanes no room)
        while y.width() < WIDE {
            let times = if y.width() * 8 >= WIDE { 8 } else { 2 };
            y = gather::concat_cols(&vec![&y; times]);
        }
        poem::output("logits", &y, None);
    }
}

/// The lanes and the top a load of `lanes` lanes and as many rows serves,
/// its program's largest still of `still` rows.
fn served(lanes: u32, still: Option<u32>) -> Option<(u32, u32)> {
    let device = backend::DeviceBoot {
        max_buffer: Some(BINDING),
        ..crate::gpu::device_boot()
    };
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return None;
    }
    let mut trace = trace_hybrid("wide-readout", &WideReadout, backend::PLATFORM);
    trace.facts.picture_rows = still;
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-fewer-lanes-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    ztensor::Writer::create(&container)
        .expect("the container opens")
        .finish()
        .expect("the container closes");
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        poem::import::Builder::new(&source, 1, backend::PLATFORM)
            .build()
            .expect("the contract builds")
    };
    let shell = Shell::load(Boot {
        trace,
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(lanes, LANES),
        patches: None,
        voxels: None,
        profile: None,
        page_size: 16,
        context: LANES,
        declared: None,
        slots: 4,
        runahead: engine::runahead::Runahead::F1,
        device: &device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        check: None,
        places_programs: false,
    });
    let _ = std::fs::remove_dir_all(&dir);
    let shell = shell.unwrap_or_else(|why| panic!("{lanes} lanes, a still of {still:?}: {why}"));
    let budget = shell.budget();
    Some((budget.max_lanes, budget.max_tokens))
}

#[test]
fn a_still_no_rung_holds_is_served_by_fewer_lanes() {
    let Some((lanes, top)) = served(LANES, Some(STILL)) else {
        return;
    };
    assert_eq!(top, LANES, "the still's rung");
    // (as many lanes as read out every row between them leave it no room)
    let every = LANES / Budget::new(LANES, LANES).readouts_per_lane.max(1);
    assert!(
        lanes > every / 2 && lanes < every,
        "{lanes} lanes, where {every} read out {LANES} rows"
    );
    // A program of no such still keeps the rungs that lie with its lanes, and
    // a lane a row of its top; a load of few enough lanes keeps them.
    let (all, narrow) = served(LANES, None).expect("the device opened once");
    assert!(narrow < STILL, "{narrow} rows at {LANES} lanes");
    assert_eq!(all, narrow);
    assert_eq!(served(4, Some(STILL)).map(|(lanes, _)| lanes), Some(4));
    // A still past every rung is no reason to refuse the load.
    assert_eq!(served(4, Some(2 * LANES)), served(4, None));
}
