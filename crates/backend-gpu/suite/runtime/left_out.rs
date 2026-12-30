//! A load whose memory holds no lane of a class serves the others: its own
//! walks fire none of it. No device is opened: the loads are fitted to stated
//! ones.

use backend_gpu::named::Facts;
use poem::ops::elemwise;
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, fact, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::RowCount;

use super::declared_context::Stored;
use crate::backend;

/// A frame of one size, [`WIDE`] columns a voxel, beside a text side of its
/// tokens' ids, where it has one.
struct Frame {
    text: bool,
}

/// The frame's sides, and its voxels.
const SIDES: [u32; 2] = [50, 64];
const FRAME: u32 = SIDES[0] * SIDES[1];
const WIDE: u32 = 2048;

impl ForwardHybrid for Frame {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "hear"]);
        if self.text {
            let text = inputs.on(fact::switch_is("reading", "text"));
            poem::output("ids", &elemwise::cast(&text.tokens(), Dtype::F32), None);
        }
        let hear = inputs.on(fact::switch_is("reading", "hear"));
        let rows = Some(RowCount::Exact(FRAME));
        let x = hear.input("frame", Dtype::Bf16, InputAxis::Voxel, WIDE, rows);
        poem::output("heard", &elemwise::add(&x, &x), Some(&hear.grid()));
    }
}

/// The voxel ceiling a load fits to memory on a device whose buffers hold
/// `mib` MiB: a frame is 12.5.
fn ceiling(text: bool, mib: u64) -> Result<u32, String> {
    let mut trace = trace_hybrid("frame", &Frame { text }, backend::PLATFORM);
    // (so the load's own fires of it bring the whole frame)
    let frame = (trace.inputs.iter_mut()).find(|input| input.name == "frame");
    frame.expect("the frame").grid = Some(SIDES);
    let mut ladder = VoxelLadder::new(1, 4);
    ladder.max_voxels = 0;
    let device = (Facts::roomy()).of_capacity(4 << 30).of_binding(mib << 20);
    let budget = Budget::new(4, 16);
    (Stored::new(&[]).seats_of(trace, budget, Some(ladder), (device, 0), 64, None))
        .map(|seats| seats.voxels)
}

#[test]
fn a_load_fires_no_class_its_memory_holds_no_lane_of() {
    let held = ceiling(true, 1024).expect("a frame lies in a buffer");
    assert!(held >= FRAME, "{held} rows");
    let short = ceiling(true, 8).expect("the load serves its text");
    assert!(short < FRAME, "{short} rows");
}

/// With no text to serve it is refused, naming the frame, its rows and fewer
/// that lie.
#[test]
fn a_load_of_nothing_but_a_clip_it_cannot_hold_is_refused_by_the_clip() {
    let held = ceiling(false, 1024).expect("a frame lies in a buffer");
    assert!(held >= FRAME, "{held} rows");
    let why = ceiling(false, 8).expect_err("no frame lies");
    assert!(
        why.contains("input `frame`") && why.contains(&format!("exactly {FRAME} a lane")),
        "{why}"
    );
    let holds = (why.split("holds ").nth(1))
        .and_then(|rest| rest.split(' ').next()?.parse::<u32>().ok())
        .unwrap_or_else(|| panic!("the rows it holds: {why}"));
    assert!((1..FRAME).contains(&holds), "{why}");
}
