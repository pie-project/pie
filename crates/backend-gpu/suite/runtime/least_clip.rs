//! A load short of room keeps its voxel ceiling at the clip a pass always
//! reads whole: its top, its lanes and its stage give way for it. No device
//! is opened: the loads are fitted to stated ones.

use backend_gpu::named::Facts;
use backend_gpu::serve::Seats;
use poem::ops::elemwise;
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, fact, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::RowCount;

use super::declared_context::{Layer, Stored, layer_stored};
use crate::backend;

/// The attention layer, beside a live frame of [`FRAME`] samples.
struct LayerAndFrame;

const FRAME: u32 = 3200;

impl ForwardHybrid for LayerAndFrame {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "hear"]);
        let hear = inputs.on(fact::switch_is("reading", "hear"));
        Layer.forward(inputs.on(fact::switch_is("reading", "text")));
        let rows = Some(RowCount::Exact(FRAME));
        let x = hear.input("frame", Dtype::F32, InputAxis::Voxel, 1, rows);
        poem::output("heard", &elemwise::add(&x, &x), Some(&hear.grid()));
    }
}

/// What a load of it serves on `mib` MiB, asked a top of 4,096 rows and more
/// lanes than its frame has parts for, its ceiling `rows` (0: fitted).
fn seats(stored: &Stored, mib: u64, rows: u32) -> Result<Seats, String> {
    let trace = trace_hybrid("frame", &LayerAndFrame, backend::PLATFORM);
    let mut ladder = VoxelLadder::new(rows.max(1), 512);
    (ladder.max_voxels, ladder.max_clips) = (rows, 512);
    let device = (Facts::roomy().of_capacity(mib << 20), 0);
    let budget = Budget::new(512, 4096);
    stored.seats_of(trace, budget, Some(ladder), device, 1024, None)
}

#[test]
fn a_ceiling_is_never_under_the_clip_a_pass_reads_whole() {
    let stored = layer_stored();
    let mut narrower = 0;
    for mib in (12..160).step_by(4) {
        let Ok(stated) = seats(&stored, mib, FRAME) else {
            continue;
        };
        let fitted = seats(&stored, mib, 0)
            .unwrap_or_else(|why| panic!("{mib} MiB, {stated:?} at the frame's: {why}"));
        assert!(fitted.voxels >= FRAME, "{mib} MiB: {fitted:?}");
        narrower += u32::from(fitted.top < 4096);
    }
    assert!(
        narrower > 0,
        "some device is short of room for the widest top"
    );
}
