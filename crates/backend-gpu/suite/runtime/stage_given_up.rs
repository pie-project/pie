//! A load that stages fewer experts at once for want of room gives its voxel
//! ceiling the room that leaves: lowered to its least before the stage gave
//! way, it is fitted again beside the narrower one. Only where a backend's
//! books hold what is staged does a stage take of that room. No device is
//! opened: the loads are fitted to stated ones.

use backend_gpu::backend::GpuApi;
use backend_gpu::named::Facts;
use backend_gpu::serve::Seats;
use poem::ops::{elemwise, gather, linear};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, Weight, fact, trace_hybrid};
use poem_compiler::VoxelLadder;
use poem_ir::RouteScore;

use super::declared_context::Stored;
use crate::backend;

/// A text whose tokens each go through one expert of [`EXPERTS`], beside a
/// sound read in tiles of `tile` samples.
struct ExpertsAndSound {
    tile: u32,
}

/// The experts of its one layer, and the columns each reads and writes: a MiB
/// of bf16 each.
const EXPERTS: u32 = 16;
const READ: u64 = 512;
const WRITTEN: u64 = 1024;

impl ForwardHybrid for ExpertsAndSound {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "hear"]);
        let arm = inputs.on(fact::switch_is("reading", "text"));
        let [table, router, bank] = weights();
        let x = gather::embed(&arm.tokens(), &table, 64);
        let scores = linear::matmul(&x, &router);
        let score = RouteScore::Softmax;
        let (routes, weights) =
            linear::moe_route(&scores, EXPERTS, 1, score, None, None, None, None, None);
        let x = linear::indexed_matmul(&x, &bank, &routes, 1, None);
        let x = linear::weighted_sum(&x, &weights);
        let x = gather::gather_rows(&x, &arm.readout_rows());
        poem::output("logits", &x, None);
        let arm = inputs.on(fact::switch_is("reading", "hear"));
        let rows = Some(poem_ir::RowCount::Tiled {
            most: 1 << 26,
            tile: self.tile,
        });
        let x = arm.input("sound", Dtype::F32, InputAxis::Voxel, 1, rows);
        poem::output("heard", &elemwise::add(&x, &x), Some(&arm.grid()));
    }
}

/// Its table, its router and its bank of experts.
fn weights() -> [Weight; 3] {
    let experts = u64::from(EXPERTS);
    [
        Weight::sym("table", [64, READ], Dtype::Bf16),
        Weight::sym("router", [experts, READ], Dtype::Bf16),
        Weight::sym("experts", [experts, WRITTEN, READ], Dtype::Bf16),
    ]
}

/// The samples of a tile.
const TILE: u32 = 1 << 12;

/// What loads of the program serve on devices from ones none lies on to ones
/// the whole of its stage does, by their MiB, of a voxel ceiling of `rows`, or
/// where 0 one fitted to memory; none where the books hold nothing staged.
fn loads(stored: &Stored, rows: u32) -> Vec<(u64, Seats)> {
    if !backend::Api::BOOKS_HOST {
        eprintln!("not asked: what is staged takes none of the device's room here");
        return Vec::new();
    }
    let load = |mib: u64| {
        let trace = trace_hybrid("staged", &ExpertsAndSound { tile: TILE }, backend::PLATFORM);
        let device = (Facts::roomy().of_capacity(mib << 20), 0);
        let sound = Some(VoxelLadder::new(rows, 1));
        let seats = stored.seats(trace, sound, device, 1024, None).ok()?;
        Some((mib, seats))
    };
    (8..96).step_by(2).filter_map(load).collect()
}

/// What of a load's stage is laid once comes to light when it is named, past
/// the ceiling fitted without it: the ceiling gives way to it, down to a tile,
/// before a lane, a rung or an expert of the stage does.
#[test]
fn a_ceiling_gives_way_before_the_lanes_the_top_and_the_stage() {
    let stored = Stored::new(&weights());
    let [least, fitted] = [TILE, 0].map(|rows| loads(&stored, rows));
    for (mib, least) in &least {
        let (_, fitted) = (fitted.iter())
            .find(|(at, _)| at == mib)
            .unwrap_or_else(|| panic!("{mib} MiB hear a tile, and no ceiling is fitted to them"));
        assert!(fitted.voxels >= TILE, "{mib} MiB: {fitted:?}");
        assert!(
            fitted.top >= least.top && fitted.lanes >= least.lanes && fitted.staged >= least.staged,
            "{mib} MiB: {fitted:?}, where a tile leaves {least:?}"
        );
    }
}

#[test]
fn a_stage_given_up_gives_a_ceiling_its_room_back() {
    let stored = Stored::new(&weights());
    let [fitted, stated] = [0, 4 * TILE].map(|rows| loads(&stored, rows));
    if !backend::Api::BOOKS_HOST {
        return;
    }
    let mut asked = 0;
    for (mib, fitted) in &fitted {
        let beside = |seats: &Seats| (seats.top, seats.lanes, seats.staged);
        let halved = fitted.staged < u64::from(EXPERTS) << 20;
        // (a device that hears four tiles beside the rest of it as it is)
        let four = (stated.iter()).any(|(at, seats)| at == mib && beside(seats) == beside(fitted));
        if halved && four {
            asked += 1;
            assert!(fitted.voxels >= 2 * TILE, "{mib} MiB: {fitted:?}");
        }
    }
    assert!(
        asked > 0,
        "some device lays a part of the stage and four tiles"
    );
}
