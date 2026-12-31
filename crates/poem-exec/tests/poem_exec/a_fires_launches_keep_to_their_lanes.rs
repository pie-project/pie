//! Every program of the paired fire, two lanes of each class side by side:
//! no launch writes a row of another's lane, and none reads a row before its
//! value lies there or after another took its place.

use poem::ops::conv::ConvShape;
use poem::ops::{conv, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Request, StateRows, Value, Weight, fact};
use poem_compiler::arena::Placement;
use poem_compiler::testing::paired::{Brings, CASES, Case, Laid, MERGE};
use poem_compiler::{
    Budget, Budgets, CompiledModel, DeviceProfile, PatchLadder, VoxelLadder, compile_axes,
};
use poem_exec::fire::cells::{Fire, Place};
use poem_exec::fire::clips::ClipStarts;
use poem_exec::fire::reach::{Readouts, Rows};
use poem_exec::fire::window::{Cutting, Windows};
use poem_exec::fire::{Lane, compose_axes};
use poem_ir::{Platform, RowAxis, Trace, ValueId};

const PLATFORM: Platform = Platform::Vulkan;

fn place(compiled: &CompiledModel, mut id: ValueId) -> Option<Place> {
    let placements = &compiled.arena.placements;
    while let Placement::Alias(to) = placements[id.0 as usize] {
        id = to;
    }
    let Placement::Arena {
        offset,
        bytes,
        width,
        dtype,
        ..
    } = placements[id.0 as usize]
    else {
        return None;
    };
    let row_bytes = width * poem_compiler::arena::elem_bytes(dtype)?;
    Some(Place {
        buffer: 0,
        first: offset,
        row_bytes,
        rows: u32::try_from(bytes / row_bytes.max(1)).unwrap_or(u32::MAX),
    })
}

/// Fires `case` with lanes of 3, 5, 2 and 1 rows, the classes by turns, its
/// clips lying as `starts` says.
fn fire(case: &Case, starts: impl Fn(&Rows, &Trace) -> Option<ClipStarts>) -> Result<(), String> {
    let (trace, _) = case.trace(PLATFORM, Laid::Apart);
    let mut budgets = Budgets::of(Budget::new(4, 64));
    if matches!(case.brings, Brings::Clip | Brings::ClipApart) {
        budgets = budgets.with_voxels(VoxelLadder::new(2048, 4));
    }
    if case.brings == Brings::Picture {
        budgets = budgets.with_patches(PatchLadder::new(64 * MERGE * MERGE, 4));
    }
    let mut boxes = Vec::new();
    let lanes: Vec<Lane> = [(0, 3), (1, 5), (0, 2), (1, 1)]
        .into_iter()
        .map(|(class, rows)| {
            let word = case.word(&trace, class, rows, false);
            let boxed = match case.brings {
                Brings::Clip => [1, 2, 2 * rows],
                _ => [1, 1, rows],
            };
            boxes.push(boxed);
            match case.brings {
                Brings::Clip | Brings::ClipApart => {
                    Lane::with_clips(word, rows, 1, boxed.iter().product())
                }
                Brings::Picture => Lane::with_images(word, rows, 1, rows * MERGE * MERGE),
                Brings::Tokens => Lane::new(word, rows),
            }
        })
        .collect();
    check(&trace, &budgets, &lanes, &boxes, starts)
}

/// Fires `trace` with `lanes`, each lane's clip of its box, the clips lying as
/// `starts` says.
fn check(
    trace: &Trace,
    budgets: &Budgets,
    lanes: &[Lane],
    boxes: &[[u32; 3]],
    starts: impl Fn(&Rows, &Trace) -> Option<ClipStarts>,
) -> Result<(), String> {
    let compiled = compile_axes(trace, budgets, &DeviceProfile::default()).expect("it plans");
    let fire = compose_axes(&compiled, budgets, lanes).expect("the lanes compose");
    let mut grid = vec![0; 4 * fire.clips() as usize];
    let (mut bounds, mut read_out) = (vec![0], vec![0]);
    for lane in fire.lanes() {
        if lane.clips > 0 {
            let [t, h, w] = boxes[lane.source as usize];
            let row = [t, h, w, lane.voxel_offset].map(|n| n as i32);
            grid[4 * lane.clip_offset as usize..][..4].copy_from_slice(&row);
        }
        bounds.push((lane.row_offset + lane.rows) as i32);
        read_out.push(lane.row_offset + lane.rows);
    }
    let laid = Rows::of(trace, &compiled.classes);
    let clips = starts(&laid, trace).unwrap_or_else(|| laid.clips().starts(&grid, fire.lanes()));
    let tables = poem_ir::PerAxis::new([
        fire.table(RowAxis::Tokens),
        fire.table(RowAxis::Patches),
        fire.table(RowAxis::Voxels),
    ]);
    let cutting = Cutting {
        copies: None,
        grouped: false,
        held_to: Some(fire.lanes()),
    };
    let windows =
        Windows::cut(trace, &compiled, tables, &bounds, &cutting).expect("the windows cut");
    Fire {
        trace,
        compiled: &compiled,
        lanes: fire.lanes(),
        laid: &laid,
        read_out: Readouts {
            bounds: &read_out,
            every: fire.rows(),
        },
        clips: &clips,
        place: &|id| place(&compiled, id),
        windows: &|region| {
            let runs = 0..windows.runs(region);
            runs.map(|run| windows.at(region, run)).collect()
        },
    }
    .check()
}

#[test]
fn a_fires_launches_keep_to_their_lanes() {
    let wrong: Vec<String> = (CASES.iter())
        .filter_map(|case| {
            let why = fire(case, |_, _| None).err()?;
            Some(format!("{}: {why}", case.name))
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Scaled planes cut at a share of the voxels, not at the rows their clips
/// make, overlap: the class before reads what the class behind wrote.
#[test]
fn a_plane_cut_at_a_share_of_its_voxels_is_told() {
    let case = (CASES.iter()).find(|case| case.name.starts_with("a strided conv3d"));
    let why = fire(case.expect("the strided case"), |_, _| {
        Some(ClipStarts::default())
    });
    assert!(why.is_err());
}

/// Two classes that each halve a clip and double what is left, one's rows
/// waiting while the other's are made.
struct Halves;

impl ForwardHybrid for Halves {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("half", &HALVES);
        let taps = Weight::sym("taps", [4, 9], Dtype::Bf16);
        let halving = ConvShape::conv2d([3, 3], [2, 2], [1, 1]).depthwise();
        let made = HALVES.map(|half| {
            let own = inputs.on(fact::switch_is("half", half));
            let x = own.input(half, Dtype::Bf16, InputAxis::Voxel, 4, None);
            let (y, grid) = conv::conv3d(&x, &own.grid(), &taps, None, halving, None);
            (elemwise::mul_scalar(2.0, &elemwise::add(&y, &y)), grid, own)
        });
        let rows = made.map(|(y, grid, own)| {
            let y = elemwise::cast(&elemwise::mul_scalar(2.0, &y), Dtype::F32);
            conv::patchify(&y, &grid, [1; 3], &own.token_grid([1, 2, 2]))
        });
        let rows = Value::merge(rows.to_vec());
        let rows = gather::gather_rows(&rows, &inputs.readout_rows());
        poem::output("logits", &rows, None);
    }
}

const HALVES: [&str; 2] = ["front", "back"];

/// Each class's halved rows are counted by its own clips alone, so both begin
/// at one row: neither may lie in the other's plane while it waits.
#[test]
fn rows_two_classes_stride_to_lie_in_planes_of_their_own() {
    let trace = poem::trace_hybrid("halves", &Halves, PLATFORM);
    let budgets = Budgets::of(Budget::new(2, 30)).with_voxels(VoxelLadder::new(120, 2));
    for halves in [[0, 1], [1, 0]] {
        let lanes = halves.map(|at| {
            let half = Request::new(15, false).switched("half", HALVES[at]);
            Lane::with_clips(trace.facts.word(&half), 15, 1, 60)
        });
        let kept = check(&trace, &budgets, &lanes, &[[1, 6, 10]; 2], |_, _| None);
        assert_eq!(kept, Ok(()), "{halves:?}");
    }
}
