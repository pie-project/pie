//! Every program of the paired fire, two lanes of each class side by side:
//! no launch writes a row of another's lane, and none reads a row before its
//! value lies there or after another took its place.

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
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|why| panic!("{}: {why}", case.name));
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
    let fire = compose_axes(&compiled, &budgets, &lanes).expect("the lanes compose");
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
    let laid = Rows::of(&trace, &compiled.classes);
    let clips = starts(&laid, &trace).unwrap_or_else(|| laid.clips().starts(&grid, fire.lanes()));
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
    let windows = Windows::cut(&trace, &compiled, tables, &bounds, &cutting)
        .unwrap_or_else(|why| panic!("{}: {why:?}", case.name));
    Fire {
        trace: &trace,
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
