//! A voxel load's rows: each voxel class carries the rows of its own fit, and the token top is
//! split from them by the voxels its patchified tokens need, not taken first.

use poem_compiler::arena::{carve_growth, voxel_ceilings};
use poem_compiler::{
    SCALE_PROBES, VoxelLadder, scale_within, split_tokens_and_voxels, voxels_within,
};
use poem_ir::ClassSet;

// Wan's denoiser reads its latent at growth 1; its VAE decode grows each latent voxel 256-fold
// (4 frames of 8x8 pixels); its text encoder reads no voxels. Held to one rung, the decode carries
// 1/256 of the denoiser's rows. Fitted each to its own cost, the decode's rows are its own: the
// cheap class (growth 1) still carries more voxels in than the expensive one (growth 256), each
// as many as its own rows leave, and the text class none.
#[test]
fn a_cheap_class_carries_more_voxel_rows_than_an_expensive_one() {
    let growth = [(1, 1), (256, 1), (1, 1)];
    let reads = ClassSet::of(vec![0, 1]);
    let one_rung = carve_growth(&growth, Some(&VoxelLadder::new(1 << 20, 4)));
    assert_eq!(
        voxel_ceilings(&one_rung, &reads, 1 << 20),
        [Some(1 << 20), Some(1 << 12), None]
    );
    // The denoiser fitted 2^17 rows, the decode 2^22 (its pixels): the fire's widest is the
    // decode's, and the denoiser's values carve at its own rows, not the decode's.
    let ladder = VoxelLadder::new(0, 4).with_class_rows(vec![1 << 17, 1 << 22, 0]);
    assert_eq!(ladder.max_voxels, 1 << 22);
    let carved = carve_growth(&growth, Some(&ladder));
    assert_eq!(
        carved[0],
        (32, 1),
        "the denoiser grows its input to its own rows"
    );
    assert_eq!(carved[1], (256, 1));
    let ceilings = voxel_ceilings(&carved, &reads, ladder.max_voxels);
    assert_eq!(ceilings, [Some(1 << 17), Some(1 << 14), None]);
    assert!(ceilings[0] > ceilings[1]);
    // A rung under the growth still seats a voxel.
    assert_eq!(voxel_ceilings(&growth, &reads, 16)[1], Some(1));
}

// A room the tokens exhausted holds not even the floor (a clip a lane): the rung is its floor, the
// least a load seats, and a split whose every rung leaves no room falls to the narrowest rung.
#[test]
fn a_room_exhausted_before_the_floor_leaves_the_floor() {
    let bytes = |rows: u32| (1u64 << 30) + (u64::from(rows) << 14);
    assert_eq!(voxels_within(1 << 29, 512, bytes), 512);
    let fitted = voxels_within(1 << 31, 512, bytes);
    assert!(
        bytes(fitted) <= 1 << 31 && bytes(fitted + fitted / 8) > 1 << 31,
        "{fitted}"
    );
    assert_eq!(
        split_tokens_and_voxels(&[512, 1024, 2048], |_| false),
        Some(512)
    );
    assert_eq!(split_tokens_and_voxels(&[], |_| true), None);
    // Classes fitted apart that pass the room together take one scale: the widest that fits,
    // short of it by no more than a probe, never a fixed step's undershoot.
    let classes = [(1u64 << 18, 1u64 << 13), (1 << 12, 1 << 20)];
    let together = |s: f64| {
        (1u64 << 30)
            + classes
                .iter()
                .map(|&(rows, cost)| (rows as f64 * s) as u64 * cost)
                .sum::<u64>()
    };
    let room = 3u64 << 30;
    let s = scale_within(room, together);
    let probe = 1.0 / f64::from(1u32 << SCALE_PROBES);
    assert!(together(s) <= room, "{s} fits");
    assert!(
        together(s + probe) > room,
        "{s} is within a probe of the widest that fits"
    );
    assert_eq!(
        scale_within(1 << 40, together),
        1.0,
        "classes that fit together keep their rows"
    );
    assert_eq!(
        scale_within(1 << 29, together),
        0.0,
        "an exhausted room leaves each its floor"
    );
}

// A class growing its input 256-fold, fitted 16,800,001 rows beside a widest class of
// 33,554,431: its carve growth is 256 * 33,554,431 / 16,800,001, past u32 in both terms with no
// common factor. Clamped to u32::MAX it admitted 131,250 input voxels where its rows hold 65,625,
// and a fire of them wrote 33.6M rows into values carved for 33.55M.
#[test]
fn a_carve_growth_past_u32_admits_no_more_than_its_rows_hold() {
    let growth = [(1, 1), (256, 1)];
    let reads = ClassSet::of(vec![0, 1]);
    let ladder = VoxelLadder::new(0, 4).with_class_rows(vec![33_554_431, 16_800_001]);
    let carved = carve_growth(&growth, Some(&ladder));
    let ceilings = voxel_ceilings(&carved, &reads, ladder.max_voxels);
    assert_eq!(ceilings[1], Some(16_800_001 / 256), "{carved:?}");
    assert!(ceilings[1].unwrap_or(0) * 256 <= 16_800_001);
    // A denominator under the scale (a class of 1 row growing 8192-fold beside 600,000): held at 1,
    // not 0, and the class is ceiled as exactly: under one voxel, the one a rung seats.
    let ladder = VoxelLadder::new(0, 4).with_class_rows(vec![600_000, 1]);
    let carved = carve_growth(&[(1, 1), (8192, 1)], Some(&ladder));
    assert_eq!(
        voxel_ceilings(&carved, &reads, ladder.max_voxels)[1],
        Some(1),
        "{carved:?}"
    );
}

// A working set that grows with its rows (faster past a knee, as an arena's does) gives a
// larger room never fewer rows, each within its room and within a step of the widest.
#[test]
fn a_larger_room_never_derives_fewer_voxel_rows() {
    const MIB: u64 = 1 << 20;
    let knee = 1u64 << 20;
    let bytes = |rows: u32| {
        let rows = u64::from(rows);
        (4 << 30) + rows * 4096 + rows.saturating_sub(knee) * 3072
    };
    let mut last = 0;
    for room in (34453..=34892).map(|mib| mib * MIB / 2) {
        let rows = voxels_within(room, 4, bytes);
        assert!(rows >= last, "{room}: {rows} after {last}");
        assert!(bytes(rows) <= room, "{room}: {rows} fit");
        let step = rows + rows / 16;
        assert!(
            bytes(step) > room,
            "{room}: {rows} is within a step of the widest"
        );
        last = rows;
    }
}

/// A carve for smaller clips holds the rows a fire of them takes of every
/// value, counted as the whole arena counts them, where the classes' own
/// rows divide unevenly.
#[test]
fn a_carve_for_smaller_clips_holds_a_fires_rows() {
    use poem_compiler::{Budget, Budgets, DeviceProfile, FireRows, Placement};
    let model = poem_compiler::catalog::parse("depth_anything2-bf16-kv-bf16").expect("a target");
    let trace = model.trace(poem_ir::Platform::Metal);
    let budgets = Budgets {
        voxels: Some(VoxelLadder::new(0, 4).with_class_rows(vec![100_003, 7_000_001, 0])),
        ..Budgets::of(Budget::new(4, 1024))
    };
    let compiled = poem_compiler::compile_axes(&trace, &budgets, &DeviceProfile::default())
        .expect("the program bakes");
    let rows = 7_000_001 / 4;
    let map = poem_compiler::arena_clips(&trace, &budgets, &compiled, rows).expect("it carves");
    assert!(map.bytes < compiled.arena.bytes / 2);
    let fire = FireRows {
        voxels: u64::from(rows),
        ..FireRows::ceilings(&budgets)
    };
    for (at, placement) in map.placements.iter().enumerate() {
        let Placement::Arena {
            bytes,
            rows,
            width,
            dtype,
            ..
        } = placement
        else {
            continue;
        };
        let element = poem_compiler::arena::elem_bytes(*dtype).unwrap_or(0);
        let takes = rows.at(fire) * width * element;
        assert!(
            takes <= *bytes,
            "value {at} takes {takes} bytes of its {bytes}"
        );
    }
}

/// A cross-attention lands a row a query, so its output is carved at its
/// queries' rows, though it is its context's class's too: a load gives that
/// class no voxel rows, and read as growing by nothing it had each of
/// sd15's sixteen carved at the fire's widest, 32 times its queries'.
#[test]
fn a_cross_attention_is_carved_at_its_queries_rows() {
    use poem_ir::{Attn, Dtype, Operation, Platform};
    let differ: Vec<String> = poem_compiler::testing::over_traced(
        &[(Dtype::Bf16, Dtype::Bf16)],
        Platform::Cuda,
        |row, trace| {
            let classes = poem_ir::resolve_classes(trace).expect("the readings resolve");
            // Each class its own rows, as a load fits them.
            let own = (0..classes.classes.len())
                .map(|at| 1 << (12 + at % 8))
                .collect();
            let growth = carve_growth(
                &poem_compiler::arena::voxel_growth(trace, &classes),
                Some(&VoxelLadder::new(0, 4).with_class_rows(own)),
            );
            let rows = poem_compiler::arena::value_rows(trace, &classes, &growth);
            (trace.nodes.iter())
                .filter_map(|node| match &node.op {
                    Operation::Attn(Attn::Ragged { q, o, .. }) => {
                        Some((rows[q.0 as usize], rows[o.0 as usize]))
                    }
                    _ => None,
                })
                .filter(|(q, o)| q != o)
                .map(|(q, o)| format!("{}: {q:?} {o:?}", row.name))
                .collect::<Vec<String>>()
        },
    )
    .into_iter()
    .flatten()
    .collect();
    assert!(differ.is_empty(), "{differ:#?}");
}

/// An input no carve lays is counted at its readers' rows, as what they make
/// of it is: read at the fire's widest, a group norm over kokoro's aligned
/// rows took eight times the rows it lands, which no kernel takes.
#[test]
fn an_input_is_counted_at_its_readers_rows() {
    let trace = poem_compiler::catalog::deployment("kokoro-bf16-kv-bf16")
        .expect("the catalog lists it")
        .try_trace(poem_ir::Platform::Cuda)
        .expect("it traces");
    let classes = poem_ir::resolve_classes(&trace).expect("its classes resolve");
    let growth = poem_compiler::arena::voxel_growth(&trace, &classes);
    // (every class at rows of its own, the last the widest)
    let rows = (0..growth.len() as u32)
        .map(|class| 4096 << class)
        .collect();
    let ladder = VoxelLadder::new(0, 4).with_class_rows(rows);
    let carved = carve_growth(&growth, Some(&ladder));
    let rows = poem_compiler::arena::value_rows(&trace, &classes, &carved);
    let mut over_inputs = 0;
    for node in &trace.nodes {
        if let poem_ir::Operation::Conv(poem_ir::Conv::GroupNorm { x, y, .. }) = &node.op {
            let input = matches!(trace.values[x.0 as usize].def, poem_ir::Def::Input(_));
            over_inputs += usize::from(input);
            assert_eq!(rows[x.0 as usize], rows[y.0 as usize], "{x:?} to {y:?}");
        }
    }
    assert!(over_inputs > 0, "no group norm reads an input as it is");
}
