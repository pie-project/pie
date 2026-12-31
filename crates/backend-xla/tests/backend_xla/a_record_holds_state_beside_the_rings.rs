//! A load with windowed attention beside a recurrence was refused where its
//! pool is laid. A lane's record holds both: the rings of its windowed
//! layers, then its state's blocks, and a snapshot inside a pass takes both
//! as of its row.

use backend_xla::snapshot::{Bits, pieces};
use backend_xla::store::kv::Paging;
use backend_xla::store::layout::{Kind, TARGET_CHUNK, What};
use backend_xla::store::{layout_of, window_of};
use engine::chunk::ShapeId;
use engine::fire::{FoldLen, Lane, LaneRecord, Lineage, RsSnapshot, Step, WindowFold};

#[test]
fn a_record_lays_the_rings_then_the_blocks_of_its_state() {
    let trace = poem_compiler::testing::deployment("lfm3(size=1p7b)-bf16-kv-bf16")
        .trace(poem_ir::Platform::Xla);
    let paging = Paging::of(16, 4096, 4, 1)
        .unwrap()
        .windowed(window_of(&trace).unwrap(), 256);
    let layout = layout_of(&trace, paging, None, TARGET_CHUNK).unwrap();
    let (ring, window) = (layout.ring().unwrap(), layout.window().unwrap());
    assert_eq!(ring.slot_bytes, window.slot_bytes);
    assert!(layout.chunk_bytes.is_multiple_of(ring.slot_bytes));
    let record: Vec<_> = layout.fixed().collect();
    assert_eq!(record[0], ring);
    assert!(record.len() > 1);
    let states: Vec<u32> = (0..)
        .zip(&trace.caches)
        .filter(|(_, row)| matches!(row, poem_ir::CacheRow::State { .. }))
        .map(|(at, _)| at)
        .collect();
    let mut laid: Vec<u32> = Vec::new();
    for shape in &record[1..] {
        assert!(matches!(shape.kind, Kind::Fixed { .. }));
        laid.extend(&shape.rows);
    }
    laid.sort_unstable();
    assert_eq!(laid, states);
}

#[test]
fn a_snapshot_s_pieces_each_fold_their_rows_into_the_rings() {
    let (ring, state) = (ShapeId(1), ShapeId(2));
    let step = Step {
        lanes: vec![Lane {
            tokens: vec![0; 50],
            kv: engine::fire::KvDelta {
                held: 40,
                folded: 40,
                ..Default::default()
            },
            record: LaneRecord::Pieces(vec![(ring, vec![[3, 3], [4, 4]]), (state, vec![[5, 5]])]),
            window: Some(WindowFold {
                base: 80,
                fold: FoldLen::Host(50),
                lineage: Lineage::Set,
            }),
            rs_snapshots: vec![RsSnapshot {
                row: 13,
                fixed: vec![(ring, vec![6, 7]), (state, vec![8])],
            }],
            ..Lane::default()
        }],
        ..Step::default()
    };
    let bits = Bits {
        single: 0,
        fresh: 0,
    };
    let cut = pieces(&step, bits, &[ring, state], 16).unwrap();
    let folds: Vec<_> = cut
        .iter()
        .map(|p| {
            let lane = &p.step.lanes[0];
            let window = lane.window.as_ref().unwrap();
            (lane.kv.held, lane.kv.folded, window.base, window.fold)
        })
        .collect();
    assert_eq!(
        folds,
        [
            (40, 40, 48, FoldLen::Host(13)),
            (53, 53, 80, FoldLen::Host(37))
        ]
    );
    assert_eq!(cut[0].copies, [(ring, 3, 6), (ring, 4, 7), (state, 5, 8)]);
}

/// A recurrence whose program states its state f32 keeps it f32 between
/// fires, beside the bf16 taps of its conv.
#[test]
fn a_state_rests_at_the_dtype_its_program_states() {
    let trace = poem_compiler::testing::deployment("nemotron_h(size=nano)-bf16-kv-bf16")
        .trace(poem_ir::Platform::Xla);
    let paging = Paging::of(16, 4096, 4, 1).unwrap();
    let layout = layout_of(&trace, paging, None, TARGET_CHUNK).unwrap();
    let mut held = Vec::new();
    for (row, cache) in (0u32..).zip(&trace.caches) {
        let poem_ir::CacheRow::State { dtype, .. } = cache else {
            continue;
        };
        let (_, plane) = layout.find(What::State { row }).unwrap();
        assert_eq!(plane.dtype, *dtype);
        held.push(plane.dtype);
    }
    assert!(held.contains(&dtype::Dtype::F32) && held.contains(&dtype::Dtype::Bf16));
}
