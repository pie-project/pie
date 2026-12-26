//! Frame caches of many factors shared no chunk size under 256 MiB, and a
//! recurrence of sixteen-byte rows filled no whole pool row a page: both
//! programs were refused where their pool is laid. A block is laid padded,
//! its content at the front.

use std::path::Path;

use backend_xla::store::kv::Paging;
use backend_xla::store::layout::{ROW_BYTES, TARGET_CHUNK, What, rs_pitch};
use backend_xla::store::layout_of;
use backend_xla::{Boot, DeviceBoot, Shell};
use poem::star::Deploy;
use poem::{Dtype, Platform};
use poem_ir::CacheRow;

#[test]
fn a_pool_pads_blocks_that_share_no_chunk() {
    for size in ["t2v_1p3b", "ti2v_5b", "t2v_a14b"] {
        let trace = poem_compiler::testing::deployment(&format!("wan2(size={size})-bf16-kv-bf16"))
            .trace(poem_ir::Platform::Xla);
        let paging = Paging::of(16, 4096, 4, 1).unwrap();
        let layout = layout_of(&trace, paging, None, TARGET_CHUNK).unwrap();
        // A chunk holds a block whole, and one of `ti2v_5b`'s takes 440 MiB.
        let blocks = trace.caches.iter().filter_map(|row| match row {
            CacheRow::State { slab, .. } => Some(slab.iter().product::<u64>() * 2),
            CacheRow::Kv { .. } => None,
        });
        let bound = blocks.max().unwrap().next_power_of_two().max(256 << 20);
        let chunk = layout.chunk_bytes;
        assert!(chunk <= bound, "{size}: {chunk}");
        let mut padded = false;
        for (at, row) in (0u32..).zip(&trace.caches) {
            let CacheRow::State { slab, .. } = row else {
                continue;
            };
            let stride = slab.iter().product::<u64>() * 2;
            let (_, plane) = layout.find(What::State { row: at }).unwrap();
            assert!(
                plane.run >= stride && plane.run < 2 * stride,
                "{size} {row:?}"
            );
            assert!(plane.run == stride || plane.per == 1, "{size} {row:?}");
            padded |= plane.run != stride;
        }
        // One that shared a chunk is laid as it was.
        assert_eq!(padded, size != "t2v_1p3b", "{size}");
    }
}

#[test]
fn a_buffered_row_fills_whole_pool_rows_a_page() {
    // Eight bf16 elements: sixteen bytes a row, 256 a page of sixteen.
    assert_eq!(rs_pitch(8, 2, 16), 16);
    for (width, elem) in [(1536, 2), (32, 4), (96, 4), (160, 4)] {
        assert_eq!(rs_pitch(width, elem, 16), width);
        assert!((u64::from(width) * elem * 16).is_multiple_of(ROW_BYTES));
    }
}

/// A chunk is whole pages of a ring too: Zonos 3's voice and codec states
/// share none with its window's page, and were refused beside it.
#[test]
fn a_pool_pads_blocks_that_share_no_chunk_with_a_ring_s_page() {
    let deploy = Deploy {
        parts: ["audio", "clip", "codec"].map(String::from).to_vec(),
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let target = poem_compiler::catalog::target("zonos3(size=small)", deploy).unwrap();
    let trace = target.try_trace(Platform::Xla).unwrap();
    let voxels = poem_compiler::VoxelLadder::of(&trace, None, None, 8);
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let shell = Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(8, 512),
            patches: None,
            page_size: 16,
            context: 2048,
            slots: 8,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&engine::StepRules::runtime()),
        },
        voxels,
        false,
    );
    shell.unwrap_or_else(|why| panic!("the program loads: {why}"));
}
