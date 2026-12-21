//! A voxel load's frame caches: the room past the weights fits the frame-cache slots, and a
//! card whose room holds fewer than the least a load seats is refused by name, never seated
//! past it.

use poem_compiler::fit_frame_slots;

const ENTRY: &str = "wan2(size=t2v_1p3b)-bf16-kv-bf16";

// Wan's VAE keeps its frame caches as state: a slot is every cache's slab together.
#[test]
fn a_card_short_of_one_frame_slot_is_refused_by_name() {
    let trace = poem_compiler::testing::deployment(ENTRY).trace(poem::Platform::Cuda);
    let slot: u64 = trace
        .caches
        .iter()
        .map(|row| match row {
            poem_ir::CacheRow::State { slab, dtype, .. } => {
                slab.iter().product::<u64>() * poem_compiler::arena::elem_bytes(*dtype).unwrap_or(2)
            }
            poem_ir::CacheRow::Kv { .. } => 0,
        })
        .sum();
    assert!(slot > 0, "{ENTRY} keeps frame caches");
    assert_eq!(fit_frame_slots(&trace, None, 3 * slot, 1, 1), Ok(3));
    let short = fit_frame_slots(&trace, None, slot - 1, 1, 1).unwrap_err();
    assert!(
        short.contains("holds 0 slot(s)") && short.contains("under the 1"),
        "{short}"
    );
}
