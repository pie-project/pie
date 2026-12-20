pub use eta_ir::artifact::FaultClass;

pub const LANE_HEADER_MISMATCH: u32 = 0x100;

pub const M1_RING_CORRUPT: u32 = 0x200;

pub const M1_HEAD_STALE: u32 = 0x300;

pub const M1_NOT_FULL: u32 = 0x400;

pub const M1_NOT_EMPTY: u32 = 0x480;

pub const M1_PUT_BLOCKED: u32 = 0x500;

pub const M3_RING_CORRUPT: u32 = 0x700;

pub const M3_NOT_READY: u32 = 0x780;

pub const FUSED_GEOMETRY_MISMATCH: u32 = 0xA0;

pub const M3_THREADS_EXCEEDED: u32 = 0xB3;

pub const M4_REDUCE_TOO_WIDE: u32 = 0xB4;

/// An access a guest runtime refused past its stage's heap or tables, or
/// past an index's own bound: the WGSL runtime writes it, with the index and
/// the limit in the status's reserved words.
pub const OUT_OF_BOUNDS: u32 = 0xB5;

const TABLE: &[(u32, &str, bool)] = &[
    (FUSED_GEOMETRY_MISMATCH, "FUSED_GEOMETRY_MISMATCH", false),
    (M3_THREADS_EXCEEDED, "M3_THREADS_EXCEEDED", false),
    (M4_REDUCE_TOO_WIDE, "M4_REDUCE_TOO_WIDE", false),
    (OUT_OF_BOUNDS, "OUT_OF_BOUNDS", false),
    (LANE_HEADER_MISMATCH, "LANE_HEADER_MISMATCH", false),
    (M1_RING_CORRUPT, "M1_RING_CORRUPT", true),
    (M1_HEAD_STALE, "M1_HEAD_STALE", true),
    (M1_NOT_FULL, "M1_NOT_FULL", true),
    (M1_NOT_EMPTY, "M1_NOT_EMPTY", true),
    (M1_PUT_BLOCKED, "M1_PUT_BLOCKED", true),
    (M3_RING_CORRUPT, "M3_RING_CORRUPT", true),
    (M3_NOT_READY, "M3_NOT_READY", true),
];

#[must_use]
pub fn classes() -> Vec<FaultClass> {
    TABLE
        .iter()
        .map(|&(base, name, per_channel)| FaultClass {
            base,
            name: name.to_string(),
            per_channel,
        })
        .collect()
}
