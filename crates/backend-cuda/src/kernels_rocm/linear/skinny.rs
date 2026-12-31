//! The decode projection with a fused epilogue (a soft cap, or GEGLU over a
//! packed `[gate | up]` bank), on the streaming skinny kernel of
//! `linear/gemv.hip`: the weight read once past the activation rows in LDS.

/// The most activation rows the kernel takes.
pub const ROWS: u32 = 8;

/// Whether the kernel's shape takes `m x n x k`: up to `ROWS` rows of K in
/// whole eights (rows past LDS are read from L2).
pub(crate) fn fits(m: i32, n: i32, k: i32) -> bool {
    (1..=ROWS as i32).contains(&m) && n > 0 && k > 0 && k % 8 == 0
}
