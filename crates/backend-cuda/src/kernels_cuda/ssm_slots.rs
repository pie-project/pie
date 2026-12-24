//! The chunk slots a chunked recurrent scan (gated-delta, KDA) lays, one
//! function the CUDA and ROCm kernels and the voxel fit's ledger all size
//! them by.

/// The rows a chunk of a chunked scan holds.
pub(crate) const CHUNK: u32 = 64;

/// The chunk slots a chunk walk of `n` rows over `lanes` lanes lays, where
/// its fire lands `snapshots` snapshot rows: a request's chunks start at
/// `⌊t0 / CHUNK⌋ + r`, so the rows' whole chunks and each lane's part chunk
/// cover them all, and one more where each snapshot cuts its lane's chunk.
/// No more snapshots than rows cut one: a snapshot cuts a chunk only at a
/// row inside its lane past the one before it.
#[must_use]
pub(crate) fn chunk_slots(n: u32, lanes: u32, snapshots: u32) -> u32 {
    n.div_ceil(CHUNK) + lanes + snapshots.min(n)
}
