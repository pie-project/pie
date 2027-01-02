use spec_macros::{sketch, spec};

pub type Run = (u32, u32);

#[derive(Debug, PartialEq, Eq)]
pub struct Moves {
    pub moves: Vec<(u32, u32, u32)>,
    pub windows: Vec<Run>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Packed {
    Moves(Moves),
    Never,
    NotReached,
}

#[spec("A run is (start, length) in chunks. A move is (from, to, length).")]
#[requires("Stretches are disjoint. Placed runs are disjoint and each fits in one stretch.")]
#[ensures("Move whole runs of at most `free` chunks to vacant space within a stretch.")]
#[ensures("After the moves, windows are disjoint and each fits in a vacant part of one stretch.")]
#[ensures("Return one window per request, preserving order and length.")]
#[ensures("Never means no arrangement fits. NotReached means the search was inconclusive.")]
pub fn make_room(stretches: &[Run], placed: &[Run], need: &[u32], free: u32) -> Packed {
    sketch! { r#"
        Try fitting all runs without regard to their current positions.
        Return Never only if that proves impossible.

        Search from the current positions, preferring to move fewer chunks.
        Return the first safe plan, or NotReached when the search ends.
    "# }
}
