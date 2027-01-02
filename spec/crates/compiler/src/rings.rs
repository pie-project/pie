//! Plan logical page slots. Respect the shard’s retained versions.
#[derive(Clone, Copy)]
pub enum Page {
    Null,
    Ring(u32),
    Slot(u32),
    Own(u32),
}

pub struct Run {
    pub to: Page,
    pub from: Page,
    pub first: u32,
    pub rows: u32,
}

pub struct Window {
    pub page: u32,
    pub rows: u32,
    pub whole_pages: bool,
}

pub struct Lane<'a> {
    pub ring: u32,
    pub slots: u32,
    pub base: u32,
    pub have: u32,
    pub rows: u32,
    pub folded: u32,
    pub fold: u32,
    pub alone: bool,
    pub snapshots: &'a [u32],
}

pub struct Composed {
    pub table: Vec<Page>,
    pub fills: Vec<Run>,
    pub snapshots: Vec<Vec<Run>>,
    pub folds: Vec<Run>,
    pub own: u32,
}

use spec_macros::{sketch, spec};

#[spec("Plan the page table and copies for one lane of sliding-window attention.")]
#[ensures(
    "Reject a missing ring, a folded prefix longer than the history, or unbuffered unfolded rows."
)]
#[ensures("A buffer must start on a page boundary at or before the end of the fold.")]
#[ensures("Keep every visible row readable until its last use. Whole-page reads must never alias.")]
#[ensures("Plan one snapshot per requested prefix, after the forward pass and before folding.")]
pub fn compose(lane: &Lane<'_>, window: Window) -> Result<Composed, String> {
    sketch! { r#"
        Mark pages older than the first window as Null.
        Use buffer slots where available. Folded page p lives at ring index p % lane.ring.

        For new rows outside the buffer, write directly to the ring only when
        the lane is unshared, has no snapshots and has enough space for all live data.
        Otherwise use private pages for those writes.
        Before the forward pass, fill any partial pages with the old rows still needed.

        For each prefix, copy its most recent rows up to the ring capacity.
        Finally fold only the rows a later window can still read.
    "# }
}
