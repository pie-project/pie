//! The pool said in a line: its budget and its census by run.

use super::*;

impl SlotPool {
    /// The state budget a guest's room is read against, in one line.
    #[must_use]
    pub fn budget_line(&self) -> String {
        format!(
            "budget: total={} reserved={} held={} headroom={} open={} free_chunks={}",
            self.total,
            self.reserved,
            self.held,
            self.headroom(),
            self.open.count,
            self.free_chunks(),
        )
    }

    /// Every chunk by what it is, for a head short of runs of `run`: opened,
    /// by shape, and open, with the longest stretch of open ones.
    #[must_use]
    pub fn census(&self, run: u32) -> String {
        let mut by_shape: BTreeMap<ShapeId, u32> = BTreeMap::new();
        for meta in self.chunks.iter().filter(|meta| meta.shape != NO_SHAPE) {
            *by_shape.entry(meta.shape).or_default() += 1;
        }
        let (mut longest, mut stretch) = (0u32, 0u32);
        for chunk in 0..self.total {
            stretch = if self.open.get(chunk) { stretch + 1 } else { 0 };
            longest = longest.max(stretch);
        }
        format!(
            "pool (scope: every chunk): run={run} total={} reserved={} opened={} headroom={} \
             open={} shapes(opened)={by_shape:?} longest_open={longest} open_runs={}",
            self.total,
            self.reserved,
            self.held,
            self.headroom(),
            self.open.count,
            self.free_chunk_runs(run),
        )
    }
}
