use std::sync::Arc;

pub use poem_exec::settle::Airborne;

use crate::device::graph::Event;
use crate::error::Result;
use crate::inputs::Free;

#[derive(Debug)]
pub struct Settlement {
    events: Vec<Event>,
    free: Arc<Free>,
}

impl Settlement {
    pub fn open(depth: usize) -> Result<Settlement> {
        let mut events = Vec::with_capacity(depth);
        for _ in 0..depth {
            events.push(Event::new()?);
        }
        Ok(Settlement {
            events,
            free: Free::of(depth),
        })
    }

    /// A settle event, as [`Free::claim`] claims: waited for while a step's
    /// landing holds one, refused by name at once where the claimant's own
    /// steps hold them all.
    pub fn claim(&self) -> Result<crate::inputs::SlotGuard> {
        self.free.claim(
            "settlement events (one per in-flight step; every one held by a step not yet \
             handed to its landing)",
        )
    }

    #[must_use]
    pub fn event(&self, at: u32) -> &Event {
        &self.events[at as usize]
    }
}
