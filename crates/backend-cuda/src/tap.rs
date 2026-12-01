//! Taps: a lane's pages read out to host slots while the fire that writes
//! them runs, a group of finished cache rows at a time. A tapped fire is
//! walked eagerly; as soon as the walk passes the last trace node that
//! touches a cache row, everything on the stream before that point has
//! written the row, so an event there lets the tap stream copy those planes
//! out while subsequent ops compute, and a host callback behind the copy
//! hands their bytes on.
#![allow(unsafe_code)]

use std::cell::Cell;

use engine::{TapSink, Tapped};
use poem_ir::{Def, Operands, Trace};

use crate::device::graph::Event;
use crate::error::Result;

/// Each cache row's completion point: the last node index in `trace.nodes`
/// that references it (`None` if no node references the row). Once the walk
/// passes that node, the row is whole and safe to copy out.
#[must_use]
pub fn row_last_nodes(trace: &Trace) -> Vec<Option<u32>> {
    let mut rows = vec![None; trace.caches.len()];
    let mut ids = Vec::new();
    for (at, node) in trace.nodes.iter().enumerate() {
        let at = u32::try_from(at).unwrap_or(u32::MAX);
        ids.clear();
        node.op.inputs(&mut ids);
        node.op.outputs(&mut ids);
        for id in &ids {
            if let Some(Def::Cache(row)) = trace.values.get(id.0 as usize).map(|decl| &decl.def) {
                let slot = &mut rows[*row as usize];
                *slot = Some(slot.map_or(at, |was: u32| was.max(at)));
            }
        }
    }
    rows
}

/// One group of a fire's taps: the copies for every tapped lane, and for
/// each lane (by tag) where its pages' planes of the group land, page after
/// page.
pub struct Group {
    pub index: u32,
    /// Last trace node index that writes/references any cache row in this group.
    pub last_node: u32,
    pub copies: Vec<(u64, u64, usize)>,
    pub lands: Vec<(u64, Vec<(u64, usize)>)>,
}

/// A fire's taps as its walk goes: the groups in ascending `last_node` order,
/// and the next group not yet issued.
pub struct Tapping {
    groups: Vec<Group>,
    next: Cell<usize>,
    torn: Cell<bool>,
    main: *mut core::ffi::c_void,
    tap: *mut core::ffi::c_void,
    sink: TapSink,
}

impl Tapping {
    #[must_use]
    pub fn new(
        groups: Vec<Group>,
        main: *mut core::ffi::c_void,
        tap: *mut core::ffi::c_void,
        sink: TapSink,
    ) -> Self {
        Self {
            groups,
            next: Cell::new(0),
            torn: Cell::new(false),
            main,
            tap,
            sink,
        }
    }

    /// The walk has completed all nodes strictly before `node_end`: any group
    /// whose `last_node < node_end` is done and can be copied out now.
    pub fn reached(&self, node_end: u32) {
        if self.torn.get() {
            return;
        }
        self.issue_below(node_end);
    }

    /// The walk is over: every group left is done.
    pub fn finish(&self) {
        if !self.torn.get() {
            self.issue_below(u32::MAX);
        }
    }

    /// The walk failed: what is not yet told never will be.
    pub fn fail(&self, why: &str) {
        if self.torn.replace(true) {
            return;
        }
        let group = self
            .groups
            .get(self.next.get())
            .map_or(u32::MAX, |group| group.index);
        let tags = self
            .groups
            .first()
            .map(|group| group.lands.iter().map(|(tag, _)| *tag));
        for tag in tags.into_iter().flatten() {
            (self.sink)(Tapped {
                tag,
                group,
                bytes: Err(why.to_string()),
            });
        }
    }

    fn issue_below(&self, node_end: u32) {
        while let Some(group) = self.groups.get(self.next.get()) {
            if group.last_node >= node_end {
                return;
            }
            if let Err(error) = self.issue(group) {
                self.fail(&format!("reading a tap group out: {error}"));
                return;
            }
            self.next.set(self.next.get() + 1);
        }
    }

    fn issue(&self, group: &Group) -> Result<()> {
        // Dropped once enqueued: the driver frees it when it is done.
        let done = Event::new()?;
        done.record(self.main)?;
        done.wait(self.tap)?;
        crate::device::copy_batch(self.tap, true, &group.copies)?;
        let (lands, sink, index) = (group.lands.clone(), self.sink.clone(), group.index);
        crate::device::ctx::host_fn_on(
            self.tap,
            Box::new(move || {
                for (tag, spans) in lands {
                    let mut bytes = Vec::with_capacity(spans.iter().map(|(_, len)| len).sum());
                    for (at, len) in spans {
                        // SAFETY: a span of the pinned host tier the copies
                        // before this callback on the tap stream filled; the
                        // tier lives as long as the load.
                        bytes.extend_from_slice(unsafe {
                            std::slice::from_raw_parts(at as *const u8, len)
                        });
                    }
                    sink(Tapped {
                        tag,
                        group: index,
                        bytes: Ok(bytes),
                    });
                }
            }),
        )
    }
}
