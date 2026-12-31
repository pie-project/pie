//! Holds a fire's launches to its lanes. The launches are walked in order,
//! every cell of the arena marked with the value written there: a launch may
//! write its own lanes' rows alone, and what it reads of a lane must hold the
//! value it names. The lanes' rows are asked for a lane at a time, the
//! launches' a window at a time, so a cut that errs is not held to itself.

use std::collections::BTreeMap;

use poem_compiler::CompiledModel;
use poem_ir::{ClassTable, Def, Dim, Operands as _, RowAxis, Trace, Ty, ValueId};

use super::clips::ClipStarts;
use super::reach::{Readouts, Rows};
use super::window::Window;
use super::{LaneRow, MaskSpan};

/// Where an engine laid a value: its buffer, its first byte there, and its
/// rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub buffer: u64,
    pub first: u64,
    pub row_bytes: u64,
    pub rows: u32,
}

/// One fire as an engine laid it.
pub struct Fire<'a> {
    pub trace: &'a Trace,
    pub compiled: &'a CompiledModel,
    pub lanes: &'a [LaneRow],
    pub laid: &'a Rows,
    pub read_out: Readouts<'a>,
    pub clips: &'a ClipStarts,
    /// None for a value the arena does not hold.
    pub place: &'a dyn Fn(ValueId) -> Option<Place>,
    /// The windows of a region's launches.
    pub windows: &'a dyn Fn(u32) -> Vec<&'a Window>,
}

/// What each run of bytes holds: from its first (in its buffer) to its end,
/// the value last written.
#[derive(Default)]
struct Marks(BTreeMap<(u64, u64), (u64, ValueId)>);

impl Marks {
    fn write(&mut self, buffer: u64, first: u64, end: u64, value: ValueId) {
        // (a value of no width holds no bytes, and takes none of another's)
        if first == end {
            return;
        }
        let over: Vec<(u64, (u64, ValueId))> = (self.0.range((buffer, 0)..(buffer, end)))
            .rev()
            .take_while(|(_, held)| held.0 > first)
            .map(|(&(_, at), &held)| (at, held))
            .collect();
        for (at, (held_end, held)) in over {
            self.0.remove(&(buffer, at));
            if at < first {
                self.0.insert((buffer, at), (first, held));
            }
            if held_end > end {
                self.0.insert((buffer, end), (held_end, held));
            }
        }
        self.0.insert((buffer, first), (end, value));
    }

    /// The first bytes of `first..end` that do not hold `value`, and what
    /// they hold.
    fn stray(
        &self,
        buffer: u64,
        first: u64,
        end: u64,
        value: ValueId,
    ) -> Option<(u64, Option<ValueId>)> {
        let mut at = first;
        while at < end {
            let held = (self.0.range((buffer, 0)..=(buffer, at)).next_back())
                .filter(|(_, held)| held.0 > at);
            match held {
                Some((_, &(held_end, held))) if held == value => at = held_end,
                Some((_, &(_, held))) => return Some((at, Some(held))),
                None => return Some((at, None)),
            }
        }
        None
    }
}

/// The value whose rows `value` names for a lane of `class`: a merge's is
/// its arm's.
fn named(trace: &Trace, classes: &ClassTable, mut value: ValueId, class: usize) -> Option<ValueId> {
    while let Def::Merge(arms) = &trace.values.get(value.0 as usize)?.def {
        let arm = (*classes.arms_of(value)?.get(class)?)?;
        value = arms.get(usize::from(arm))?.0;
    }
    Some(value)
}

/// Whether a value led by `dim` has rows that are each one lane's.
fn a_lanes(dim: Dim) -> bool {
    matches!(
        dim,
        Dim::Tokens
            | Dim::TokensTimes(_)
            | Dim::Readouts
            | Dim::Lanes
            | Dim::Patches
            | Dim::Images
            | Dim::Voxels
            | Dim::VoxelsScaled(..)
            | Dim::Clips
    )
}

/// `lane`, the fire's `at`th, as a window of its own on every axis.
fn alone(at: u32, lane: &LaneRow) -> Window {
    let span = |row_offset, rows, lane_offset, lanes| MaskSpan {
        row_offset,
        rows,
        lane_offset,
        lanes,
    };
    let tokens = span(lane.row_offset, lane.rows, at, 1);
    Window {
        axis: RowAxis::Tokens,
        span: tokens,
        tokens,
        patch: span(
            lane.patch_offset,
            lane.patches,
            lane.image_offset,
            lane.images,
        ),
        voxel: span(lane.voxel_offset, lane.voxels, lane.clip_offset, lane.clips),
        bounds: Vec::new(),
        groups: Vec::new(),
        copied: None,
    }
}

impl Fire<'_> {
    /// The rows of `value` in `window`, one after another in its place.
    fn rows(&self, value: ValueId, place: Place, window: &Window) -> Option<(u32, u32)> {
        let values = &self.trace.values;
        let (first, rows) = (self.laid).cut(values, value, window, self.read_out, self.clips)?;
        let first = first.min(place.rows);
        Some((first, rows.min(place.rows - first)))
    }

    /// Walks the fire's launches.
    ///
    /// # Errors
    ///
    /// The first launch that writes rows of no lane of its own, or reads a
    /// lane's row of a value that lies there no more or not yet, by name.
    pub fn check(&self) -> Result<(), String> {
        let (trace, classes) = (self.trace, &self.compiled.classes);
        let lanes: Vec<(&LaneRow, Window)> = (0u32..)
            .zip(self.lanes)
            .map(|(at, lane)| (lane, alone(at, lane)))
            .collect();
        let mut marks = Marks::default();
        let (mut ins, mut outs) = (Vec::new(), Vec::new());
        for (at, region) in (0u32..).zip(self.compiled.template()) {
            let own: Vec<&(&LaneRow, Window)> = (lanes.iter())
                .filter(|(lane, _)| region.mask.contains(lane.class as usize))
                .collect();
            if own.is_empty() {
                continue;
            }
            for (run, window) in (self.windows)(at).into_iter().enumerate() {
                let apart = window.copied.is_some() || !window.groups.is_empty();
                for node in region.nodes.clone() {
                    let op = &trace.nodes[node as usize].op;
                    let told = |what: String| {
                        format!(
                            "node {node} ({}), run {run} of region {at}: {what}",
                            op.name()
                        )
                    };
                    ins.clear();
                    outs.clear();
                    op.inputs(&mut ins);
                    op.outputs(&mut outs);
                    for (&id, writes) in
                        (ins.iter().map(|id| (id, false))).chain(outs.iter().map(|id| (id, true)))
                    {
                        let Ty::Tensor { shape, .. } = &trace.values[id.0 as usize].ty else {
                            continue;
                        };
                        if !shape.first().is_some_and(|&dim| a_lanes(dim)) {
                            continue;
                        }
                        let Some(place) = (self.place)(id) else {
                            continue;
                        };
                        let reach = self.rows(id, place, window);
                        let bytes = |row: u32| place.first + u64::from(row) * place.row_bytes;
                        // Each lane's rows the launch covers.
                        let mut covered = Vec::new();
                        for (lane, alone) in &own {
                            let Some((first, rows)) = self.rows(id, place, alone) else {
                                continue;
                            };
                            let inside = apart
                                || reach.is_some_and(|(from, n)| {
                                    from <= first && first + rows <= from + n
                                });
                            if rows > 0 && inside {
                                covered.push((first, rows, *lane));
                            }
                        }
                        if writes {
                            if !apart && let Some((first, rows)) = reach {
                                covered.sort_unstable_by_key(|&(first, ..)| first);
                                let mut next = first;
                                for &(at, held, _) in &covered {
                                    if at == next {
                                        next += held;
                                    }
                                }
                                // (rows behind every lane's fill the fire's shape)
                                let end = (lanes.iter())
                                    .filter_map(|(_, alone)| self.rows(id, place, alone))
                                    .map(|(first, rows)| first + rows)
                                    .max();
                                if next < (first + rows).min(end.unwrap_or(0)) {
                                    return Err(told(format!(
                                        "writes rows {first}..{} of v{}, and row {next} is of no \
                                         lane it runs",
                                        first + rows,
                                        id.0
                                    )));
                                }
                            }
                            for &(first, rows, _) in &covered {
                                marks.write(place.buffer, bytes(first), bytes(first + rows), id);
                            }
                            continue;
                        }
                        for &(first, rows, lane) in &covered {
                            let Some(value) = named(trace, classes, id, lane.class as usize) else {
                                continue;
                            };
                            let made = match trace.values[value.0 as usize].def {
                                Def::Op(maker) => {
                                    // (rows of the lanes that make it, a
                                    // memory another class reads whole)
                                    let maker = &classes.node_mask[maker as usize];
                                    if !maker.contains(lane.class as usize) {
                                        continue;
                                    }
                                    true
                                }
                                _ => false,
                            };
                            let stray =
                                marks.stray(place.buffer, bytes(first), bytes(first + rows), value);
                            // (what the host feeds lies there before any launch)
                            let Some((byte, held)) =
                                stray.filter(|(_, held)| made || held.is_some())
                            else {
                                continue;
                            };
                            let row = (byte - place.first) / place.row_bytes.max(1);
                            return Err(told(format!(
                                "reads v{} of lane {} at row {row}, which {}",
                                value.0,
                                lane.source,
                                held.map_or("nothing has written yet".to_string(), |held| format!(
                                    "holds v{} by now",
                                    held.0
                                ))
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
