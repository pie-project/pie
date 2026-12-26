//! Where each clip's rows of a value lie, worked out once for every engine.
//! A conv makes of a clip as many rows as its box says, which need be no
//! whole share of the voxels it was fed: so a value's clips lie one after
//! another by the rows each really makes of it, as the grids count them.

use std::collections::HashMap;

use poem_ir::{
    ClassTable, Conv, Def, Dim, GridRule, Operands as _, Operation, RowAxis, RuntimeInput, Tiling,
    Trace, Ty, ValueDecl, ValueId,
};

use super::{LaneRow, MaskSpan};

/// What a value holds of the box its grid rules make of a clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Held {
    Box,
    /// The box padded to whole windows.
    Padded(Tiling),
    /// The windows' bounds, laid at two a padded row.
    Bounds(Tiling),
}

/// The rows a value holds of a clip.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Made {
    rules: Vec<GridRule>,
    held: Held,
}

impl Made {
    /// Of a clip the fire feeds as `extent`; none of one a rule cannot
    /// shape, as the kernels land it empty.
    fn rows(&self, extent: [u32; 3]) -> u32 {
        let volume = |extent: [u32; 3]| extent.into_iter().map(u64::from).product::<u64>();
        let made = (self.rules.iter())
            .try_fold(extent, |extent, rule| rule.out_extent(extent))
            .filter(|&extent| volume(extent) > 0);
        let rows = made.map_or(0, |extent| match self.held {
            Held::Box => volume(extent),
            Held::Padded(tiling) => volume(tiling.padded(extent)),
            Held::Bounds(tiling) => 2 * volume(tiling.padded(extent)),
        });
        u32::try_from(rows).unwrap_or(u32::MAX)
    }
}

/// Whether `rule` keeps every box as it is.
fn keeps(rule: GridRule) -> bool {
    match rule {
        GridRule::Conv {
            k,
            stride,
            pad,
            pad_back,
            causal_t,
        } => (0..3).all(|axis| {
            let back = if causal_t && axis == 0 {
                0
            } else {
                pad_back[axis]
            };
            stride[axis] <= 1 && pad[axis] + back + 1 == k[axis]
        }),
        GridRule::Upsample { factor, .. } | GridRule::AvgDown { factor } => factor == [1; 3],
        GridRule::Shuffle { r, trim_t } => r == [1; 3] && trim_t == 0,
        GridRule::Unshuffle { r } => r == [1; 3],
    }
}

/// Each class's [`Made`], by its place among the program's.
type ByClass = Vec<Option<u32>>;

/// How each value of a program lies clip by clip.
#[derive(Debug, Clone, Default)]
pub struct ClipRows {
    made: Vec<Made>,
    /// The layouts values lie by. Values one plane may hold (a merge and its
    /// arms, an output over its input) share one.
    layouts: Vec<ByClass>,
    /// Each value's; none for one that lies by the fire's own voxels, or has
    /// none.
    of: Vec<Option<u32>>,
}

/// Of a program whose values lie as they are declared.
pub static DECLARED: ClipRows = ClipRows::none();

/// The first row of each of a fire's clips in every layout, and the end of
/// the last.
#[derive(Debug, Clone, Default)]
pub struct ClipStarts(Vec<Vec<u32>>);

impl ClipStarts {
    /// Whether every value of the fire lies by its voxels alone.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|starts| starts.len() <= 1)
    }
}

struct Reading<'a> {
    trace: &'a Trace,
    classes: usize,
    made: Vec<Made>,
    at: HashMap<Made, u32>,
    by_class: Vec<Option<ByClass>>,
}

fn voxel_dim(trace: &Trace, id: ValueId) -> Option<Dim> {
    match &trace.values.get(id.0 as usize)?.ty {
        Ty::Tensor { shape, .. } => {
            (shape.first().copied()).filter(|dim| dim.axis() == Some(RowAxis::Voxels))
        }
        Ty::Struct(_) => None,
    }
}

impl Reading<'_> {
    fn intern(&mut self, made: Made) -> u32 {
        *self.at.entry(made).or_insert_with_key(|made| {
            self.made.push(made.clone());
            self.made.len() as u32 - 1
        })
    }

    /// Value `id`'s rows by class: the fire's voxels as they are, what its op
    /// made, or each arm's of a merge.
    fn of(&mut self, id: ValueId) -> Option<ByClass> {
        let at = id.0 as usize;
        if let Some(held) = &self.by_class[at] {
            return Some(held.clone());
        }
        let trace = self.trace;
        let found = match &trace.values[at].def {
            Def::Input(RuntimeInput::Grid) => self.as_fed(),
            Def::Input(_) if voxel_dim(trace, id).is_some_and(|dim| dim == Dim::Voxels) => {
                self.as_fed()
            }
            Def::Merge(arms) => {
                let mut merged: Option<ByClass> = None;
                for (arm, _) in arms {
                    let Some(arm) = self.of(*arm) else { continue };
                    match &mut merged {
                        Some(merged) => join(merged, &arm),
                        None => merged = Some(arm),
                    }
                }
                merged?
            }
            _ => return None,
        };
        self.by_class[at] = Some(found.clone());
        Some(found)
    }

    fn as_fed(&mut self) -> ByClass {
        let fed = self.intern(Made {
            rules: Vec::new(),
            held: Held::Box,
        });
        vec![Some(fed); self.classes]
    }

    /// `source`'s rows with `step` taken of each.
    fn stepped(&mut self, source: ByClass, step: impl Fn(&mut Made)) -> ByClass {
        (source.into_iter())
            .map(|made| {
                let mut made = self.made[made? as usize].clone();
                step(&mut made);
                Some(self.intern(made))
            })
            .collect()
    }
}

fn join(into: &mut ByClass, other: &ByClass) {
    for (into, other) in into.iter_mut().zip(other) {
        *into = into.or(*other);
    }
}

/// The grid whose boxes a conv op lays its rows on.
fn laid_on(op: &Conv) -> Option<ValueId> {
    match op {
        Conv::Conv3d { y_grid, .. }
        | Conv::Upsample { y_grid, .. }
        | Conv::ResizeBilinear { y_grid, .. }
        | Conv::PixelShuffle { y_grid, .. }
        | Conv::PixelUnshuffle { y_grid, .. }
        | Conv::AvgDown { y_grid, .. }
        | Conv::MaxDown { y_grid, .. } => Some(*y_grid),
        Conv::GroupNorm { grid, .. }
        | Conv::Windows { grid, .. }
        | Conv::Unwindows { grid, .. }
        | Conv::CacheStore { grid, .. }
        | Conv::Unpatchify { grid, .. } => Some(*grid),
        Conv::Grid { .. } | Conv::Patchify { .. } | Conv::Cells { .. } => None,
    }
}

/// The first of the values one plane holds with value `at`.
fn first(plane: &mut [u32], mut at: u32) -> u32 {
    while plane[at as usize] != at {
        plane[at as usize] = plane[plane[at as usize] as usize];
        at = plane[at as usize];
    }
    at
}

impl ClipRows {
    #[must_use]
    pub const fn none() -> ClipRows {
        ClipRows {
            made: Vec::new(),
            layouts: Vec::new(),
            of: Vec::new(),
        }
    }

    #[must_use]
    pub fn of(trace: &Trace, classes: &ClassTable) -> ClipRows {
        let ids = || (0..trace.values.len() as u32).map(ValueId);
        if !ids().any(|id| voxel_dim(trace, id).is_some()) {
            return ClipRows::default();
        }
        let mut read = Reading {
            trace,
            classes: classes.classes.len(),
            made: Vec::new(),
            at: HashMap::new(),
            by_class: vec![None; trace.values.len()],
        };
        let (mut ins, mut outs) = (Vec::new(), Vec::new());
        for (at, node) in trace.nodes.iter().enumerate() {
            ins.clear();
            outs.clear();
            node.op.inputs(&mut ins);
            node.op.outputs(&mut outs);
            for &out in &outs {
                let laid = match &node.op {
                    Operation::Conv(Conv::Grid { grid, rule, .. }) => {
                        let rule = *rule;
                        read.of(*grid).map(|source| {
                            read.stepped(source, |made| {
                                if !keeps(rule) {
                                    made.rules.push(rule);
                                }
                            })
                        })
                    }
                    _ if voxel_dim(trace, out).is_none() => None,
                    Operation::Conv(Conv::Windows {
                        grid,
                        tiling,
                        indptr,
                        ..
                    }) => {
                        let held = if out == *indptr {
                            Held::Bounds(*tiling)
                        } else {
                            Held::Padded(*tiling)
                        };
                        (read.of(*grid)).map(|source| read.stepped(source, |made| made.held = held))
                    }
                    Operation::Conv(op) => laid_on(op).and_then(|grid| read.of(grid)),
                    // Any other op makes a row of a row.
                    _ => (ins.iter())
                        .filter(|&&id| voxel_dim(trace, id) == voxel_dim(trace, out))
                        .find_map(|&id| read.of(id)),
                };
                read.by_class[out.0 as usize] = laid.map(|mut laid| {
                    for (class, made) in laid.iter_mut().enumerate() {
                        let runs = classes.node_mask.get(at);
                        if !runs.is_some_and(|mask| mask.contains(class)) {
                            *made = None;
                        }
                    }
                    laid
                });
            }
        }
        for id in ids() {
            read.of(id);
        }

        // Values that may stand in one plane, by the first of them.
        let mut plane: Vec<u32> = (0..trace.values.len() as u32).collect();
        let merged = trace.values.iter().enumerate().flat_map(|(at, decl)| {
            let arms: &[_] = match &decl.def {
                Def::Merge(arms) => arms,
                _ => &[],
            };
            (arms.iter()).map(move |(arm, _)| (ValueId(at as u32), *arm))
        });
        let over = poem_ir::cover::effective_aliases(trace, classes);
        for (a, b) in merged.chain(over) {
            if read.by_class[a.0 as usize].is_some() && read.by_class[b.0 as usize].is_some() {
                let (a, b) = (first(&mut plane, a.0), first(&mut plane, b.0));
                plane[a.max(b) as usize] = a.min(b);
            }
        }
        let mut held: HashMap<u32, ByClass> = HashMap::new();
        for id in ids() {
            if let Some(by_class) = &read.by_class[id.0 as usize] {
                let root = first(&mut plane, id.0);
                (held.entry(root))
                    .and_modify(|held| join(held, by_class))
                    .or_insert_with(|| by_class.clone());
            }
        }
        let mut out = ClipRows::default();
        let mut laid: HashMap<ByClass, u32> = HashMap::new();
        out.of = ids()
            .map(|id| {
                let by_class = held.get(&first(&mut plane, id.0))?;
                let as_fed = |made: u32| {
                    let made = &read.made[made as usize];
                    made.rules.is_empty() && made.held == Held::Box
                };
                if by_class.iter().flatten().all(|&made| as_fed(made)) {
                    return None;
                }
                Some(
                    *laid.entry(by_class.clone()).or_insert_with_key(|by_class| {
                        out.layouts.push(by_class.clone());
                        out.layouts.len() as u32 - 1
                    }),
                )
            })
            .collect();
        out.made = read.made;
        out
    }

    /// Where the clips of a fire lie: `grid` its clips' boxes, four numbers
    /// each, and `lanes` whose they are.
    #[must_use]
    pub fn starts(&self, grid: &[i32], lanes: &[LaneRow]) -> ClipStarts {
        let boxes = grid.as_chunks::<4>().0;
        let mut classes: Vec<Option<usize>> = vec![None; boxes.len()];
        for lane in lanes {
            let first = lane.clip_offset as usize;
            if let Some(clips) = classes.get_mut(first..first + lane.clips as usize) {
                clips.fill(Some(lane.class as usize));
            }
        }
        let laid = |by_class: &ByClass| {
            let mut at = 0u32;
            let mut starts = vec![0];
            for ([t, h, w, _], class) in boxes.iter().zip(&classes) {
                let extent = [*t, *h, *w].map(|n| u32::try_from(n).unwrap_or(0));
                let made = class.and_then(|class| by_class.get(class).copied().flatten());
                at =
                    at.saturating_add(made.map_or(0, |made| self.made[made as usize].rows(extent)));
                starts.push(at);
            }
            starts
        };
        ClipStarts(self.layouts.iter().map(laid).collect())
    }

    /// The first row of value `id` the voxels and clips of `span` make, and
    /// how many: by the rows the fire's clips make of it, or `dim`'s share of
    /// their voxels where the value lies by the fire's own or `starts` is of
    /// no clips.
    #[must_use]
    pub fn span(
        &self,
        (id, dim): (ValueId, Dim),
        span: MaskSpan,
        starts: &ClipStarts,
    ) -> (u32, u32) {
        let laid = self.of.get(id.0 as usize).copied().flatten();
        let starts = laid.and_then(|laid| starts.0.get(laid as usize));
        let last = span.lane_offset + span.lanes;
        if let Some(starts) = starts.filter(|starts| starts.len() > 1)
            && let Some(&end) = starts.get(last as usize)
        {
            let first = starts[span.lane_offset as usize];
            return (first, end - first);
        }
        let (num, den) = match dim {
            Dim::VoxelsScaled(num, den) | Dim::Ragged { num, den, .. } => (num, den),
            _ => (1, 1),
        };
        poem_ir::value::scaled_span(num, den, span.row_offset, span.rows)
    }

    /// The first row `lane`'s clips make of value `id`, and how many.
    #[must_use]
    pub fn lane_rows(
        &self,
        values: &[ValueDecl],
        id: ValueId,
        lane: &LaneRow,
        starts: &ClipStarts,
    ) -> (u32, u32) {
        let dim = match &values[id.0 as usize].ty {
            Ty::Tensor { shape, .. } => shape.first().copied(),
            Ty::Struct(_) => None,
        };
        let span = MaskSpan {
            row_offset: lane.voxel_offset,
            rows: lane.voxels,
            lane_offset: lane.clip_offset,
            lanes: lane.clips,
        };
        self.span((id, dim.unwrap_or(Dim::Voxels)), span, starts)
    }

    /// The row grid `id` counts the first clip of `span` at: every grid
    /// counts the rows of the plane it boxes, from the fire's first clip.
    #[must_use]
    pub fn grid_first(&self, id: ValueId, span: MaskSpan, starts: &ClipStarts) -> u32 {
        self.span((id, Dim::Voxels), span, starts).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_compiler::testing::paired::{CASES, Laid};

    /// Two classes halve planes of 2 x 6 and 2 x 10 voxels, carved at nine
    /// sixteenths of them: the second's five rows lie behind the first's
    /// three, on the grid each class makes and the one made over both.
    #[test]
    fn a_class_lies_behind_the_rows_the_other_really_makes() {
        let case = (CASES.iter()).find(|case| case.name.starts_with("a strided conv3d"));
        let (trace, _) =
            (case.expect("the strided case")).trace(poem_ir::Platform::Vulkan, Laid::Apart);
        let classes = poem_ir::resolve_classes(&trace).expect("two classes");
        let rows = ClipRows::of(&trace, &classes);
        let lane = |class, voxel_offset, voxels, clip_offset| LaneRow {
            class,
            voxel_offset,
            voxels,
            clip_offset,
            clips: 1,
            ..LaneRow::default()
        };
        let lanes = [lane(0, 0, 12, 0), lane(1, 12, 20, 1)];
        let starts = rows.starts(&[1, 2, 6, 0, 1, 2, 10, 12], &lanes);
        let (mut merged, mut boxed) = (0, 0);
        for (at, decl) in (0..).zip(&trace.values) {
            let id = ValueId(at);
            if let (Some(Dim::VoxelsScaled(9, 16)), Def::Merge(arms)) =
                (voxel_dim(&trace, id), &decl.def)
            {
                merged += 1;
                for id in arms.iter().map(|(arm, _)| *arm).chain([id]) {
                    let behind = rows.lane_rows(&trace.values, id, &lanes[1], &starts);
                    assert_eq!(behind, (3, 5), "value {}", id.0);
                }
            }
        }
        for (node, mask) in trace.nodes.iter().zip(&classes.node_mask) {
            if let Operation::Conv(Conv::Grid { y, .. }) = &node.op {
                boxed += 1;
                let span = MaskSpan {
                    row_offset: 12,
                    rows: 20,
                    lane_offset: 1,
                    lanes: 1,
                };
                let first = rows.grid_first(*y, span, &starts);
                // (the second class's own grid boxes none of the first's)
                let behind = if mask.contains(0) { 3 } else { 0 };
                assert_eq!(first, behind, "grid {}", y.0);
            }
        }
        assert!(merged > 0 && boxed > 1);
    }
}
