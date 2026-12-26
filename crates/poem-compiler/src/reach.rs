//! What each output of a trace reads of each clip it is given, axis by axis,
//! and the pieces a clip is cut into where that shows a cut changes nothing.

use std::collections::BTreeMap;

use poem_ir::{
    Along, Collective, Conv, Def, Elemwise, InputAxis, Operands, Operation, Reads, RuntimeInput,
    Trace, ValueId,
};

/// How far one output reads along one axis of one input's clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// The cells `s..e` of the input make their share of the output out of
    /// `s - behind .. e + ahead`, for `s` and `e` whole multiples of `step`.
    Finite { behind: u64, ahead: u64, step: u64 },
    /// A state holds what came before: passes of whole `step`s, in order.
    Carried { step: u64 },
    /// Any cell of the axis; `by` is the first op that does.
    Whole { by: &'static str },
}

/// What output `output` of a trace reads of the voxel input `input`, both by
/// their place in the trace's lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reach {
    pub input: usize,
    pub output: usize,
    /// Along time, height and width.
    pub axes: [Axis; 3],
    /// The output's cells to the input's along each axis, `(out, in)` in
    /// lowest terms.
    pub scale: [(u64, u64); 3],
}

/// A box of cells: where it begins and how far it goes, along each axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cells {
    pub start: [u32; 3],
    pub extent: [u32; 3],
}

impl Cells {
    #[must_use]
    pub fn rows(self) -> u64 {
        self.extent.iter().map(|&n| u64::from(n)).product()
    }
}

/// One fire of a clip cut in several.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    /// What it is given, of the input's clip.
    pub read: Cells,
    /// What is kept of what it makes, counted from its own first cell.
    pub kept: Cells,
    /// Where that goes in the whole clip's output.
    pub at: [u32; 3],
}

/// One axis of a value on the way from the input.
#[derive(Clone, Copy)]
struct Track {
    /// Input cells to the value's.
    cells: (u64, u64),
    /// The multiple a piece must start on for each value on the way to have
    /// a cell there.
    step: u64,
    /// Whether a state holds the axis, and the first op that reads past the
    /// cell it is on with no state to do so.
    carried: bool,
    bare: Option<&'static str>,
    /// The first op that reads blocks counted from the clip's end.
    blocks: Option<&'static str>,
    whole: Option<&'static str>,
}

const START: Track = Track {
    cells: (1, 1),
    step: 1,
    carried: false,
    bare: None,
    blocks: None,
    whole: None,
};

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Track {
    fn read(mut self, along: Along, by: &'static str) -> Track {
        let (mut num, mut den) = self.cells;
        match along {
            Along::Around {
                behind,
                ahead,
                stride,
            } => {
                num *= u64::from(stride);
                if i64::from(behind) + i64::from(ahead) >= i64::from(stride) || behind > 0 {
                    self.bare = self.bare.or(Some(by));
                }
            }
            Along::Under { factor, .. } => den *= u64::from(factor),
            Along::Carried { stride } => {
                num *= u64::from(stride);
                self.carried = true;
            }
            Along::Blocks { stride } => {
                num *= u64::from(stride);
                self.blocks = self.blocks.or(Some(by));
            }
            Along::All => self.whole = self.whole.or(Some(by)),
        }
        let by = gcd(num, den).max(1);
        self.cells = (num / by, den / by);
        self.step = self.step / gcd(self.step, self.cells.0) * self.cells.0;
        self
    }

    fn join(self, other: Track, by: &'static str) -> Track {
        let apart = (self.cells != other.cells).then_some(by);
        Track {
            cells: self.cells,
            step: self.step / gcd(self.step, other.step) * other.step,
            carried: self.carried || other.carried,
            bare: self.bare.or(other.bare),
            blocks: self.blocks.or(other.blocks),
            whole: self.whole.or(other.whole).or(apart),
        }
    }
}

/// What a value holds of the input.
#[derive(Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "a trace holds some thousands, each for one pass over it"
)]
enum Held {
    Nothing,
    /// Where its rows stand, or rows beside the clip's: a piece of the clip
    /// would number them anew, or need them cut with it.
    Place,
    Clip([Track; 3]),
}

impl Held {
    /// Read whole, by `by`.
    fn whole(self, by: &'static str) -> Held {
        match self {
            Held::Clip(tracks) => Held::Clip(tracks.map(|track| track.read(Along::All, by))),
            other => other,
        }
    }

    fn join(self, other: Held, by: &'static str) -> Held {
        match (self, other) {
            (Held::Nothing, x) | (x, Held::Nothing) => x,
            (Held::Place, Held::Place) => Held::Place,
            (Held::Clip(axes), Held::Place) | (Held::Place, Held::Clip(axes)) => {
                Held::Clip(axes.map(|t| Track {
                    whole: t.whole.or(Some(by)),
                    ..t
                }))
            }
            (Held::Clip(a), Held::Clip(b)) => {
                Held::Clip(std::array::from_fn(|at| a[at].join(b[at], by)))
            }
        }
    }
}

/// What a value given from outside holds of the clip on input `clip`. Rows
/// told their place in a clip, a lane or a fire, and rows that lie beside the
/// clip's (another input's, a token's), are as a place is: a piece of the
/// clip would need theirs cut with it.
fn given(def: &Def, clip: usize) -> Held {
    let Def::Input(input) = def else {
        return Held::Nothing;
    };
    match input {
        RuntimeInput::Guest { id, axis, .. } => match axis {
            InputAxis::Voxel if *id as usize == clip => Held::Clip([START; 3]),
            InputAxis::Voxel | InputAxis::Row => Held::Place,
            InputAxis::Lane => Held::Nothing,
        },
        // (a lane's own)
        RuntimeInput::Mask | RuntimeInput::AdapterRoutes => Held::Nothing,
        RuntimeInput::Tokens
        | RuntimeInput::Patches
        | RuntimeInput::PatchRoutes
        | RuntimeInput::ImageMarks
        | RuntimeInput::Positions
        | RuntimeInput::MropePositions
        | RuntimeInput::Geometry { .. }
        | RuntimeInput::ReadoutRows
        | RuntimeInput::PatchSegments
        | RuntimeInput::PictureEnds
        | RuntimeInput::PatchPositions
        | RuntimeInput::ImageGrids
        | RuntimeInput::PatchPlaces
        | RuntimeInput::RunSegments
        | RuntimeInput::RowPermutation { .. }
        | RuntimeInput::Grid
        | RuntimeInput::TokenGrid { .. } => Held::Place,
    }
}

/// Whether `op` keeps in its cache the cells just before the ones it is on,
/// which is what an axis [`Along::Carried`] says of it.
fn carries(op: &Operation) -> bool {
    matches!(
        op,
        Operation::Conv(Conv::Conv3d { .. } | Conv::CacheStore { .. }) | Operation::Ssm(_)
    )
}

/// Whether `op` reads of its operand only how many rows it has: a piece of a
/// clip gets the same numbers, as many as its own rows.
fn counts(op: &Operation) -> bool {
    matches!(
        op,
        Operation::Elemwise(Elemwise::Fill { .. } | Elemwise::Iota { .. })
    )
}

fn held(trace: &Trace, held_by: &[Held], v: ValueId, by: &'static str) -> Held {
    match &trace.values[v.0 as usize].def {
        Def::Merge(arms) => arms.iter().fold(Held::Nothing, |so_far, (arm, _)| {
            so_far.join(held(trace, held_by, *arm, by), by)
        }),
        _ => held_by[v.0 as usize],
    }
}

type Span = [(i64, i64); 3];

fn need(trace: &Trace, spans: &mut [Option<Span>], v: ValueId, span: Span) {
    if let Def::Merge(arms) = &trace.values[v.0 as usize].def {
        for (arm, _) in arms {
            need(trace, spans, *arm, span);
        }
        return;
    }
    let slot = &mut spans[v.0 as usize];
    *slot = Some(slot.map_or(span, |had| {
        std::array::from_fn(|at| (had[at].0.min(span[at].0), had[at].1.max(span[at].1)))
    }));
}

/// The cells `along` reads for the output cells `from..to`.
fn before(along: Along, (from, to): (i64, i64)) -> (i64, i64) {
    match along {
        Along::Around {
            behind,
            ahead,
            stride,
        } => {
            let stride = i64::from(stride);
            (
                from * stride - i64::from(behind),
                (to - 1) * stride + i64::from(ahead) + 1,
            )
        }
        Along::Under { factor, skip } => {
            let (factor, skip) = (i64::from(factor), i64::from(skip));
            (
                (from + skip).div_euclid(factor),
                (to - 1 + skip).div_euclid(factor) + 1,
            )
        }
        Along::Carried { stride } | Along::Blocks { stride } => {
            (from * i64::from(stride), to * i64::from(stride))
        }
        Along::All => (from, to),
    }
}

/// What each output of `trace` reads of each voxel input that reaches it in
/// one fire. An output not named here may depend on the clip all the same: by
/// a state an earlier fire left, or by what another stage of the model sent.
#[must_use]
pub fn reaches(trace: &Trace) -> Vec<Reach> {
    let reads: Vec<Vec<(ValueId, Reads)>> = trace.nodes.iter().map(|n| n.op.reads()).collect();
    let mut made: Vec<Vec<ValueId>> = vec![Vec::new(); trace.nodes.len()];
    let mut clips: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (at, value) in trace.values.iter().enumerate() {
        match &value.def {
            Def::Op(node) => made[*node as usize].push(ValueId(at as u32)),
            Def::Input(RuntimeInput::Guest {
                id,
                axis: InputAxis::Voxel,
                ..
            }) => clips.entry(*id as usize).or_default().push(at),
            _ => {}
        }
    }
    let mut found = Vec::new();
    for (&input, starts) in &clips {
        let mut state: Vec<Held> = (trace.values.iter())
            .map(|value| given(&value.def, input))
            .collect();
        // What each cache holds of the clip, as this fire writes it.
        let mut kept = vec![Held::Nothing; trace.caches.len()];
        for (at, node) in trace.nodes.iter().enumerate() {
            let by = node.op.name();
            let mut all = Held::Nothing;
            let mut caches = Vec::new();
            for &(v, reads) in &reads[at] {
                if let Def::Cache(row) = trace.values[v.0 as usize].def {
                    caches.push(row as usize);
                    continue;
                }
                let from = held(trace, &state, v, by);
                let from = match (from, reads.along()) {
                    (Held::Clip(tracks), Some(axes)) => {
                        Held::Clip(std::array::from_fn(|at| tracks[at].read(axes[at], by)))
                    }
                    // (said to hold no rows, and holds the clip's)
                    (from @ Held::Clip(_), None) if !counts(&node.op) => from.whole(by),
                    (_, None) => continue,
                    (from, Some(_)) => from,
                };
                all = all.join(from, by);
            }
            for &row in &caches {
                // What an op carries of the clip it is on is the past of its
                // own cells; read any other way, a cache is read whole.
                if !(carries(&node.op) && matches!(all, Held::Clip(_))) {
                    all = all.join(kept[row].whole(by), by);
                }
            }
            for &row in &caches {
                kept[row] = kept[row].join(all, by);
            }
            // (what another stage sent may be of the clip)
            if matches!(node.op, Operation::Collective(Collective::Recv { .. })) {
                all = Held::Place;
            }
            for v in &made[at] {
                state[v.0 as usize] = all;
            }
        }
        for (output, out) in trace.outputs.iter().enumerate() {
            let Held::Clip(tracks) = held(trace, &state, out.value, "output") else {
                continue;
            };
            let spans = context(trace, &reads, &made, out.value, &tracks);
            let axes = std::array::from_fn(|at| {
                let track = tracks[at];
                if let Some(by) = track.whole {
                    return Axis::Whole { by };
                }
                if track.carried {
                    return match track.bare {
                        Some(by) => Axis::Whole { by },
                        None => Axis::Carried { step: track.step },
                    };
                }
                // (passes of whole steps hold whole blocks; a piece of a clip
                // of any length need not)
                if let Some(by) = track.blocks {
                    return Axis::Whole { by };
                }
                let own = own(track);
                let (mut from, mut to) = own;
                for (v, span) in spans.iter().enumerate() {
                    let (Some(span), Held::Clip(tracks)) = (span, &state[v]) else {
                        continue;
                    };
                    // A piece holds a value's cells from its own first on:
                    // it begins no later than the first one read stands.
                    let (num, den) = tracks[at].cells;
                    let first = (span[at].0 * num.cast_signed()).div_euclid(den.cast_signed());
                    from = from.min(first);
                    if starts.contains(&v) {
                        to = to.max(span[at].1);
                    }
                }
                Axis::Finite {
                    behind: (own.0 - from).unsigned_abs(),
                    ahead: (to - own.1).unsigned_abs(),
                    step: track.step,
                }
            });
            found.push(Reach {
                input,
                output,
                axes,
                scale: tracks.map(|t| (t.cells.1, t.cells.0)),
            });
        }
    }
    found
}

/// A step of the input far from either end of its axis.
fn own(track: Track) -> (i64, i64) {
    let step = track.step.cast_signed();
    (step << 20, (step << 20) + step)
}

/// The cells of each value that one step's share of `out` is made of.
fn context(
    trace: &Trace,
    reads: &[Vec<(ValueId, Reads)>],
    made: &[Vec<ValueId>],
    out: ValueId,
    tracks: &[Track; 3],
) -> Vec<Option<Span>> {
    let mut spans: Vec<Option<Span>> = vec![None; trace.values.len()];
    let share = tracks.map(|track| {
        let (num, den) = (track.cells.0.cast_signed(), track.cells.1.cast_signed());
        let (from, to) = own(track);
        (from / num * den, to / num * den)
    });
    need(trace, &mut spans, out, share);
    for at in (0..trace.nodes.len()).rev() {
        let wanted = made[at]
            .iter()
            .filter_map(|v| spans[v.0 as usize])
            .reduce(|a, b| std::array::from_fn(|x| (a[x].0.min(b[x].0), a[x].1.max(b[x].1))));
        let Some(wanted) = wanted else { continue };
        for &(v, reads) in &reads[at] {
            if let Some(axes) = reads.along() {
                let span = std::array::from_fn(|x| before(axes[x], wanted[x]));
                need(trace, &mut spans, v, span);
            }
        }
    }
    spans
}

/// One axis of a clip cut in `pieces`: what each reads and keeps of the input.
#[derive(Clone)]
struct Cut {
    parts: Vec<((u64, u64), (u64, u64))>,
    widest: u64,
    read: u64,
}

impl Axis {
    fn cut(self, extent: u64, pieces: u64) -> Option<Cut> {
        let whole = Cut {
            parts: vec![((0, extent), (0, extent))],
            widest: extent,
            read: extent,
        };
        if pieces <= 1 {
            return Some(whole);
        }
        let Axis::Finite {
            behind,
            ahead,
            step,
        } = self
        else {
            return None;
        };
        let steps = extent.div_ceil(step);
        if pieces > steps {
            return None;
        }
        let parts: Vec<_> = (0..pieces)
            .map(|at| {
                let from = at * steps / pieces * step;
                let to = ((at + 1) * steps / pieces * step).min(extent);
                let first = from.saturating_sub(behind) / step * step;
                ((first, (to + ahead).min(extent)), (from, to))
            })
            .collect();
        let lengths = || parts.iter().map(|((first, last), _)| last - first);
        Some(Cut {
            widest: lengths().max()?,
            read: lengths().sum(),
            parts,
        })
    }
}

impl Reach {
    /// The pieces of a clip of `extent`, each of at most `most` cells, that
    /// make its output of `out` cells between them and read the fewest cells
    /// doing so; `None` where the axes that can be cut don't bring it under.
    /// An axis a state carries is the caller's to pass in order.
    #[must_use]
    pub fn pieces(&self, extent: [u32; 3], out: [u32; 3], most: u64) -> Option<Vec<Piece>> {
        let cuts =
            |axis: usize| (1..).map_while(move |n| self.axes[axis].cut(extent[axis].into(), n));
        let (heights, widths): (Vec<Cut>, Vec<Cut>) = (cuts(1).collect(), cuts(2).collect());
        let mut best: Option<(u64, [Cut; 3])> = None;
        for t in cuts(0) {
            for h in &heights {
                let fits = |w: &&Cut| t.widest * h.widest * w.widest <= most;
                let Some(w) = widths.iter().find(fits) else {
                    continue;
                };
                let read = t.read * h.read * w.read;
                if best.as_ref().is_none_or(|(least, _)| read < *least) {
                    best = Some((read, [&t, h, w].map(Cut::clone)));
                }
            }
        }
        let (_, [t, h, w]) = best?;
        let mut pieces = Vec::new();
        for t in &t.parts {
            for h in &h.parts {
                for w in &w.parts {
                    pieces.push(self.piece([*t, *h, *w], extent, out));
                }
            }
        }
        Some(pieces)
    }

    fn piece(
        &self,
        parts: [((u64, u64), (u64, u64)); 3],
        extent: [u32; 3],
        out: [u32; 3],
    ) -> Piece {
        let cells = |n: u64| u32::try_from(n).expect("a cell of a clip the caller counted in u32");
        let mut piece = Piece {
            read: Cells {
                start: [0; 3],
                extent: [0; 3],
            },
            kept: Cells {
                start: [0; 3],
                extent: [0; 3],
            },
            at: [0; 3],
        };
        for axis in 0..3 {
            let ((first, last), (from, to)) = parts[axis];
            let (num, den) = self.scale[axis];
            // An axis read whole has no share of the output to speak of.
            let made = |n: u64| {
                if n == 0 {
                    0
                } else if n == u64::from(extent[axis]) {
                    u64::from(out[axis])
                } else {
                    n / den * num
                }
            };
            piece.read.start[axis] = cells(first);
            piece.read.extent[axis] = cells(last - first);
            piece.at[axis] = cells(made(from));
            piece.kept.start[axis] = cells(made(from) - made(first));
            piece.kept.extent[axis] = cells(made(to) - made(from));
        }
        piece
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Build, act};
    use poem_ir::ops::{Conv, GridRule};
    use poem_ir::{BinaryOp, Dtype, Guard, Operation, PadMode};

    /// Cells of a clip, (t, h, w) row-major.
    type Clip = ([u32; 3], Vec<i64>);

    fn cells([t, h, w]: [u32; 3]) -> impl Iterator<Item = [u32; 3]> {
        (0..t).flat_map(move |t| (0..h).flat_map(move |h| (0..w).map(move |w| [t, h, w])))
    }

    fn at(([_, h, w], x): &Clip, [i, j, k]: [u32; 3]) -> i64 {
        x[((i * h + j) * w + k) as usize]
    }

    struct Net {
        build: Build,
        rules: BTreeMap<u32, GridRule>,
    }

    impl Net {
        fn new() -> (Net, ValueId) {
            let mut build = Build::new();
            build.input(1);
            let clip = RuntimeInput::Guest {
                id: 0,
                axis: InputAxis::Voxel,
                width: 1,
                dtype: Dtype::Bf16,
            };
            let x = build.value(Def::Input(clip), act(1));
            let rules = BTreeMap::new();
            (Net { build, rules }, x)
        }

        fn push(&mut self, op: impl FnOnce(ValueId, ValueId) -> Operation) -> ValueId {
            let node = self.build.trace.nodes.len() as u32;
            let grid = self.build.value(Def::Input(RuntimeInput::Grid), act(4));
            let y = self.build.value(Def::Op(node), act(1));
            self.build.push(op(grid, y), Guard::Always);
            y
        }

        fn conv(
            &mut self,
            x: ValueId,
            [k, stride, pad, back, dilation]: [u32; 5],
            mode: PadMode,
        ) -> ValueId {
            let y = self.push(|grid, y| {
                Operation::Conv(Conv::Conv3d {
                    x,
                    grid,
                    w: grid,
                    bias: None,
                    k: [k, 3, 1],
                    stride: [stride, 1, 1],
                    pad: [pad, 1, 0],
                    pad_back: [back, 1, 0],
                    causal_t: false,
                    pad_mode: [mode, PadMode::Zero, PadMode::Zero],
                    dilation: [dilation, 1, 1],
                    depthwise: false,
                    cache: None,
                    y_grid: grid,
                    y,
                })
            });
            let rule = GridRule::Conv {
                k: [(k - 1) * dilation + 1, 3, 1],
                stride: [stride, 1, 1],
                pad: [pad, 1, 0],
                pad_back: [back, 1, 0],
                causal_t: false,
            };
            self.rules.insert(y.0, rule);
            y
        }

        fn up(&mut self, x: ValueId, factor: [u32; 3], keep_first_frame: bool) -> ValueId {
            let y = self.push(|grid, y| {
                Operation::Conv(Conv::Upsample {
                    x,
                    grid,
                    factor,
                    keep_first_frame,
                    y_grid: grid,
                    y,
                })
            });
            let rule = GridRule::Upsample {
                factor,
                keep_first_frame,
            };
            self.rules.insert(y.0, rule);
            y
        }

        fn add(&mut self, x: ValueId, y: ValueId) -> ValueId {
            let op = BinaryOp::Add;
            self.push(|_, z| Elemwise::Binary { x, y, op, z }.into())
        }

        fn reach(&mut self, out: ValueId) -> Reach {
            self.build.trace.outputs = vec![poem_ir::Output {
                name: "out".into(),
                value: out,
                grid: None,
                planes: Vec::new(),
            }];
            let [reach] = reaches(&self.build.trace)
                .try_into()
                .expect("one input, one output");
            reach
        }

        /// What `v` is of the input `clip`, in whole numbers.
        fn run(&self, v: ValueId, clip: &Clip) -> Clip {
            let Def::Op(node) = self.build.trace.values[v.0 as usize].def else {
                return clip.clone();
            };
            match &self.build.trace.nodes[node as usize].op {
                Operation::Elemwise(Elemwise::Binary { x, y, .. }) => {
                    let (x, y) = (self.run(*x, clip), self.run(*y, clip));
                    assert_eq!(x.0, y.0);
                    let sum =
                        x.1.iter()
                            .zip(&y.1)
                            .map(|(a, b)| a.wrapping_mul(5).wrapping_add(*b));
                    (x.0, sum.collect())
                }
                Operation::Conv(Conv::Conv3d {
                    x,
                    k,
                    stride,
                    pad,
                    pad_mode,
                    dilation,
                    ..
                }) => {
                    let x = self.run(*x, clip);
                    let extent = self.rules[&v.0].out_extent(x.0).expect("a box");
                    let one = |to: [u32; 3]| {
                        cells(*k).fold(1i64, |sum, tap| {
                            let from: [Option<usize>; 3] = std::array::from_fn(|a| {
                                let i = to[a] * stride[a] + tap[a] * dilation[a];
                                pad_mode[a].read(i64::from(i) - i64::from(pad[a]), x.0[a] as usize)
                            });
                            let [Some(t), Some(h), Some(w)] = from else {
                                return sum;
                            };
                            let weight = i64::from(tap[0] * 7 + tap[1] * 3 + 11);
                            let value = at(&x, [t as u32, h as u32, w as u32]);
                            sum.wrapping_add(value.wrapping_mul(weight))
                        })
                    };
                    (extent, cells(extent).map(one).collect())
                }
                Operation::Conv(Conv::Upsample {
                    x,
                    factor,
                    keep_first_frame,
                    ..
                }) => {
                    let x = self.run(*x, clip);
                    let extent = self.rules[&v.0].out_extent(x.0).expect("a box");
                    let one = |[t, h, w]: [u32; 3]| {
                        let t = if *keep_first_frame {
                            t.div_ceil(factor[0])
                        } else {
                            t / factor[0]
                        };
                        at(&x, [t, h / factor[1], w / factor[2]])
                    };
                    (extent, cells(extent).map(one).collect())
                }
                op => panic!("{op:?}"),
            }
        }

        /// Asserts that `clip` cut to pieces of `most` cells makes what it
        /// makes whole, and gives the number of pieces.
        fn cut_alike(&mut self, out: ValueId, extent: [u32; 3], most: u64) -> usize {
            let reach = self.reach(out);
            let clip: Clip = (
                extent,
                (0..)
                    .zip(cells(extent))
                    .map(|(n, _)| (n * 7919 + 13) % 1009)
                    .collect(),
            );
            let whole = self.run(out, &clip);
            let pieces = reach.pieces(extent, whole.0, most).expect("a cut");
            let mut made = vec![None; whole.1.len()];
            for piece in &pieces {
                assert!(piece.read.rows() <= most);
                let shift = |a: [u32; 3], b: [u32; 3]| std::array::from_fn(|x| a[x] + b[x]);
                let read = cells(piece.read.extent).map(|c| at(&clip, shift(c, piece.read.start)));
                let part = self.run(out, &(piece.read.extent, read.collect()));
                for cell in cells(piece.kept.extent) {
                    let [t, h, w] = shift(cell, piece.at);
                    let to = ((t * whole.0[1] + h) * whole.0[2] + w) as usize;
                    let had = made[to].replace(at(&part, shift(cell, piece.kept.start)));
                    assert_eq!(had, None, "two pieces make one cell");
                }
            }
            let made: Vec<i64> = made
                .into_iter()
                .map(|x| x.expect("every cell is made"))
                .collect();
            assert_eq!(made, whole.1);
            pieces.len()
        }
    }

    #[test]
    fn a_clip_cut_where_its_reach_allows_makes_what_it_makes_whole() {
        for mode in [PadMode::Zero, PadMode::Replicate, PadMode::Reflect] {
            // Down by 2 and by 3, a dilated residual, up again with the first
            // frame kept.
            let (mut net, x) = Net::new();
            let a = net.conv(x, [3, 2, 1, 0, 1], mode);
            let b = net.conv(a, [3, 1, 2, 2, 2], mode);
            let c = net.add(a, b);
            let d = net.conv(c, [5, 3, 2, 2, 1], mode);
            let e = net.up(d, [2, 2, 1], true);
            let out = net.conv(e, [3, 1, 2, 0, 1], mode);
            assert_eq!(net.reach(out).scale, [(1, 3), (2, 1), (1, 1)]);
            assert_eq!(
                net.reach(out).axes[2],
                Axis::Finite {
                    behind: 0,
                    ahead: 0,
                    step: 1
                }
            );
            for frames in [121, 126, 131] {
                assert!(net.cut_alike(out, [frames, 9, 2], 900) > 2);
            }
        }
    }

    #[test]
    fn an_axis_read_whole_or_from_a_state_is_not_cut() {
        let (mut net, x) = Net::new();
        let normed = net.push(|grid, y| {
            Operation::Conv(Conv::GroupNorm {
                x,
                grid,
                groups: 1,
                weight: grid,
                bias: grid,
                eps: 1e-6,
                silu: false,
                y,
            })
        });
        let reach = net.reach(normed);
        assert_eq!(
            reach.axes,
            [Axis::Whole {
                by: "conv.group_norm"
            }; 3]
        );
        assert_eq!(reach.pieces([4, 4, 4], [4, 4, 4], 63), None);
        assert_eq!(
            reach.pieces([4, 4, 4], [4, 4, 4], 64).map(|p| p.len()),
            Some(1)
        );

        let (mut net, x) = Net::new();
        let y = net.conv(x, [3, 2, 2, 0, 1], PadMode::Zero);
        let cache = net.build.cache();
        let Operation::Conv(Conv::Conv3d { cache: held, .. }) = &mut net.build.trace.nodes[0].op
        else {
            unreachable!()
        };
        *held = Some(cache);
        assert_eq!(net.reach(y).axes[0], Axis::Carried { step: 2 });
        // Blocks counted from the clip's end are whole ones in each of its
        // passes, and need not be in a piece of any length.
        let halved = |net: &mut Net, x| {
            net.push(|grid, y| {
                Operation::Conv(Conv::AvgDown {
                    x,
                    grid,
                    factor: [2, 1, 1],
                    group: 1,
                    y_grid: grid,
                    y,
                })
            })
        };
        let out = halved(&mut net, y);
        assert_eq!(net.reach(out).axes[0], Axis::Carried { step: 4 });
        let (mut net, x) = Net::new();
        let out = halved(&mut net, x);
        let by = "conv.avg_down";
        assert_eq!(net.reach(out).axes[0], Axis::Whole { by });
    }

    /// What is not of the clip's own cells, or can't be told to be, is read
    /// whole.
    #[test]
    fn what_lies_beside_a_clip_is_not_cut_with_it() {
        // Rows added to its cells, and what another stage sent.
        let row = RuntimeInput::Guest {
            id: 1,
            axis: InputAxis::Row,
            width: 1,
            dtype: Dtype::Bf16,
        };
        for beside in [
            row,
            RuntimeInput::Tokens,
            RuntimeInput::ImageMarks,
            RuntimeInput::PatchRoutes,
            RuntimeInput::Positions,
        ] {
            let (mut net, x) = Net::new();
            let beside = net.build.value(Def::Input(beside), act(1));
            let out = net.add(x, beside);
            let by = "elemwise.binary";
            assert_eq!(net.reach(out).axes, [Axis::Whole { by }; 3]);
        }
        let (mut net, x) = Net::new();
        let sent = net.push(|_, y| {
            Operation::Collective(Collective::Recv {
                comm: Default::default(),
                src_stage: 0,
                tag: 0,
                y,
            })
        });
        let out = net.add(x, sent);
        let by = "elemwise.binary";
        assert_eq!(net.reach(out).axes, [Axis::Whole { by }; 3]);
        // An operand said to hold no rows that holds the clip's.
        let (mut net, x) = Net::new();
        let out = net.conv(x, [1, 1, 0, 0, 1], PadMode::Zero);
        let Operation::Conv(Conv::Conv3d { w, .. }) = &mut net.build.trace.nodes[0].op else {
            unreachable!()
        };
        *w = x;
        let by = "conv.conv3d";
        assert_eq!(net.reach(out).axes, [Axis::Whole { by }; 3]);
        // One number a row, of which its cells tell only how many.
        let (mut net, x) = Net::new();
        let filled = net.push(|_, y| {
            let (like, width, value) = (x, 1, 2.0);
            let fill = Elemwise::Fill {
                like,
                width,
                value,
                y,
            };
            fill.into()
        });
        let out = net.add(x, filled);
        let own = Axis::Finite {
            behind: 0,
            ahead: 0,
            step: 1,
        };
        assert_eq!(net.reach(out).axes, [own; 3]);
        // Its rows appended to a cache that others' queries read.
        let (mut net, x) = Net::new();
        net.build.append(x, Guard::Always);
        let at = net.build.input(1);
        let q = net.build.value(Def::Input(RuntimeInput::Tokens), act(4));
        let plan = net.build.prepare_over(at, Guard::Always);
        let out = net.build.decode(q, plan, Guard::Always);
        // (each written where its page says, already a place of its own)
        let by = "attn.kv_append";
        assert_eq!(net.reach(out).axes, [Axis::Whole { by }; 3]);
    }
}
