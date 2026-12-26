//! How far an output reads along each axis of a clip, and the pieces the clip
//! is cut into where that shows a cut changes nothing.

use serde::{Deserialize, Serialize};

use crate::GridRule;

/// How far one output reads along one axis of one input's clip.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis {
    /// The cells `s..e` of the input make their share of the output out of
    /// `s - behind .. e + ahead`, for `s` and `e` whole multiples of `step`.
    Finite { behind: u64, ahead: u64, step: u64 },
    /// A state holds what came before: passes of whole `step`s, in order.
    Carried { step: u64 },
    /// Any cell of the axis; `by` is the first op that does.
    Whole { by: String },
}

/// What output `output` of a trace reads of the voxel input `input`, both by
/// their place in the trace's lists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reach {
    pub input: u32,
    pub output: u32,
    /// Along time, height and width.
    pub axes: [Axis; 3],
    /// The output's cells to the input's along each axis, `(out, in)` in
    /// lowest terms.
    pub scale: [(u64, u64); 3],
    /// What makes the output's grid of the clip's, in order.
    pub rules: Vec<GridRule>,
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

/// One axis of a clip cut in `pieces`: what each reads and keeps of the input.
#[derive(Clone)]
struct Cut {
    parts: Vec<((u64, u64), (u64, u64))>,
    widest: u64,
    read: u64,
}

/// The counts of pieces worth trying of at most `most`: each of the first,
/// then each a quarter more than the one before, and `most` itself.
fn counts(most: u64) -> impl Iterator<Item = u64> {
    std::iter::successors(Some(1), move |&n: &u64| {
        (n < most).then(|| (n + (n / 4).max(1)).min(most))
    })
}

impl Axis {
    /// The pieces `extent` cells can be cut in at most.
    fn steps(&self, extent: u64) -> u64 {
        match *self {
            Axis::Finite { step, .. } => extent.div_ceil(step).max(1),
            Axis::Carried { .. } | Axis::Whole { .. } => 1,
        }
    }

    /// The cells `from..extent` of the axis made in `pieces`.
    fn cut(&self, from: u64, extent: u64, pieces: u64) -> Option<Cut> {
        let Axis::Finite {
            behind,
            ahead,
            step,
        } = *self
        else {
            return (pieces == 1).then(|| Cut {
                parts: vec![((0, extent), (from, extent))],
                widest: extent,
                read: extent,
            });
        };
        let (from, steps) = (from / step, extent.div_ceil(step));
        if pieces > (steps - from).max(1) {
            return None;
        }
        let edge = |at: u64| ((from + at * (steps - from) / pieces) * step).min(extent);
        let parts: Vec<_> = (0..pieces)
            .map(|at| {
                let (from, to) = (edge(at), edge(at + 1));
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

    /// The fewest pieces of at most `most` cells that make `from..extent`.
    fn fewest(&self, from: u64, extent: u64, most: u64) -> Option<Cut> {
        // (one piece and two read past themselves on one side alone)
        let few = [1, 2].map(|pieces| self.cut(from, extent, pieces));
        if let Some(cut) = few.into_iter().flatten().find(|cut| cut.widest <= most) {
            return Some(cut);
        }
        let Axis::Finite {
            behind,
            ahead,
            step,
        } = *self
        else {
            return None;
        };
        let own = most.checked_sub(behind.next_multiple_of(step) + ahead)? / step;
        let steps = extent.div_ceil(step) - from / step;
        (own > 0)
            .then(|| self.cut(from, extent, steps.div_ceil(own)))
            .flatten()
    }
}

impl Reach {
    /// The output's extent of a clip of `extent`; `None` where a rule reads
    /// no such box.
    #[must_use]
    pub fn out(&self, extent: [u32; 3]) -> Option<[u32; 3]> {
        (self.rules.iter()).try_fold(extent, |extent, rule| rule.out_extent(extent))
    }

    /// How many of the frames a clip of `extent` makes stay as they are where
    /// it goes on: those that read no cell past its end.
    #[must_use]
    pub fn settled(&self, extent: [u32; 3]) -> Option<u32> {
        let out = self.out(extent)?[0];
        let (num, den) = self.scale[0];
        let (ahead, step) = match self.axes[0] {
            Axis::Finite { ahead, step, .. } => (ahead, step),
            Axis::Carried { step } => (0, step),
            Axis::Whole { .. } => return Some(0),
        };
        let steps = u64::from(extent[0]).saturating_sub(ahead) / step;
        u32::try_from((steps * step / den * num).min(out.into())).ok()
    }

    /// The pieces of a clip of `extent`, each of at most `most` cells, that
    /// make between them its output's frames from `made` on, and read few
    /// cells more than once: one, where that is no larger. `Err` says what
    /// keeps it from being cut so.
    pub fn pieces(&self, extent: [u32; 3], made: u32, most: u64) -> Result<Vec<Piece>, String> {
        let out =
            (self.out(extent)).ok_or_else(|| format!("it reads no clip of {extent:?} cells"))?;
        if made >= out[0] {
            return Ok(Vec::new());
        }
        // The cells before the step that makes frame `made` made others.
        let (num, den) = self.scale[0];
        let from = u64::from(made) / num * den;
        let cuts = |axis: usize| {
            let steps = self.axes[axis].steps(extent[axis].into());
            let cut = move |n| self.axes[axis].cut(0, extent[axis].into(), n);
            counts(steps).filter_map(cut).collect::<Vec<Cut>>()
        };
        let (heights, widths) = (cuts(1), cuts(2));
        let mut best: Option<(u64, [Cut; 3])> = None;
        for h in &heights {
            for w in &widths {
                let most = most / (h.widest * w.widest).max(1);
                let Some(t) = self.axes[0].fewest(from, extent[0].into(), most) else {
                    continue;
                };
                let read = t.read * h.read * w.read;
                if best.as_ref().is_none_or(|(least, _)| read < *least) {
                    best = Some((read, [&t, h, w].map(Cut::clone)));
                }
            }
        }
        let Some((_, [t, h, w])) = best else {
            return Err(self.uncut(extent));
        };
        let mut pieces = Vec::new();
        for t in &t.parts {
            for h in &h.parts {
                for w in &w.parts {
                    // (cells at the end can be too few to make one more)
                    let piece = self.piece([*t, *h, *w], extent, out, made);
                    pieces.extend((piece.kept.rows() > 0).then_some(piece));
                }
            }
        }
        // (a rule can refuse a piece's box where it reads the clip's)
        let made = |piece: &Piece| {
            self.out(piece.read.extent).is_some_and(|made| {
                (0..3).all(|a| piece.kept.start[a] + piece.kept.extent[a] <= made[a])
            })
        };
        match pieces.iter().find(|piece| !made(piece)) {
            None => Ok(pieces),
            Some(piece) => Err(format!(
                "a piece of {:?} cells makes less than its share",
                piece.read.extent
            )),
        }
    }

    /// Why no cut brings a clip of `extent` under a fire.
    fn uncut(&self, extent: [u32; 3]) -> String {
        const AXES: [&str; 3] = ["time", "height", "width"];
        let said = (0..3)
            .filter(|&a| extent[a] > 1)
            .map(|a| match &self.axes[a] {
                Axis::Whole { by } => format!("`{by}` reads all of its {}", AXES[a]),
                Axis::Carried { .. } => format!("a state carries its {}", AXES[a]),
                Axis::Finite { behind, ahead, .. } => format!(
                    "a piece reads {behind} cells behind and {ahead} ahead along its {}",
                    AXES[a]
                ),
            });
        said.collect::<Vec<_>>().join(", ")
    }

    fn piece(
        &self,
        parts: [((u64, u64), (u64, u64)); 3],
        extent: [u32; 3],
        out: [u32; 3],
        made: u32,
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
            // An axis read whole has no share of the output to speak of, and
            // the last cells may make none of their own.
            let share = |n: u64| {
                if n == 0 {
                    0
                } else if n == u64::from(extent[axis]) {
                    u64::from(out[axis])
                } else {
                    (n / den * num).min(out[axis].into())
                }
            };
            // (of a step begun before, what was made is left out)
            let had = if axis == 0 { made.into() } else { 0 };
            let (from, to) = (share(from).max(had), share(to).max(had));
            piece.read.start[axis] = cells(first);
            piece.read.extent[axis] = cells(last - first);
            piece.at[axis] = cells(from);
            piece.kept.start[axis] = cells(from - share(first));
            piece.kept.extent[axis] = cells(to - from);
        }
        piece
    }
}
