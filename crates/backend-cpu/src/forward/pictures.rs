//! A fire's pictures on the host: what a step states of them as the inputs a tower reads, and the
//! ops that take patch rows to the token rows they land on.
//!
//! Patch rows lie lane by lane, a lane's pictures in turn, each picture's patches in the order
//! its step lays them. A fold makes a row of a run of them, so a folded value's rows are still
//! each lane's own ([`super::stream`] keeps how many).

use std::sync::Arc;

use engine::fire::{StepMedia, run_segments};
use poem_ir::{Gather, MropeForm, Operands, PixelOrder, RuntimeInput, Turn, ValueId, Yarn};

use super::{Held, Run};

/// The pictures of a fire, laid lane by lane.
pub(super) struct Pictures {
    /// Each lane's patch rows, none for a lane without a picture.
    pub patches: Vec<usize>,
    /// Each picture's patches, and the run of its lane it is a still of.
    rows: Vec<u32>,
    runs: Vec<Option<(u32, u32)>>,
    payload: Vec<f32>,
    places: Vec<i32>,
    grids: Vec<i32>,
    routes: Vec<i32>,
    mosaic: Vec<i32>,
    turns: Vec<i32>,
    marks: Vec<i32>,
    ends: Vec<i32>,
}

impl Pictures {
    /// `media` over the lanes whose token rows are `rows` each, at
    /// `positions`, in their caches at `slots`.
    pub(super) fn of(
        media: &[StepMedia],
        rows: &[usize],
        positions: &[i32],
        slots: &[i32],
    ) -> Result<Pictures, String> {
        let mut all = Pictures {
            patches: vec![0; rows.len()],
            rows: vec![],
            runs: vec![],
            payload: vec![],
            places: vec![],
            grids: vec![],
            routes: vec![],
            mosaic: vec![],
            turns: positions.iter().flat_map(|&p| [p; 3]).collect(),
            marks: vec![0; positions.len()],
            ends: slots.to_vec(),
        };
        if let Some(of) = media.iter().find(|m| m.lane as usize >= rows.len()) {
            return Err(format!("a picture of lane {} of {}", of.lane, rows.len()));
        }
        let mut first = 0;
        for (l, &n) in rows.iter().enumerate() {
            let mut of = media.iter().filter(|m| m.lane as usize == l);
            if let Some(m) = of.next() {
                if of.next().is_some() {
                    return Err(format!("lane {l}'s pictures are stated twice"));
                }
                m.validate(n as u32).map_err(|why| format!("{why:?}"))?;
                let patches = m.payload_rows() as usize;
                all.patches[l] = patches;
                all.rows.extend(&m.rows);
                all.runs
                    .extend(m.runs.iter().map(|&run| Some((l as u32, run))));
                all.payload.extend(m.patches.iter().map(|&v| f32::from(v)));
                all.places.extend(&m.positions);
                all.grids.extend(&m.grids);
                // (a step states its lane's rows; the fire's are what a tower lands on)
                let lands = |r: &i32| if *r < 0 { -1 } else { r + first as i32 };
                all.routes.extend(m.routes.iter().map(lands));
                if m.places.is_empty() {
                    all.mosaic.extend(std::iter::repeat_n(-1, 4 * patches));
                } else {
                    all.mosaic.extend(&m.places);
                }
                if !m.token_positions.is_empty() {
                    all.turns[3 * first..][..3 * n].copy_from_slice(&m.token_positions);
                }
                if !m.marks.is_empty() {
                    all.marks[first..][..n].copy_from_slice(&m.marks);
                }
                for &[row, last] in &m.ends {
                    all.ends[first + row as usize] += last - row;
                }
            }
            first += n;
        }
        Ok(all)
    }

    /// What the fire holds of `input`, where it is one of a picture's.
    pub(super) fn held(&self, input: &RuntimeInput) -> Option<Held> {
        let ints = |width: usize, v: Vec<i32>| {
            Some(Held::Ints {
                rows: v.len() / width,
                width,
                v,
            })
        };
        let patches: usize = self.patches.iter().sum();
        match input {
            RuntimeInput::MropePositions => ints(3, self.turns.clone()),
            RuntimeInput::ImageMarks => ints(1, self.marks.clone()),
            RuntimeInput::PictureEnds => ints(1, self.ends.clone()),
            _ if patches == 0 => None,
            RuntimeInput::Patches => Some(Held::Floats {
                rows: patches,
                width: self.payload.len() / patches,
                v: Arc::new(self.payload.clone()),
            }),
            RuntimeInput::PatchPositions => ints(3, self.places.clone()),
            RuntimeInput::ImageGrids => ints(3, self.grids.clone()),
            RuntimeInput::PatchRoutes => ints(1, self.routes.clone()),
            RuntimeInput::PatchPlaces => ints(4, self.mosaic.clone()),
            RuntimeInput::PatchSegments => {
                let mut bounds = vec![0];
                for &rows in &self.rows {
                    bounds.push(bounds[bounds.len() - 1] + rows as i32);
                }
                ints(1, bounds)
            }
            RuntimeInput::RunSegments => ints(1, run_segments(&self.rows, &self.runs)),
            _ => None,
        }
    }
}

/// `bounds` over patch rows, of which only those of the lanes `live` are left: a segment of
/// another lane's an empty one.
pub(super) fn bounds_of(bounds: &[i32], patches: &[usize], live: &[bool]) -> Vec<i32> {
    let mut left = vec![0];
    for (&n, &live) in patches.iter().zip(live) {
        for _ in 0..n {
            left.push(left[left.len() - 1] + i32::from(live));
        }
    }
    let last = left.len() - 1;
    (bounds.iter())
        .map(|&b| left[(b.max(0) as usize).min(last)])
        .collect()
}

/// A pair of a head's columns that turn together, `(a, b)`, its frequency, and which of a
/// position's numbers it turns by.
pub(super) struct Pair {
    pub a: usize,
    pub b: usize,
    pub inv: f32,
    pub axis: usize,
}

/// What YaRN multiplies the frequency of pair `i` of `dim` turned dims by: 1 where it turns
/// `beta_fast` times or more over the trained positions, `1 / factor` where `beta_slow` or
/// fewer, a ramp over the pairs between.
fn stretched(yarn: Yarn, i: usize, dim: usize, theta: f32) -> f32 {
    let (low, high) = yarn.ramp(dim as u32, theta);
    let past = ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
    past / yarn.factor + 1.0 - past
}

/// The pairs `turn` turns of a head of `hd`, at `theta`'s frequencies or the ones `stated`.
pub(super) fn pairs(turn: Turn, hd: usize, theta: f32, stated: Option<&[f32]>) -> Vec<Pair> {
    let inv = |i: usize, of: usize| match stated {
        Some(table) => table.get(i).copied().unwrap_or(0.0),
        None => theta.powf(-(i as f32) / of as f32),
    };
    let flat = |pairs: usize, span: usize, interleaved: bool| {
        (0..pairs)
            .map(|i| {
                let (a, b) = if interleaved {
                    (2 * i, 2 * i + 1)
                } else {
                    (i, i + span)
                };
                let inv = inv(i, span);
                Pair { a, b, inv, axis: 0 }
            })
            .collect()
    };
    match turn {
        Turn::Partial { rotary_dim, span } => flat(rotary_dim as usize / 2, span as usize, false),
        Turn::Full { interleaved } => flat(hd / 2, hd / 2, interleaved),
        Turn::Mrope {
            sections,
            form,
            rotary_dim,
        } => {
            let half = rotary_dim as usize / 2;
            let sections = sections.map(|s| s as usize);
            // each section's axis, first pair and pairs
            let runs = || {
                (0..3).map(|axis| (axis, sections[..axis].iter().sum::<usize>(), sections[axis]))
            };
            match form {
                MropeForm::Interleaved => (0..half)
                    .map(|i| Pair {
                        a: i,
                        b: i + half,
                        inv: inv(i, half),
                        axis: if i < 3 * sections[i % 3] { i % 3 } else { 0 },
                    })
                    .collect(),
                MropeForm::Sections => runs()
                    .flat_map(|(axis, at, n)| (at..at + n).map(move |i| (axis, i)))
                    .map(|(axis, i)| Pair {
                        a: i,
                        b: i + half,
                        inv: inv(i, half),
                        axis,
                    })
                    .collect(),
                MropeForm::Blocked => runs()
                    .flat_map(|(axis, at, n)| (0..n).map(move |j| (axis, at + j, j, n)))
                    .map(|(axis, i, j, n)| Pair {
                        a: i,
                        b: i + half,
                        inv: inv(j, n),
                        axis,
                    })
                    .collect(),
                MropeForm::Split => runs()
                    .flat_map(|(axis, at, n)| (0..n).map(move |j| (axis, 2 * at + j, j, n)))
                    .map(|(axis, a, j, n)| Pair {
                        a,
                        b: a + n,
                        inv: inv(j, n),
                        axis,
                    })
                    .collect(),
            }
        }
        Turn::Last {
            rotary_dim,
            interleaved,
            inverse,
            yarn,
        } => {
            let (dim, first) = (rotary_dim as usize, hd - rotary_dim as usize);
            let mut turned = flat(dim / 2, dim / 2, interleaved);
            for (i, pair) in turned.iter_mut().enumerate() {
                (pair.a, pair.b) = (pair.a + first, pair.b + first);
                if let Some(yarn) = yarn.filter(|_| stated.is_none()) {
                    pair.inv *= stretched(yarn, i, dim, theta);
                }
                if inverse {
                    pair.inv = -pair.inv;
                }
            }
            turned
        }
        Turn::Yarn {
            yarn, interleaved, ..
        } => {
            let mut turned = flat(hd / 2, hd / 2, interleaved);
            if stated.is_none() {
                for (i, pair) in turned.iter_mut().enumerate() {
                    pair.inv *= stretched(yarn, i, hd, theta);
                }
            }
            turned
        }
    }
}

impl Run<'_> {
    /// Patch rows made, folded and landed.
    pub(super) fn pictures(&mut self, op: &Gather) -> Result<(), String> {
        match *op {
            Gather::Pixels {
                x,
                patch,
                mean,
                std,
                order,
                temporal,
                y,
            } => {
                let xs = self.floats(x)?;
                let cells = (patch * patch) as usize;
                if xs.width != 3 * cells {
                    return Err(format!("rows of {} bytes for {patch} pixels", xs.width));
                }
                let of =
                    |row: &[f32], at: usize, c: usize| (row[3 * at + c] / 255.0 - mean[c]) / std[c];
                let mut out = Vec::with_capacity(xs.v.len() * temporal as usize);
                for r in 0..xs.rows {
                    let row = xs.row(r);
                    match order {
                        PixelOrder::Chw => {
                            for c in 0..3 {
                                for _ in 0..temporal {
                                    out.extend((0..cells).map(|at| of(row, at, c)));
                                }
                            }
                        }
                        PixelOrder::Hwc => {
                            for _ in 0..temporal {
                                out.extend((0..3 * cells).map(|k| of(row, k / 3, k % 3)));
                            }
                        }
                    }
                }
                let rows = xs.rows;
                self.put(y, rows, out)
            }
            Gather::MergeRows { x, side, y } | Gather::PoolRows { x, side, y } => {
                let xs = self.floats(x)?;
                let block = (side * side) as usize;
                if block == 0 || !xs.rows.is_multiple_of(block) {
                    return Err(format!("{} rows folded {block} to one", xs.rows));
                }
                let (rows, width) = (xs.rows / block, xs.width);
                let out = if matches!(op, Gather::MergeRows { .. }) {
                    xs.v.to_vec()
                } else {
                    (xs.v.chunks(block * width))
                        .flat_map(|rows| {
                            (0..width).map(move |c| {
                                rows.iter().skip(c).step_by(width).sum::<f32>() / block as f32
                            })
                        })
                        .collect()
                };
                self.put(y, rows, out)
            }
            Gather::ScatterLiveRows {
                src,
                routes,
                y,
                y_out,
            } => self.land(src, routes, y, y_out),
            _ => Err(format!("`{}` has no host forward", Operands::name(op))),
        }
    }

    fn land(
        &mut self,
        src: ValueId,
        routes: ValueId,
        y: ValueId,
        y_out: ValueId,
    ) -> Result<(), String> {
        let (from, to, into) = (self.floats(src)?, self.ints(routes)?, self.floats(y)?);
        if from.width != into.width {
            return Err(format!("rows of {} on rows of {}", from.width, into.width));
        }
        if self.packed[y.0 as usize].is_some() {
            return Err(
                "a picture lands on rows as the fire lays them, and these are packed".into(),
            );
        }
        let spans = |v: ValueId, rows: usize| match &self.spans[v.0 as usize] {
            Some(span) => span.clone(),
            None => vec![rows],
        };
        let (made, routed) = (spans(src, from.rows), spans(routes, to.rows));
        if made.len() != routed.len() || made.iter().zip(&routed).any(|(m, r)| m > r) {
            return Err(format!("rows {made:?} a lane, routed by {routed:?}"));
        }
        let (rows, width) = (into.rows, into.width);
        let mut out = into.v.to_vec();
        let (mut row, mut route) = (0, 0);
        for (&made, &routed) in made.iter().zip(&routed) {
            for i in 0..made {
                let Ok(at) = usize::try_from(to.v[route + i]) else {
                    continue;
                };
                if at >= rows {
                    return Err(format!("a picture's row lands on row {at} of {rows}"));
                }
                out[at * width..][..width].copy_from_slice(from.row(row + i));
            }
            (row, route) = (row + made, route + routed);
        }
        self.put(y_out, rows, out)
    }
}
