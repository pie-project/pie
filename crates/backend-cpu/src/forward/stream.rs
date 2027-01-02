//! A stream step on the host: several lanes at once, each its own request word, their rows side
//! by side (a diffusion transformer's denoise: text and image lanes attending each other).
//!
//! A node runs over every row and keeps only the rows of lanes whose word its guard holds: the
//! others are NaN, or what an in-place op found there. A merge takes each row from its lane's
//! arm. Every lane is one group, packed in lane order; a media lane's rows are its clip's
//! voxels (or patches) in (t, h, w) order. Voxel rows alone are not every lane's: two readings
//! take a clip through grids of their own, so a node reads and makes those of its own lanes'
//! clips and no others ([`Run::cut`]).

use engine::fire::StepMedia;
use poem_exec::fire::{GroupMask, GuestRows, LaneMask, LaneRow, PackingKey};
use poem_ir::{
    Attn, BinaryOp, Conv, Def, Dim, Dtype, Elemwise, Gather, GeomKind, InputAxis, Operands,
    Pooling, RaggedMask, RopeForm, RowAxis, RuntimeInput, Ty, ValueId,
};

use super::pictures::{Pictures, bounds_of};
use super::{Forward, Held, Output, Run, Values, Word, dot, dot_f64, sigmoid};

/// One lane of a stream step: its request word, its rows and, for a media lane, its clip's voxel
/// grid `(t, h, w)`.
#[derive(Clone, Debug)]
pub struct StreamLane {
    pub word: u64,
    pub rows: usize,
    pub clip: Option<[u32; 3]>,
}

/// A stream step: its lanes, the guest inputs by name, f32 laid a row a lane, a token or a
/// voxel (a lane that does not read one holds zeros); and the rows' token ids, if any lane
/// reads them.
#[derive(Clone, Debug)]
pub struct StreamStep<'a> {
    pub lanes: Vec<StreamLane>,
    pub inputs: Vec<(&'a str, Vec<f32>)>,
    pub tokens: Vec<u32>,
}

/// How a stream step's lanes sit in their fire, where a step does not say.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fire<'a> {
    /// The rows' positions, each lane's counted from 0 where none are given:
    /// a step given them continues its sequences, and one given none starts
    /// them.
    pub positions: Option<&'a [i32]>,
    /// Each row's place in its lane's cache, where that is not its position:
    /// the rows past a picture turn from fewer positions than it has rows.
    pub slots: Option<&'a [i32]>,
    /// The token rows read out, else every row of the lanes that read any.
    pub readout: Option<&'a [i32]>,
    /// Each lane's group, whose lanes attend each other: a run of lanes each,
    /// counted from 0. One group of every lane, else.
    pub groups: Option<&'a [usize]>,
    /// The sequence each lane appends to and reads, else its own, by its place.
    pub seats: Option<&'a [usize]>,
    /// The lanes' pictures, one entry a lane that has any, as a step states
    /// them.
    pub media: &'a [StepMedia],
    /// Which of the trace's inputs each of the step's is, by its place there.
    /// Else they are told apart by name, and those of one name by length.
    pub inputs: Option<&'a [u32]>,
    /// The mask each lane states over its group's rows, by its place; empty
    /// where none does.
    pub group_masks: &'a [Option<LaneMask>],
    /// The places of its cache each lane's rows read, a list a row, by the
    /// lane's place; empty where none states a mask.
    pub kv_masks: &'a [Option<LaneMask>],
    /// The slot of the adapter each lane is computed with ([`Forward::bind_adapter`]),
    /// by its place, below zero for none; empty where none is.
    pub adapters: &'a [i32],
}

/// Each row's lane, by the axis a value's rows run over.
pub(super) struct RowLanes {
    pub words: Vec<u64>,
    pub token: Vec<usize>,
    /// Each lane's rows of its clip, none for a lane without one.
    pub voxels: Vec<usize>,
    /// Each lane's patches, none for a lane without a picture.
    pub patches: Vec<usize>,
    pub clip: Vec<usize>,
    /// The rows read out.
    pub readout: Vec<usize>,
    /// Each lane's sequence ([`Fire::seats`]).
    pub seats: Vec<usize>,
    /// The places of its cache each token row reads, where its lane states a
    /// mask ([`Fire::kv_masks`]).
    pub admits: Vec<Option<Vec<std::ops::Range<u64>>>>,
    /// The masks the lanes state over their groups ([`Fire::group_masks`]).
    pub grouped: Option<Grouped>,
}

/// The masks a step's lanes state over their groups, and what lays them.
pub(super) struct Grouped {
    lanes: Vec<LaneRow>,
    groups: Vec<i32>,
    guests: Vec<GuestRows>,
    masks: Vec<Option<LaneMask>>,
}

impl RowLanes {
    /// The lane row `r` of a value of type `ty` belongs to, if its rows are a lane's.
    fn lane(&self, ty: &Ty, r: usize) -> Option<usize> {
        let Ty::Tensor { shape, .. } = ty else {
            return None;
        };
        match shape.first()? {
            Dim::Tokens => self.token.get(r).copied(),
            Dim::Lanes | Dim::LanesPlus(_) => (r < self.words.len()).then_some(r),
            Dim::Clips | Dim::ClipsPlus(_) => self.clip.get(r).copied(),
            Dim::Readouts => self.readout.get(r).copied(),
            _ => None,
        }
    }
}

/// A clip as a grid input states it: `(t, h, w)` and its first row.
#[derive(Clone, Copy)]
struct Clip {
    t: usize,
    h: usize,
    w: usize,
    off: usize,
}

impl Clip {
    fn rows(self) -> usize {
        self.t * self.h * self.w
    }

    fn unravel(self, local: usize) -> (usize, usize, usize) {
        let w = local % self.w;
        let rest = local / self.w;
        (rest / self.h, rest % self.h, w)
    }

    fn ravel(self, t: usize, h: usize, w: usize) -> usize {
        self.off + (t * self.h + h) * self.w + w
    }
}

/// The clips a grid input holds, and the one row `r` falls in.
fn clips(grid: &[i32]) -> Vec<Clip> {
    grid.chunks(4)
        .map(|c| Clip {
            t: c[0].max(0) as usize,
            h: c[1].max(0) as usize,
            w: c[2].max(0) as usize,
            off: c[3].max(0) as usize,
        })
        .collect()
}

/// `attn.voxel_window` over `[voxels, width]` rows.
struct VoxelBox {
    window: [usize; 3],
    head_dim: usize,
    sm_scale: f32,
}

impl VoxelBox {
    /// The result's rows `strip`, of `q`, `k` and `v` whole: a row depends on
    /// no other row of the result, so any strips laid end to end are the
    /// whole bit for bit.
    fn strip(
        &self,
        [q, k, v]: [&[f32]; 3],
        width: usize,
        clips: &[Clip],
        strip: std::ops::Range<usize>,
    ) -> Result<Vec<f32>, String> {
        let (d, rows) = (self.head_dim, q.len() / width.max(1));
        if clips.iter().any(|clip| clip.off + clip.rows() > rows) {
            return Err("a voxel row outside its clip".into());
        }
        let along = |at: usize, side: usize, of: usize| {
            let held = side.min(of);
            let from = at.saturating_sub(side / 2).min(of - held);
            from..from + held
        };
        let mut out = vec![0.0f32; strip.len() * width];
        let fill = |scores: &mut Vec<f32>, at: usize, o_row: &mut [f32]| {
            let r = strip.start + at;
            let Some((_, clip)) = clip_of(clips, r) else {
                return;
            };
            let (t, h, w) = clip.unravel(r - clip.off);
            let ts = along(t, self.window[0], clip.t);
            let hs = along(h, self.window[1], clip.h);
            let ws = along(w, self.window[2], clip.w);
            let keys = || {
                (ts.clone())
                    .flat_map(|t| hs.clone().map(move |h| (t, h)))
                    .flat_map(|(t, h)| ws.clone().map(move |w| clip.ravel(t, h, w)))
            };
            for (head, o_head) in o_row.chunks_mut(d).enumerate() {
                let of = |plane: &'_ [f32], row: usize| -> std::ops::Range<usize> {
                    debug_assert!((row + 1) * width <= plane.len());
                    row * width + head * d..row * width + (head + 1) * d
                };
                let q_head = &q[of(q, r)];
                scores.clear();
                scores.extend(keys().map(|j| dot(q_head, &k[of(k, j)]) * self.sm_scale));
                let most = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for (j, score) in keys().zip(scores.iter()) {
                    let weight = (score - most).exp();
                    sum += weight;
                    for (acc, x) in o_head.iter_mut().zip(&v[of(v, j)]) {
                        *acc += weight * x;
                    }
                }
                for x in o_head {
                    *x /= sum;
                }
            }
        };
        let read: usize = self.window.iter().product();
        super::par::rows(&mut out, width, 2 * width * read, Vec::new, fill);
        Ok(out)
    }
}

/// Lays the clips of a grid over voxel rows end to end.
fn offsets(grid: &mut [i32]) {
    let mut first = 0;
    for clip in grid.chunks_mut(4) {
        clip[3] = first;
        first += clip[..3].iter().map(|&n| n.max(0)).product::<i32>();
    }
}

fn clip_of(clips: &[Clip], r: usize) -> Option<(usize, Clip)> {
    clips
        .iter()
        .enumerate()
        .find(|(_, c)| r >= c.off && r < c.off + c.rows())
        .map(|(i, c)| (i, *c))
}

/// `attn.rel_pos`'s projected relative positions: row `t` (of `2·longest − 1`, each `c` wide)
/// is `w · P(longest − 1 − t)`, `w` `[c, c]` (out, in) and `P(r)` the interleaved sinusoid
/// `[sin(r·f_m), cos(r·f_m)]`, `f_m = 1 / base^(2m / c)`, the frequencies and the sinusoid
/// both in f32.
pub(crate) fn rel_pos_table(w: &[f32], c: usize, base: f32, longest: usize) -> Vec<f32> {
    let span = (2 * longest).saturating_sub(1);
    let inv: Vec<f32> = (0..c / 2)
        .map(|m| 1.0 / base.powf((2 * m) as f32 / c as f32))
        .collect();
    let mut out = vec![0.0f32; span * c];
    let mut pe = vec![0.0f32; c];
    for t in 0..span {
        let r = (longest as f32 - 1.0) - t as f32;
        for (m, f) in inv.iter().enumerate() {
            let a = f64::from(r * f);
            pe[2 * m] = a.sin() as f32;
            pe[2 * m + 1] = a.cos() as f32;
        }
        for (o, row) in out[t * c..(t + 1) * c].iter_mut().zip(w.chunks_exact(c)) {
            *o = dot_f64(row, &pe) as f32;
        }
    }
    out
}

/// erf to about 1.5e-7 (Abramowitz and Stegun 7.1.26), for the exact GELU.
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-x * x).exp();
    y.copysign(x)
}

/// A node's value as one stream step held it ([`Forward::stream_capture`]): an input before
/// it ran, or an output after.
#[derive(Clone, Debug, PartialEq)]
pub struct Captured {
    pub node: usize,
    /// `true`: one of the node's inputs, as it read it; `false`: one of its outputs.
    pub input: bool,
    pub value: ValueId,
    pub rows: usize,
    pub width: usize,
    pub values: Values,
}

impl Forward {
    /// One stream step of `step`'s lanes, every lane one group. Returns every output its lanes'
    /// words write, in the order the trace first names them.
    pub fn stream(&mut self, step: &StreamStep<'_>) -> Result<Vec<Output>, String> {
        Ok(self.stream_capture(step, &[])?.0)
    }

    /// A served stream step: [`Forward::stream`] continuing this forward's caches, its rows at
    /// `positions` (one a token row, as the fire states them), its lanes reading out the token
    /// rows `readout` rather than every row. A row of a lane whose word appends to no cache
    /// leaves the caches as they are; one that appends writes its row at its position.
    pub fn stream_served(
        &mut self,
        step: &StreamStep<'_>,
        readout: &[i32],
        positions: &[i32],
    ) -> Result<Vec<Output>, String> {
        // (one sequence: the lanes that hold no kv sit beside it)
        let seats = vec![0; step.lanes.len()];
        self.stream_fire(
            step,
            &Fire {
                positions: Some(positions),
                readout: Some(readout),
                seats: Some(&seats),
                ..Fire::default()
            },
        )
    }

    /// [`Forward::stream`], its lanes seated as `fire` says: several requests, each a group of
    /// lanes, answer in one step what each answers alone.
    pub fn stream_fire(
        &mut self,
        step: &StreamStep<'_>,
        fire: &Fire<'_>,
    ) -> Result<Vec<Output>, String> {
        Ok(self.stream_run(step, &[], &[], None, fire)?.0)
    }

    /// [`Forward::stream`], capturing each of `nodes`' inputs and outputs: the op-level oracle.
    /// A node its guard keeps from every lane captures nothing; one no lane needs runs too.
    pub fn stream_capture(
        &mut self,
        step: &StreamStep<'_>,
        nodes: &[usize],
    ) -> Result<(Vec<Output>, Vec<Captured>), String> {
        self.stream_run(step, nodes, &[], None, &Fire::default())
    }

    /// The values `wanted` as one stream step makes them, running only the nodes they need, with
    /// `given` held already: the host's part of a step a device runs the rest of. A needed node
    /// reading a value neither given nor made from the inputs errs. Each value comes back as its
    /// maker held it ([`Captured::node`] its node; `usize::MAX` for a value no node makes).
    pub fn stream_values(
        &mut self,
        step: &StreamStep<'_>,
        given: &[Captured],
        wanted: &[ValueId],
    ) -> Result<Vec<Captured>, String> {
        let (_, mut caps) = self.stream_run(step, &[], given, Some(wanted), &Fire::default())?;
        caps.retain(|c| !c.input);
        Ok(caps)
    }

    /// [`Forward::host`] holding the weights the values `wanted` need from the step's inputs
    /// alone, from `plane` as [`Forward::new`] reads them.
    pub fn host_for(
        trace: poem_ir::Trace,
        plane: &dyn Fn(&str, usize) -> Vec<f32>,
        wanted: &[ValueId],
    ) -> Result<Forward, String> {
        let mut f = Forward::host(trace);
        let need = f.slice(&[], wanted);
        let mut ins = Vec::new();
        for (at, node) in f.trace.nodes.iter().enumerate() {
            if !need[at] {
                continue;
            }
            ins.clear();
            node.op.inputs(&mut ins);
            for &v in &ins {
                let Def::Weight(p) = f.trace.values[v.0 as usize].def else {
                    continue;
                };
                let param = &f.trace.params[p as usize];
                let rows = *param.shape.first().unwrap_or(&1) as usize;
                let each: usize = param.shape.iter().skip(1).product::<u64>() as usize;
                let w = plane(&param.name, rows * each);
                if w.len() != rows * each {
                    return Err(format!(
                        "`{}`: {} values for {rows} x {each}",
                        param.name,
                        w.len()
                    ));
                }
                f.weights[v.0 as usize] = Some(Held::Floats {
                    rows,
                    width: each,
                    v: std::sync::Arc::new(super::laid(
                        param.layout,
                        w.into_iter().map(super::bf16).collect(),
                    )),
                });
            }
        }
        Ok(f)
    }

    /// The nodes `wanted` needs: each one's maker, back to the inputs, weights and `given`.
    fn slice(&self, given: &[Captured], wanted: &[ValueId]) -> Vec<bool> {
        let mut need = vec![false; self.trace.nodes.len()];
        let mut seen = vec![false; self.trace.values.len()];
        let mut work: Vec<ValueId> = wanted.to_vec();
        let (mut ins, mut aliases) = (Vec::new(), Vec::new());
        while let Some(v) = work.pop() {
            if std::mem::replace(&mut seen[v.0 as usize], true)
                || given.iter().any(|g| g.value == v)
            {
                continue;
            }
            match &self.trace.values[v.0 as usize].def {
                Def::Op(node) => {
                    let n = *node as usize;
                    if !std::mem::replace(&mut need[n], true) {
                        ins.clear();
                        self.trace.nodes[n].op.inputs(&mut ins);
                        aliases.clear();
                        self.trace.nodes[n].op.aliases(&mut aliases);
                        work.extend(ins.iter().copied());
                        work.extend(aliases.iter().map(|&(_, into)| into));
                    }
                }
                Def::Merge(arms) => work.extend(arms.iter().map(|&(a, _)| a)),
                // a cache read: the step's appends into it make what it holds
                Def::Cache(_) => {
                    for (n, node) in self.trace.nodes.iter().enumerate() {
                        if matches!(&node.op, poem_ir::Operation::Attn(Attn::KvAppend { cache, .. }) if *cache == v)
                            && !std::mem::replace(&mut need[n], true)
                        {
                            ins.clear();
                            node.op.inputs(&mut ins);
                            work.extend(ins.iter().copied());
                        }
                    }
                }
                _ => {}
            }
        }
        need
    }

    /// Whether a node, or a merge, one of `words` runs reads `v`.
    fn reads(&self, v: ValueId, words: &[Word]) -> bool {
        let mut ins = Vec::new();
        (self.trace.nodes.iter().enumerate()).any(|(at, node)| {
            ins.clear();
            node.op.inputs(&mut ins);
            ins.contains(&v) && (words.iter()).any(|&w| self.needs.runs(at, &node.guard, w))
        }) || (self.trace.values.iter().enumerate()).any(|(id, decl)| {
            let Def::Merge(arms) = &decl.def else {
                return false;
            };
            let merge = ValueId(id as u32);
            (arms.iter().enumerate()).any(|(arm, (a, g))| {
                *a == v && (words.iter()).any(|&w| self.needs.takes(merge, arm, g, w))
            })
        })
    }

    /// The masks `masks` of a step's lanes, `groups` their groups, with what
    /// lays them; none where no lane states one.
    fn grouped(
        &self,
        step: &StreamStep<'_>,
        masks: &[Option<LaneMask>],
        groups: &[usize],
    ) -> Result<Option<Grouped>, String> {
        if masks.iter().all(Option::is_none) {
            return Ok(None);
        }
        if masks.len() != step.lanes.len() {
            return Err(format!(
                "{} masks for {} lanes",
                masks.len(),
                step.lanes.len()
            ));
        }
        let (mut lanes, mut guests, mut row_offset) = (Vec::new(), Vec::new(), 0);
        for (source, lane) in (0u32..).zip(&step.lanes) {
            let row = LaneRow {
                source,
                word: lane.word,
                row_offset,
                rows: lane.rows as u32,
                ..LaneRow::default()
            };
            row_offset += row.rows;
            // (a lane outside the token grid reads its rows as they are)
            let patch = (0u32..).zip(&self.trace.values).find_map(|(id, decl)| {
                let Def::Input(RuntimeInput::TokenGrid { p }) = decl.def else {
                    return None;
                };
                self.reads(ValueId(id), &[self.needs.word(lane.word)])
                    .then_some(p)
            });
            let clip = lane.clip.filter(|_| patch.is_some());
            let guest =
                poem_exec::fire::guest_rows(&row, clip.as_ref().map(std::slice::from_ref), patch);
            guests.push(guest.map_err(|why| why.to_string())?);
            lanes.push(row);
        }
        Ok(Some(Grouped {
            lanes,
            groups: groups.iter().map(|&g| g as i32).collect(),
            guests,
            masks: masks.to_vec(),
        }))
    }

    /// Every token row of the lanes whose words read any out.
    fn read_rows(&self, words: &[u64], token: &[usize]) -> Vec<i32> {
        let (mut ins, mut by) = (Vec::new(), Vec::new());
        for node in &self.trace.nodes {
            ins.clear();
            node.op.inputs(&mut ins);
            if ins.iter().any(|v| {
                matches!(
                    self.trace.values[v.0 as usize].def,
                    Def::Input(RuntimeInput::ReadoutRows)
                )
            }) {
                by.push(&node.guard);
            }
        }
        (token.iter().enumerate())
            .filter(|&(_, &l)| by.iter().any(|g| g.holds(words[l])))
            .map(|(r, _)| r as i32)
            .collect()
    }

    /// A stream step: every node (`wanted` none), or only those `wanted` needs; `nodes`' values
    /// captured on the way.
    fn stream_run(
        &mut self,
        step: &StreamStep<'_>,
        nodes: &[usize],
        given: &[Captured],
        wanted: Option<&[ValueId]>,
        fire: &Fire<'_>,
    ) -> Result<(Vec<Output>, Vec<Captured>), String> {
        let need = wanted.map(|w| self.slice(given, w));
        let mut captured: Vec<Captured> = Vec::new();
        let words: Vec<u64> = step.lanes.iter().map(|l| l.word).collect();
        // What each lane runs: what its class needs, or, where values or nodes are asked by id,
        // all its guards let.
        let asked = wanted.is_some() || !nodes.is_empty();
        let needs = std::sync::Arc::clone(&self.needs);
        let needed: Vec<Word> = (words.iter())
            .map(|&word| match asked {
                true => Word { word, class: None },
                false => needs.word(word),
            })
            .collect();
        let (mut token, mut positions, mut clip) = (vec![], vec![], vec![]);
        let mut voxels = vec![0; step.lanes.len()];
        let (mut grid, mut tgrid) = (Vec::new(), Vec::new());
        for (i, lane) in step.lanes.iter().enumerate() {
            if let Some([t, h, w]) = lane.clip {
                let first = voxels.iter().sum::<usize>() as u32;
                grid.extend([t, h, w, first].map(|v| v as i32));
                voxels[i] = (t * h * w) as usize;
                clip.push(i);
                tgrid.push((i, token.len()));
            }
            positions.extend(0..lane.rows as i32);
            token.extend(std::iter::repeat_n(i, lane.rows));
        }
        let (n, lanes) = (token.len(), step.lanes.len());
        let seats = match fire.seats {
            Some(seats) if seats.len() == lanes => seats.to_vec(),
            Some(seats) => return Err(format!("{} seats for {lanes} lanes", seats.len())),
            None => (0..lanes).collect(),
        };
        let groups = match fire.groups {
            Some(groups) if groups.len() == lanes && groups.is_sorted() => groups.to_vec(),
            Some(groups) => return Err(format!("groups {groups:?} of {lanes} lanes")),
            None => vec![0; lanes],
        };
        let readout = match fire.readout {
            Some(rows) => rows.to_vec(),
            None => self.read_rows(&words, &token),
        };
        match fire.positions {
            // a served step continues its caches, its rows where the fire puts them
            Some(at) if at.len() == n => positions = at.to_vec(),
            Some(at) => {
                return Err(format!("{} positions for a step of {n} rows", at.len()));
            }
            // a stream step holds no cache across steps: a prefill's pages are this step's rows
            None => {
                self.seats.clear();
            }
        }
        let slots = match fire.slots {
            Some(slots) if slots.len() == n => slots.to_vec(),
            Some(slots) => {
                return Err(format!("{} places for a step of {n} rows", slots.len()));
            }
            None => positions.clone(),
        };
        let of: Vec<usize> = step.lanes.iter().map(|l| l.rows).collect();
        let pictures = Pictures::of(fire.media, &of, &positions, &slots)?;
        let admits = admitted(fire.kv_masks, &of)?;
        let grouped = self.grouped(step, fire.group_masks, &groups)?;
        let rows = RowLanes {
            readout: (readout.iter())
                .map(|&r| usize::try_from(r).ok().and_then(|r| token.get(r).copied()))
                .collect::<Option<_>>()
                .ok_or_else(|| format!("rows {readout:?} read out of {n}"))?,
            words,
            token,
            voxels,
            patches: pictures.patches.clone(),
            clip,
            seats,
            admits,
            grouped,
        };
        // each group's bounds over the rows of the selected lanes, `at` a lane
        let bounds = |select: poem_ir::Selection, at: &dyn Fn(usize) -> Result<i32, String>| {
            let mut v = vec![0i32; lanes + 1];
            for l in (0..lanes).filter(|&l| select.holds(rows.words[l])) {
                v[groups[l] + 1] += at(l)?;
            }
            for g in 0..lanes {
                v[g + 1] += v[g];
            }
            Ok::<_, String>(Some(Held::Ints {
                rows: lanes + 1,
                width: 1,
                v,
            }))
        };
        let adapter = |lane: usize| fire.adapters.get(lane).copied().unwrap_or(-1);
        let mut vals: Vec<Option<Held>> = self.weights.clone();
        let held = rows.seats.iter().max().map_or(1, |&s| s + 1);
        if self.seats.len() < held {
            let trace = &self.trace;
            self.seats.resize_with(held, || super::empty(trace));
        }
        for (id, decl) in self.trace.values.iter().enumerate() {
            let Def::Input(input) = &decl.def else {
                continue;
            };
            let ints = |rows: usize, width: usize, v: Vec<i32>| Some(Held::Ints { rows, width, v });
            vals[id] = match *input {
                RuntimeInput::Positions => ints(n, 1, positions.clone()),
                RuntimeInput::Tokens if step.tokens.len() == n => {
                    ints(n, 1, step.tokens.iter().map(|&t| t as i32).collect())
                }
                RuntimeInput::Geometry {
                    kind: GeomKind::RequestOfToken,
                    ..
                } => ints(n, 1, rows.token.iter().map(|&l| l as i32).collect()),
                // every selected lane's rows, in lane order, then the rest's
                RuntimeInput::RowPermutation { select } => {
                    let (mut sel, mut rest): (Vec<i32>, Vec<i32>) = (vec![], vec![]);
                    for (r, &l) in rows.token.iter().enumerate() {
                        if select.holds(rows.words[l]) {
                            sel.push(r as i32);
                        } else {
                            rest.push(r as i32);
                        }
                    }
                    sel.extend(rest);
                    ints(n, 1, sel)
                }
                RuntimeInput::Geometry {
                    kind: GeomKind::GroupOfLane,
                    ..
                } => ints(lanes, 1, groups.iter().map(|&g| g as i32).collect()),
                RuntimeInput::Geometry {
                    kind: GeomKind::GroupIndptr { select },
                    ..
                } => bounds(select, &|l| Ok(step.lanes[l].rows as i32))?,
                // each selected lane's clip at the grid `down` divides
                RuntimeInput::Geometry {
                    kind: GeomKind::GroupIndptrAt { select, down },
                    ..
                } => bounds(select, &|l| {
                    let Some(clip) = step.lanes[l].clip else {
                        return Ok(0);
                    };
                    if (0..3).any(|a| down[a] == 0 || clip[a] % down[a] != 0) {
                        return Err(format!(
                            "lane {l}'s clip of extent {clip:?} does not divide into the grid \
                             its model reads group bounds at, each extent divided by {down:?}"
                        ));
                    }
                    Ok((0..3).map(|a| clip[a] / down[a]).product::<u32>() as i32)
                })?,
                // a group a selected lane: their rows packed in lane order
                RuntimeInput::Geometry {
                    kind: GeomKind::LaneIndptr { select },
                    ..
                } => {
                    let mut v = vec![0i32];
                    for (l, lane) in step.lanes.iter().enumerate() {
                        let last = *v.last().unwrap_or(&0);
                        let r = if select.holds(rows.words[l]) {
                            lane.rows as i32
                        } else {
                            0
                        };
                        v.push(last + r);
                    }
                    ints(lanes + 1, 1, v)
                }
                RuntimeInput::Grid => ints(grid.len() / 4, 4, grid.clone()),
                RuntimeInput::TokenGrid { p } => {
                    let v: Vec<i32> = (tgrid.iter())
                        .flat_map(|&(lane, off)| {
                            let [t, h, w] = step.lanes[lane].clip.unwrap_or([0; 3]);
                            [t / p[0], h / p[1], w / p[2], off as u32].map(|v| v as i32)
                        })
                        .collect();
                    ints(v.len() / 4, 4, v)
                }
                RuntimeInput::Guest {
                    id: guest,
                    axis,
                    width,
                    ..
                } => {
                    let name = &self.trace.inputs[guest as usize].name;
                    let want = match axis {
                        InputAxis::Lane => lanes,
                        InputAxis::Row => n,
                        InputAxis::Voxel => rows.voxels.iter().sum(),
                    };
                    // (two readings may each read an input of one name, laid as its own)
                    let mut named = (step.inputs.iter().enumerate())
                        .filter(|(at, (n, _))| match fire.inputs {
                            Some(ids) => ids.get(*at) == Some(&guest),
                            None => n == name,
                        })
                        .map(|(_, fed)| fed)
                        .peekable();
                    let Some((_, first)) = named.peek() else {
                        continue;
                    };
                    let of = first.len();
                    let Some((_, v)) = named.find(|(_, v)| v.len() == want * width as usize) else {
                        if !self.reads(ValueId(id as u32), &needed) {
                            continue;
                        }
                        return Err(format!(
                            "input `{name}`: {of} values for {want} rows of {width}"
                        ));
                    };
                    let whole =
                        matches!(&decl.ty, Ty::Tensor { dtype, .. } if *dtype == Dtype::I32);
                    if whole {
                        ints(want, width as usize, v.iter().map(|&v| v as i32).collect())
                    } else {
                        Some(Held::Floats {
                            rows: want,
                            width: width as usize,
                            v: std::sync::Arc::new(v.clone()),
                        })
                    }
                }
                RuntimeInput::ReadoutRows => ints(readout.len(), 1, readout.clone()),
                RuntimeInput::AdapterRoutes => {
                    ints(n, 1, rows.token.iter().map(|&l| adapter(l)).collect())
                }
                RuntimeInput::ClipAdapters => {
                    let clips = (0..lanes).filter(|&l| step.lanes[l].clip.is_some());
                    let of: Vec<i32> = clips.map(adapter).collect();
                    ints(of.len(), 1, of)
                }
                RuntimeInput::Mask | RuntimeInput::Geometry { .. } => Some(Held::Opaque),
                ref input => match pictures.held(input) {
                    Some(held) => Some(held),
                    None => continue,
                },
            };
        }
        let mut spans = vec![None; self.trace.values.len()];
        for (span, decl) in spans.iter_mut().zip(&self.trace.values) {
            if matches!(decl.def, Def::Input(_)) {
                *span = match media_axis(&decl.ty) {
                    Some(RowAxis::Patches) => Some(rows.patches.clone()),
                    Some(_) => Some(rows.voxels.clone()),
                    None => None,
                };
            }
        }
        for g in given {
            vals[g.value.0 as usize] = Some(match &g.values {
                Values::F32(v) => Held::Floats {
                    rows: g.rows,
                    width: g.width,
                    v: std::sync::Arc::new(v.clone()),
                },
                Values::I32(v) => Held::Ints {
                    rows: g.rows,
                    width: g.width,
                    v: v.clone(),
                },
            });
        }
        let mut run = Run {
            trace: &self.trace,
            vals,
            word: 0,
            positions: &slots,
            seats: &mut self.seats,
            group: self.group.as_ref(),
            mesh: self.mesh.as_ref(),
            placed: &self.placed,
            context: self.context,
            pre_allreduce: &self.pre_allreduce,
            exact: self.exact,
            f64_partials: std::collections::HashMap::new(),
            rows: Some(&rows),
            live: vec![true; lanes],
            packed: vec![None; self.trace.values.len()],
            spans,
        };
        let (mut ins, mut outs, mut aliases) = (Vec::new(), Vec::new(), Vec::new());
        for (at, node) in self.trace.nodes.iter().enumerate() {
            // (values asked by id are read past the last node)
            if wanted.is_none() && at > 0 {
                run.let_go(&self.ends[at - 1..at]);
            }
            if need.as_ref().is_some_and(|n| !n[at]) {
                continue;
            }
            ins.clear();
            node.op.inputs(&mut ins);
            outs.clear();
            node.op.outputs(&mut outs);
            // (a tower's op has nothing to do for a lane without a picture)
            let tower = (outs.iter())
                .any(|o| media_axis(&self.trace.values[o.0 as usize].ty) == Some(RowAxis::Patches));
            let live: Vec<bool> = (needed.iter().zip(&rows.patches))
                .map(|(&w, &patches)| needs.runs(at, &node.guard, w) && !(tower && patches == 0))
                .collect();
            aliases.clear();
            node.op.aliases(&mut aliases);
            if !live.iter().any(|&l| l) {
                for &(out, into) in &aliases {
                    run.materialize(into)?;
                    let kept = run.held(into).ok().cloned();
                    run.vals[out.0 as usize] = kept;
                    run.packed[out.0 as usize] = run.packed[into.0 as usize];
                    run.spans[out.0 as usize] = run.spans[into.0 as usize].clone();
                }
                continue;
            }
            for &v in &ins {
                run.materialize(v)?;
            }
            let tapped = nodes.contains(&at);
            if tapped {
                for &v in &ins {
                    captured.extend(run.captured(at, true, v));
                }
            }
            run.live.clone_from(&live);
            let whole = run.cut(&ins);
            run.op(&node.op)
                .map_err(|why| format!("node {at}: {why}"))?;
            for &o in &outs {
                run.spans[o.0 as usize] = run.spanned(o, &ins);
            }
            for (v, held, span) in whole {
                run.vals[v.0 as usize] = Some(held);
                run.spans[v.0 as usize] = span;
            }
            let order = run.order(&node.op, &ins);
            for &o in &outs {
                run.packed[o.0 as usize] = order;
            }
            if !live.iter().all(|&l| l) {
                for &o in &outs {
                    let into = aliases.iter().find(|(out, _)| *out == o).map(|&(_, i)| i);
                    run.keep(o, &live, into);
                }
            }
            if tapped {
                for &o in &outs {
                    captured.extend(run.captured(at, false, o));
                }
            }
        }
        if let Some(wanted) = wanted {
            for &v in wanted {
                run.materialize(v)?;
                let node = match &self.trace.values[v.0 as usize].def {
                    Def::Op(n) => *n as usize,
                    _ => usize::MAX,
                };
                captured.push(
                    run.captured(node, false, v)
                        .ok_or_else(|| format!("value {} holds no rows", v.0))?,
                );
            }
            return Ok((Vec::new(), captured));
        }
        let holds = |g: &poem_ir::Guard| rows.words.iter().any(|&w| g.holds(w));
        let mut out: Vec<Output> = Vec::new();
        for output in &self.trace.outputs {
            let written = match &self.trace.values[output.value.0 as usize].def {
                Def::Op(node) => holds(&self.trace.nodes[*node as usize].guard),
                Def::Merge(arms) => arms.iter().any(|(_, g)| holds(g)),
                _ => false,
            };
            if !written {
                continue;
            }
            run.materialize(output.value)?;
            let (rows, width, values) = match run.held(output.value)? {
                Held::Floats { rows, width, v } => (*rows, *width, Values::F32(v.as_ref().clone())),
                Held::Ints { rows, width, v } => (*rows, *width, Values::I32(v.clone())),
                Held::Opaque => return Err(format!("output `{}` holds no rows", output.name)),
            };
            out.push(Output {
                name: output.name.clone(),
                layers: 0,
                rows,
                width,
                values,
            });
        }
        Ok((out, captured))
    }
}

/// The places of its cache each row of lanes of `rows` reads, of the masks
/// the lanes state.
fn admitted(
    masks: &[Option<LaneMask>],
    rows: &[usize],
) -> Result<Vec<Option<Vec<std::ops::Range<u64>>>>, String> {
    let mut admits = Vec::new();
    for (lane, mask) in masks.iter().enumerate() {
        let rows = rows.get(lane).copied().unwrap_or(0);
        match mask {
            Some(mask) if mask.rows.len() == rows => {
                admits.extend(mask.rows.iter().cloned().map(Some));
            }
            Some(mask) => {
                let stated = mask.rows.len();
                return Err(format!("a mask of {stated} rows on a lane of {rows}"));
            }
            None => admits.extend(std::iter::repeat_n(None, rows)),
        }
    }
    Ok(admits)
}

/// The axis of a value whose rows are its lanes' clips' or pictures', each lane's as many as
/// its clip's grid there holds, or as its patches are folded to.
pub(super) fn media_axis(ty: &Ty) -> Option<RowAxis> {
    let Ty::Tensor { shape, .. } = ty else {
        return None;
    };
    match shape.first()? {
        Dim::Voxels | Dim::VoxelsScaled(..) => Some(RowAxis::Voxels),
        Dim::Patches => Some(RowAxis::Patches),
        _ => None,
    }
}

/// The rows `take(lane)` names of each lane's in turn, `(held, its spans)`, laid end to end.
fn joined<'a>(
    lanes: usize,
    take: impl Fn(usize) -> Option<(&'a Held, &'a [usize])>,
) -> Option<(Held, Vec<usize>)> {
    let (mut span, mut width) = (vec![0; lanes], 0);
    let (mut floats, mut ints, mut whole) = (Vec::new(), Vec::new(), false);
    for l in 0..lanes {
        let Some((held, of)) = take(l) else {
            continue;
        };
        let first = of[..l].iter().sum::<usize>();
        let at = |w: usize| first * w..(first + of[l]) * w;
        match held {
            Held::Floats { width: w, v, .. } => {
                floats.extend_from_slice(&v[at(*w)]);
                width = *w;
            }
            Held::Ints { width: w, v, .. } => {
                ints.extend_from_slice(&v[at(*w)]);
                (width, whole) = (*w, true);
            }
            Held::Opaque => return None,
        }
        span[l] = of[l];
    }
    let rows = span.iter().sum();
    let held = if whole {
        Held::Ints {
            rows,
            width,
            v: ints,
        }
    } else {
        Held::Floats {
            rows,
            width,
            v: std::sync::Arc::new(floats),
        }
    };
    Some((held, span))
}

impl Run<'_> {
    /// Whether `v` states the clips' grids, and whether over voxel rows (`Some(true)`) or the
    /// token rows a latent's patches lie in.
    fn grid_of(&self, v: ValueId) -> Option<bool> {
        match &self.trace.values[v.0 as usize].def {
            Def::Input(RuntimeInput::Grid) => Some(true),
            Def::Input(RuntimeInput::TokenGrid { .. }) => Some(false),
            Def::Op(n) => match &self.trace.nodes[*n as usize].op {
                poem_ir::Operation::Conv(Conv::Grid { grid, .. }) => self.grid_of(*grid),
                _ => None,
            },
            Def::Merge(arms) => self.grid_of(arms.first()?.0),
            _ => None,
        }
    }

    /// The mask a stated attention's rows between the bounds `q` read their
    /// keys between `kv` under, laid as every engine lays it; none where no
    /// lane of its queries states one.
    fn group_mask(&self, q: ValueId, kv: ValueId) -> Result<Option<GroupMask>, String> {
        let select = |id: ValueId| match self.trace.values[id.0 as usize].def {
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptr { select },
            }) => Some(select),
            _ => None,
        };
        let grouped = self.rows.and_then(|rows| rows.grouped.as_ref());
        let (Some(of), Some(q), Some(kv)) = (grouped, select(q), select(kv)) else {
            return Ok(None);
        };
        let rows = of.lanes.iter().map(|lane| lane.rows).sum();
        let pack = |select| {
            let key = PackingKey::of(select);
            poem_exec::fire::pack(key, &of.lanes, &of.groups, rows, &|_| Vec::new())
        };
        let masks: Vec<Option<&LaneMask>> = of.masks.iter().map(Option::as_ref).collect();
        let laid = || {
            let (q, kv) = (pack(q)?, pack(kv)?);
            poem_exec::fire::group_mask(&of.lanes, &of.groups, &q, &kv, &masks, &of.guests)
        };
        laid().map_err(|why| why.to_string())
    }

    /// Whether `v` bounds pictures' or runs' patch rows.
    fn bounds_patches(&self, v: ValueId) -> bool {
        matches!(
            self.trace.values[v.0 as usize].def,
            Def::Input(RuntimeInput::PatchSegments | RuntimeInput::RunSegments)
        )
    }

    /// Cuts the voxel and patch rows and what bounds them among `ins` to the lanes the op about
    /// to run runs for, a clip or a picture of another lane an empty one. Returns what each cut one held.
    fn cut(&mut self, ins: &[ValueId]) -> Vec<(ValueId, Held, Option<Vec<usize>>)> {
        let mut whole = Vec::new();
        let Some(rows) = self.rows else {
            return whole;
        };
        if self.live.iter().all(|&l| l) {
            return whole;
        }
        for &v in ins {
            let at = v.0 as usize;
            if whole.iter().any(|(o, ..)| *o == v) {
                continue;
            }
            let Some(held) = &self.vals[at] else {
                continue;
            };
            let cut = if let (Some(over), Held::Ints { rows: n, width, v }) =
                (self.grid_of(v), held)
            {
                let mut v = v.clone();
                for (clip, &l) in v.chunks_mut(4).zip(&rows.clip) {
                    if !self.live[l] {
                        clip[..3].fill(0);
                    }
                }
                if over {
                    offsets(&mut v);
                }
                let (rows, width) = (*n, *width);
                (Held::Ints { rows, width, v }, None)
            } else if let (true, Held::Ints { rows: n, width, v }) = (self.bounds_patches(v), held)
            {
                let v = bounds_of(v, &rows.patches, &self.live);
                let (rows, width) = (*n, *width);
                (Held::Ints { rows, width, v }, None)
            } else if let Some(span) = &self.spans[at] {
                let live = |l: usize| self.live[l].then_some((held, &span[..]));
                let Some((cut, span)) = joined(span.len(), live) else {
                    continue;
                };
                (cut, Some(span))
            } else {
                continue;
            };
            let held = self.vals[at].replace(cut.0);
            let span = std::mem::replace(&mut self.spans[at], cut.1);
            whole.extend(held.map(|held| (v, held, span)));
        }
        whole
    }

    /// The rows of each lane in `o`, which an op made of `ins`: those of the voxel rows or the
    /// grid it read that hold as many.
    fn spanned(&self, o: ValueId, ins: &[ValueId]) -> Option<Vec<usize>> {
        media_axis(&self.trace.values[o.0 as usize].ty)?;
        let made = match self.vals[o.0 as usize].as_ref()? {
            Held::Floats { rows, .. } | Held::Ints { rows, .. } => *rows,
            Held::Opaque => return None,
        };
        let rows = self.rows?;
        ins.iter()
            .filter_map(|&v| match self.grid_of(v) {
                Some(true) => {
                    let mut span = vec![0; rows.words.len()];
                    for (clip, &l) in clips(self.ints(v).ok()?.v).iter().zip(&rows.clip) {
                        span[l] = clip.rows();
                    }
                    Some(span)
                }
                Some(false) => None,
                None => self.spans[v.0 as usize].clone(),
            })
            .find_map(|span| {
                // as many rows, or a fold of them
                let of = span.iter().sum::<usize>();
                let fold = of.checked_div(made).unwrap_or(1);
                let folds = fold > 0 && made * fold == of && span.iter().all(|n| n % fold == 0);
                folds.then(|| span.iter().map(|n| n / fold).collect())
            })
    }

    /// The permutation the token rows `op` makes of `ins` lie in, where they are packed
    /// ([`Gather::PackRows`]): the one the rows it reads lie in, a gather's rows its index's.
    fn order(&self, op: &poem_ir::Operation, ins: &[ValueId]) -> Option<ValueId> {
        let of = |v: ValueId| self.packed[v.0 as usize];
        match op {
            poem_ir::Operation::Gather(op) => match *op {
                Gather::PackRows { perm, .. } => Some(perm),
                Gather::UnpackRows { .. } => None,
                Gather::Rows { rows, .. } => of(rows),
                Gather::GroupRows { lanes, .. } | Gather::GroupFirst { lanes, .. } => of(lanes),
                _ => ins.iter().find_map(|&v| of(v)),
            },
            poem_ir::Operation::Attn(Attn::Ragged { q, .. }) => of(*q),
            _ => ins.iter().find_map(|&v| of(v)),
        }
    }

    /// The lane row `r` of value `v` is of, if its rows are a lane's.
    pub(super) fn lane_of(&self, v: ValueId, r: usize) -> Option<usize> {
        let ty = &self.trace.values[v.0 as usize].ty;
        let tokens = matches!(ty, Ty::Tensor { shape, .. } if shape.first() == Some(&Dim::Tokens));
        let r = match self.packed[v.0 as usize] {
            Some(perm) if tokens => usize::try_from(*self.ints(perm).ok()?.v.get(r)?).ok()?,
            _ => r,
        };
        self.rows?.lane(ty, r)
    }

    /// Whether row `r` of `v`, which the op running makes, is a lane's its guard keeps from:
    /// what such a row reads is nothing's.
    pub(super) fn dead(&self, v: ValueId, r: usize) -> bool {
        self.lane_of(v, r).is_some_and(|l| !self.live[l])
    }

    /// `v` as it is held now, node `at`'s input or output.
    fn captured(&self, at: usize, input: bool, v: ValueId) -> Option<Captured> {
        let (rows, width, values) = match self.held(v).ok()? {
            Held::Floats { rows, width, v } => (*rows, *width, Values::F32(v.as_ref().clone())),
            Held::Ints { rows, width, v } => (*rows, *width, Values::I32(v.clone())),
            Held::Opaque => return None,
        };
        Some(Captured {
            node: at,
            input,
            value: v,
            rows,
            width,
            values,
        })
    }

    /// A merge `v` (in a stream step) as a value: each row from the arm its lane's word takes.
    pub(super) fn materialize(&mut self, v: ValueId) -> Result<(), String> {
        let Some(rows) = self.rows else {
            return Ok(());
        };
        let Def::Merge(arms) = &self.trace.values[v.0 as usize].def else {
            return Ok(());
        };
        if self.vals[v.0 as usize].is_some() {
            return Ok(());
        }
        for &(a, _) in arms {
            self.materialize(a)?;
        }
        if media_axis(&self.trace.values[v.0 as usize].ty).is_some() {
            let arm = |l: usize| {
                let of = |a: &ValueId| {
                    let held = self.vals[a.0 as usize].as_ref()?;
                    Some((held, self.spans[a.0 as usize].as_deref()?))
                };
                (arms.iter())
                    .filter(|(_, g)| g.holds(rows.words[l]))
                    .find_map(|(a, _)| of(a))
            };
            let made = (0..rows.words.len()).any(|l| arm(l).is_some());
            if let Some((held, span)) = made.then(|| joined(rows.words.len(), arm)).flatten() {
                self.vals[v.0 as usize] = Some(held);
                self.spans[v.0 as usize] = Some(span);
            }
            return Ok(());
        }
        self.packed[v.0 as usize] = arms.iter().find_map(|(a, _)| self.packed[a.0 as usize]);
        let held: Vec<Option<&Held>> = arms
            .iter()
            .map(|(a, _)| self.vals[a.0 as usize].as_ref())
            .collect();
        let Some(first) = held.iter().flatten().next() else {
            return Ok(());
        };
        let pick = |r: usize| {
            let lane = self.lane_of(v, r);
            arms.iter()
                .zip(&held)
                .position(|((_, g), h)| h.is_some() && lane.is_none_or(|l| g.holds(rows.words[l])))
        };
        let mut merged = match first {
            Held::Floats { rows: n, width, .. } => {
                let (n, width) = (*n, *width);
                let mut out = vec![f32::NAN; n * width];
                for r in 0..n {
                    if let Some(Some(Held::Floats { v, .. })) = pick(r).map(|i| held[i])
                        && v.len() >= (r + 1) * width
                    {
                        out[r * width..(r + 1) * width].copy_from_slice(&v[r * width..][..width]);
                    }
                }
                Held::Floats {
                    rows: n,
                    width,
                    v: std::sync::Arc::new(out),
                }
            }
            Held::Ints { rows: n, width, .. } => {
                let (n, width) = (*n, *width);
                let mut out = vec![-1; n * width];
                for r in 0..n {
                    if let Some(Some(Held::Ints { v, .. })) = pick(r).map(|i| held[i])
                        && v.len() >= (r + 1) * width
                    {
                        out[r * width..(r + 1) * width].copy_from_slice(&v[r * width..][..width]);
                    }
                }
                Held::Ints {
                    rows: n,
                    width,
                    v: out,
                }
            }
            Held::Opaque => Held::Opaque,
        };
        if let (Some(true), Held::Ints { v, .. }) = (self.grid_of(v), &mut merged) {
            offsets(v);
        }
        self.vals[v.0 as usize] = Some(merged);
        Ok(())
    }

    /// Output `o` of a node only some lanes run: the other lanes' rows NaN, or what the node
    /// found in `into` where it writes in place.
    fn keep(&mut self, o: ValueId, live: &[bool], into: Option<ValueId>) {
        if media_axis(&self.trace.values[o.0 as usize].ty).is_some() {
            // The rows it made are its own lanes'; the others' stand as it found them.
            let of = |v: ValueId| {
                let held = self.vals[v.0 as usize].as_ref()?;
                Some((held, self.spans[v.0 as usize].as_deref()?))
            };
            let kept = into.and_then(|i| {
                of(o).and(of(i))?;
                joined(live.len(), |l| if live[l] { of(o) } else { of(i) })
            });
            if let Some((held, span)) = kept {
                self.vals[o.0 as usize] = Some(held);
                self.spans[o.0 as usize] = Some(span);
            }
            return;
        }
        let found = into.and_then(|i| self.vals[i.0 as usize].clone());
        let of = match &self.vals[o.0 as usize] {
            Some(Held::Floats { rows, .. } | Held::Ints { rows, .. }) => *rows,
            _ => return,
        };
        let dead: Vec<bool> = (0..of)
            .map(|r| self.lane_of(o, r).is_some_and(|l| !live[l]))
            .collect();
        let dead = |r: usize| dead[r];
        let Some(held) = self.vals[o.0 as usize].as_mut() else {
            return;
        };
        match held {
            Held::Floats { rows: n, width, v } => {
                let v = std::sync::Arc::make_mut(v);
                for r in (0..*n).filter(|&r| dead(r)) {
                    let row = &mut v[r * *width..(r + 1) * *width];
                    match &found {
                        Some(Held::Floats { v: f, width: w, .. })
                            if w == width && f.len() >= (r + 1) * *w =>
                        {
                            row.copy_from_slice(&f[r * *w..(r + 1) * *w]);
                        }
                        _ => row.fill(f32::NAN),
                    }
                }
            }
            Held::Ints { rows: n, width, v } => {
                for r in (0..*n).filter(|&r| dead(r)) {
                    v[r * *width..(r + 1) * *width].fill(-1);
                }
            }
            Held::Opaque => {}
        }
    }

    pub(super) fn elemwise_more(&mut self, op: &Elemwise) -> Result<(), String> {
        match *op {
            // T5's bucketed relative bias: each head's row over the distances
            // `-(max_len - 1) ..= max_len - 1`
            Elemwise::RelativeBucketBias {
                embedding,
                max_len,
                num_buckets,
                max_distance,
                bidirectional,
                y,
            } => {
                let e = self.floats(embedding)?;
                let heads = e.width;
                let buckets = if bidirectional {
                    num_buckets / 2
                } else {
                    num_buckets
                } as i32;
                let exact = buckets / 2;
                let log_ratio = (f64::from(max_distance) / f64::from(exact)).ln() as f32;
                let bucket = |d: i32| -> usize {
                    let (base, n) = if bidirectional {
                        (if d > 0 { buckets } else { 0 }, d.abs())
                    } else {
                        (0, (-d).max(0))
                    };
                    let b = if n < exact {
                        n
                    } else {
                        let x =
                            (n as f32 / exact as f32).ln() / log_ratio * (buckets - exact) as f32;
                        (exact + x as i32).min(buckets - 1)
                    };
                    (base + b) as usize
                };
                let span = 2 * max_len as usize - 1;
                let mut out = vec![0.0f32; heads * span];
                for c in 0..span {
                    let b = bucket(c as i32 - (max_len as i32 - 1));
                    for h in 0..heads {
                        out[h * span + c] = e.v[b * heads + h];
                    }
                }
                self.put(y, heads, out)
            }
            Elemwise::Binary { x, y, op, z }
                if matches!(
                    &self.trace.values[z.0 as usize].ty,
                    Ty::Tensor {
                        dtype: Dtype::I32,
                        ..
                    }
                ) =>
            {
                // Rows of ints (a token's bounds): each pair at its row and
                // column, a one-column side read across its row.
                let (xs, ys) = (self.ints(x)?, self.ints(y)?);
                let rows = xs.rows.max(ys.rows);
                let width = xs.width.max(ys.width);
                let at = |side: &super::Ints<'_>, t: usize, c: usize| -> i32 {
                    let r = if side.rows == 1 { 0 } else { t };
                    let c = if side.width == 1 { 0 } else { c };
                    side.v[r * side.width + c]
                };
                let mut out = Vec::with_capacity(rows * width);
                for t in 0..rows {
                    for c in 0..width {
                        let (a, b) = (at(&xs, t, c), at(&ys, t, c));
                        out.push(match op {
                            BinaryOp::Add => a.wrapping_add(b),
                            BinaryOp::Sub => a.wrapping_sub(b),
                            BinaryOp::Mul => a.wrapping_mul(b),
                            BinaryOp::Max => a.max(b),
                            BinaryOp::Min => a.min(b),
                            other => {
                                return Err(format!(
                                    "an i32 `{other:?}` this engine has no rows for"
                                ));
                            }
                        });
                    }
                }
                self.put_ints(z, rows, width, out);
                Ok(())
            }
            Elemwise::Binary { x, y, op, z } => {
                let is_const_row = |id: ValueId| -> Result<bool, String> {
                    let decl = &self.trace.values[self.resolve(id)?.0 as usize];
                    Ok(matches!(decl.def, Def::Weight(_))
                        || matches!(
                            &decl.ty,
                            Ty::Tensor { shape, .. }
                                if matches!(
                                    shape.as_slice(),
                                    [Dim::Const(_)] | [Dim::Const(1), Dim::Const(_)]
                                )
                        ))
                };
                let x_is_w = is_const_row(x)?;
                let y_is_w = is_const_row(y)?;
                let (xs, ys) = (self.floats(x)?, self.floats(y)?);
                let (xr, xw) = if x_is_w {
                    (1, xs.v.len())
                } else {
                    (xs.rows, xs.width)
                };
                let (yr, yw) = if y_is_w {
                    (1, ys.v.len())
                } else {
                    (ys.rows, ys.width)
                };
                let rows = if xr == 0 || yr == 0 { 0 } else { xr.max(yr) };
                let width = xw.max(yw);
                let fetch = |b_rows: usize,
                             b_width: usize,
                             is_w: bool,
                             v: &[f32],
                             t: usize,
                             c: usize|
                 -> f32 {
                    let r = if b_rows == 1 { 0 } else { t };
                    let col = if b_width == 1 {
                        0
                    } else if b_width == width {
                        c
                    } else if is_w {
                        c % b_width
                    } else {
                        c / (width / b_width)
                    };
                    v[r * b_width + col]
                };
                let mut out = Vec::with_capacity(rows * width);
                for t in 0..rows {
                    for c in 0..width {
                        let a = fetch(xr, xw, x_is_w, xs.v, t, c);
                        let b = fetch(yr, yw, y_is_w, ys.v, t, c);
                        out.push(match op {
                            BinaryOp::Add => a + b,
                            BinaryOp::Sub => a - b,
                            BinaryOp::Mul => a * b,
                            BinaryOp::Div => a / b,
                            BinaryOp::Mod => a - b * (a / b).floor(),
                            BinaryOp::Max => a.max(b),
                            BinaryOp::Min => a.min(b),
                            BinaryOp::Pow => a.powf(b),
                            BinaryOp::Gt => f32::from(a > b),
                            BinaryOp::Ge => f32::from(a >= b),
                            BinaryOp::Eq => f32::from(a == b),
                            BinaryOp::Ne => f32::from(a != b),
                            BinaryOp::Lt => f32::from(a < b),
                            BinaryOp::Le => f32::from(a <= b),
                        });
                    }
                }
                self.put(z, rows, out)
            }
            Elemwise::Unary { x, op, y } => {
                let xs = self.floats(x)?;
                let out = xs
                    .v
                    .iter()
                    .map(|&v| match op {
                        poem_ir::UnaryOp::Exp => v.exp(),
                        poem_ir::UnaryOp::Log => v.ln(),
                        poem_ir::UnaryOp::Recip => 1.0 / v,
                        poem_ir::UnaryOp::Sin => v.sin(),
                        poem_ir::UnaryOp::Cos => v.cos(),
                        poem_ir::UnaryOp::Atan => v.atan(),
                        poem_ir::UnaryOp::Sqrt => v.sqrt(),
                        poem_ir::UnaryOp::Rsqrt => 1.0 / v.sqrt(),
                        poem_ir::UnaryOp::Tanh => v.tanh(),
                        poem_ir::UnaryOp::Erf => {
                            let s = if v < 0.0 { -1.0 } else { 1.0 };
                            let a = v.abs();
                            let t = 1.0 / (1.0 + 0.327_591_1 * a);
                            let poly = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t
                                - 0.284_496_74)
                                * t
                                + 0.254_829_6)
                                * t;
                            s * (1.0 - poly * (-a * a).exp())
                        }
                        poem_ir::UnaryOp::Floor => v.floor(),
                        poem_ir::UnaryOp::Neg => -v,
                        poem_ir::UnaryOp::Abs => v.abs(),
                        poem_ir::UnaryOp::Sign => {
                            if v > 0.0 {
                                1.0
                            } else if v < 0.0 {
                                -1.0
                            } else {
                                0.0
                            }
                        }
                        poem_ir::UnaryOp::Sigmoid => 1.0 / (1.0 + (-v).exp()),
                        poem_ir::UnaryOp::Silu => v * sigmoid(v),
                        poem_ir::UnaryOp::Gelu { tanh: true } => {
                            0.5 * v * (1.0 + (0.797_884_6 * (v + 0.044_715 * v * v * v)).tanh())
                        }
                        poem_ir::UnaryOp::Gelu { tanh: false } => {
                            0.5 * v * (1.0 + erf(v * std::f32::consts::FRAC_1_SQRT_2))
                        }
                    })
                    .collect();
                let rows = xs.rows;
                self.put(y, rows, out)
            }
            Elemwise::Select { cond, a, b, y } => {
                let (cs, as_, bs) = (self.floats(cond)?, self.floats(a)?, self.floats(b)?);
                let rows = if cs.rows == 0 || as_.rows == 0 || bs.rows == 0 {
                    0
                } else {
                    cs.rows.max(as_.rows).max(bs.rows)
                };
                let width = cs.width.max(as_.width).max(bs.width);
                let fetch = |b_rows: usize, b_width: usize, v: &[f32], t: usize, c: usize| -> f32 {
                    let r = if b_rows == 1 { 0 } else { t };
                    let col = if b_width == 1 {
                        0
                    } else if b_width == width {
                        c
                    } else {
                        c / (width / b_width)
                    };
                    v[r * b_width + col]
                };
                let mut out = Vec::with_capacity(rows * width);
                for t in 0..rows {
                    for c in 0..width {
                        out.push(if fetch(cs.rows, cs.width, cs.v, t, c) != 0.0 {
                            fetch(as_.rows, as_.width, as_.v, t, c)
                        } else {
                            fetch(bs.rows, bs.width, bs.v, t, c)
                        });
                    }
                }
                self.put(y, rows, out)
            }
            Elemwise::Fill {
                like,
                width,
                value,
                y,
            } => {
                let rows = self.rows_of(like)?;
                self.put(y, rows, vec![value; rows * width as usize])
            }
            Elemwise::Cast { x, y } => {
                let to_ints = matches!(
                    self.trace.values[y.0 as usize].ty,
                    Ty::Tensor {
                        dtype: poem_ir::Dtype::I32
                            | poem_ir::Dtype::I64
                            | poem_ir::Dtype::U32
                            | poem_ir::Dtype::U64,
                        ..
                    }
                );
                if to_ints {
                    // floats to integers truncate toward zero, as a
                    // device's conversion does; integers stay as they are
                    let (rows, width, v) = match self.floats(x) {
                        Ok(xs) => (xs.rows, xs.width, xs.v.iter().map(|&f| f as i32).collect()),
                        Err(_) => {
                            let xs = self.ints(x)?;
                            (xs.rows, xs.width, xs.v.to_vec())
                        }
                    };
                    self.put_ints(y, rows, width, v);
                    Ok(())
                } else if let Ok(xs) = self.floats(x) {
                    let rows = xs.rows;
                    let v = xs.v.to_vec();
                    self.put(y, rows, v)
                } else {
                    let xs = self.ints(x)?;
                    let rows = xs.rows;
                    let v: Vec<f32> = xs.v.iter().map(|&i| i as f32).collect();
                    self.put(y, rows, v)
                }
            }
            Elemwise::Reduce { x, op, axis, y } => {
                let xs = self.floats(x)?;
                let combine = |acc: f32, v: f32| match op {
                    poem_ir::ReduceOp::Sum => acc + v,
                    poem_ir::ReduceOp::Max => acc.max(v),
                    poem_ir::ReduceOp::Min => acc.min(v),
                };
                let init = match op {
                    poem_ir::ReduceOp::Sum => 0.0f32,
                    poem_ir::ReduceOp::Max => f32::NEG_INFINITY,
                    poem_ir::ReduceOp::Min => f32::INFINITY,
                };
                let mut out = Vec::new();
                match axis {
                    poem_ir::ReduceAxis::Row => {
                        for t in 0..xs.rows {
                            let acc = xs.row(t).iter().copied().fold(init, combine);
                            out.push(acc);
                        }
                    }
                    poem_ir::ReduceAxis::Head(d) => {
                        let d = d as usize;
                        for t in 0..xs.rows {
                            for chunk in xs.row(t).chunks_exact(d) {
                                out.push(chunk.iter().copied().fold(init, combine));
                            }
                        }
                    }
                    poem_ir::ReduceAxis::Stride(s) => {
                        let s = s as usize;
                        let lanes = xs.width / s;
                        for t in 0..xs.rows {
                            let row = xs.row(t);
                            for col in 0..s {
                                let mut acc = init;
                                for m in 0..lanes {
                                    acc = combine(acc, row[m * s + col]);
                                }
                                out.push(acc);
                            }
                        }
                    }
                }
                let rows = xs.rows;
                self.put(y, rows, out)
            }
            Elemwise::Iota { like, width, y } => {
                let rows = self.rows_of(like)?;
                let w = width as usize;
                let mut out = Vec::with_capacity(rows * w);
                for _ in 0..rows {
                    for c in 0..w {
                        out.push(c as f32);
                    }
                }
                self.put(y, rows, out)
            }
            Elemwise::Peer { x, at, y } => {
                let ats = self.floats(at)?;
                let (rows, cols) = (ats.rows, ats.width);
                // each number's place in `x`, laid row after row
                let of = |width: usize| -> Vec<usize> {
                    (ats.v.iter().enumerate())
                        .map(|(i, &c)| i / cols * width + (c as usize).min(width.saturating_sub(1)))
                        .collect()
                };
                if let Held::Ints { width, v, .. } = self.held(x)? {
                    let out = of(*width).into_iter().map(|at| v[at]).collect();
                    self.put_ints(y, rows, cols, out);
                    return Ok(());
                }
                let xs = self.floats(x)?;
                let out = of(xs.width).into_iter().map(|at| xs.v[at]).collect();
                self.put(y, rows, out)
            }
            Elemwise::RopeAxes {
                x,
                positions,
                dims,
                thetas,
                form,
                rotary_dim,
                head_dim,
                x_out,
            } => {
                let (xs, pos) = (self.floats(x)?, self.floats(positions)?);
                let (hd, angles) = (head_dim as usize, rotary_dim as usize / 2);
                let mut v = xs.v.to_vec();
                if form == RopeForm::SplitLadder {
                    // the row's pairs, head after head, handed to the axes in turn past the pad
                    let n = dims.iter().take_while(|d| **d != 0).count();
                    let heads = xs.width / hd;
                    let span: usize = dims[..n].iter().map(|&d| d as usize).sum();
                    let pad = (heads * rotary_dim as usize).saturating_sub(span) / 2;
                    let ladder = dims[0] as usize / 2;
                    for t in 0..xs.rows {
                        for idx in pad..heads * angles {
                            let slot = idx - pad;
                            let (axis, f) = (slot % n, slot / n);
                            let e = if ladder > 1 {
                                f as f32 / (ladder - 1) as f32
                            } else {
                                0.0
                            };
                            let a = pos.v[t * pos.width + axis] * thetas[axis].powf(e);
                            let (sin, cos) = a.sin_cos();
                            let base = t * xs.width + (idx / angles) * hd;
                            let (lo, hi) = (base + idx % angles, base + idx % angles + angles);
                            let (p, q) = (xs.v[lo], xs.v[hi]);
                            v[lo] = p.mul_add(cos, -(q * sin));
                            v[hi] = q.mul_add(cos, p * sin);
                        }
                    }
                    let rows = xs.rows;
                    return self.put(x_out, rows, v);
                }
                if form == RopeForm::InterleavedTiled {
                    // adjacent pairs, channel `k` of a block at the angle `k mod block/2`
                    for t in 0..xs.rows {
                        for head in 0..xs.width / hd {
                            let base = t * xs.width + head * hd;
                            let mut first = 0;
                            for (axis, &block) in dims.iter().enumerate() {
                                let block = block as usize;
                                let turn = |k: usize| {
                                    let freq = f64::from(thetas[axis])
                                        .powf(-2.0 * (k % (block / 2)) as f64 / block as f64);
                                    let angle = f64::from(pos.v[t * pos.width + axis]) * freq;
                                    (angle.sin() as f32, angle.cos() as f32)
                                };
                                for k in (0..block).step_by(2) {
                                    let (lo, hi) = (base + first + k, base + first + k + 1);
                                    let (a, b) = (xs.v[lo], xs.v[hi]);
                                    let ((s0, c0), (s1, c1)) = (turn(k), turn(k + 1));
                                    v[lo] = a.mul_add(c0, -(b * s0));
                                    v[hi] = b.mul_add(c1, a * s1);
                                }
                                first += block;
                            }
                        }
                    }
                    let rows = xs.rows;
                    return self.put(x_out, rows, v);
                }
                for t in 0..xs.rows {
                    for head in 0..xs.width / hd {
                        let base = t * xs.width + head * hd;
                        let (mut first_angle, mut first_channel) = (0, 0);
                        for (axis, &block) in dims.iter().enumerate() {
                            let block = block as usize;
                            for within in 0..block / 2 {
                                // the angle in f64, as diffusers' tables are made
                                let freq = f64::from(thetas[axis])
                                    .powf(-2.0 * within as f64 / block as f64);
                                let angle = f64::from(pos.v[t * pos.width + axis]) * freq;
                                let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
                                let (lo, hi) = match form {
                                    RopeForm::Interleaved => {
                                        (first_channel + 2 * within, first_channel + 2 * within + 1)
                                    }
                                    RopeForm::Neox => {
                                        (first_angle + within, first_angle + within + angles)
                                    }
                                    RopeForm::Split => {
                                        (first_channel + within, first_channel + block / 2 + within)
                                    }
                                    RopeForm::SplitLadder | RopeForm::InterleavedTiled => {
                                        unreachable!("turned above")
                                    }
                                };
                                let (a, b) = (xs.v[base + lo], xs.v[base + hi]);
                                v[base + lo] = a.mul_add(cos, -(b * sin));
                                v[base + hi] = b.mul_add(cos, a * sin);
                            }
                            first_angle += block / 2;
                            first_channel += block;
                        }
                    }
                }
                let rows = xs.rows;
                self.put(x_out, rows, v)
            }
            _ => Err(format!("`{}` has no host forward", Operands::name(op))),
        }
    }

    pub(super) fn gather_more(&mut self, op: &Gather) -> Result<(), String> {
        match op {
            Gather::PackRows { x, perm, y } | Gather::UnpackRows { x, perm, y } => {
                let pack = matches!(op, Gather::PackRows { .. });
                let (xs, p) = (self.floats(*x)?, self.ints(*perm)?);
                let w = xs.width;
                let mut out = vec![f32::NAN; p.rows * w];
                for (r, &to) in p.v.iter().enumerate() {
                    let to = usize::try_from(to).map_err(|_| "a negative row in a permutation")?;
                    let (src, dst) = if pack { (to, r) } else { (r, to) };
                    if src < xs.rows && dst < p.rows {
                        out[dst * w..(dst + 1) * w].copy_from_slice(xs.row(src));
                    }
                }
                let rows = p.rows;
                self.put(*y, rows, out)
            }
            // (a group's first packed row, zeros where it has none: the GPU kernel's rule)
            Gather::GroupFirst {
                x,
                csr,
                groups,
                lanes,
                y,
            } => {
                let xs = self.floats(*x)?;
                let (w, xr) = (xs.width, xs.rows);
                let xv = xs.v.to_vec();
                let c = self.ints(*csr)?.v.to_vec();
                let g = self.ints(*groups)?.v.to_vec();
                let l = self.ints(*lanes)?;
                let rows = l.rows;
                let lv = l.v.to_vec();
                let mut out = vec![0.0f32; rows * w];
                for (row, &ln) in lv.iter().enumerate() {
                    let gi = usize::try_from(ln).ok().and_then(|ln| g.get(ln).copied());
                    let first = gi
                        .and_then(|gi| usize::try_from(gi).ok())
                        .and_then(|gi| (gi + 1 < c.len() && c[gi + 1] > c[gi]).then_some(c[gi]));
                    if let Some(f) = first.and_then(|f| usize::try_from(f).ok())
                        && f < xr
                    {
                        out[row * w..(row + 1) * w].copy_from_slice(&xv[f * w..(f + 1) * w]);
                    }
                }
                self.put(*y, rows, out)
            }
            // (each lane's rows pooled to one; zeros for a lane of none: the CUDA kernel's rule)
            Gather::SegmentPool { x, csr, pooling, y } => {
                let xs = self.floats(*x)?;
                let (w, xr) = (xs.width, xs.rows);
                let xv = xs.v.to_vec();
                let c = self.ints(*csr)?.v.to_vec();
                let lanes = c.len().saturating_sub(1);
                let at = |i: usize| usize::try_from(c[i]).unwrap_or(0).min(xr);
                let mut out = vec![0.0f32; lanes * w];
                for (l, o) in out.chunks_exact_mut(w.max(1)).enumerate().take(lanes) {
                    let (lo, hi) = (at(l), at(l + 1));
                    if hi <= lo {
                        continue;
                    }
                    let row = |r: usize| &xv[r * w..(r + 1) * w];
                    match pooling {
                        Pooling::First => o.copy_from_slice(row(lo)),
                        Pooling::Last => o.copy_from_slice(row(hi - 1)),
                        Pooling::Mean => {
                            for r in lo..hi {
                                for (acc, v) in o.iter_mut().zip(row(r)) {
                                    *acc += v;
                                }
                            }
                            let n = (hi - lo) as f32;
                            o.iter_mut().for_each(|acc| *acc /= n);
                        }
                    }
                }
                self.put(*y, lanes, out)
            }
            Gather::GroupRows {
                csr,
                groups,
                lanes,
                y,
            } => {
                let c = self.ints(*csr)?.v.to_vec();
                let g = self.ints(*groups)?.v.to_vec();
                let l = self.ints(*lanes)?;
                let rows = l.rows;
                let lv = l.v.to_vec();
                let out: Vec<f32> = lv
                    .iter()
                    .map(|&ln| {
                        usize::try_from(ln)
                            .ok()
                            .and_then(|ln| g.get(ln).copied())
                            .and_then(|gi| usize::try_from(gi).ok())
                            .filter(|&gi| gi + 1 < c.len())
                            .map_or(0.0, |gi| (c[gi + 1] - c[gi]) as f32)
                    })
                    .collect();
                self.put(*y, rows, out)
            }
            Gather::ConcatCols { xs, y } if xs.iter().all(|&x| self.ints(x).is_ok()) => {
                let parts = xs
                    .iter()
                    .map(|&x| self.ints(x))
                    .collect::<Result<Vec<_>, _>>()?;
                let rows = parts.first().map_or(0, |p| p.rows);
                let width = parts.iter().map(|p| p.width).sum();
                let out = (0..rows)
                    .flat_map(|t| parts.iter().flat_map(move |p| p.row(t)))
                    .copied()
                    .collect();
                self.put_ints(*y, rows, width, out);
                Ok(())
            }
            Gather::ConcatCols { xs, y } => {
                let parts = xs
                    .iter()
                    .map(|&x| self.floats(x).map(|r| (r.rows, r.width, r.v.to_vec())))
                    .collect::<Result<Vec<_>, _>>()?;
                let rows = parts.first().map_or(0, |p| p.0);
                let mut out = Vec::new();
                for t in 0..rows {
                    for (_, w, v) in &parts {
                        out.extend_from_slice(&v[t * w..(t + 1) * w]);
                    }
                }
                self.put(*y, rows, out)
            }
            Gather::NgramIds {
                ids,
                state,
                eos,
                mults,
                primes,
                offsets,
                heads_per_ngram,
                map,
                ngram_ids,
            } => self.ngram_ids(
                *ids,
                *state,
                *eos as i32,
                [mults, primes, offsets],
                *heads_per_ngram as usize,
                *map,
                *ngram_ids,
            ),
            _ => self.pictures(op),
        }
    }

    pub(super) fn attn_more(&mut self, op: &Attn) -> Result<(), String> {
        match *op {
            // each segment's queries over its own keys and values: a ragged attention whose
            // queries and keys share their bounds, a row outside every segment zero
            Attn::Dense {
                q,
                k,
                v,
                segments,
                head_dim,
                sm_scale,
                o,
            } => {
                let kv_heads = (self.floats(k)?.width / (head_dim as usize).max(1)) as u32;
                self.attn_more(&Attn::Ragged {
                    q,
                    k,
                    v,
                    q_indptr: segments,
                    kv_indptr: segments,
                    mask: RaggedMask::None,
                    head_dim,
                    kv_heads,
                    sm_scale,
                    o,
                })
            }
            // each voxel row over its clip's (or its frames') rows: one head as wide as the row
            Attn::Voxel {
                q,
                k,
                v,
                grid,
                segment,
                sm_scale,
                o,
            } => {
                let (qs, ks, vs) = (self.floats(q)?, self.floats(k)?, self.floats(v)?);
                let g = clips(self.ints(grid)?.v);
                let (c, rows) = (qs.width, qs.rows);
                // each voxel row's keys: the rows of its segment of its clip
                let mut keys = vec![None; rows];
                for clip in &g {
                    for (r, key) in keys
                        .iter_mut()
                        .enumerate()
                        .take(clip.off + clip.rows())
                        .skip(clip.off)
                    {
                        let (b, e) = segment
                            .bounds(
                                [clip.t as u32, clip.h as u32, clip.w as u32],
                                (r - clip.off) as u32,
                            )
                            .ok_or("a voxel row outside its clip")?;
                        *key = Some((clip.off + b as usize, clip.off + e as usize));
                    }
                }
                let widest = keys.iter().flatten().map(|&(b, e)| e - b).max();
                let mut out = vec![0.0f32; rows * c];
                let fill = |(): &mut (), r: usize, o_row: &mut [f32]| {
                    let Some((b, e)) = keys[r] else {
                        return;
                    };
                    let scores: Vec<f32> = (b..e)
                        .map(|j| dot(qs.row(r), ks.row(j)) * sm_scale)
                        .collect();
                    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let wts: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                    let den: f32 = wts.iter().sum();
                    for (wt, j) in wts.iter().zip(b..e) {
                        for (acc, x) in o_row.iter_mut().zip(vs.row(j)) {
                            *acc += wt * x;
                        }
                    }
                    for x in o_row.iter_mut() {
                        *x /= den;
                    }
                };
                super::par::rows(&mut out, c, 2 * c * widest.unwrap_or(0), || (), fill);
                self.put(o, rows, out)
            }
            // each voxel row over the box around it, a head at a time
            Attn::VoxelWindow {
                q,
                k,
                v,
                grid,
                window,
                head_dim,
                sm_scale,
                o,
            } => {
                let (qs, ks, vs) = (self.floats(q)?, self.floats(k)?, self.floats(v)?);
                let g = clips(self.ints(grid)?.v);
                let rows = qs.rows;
                let box_of = VoxelBox {
                    window: window.map(|w| w as usize),
                    head_dim: (head_dim as usize).max(1),
                    sm_scale,
                };
                let out = box_of.strip([qs.v, ks.v, vs.v], qs.width, &g, 0..rows)?;
                self.put(o, rows, out)
            }
            // each channel of a clip over its group's channels, scored over the clip's rows
            Attn::Channel {
                q,
                k,
                v,
                grid,
                head_dim,
                o,
            } => {
                let (qs, ks, vs) = (self.floats(q)?, self.floats(k)?, self.floats(v)?);
                let g = clips(self.ints(grid)?.v);
                let (c, rows, d) = (qs.width, qs.rows, (head_dim as usize).max(1));
                let mut out = vec![0.0f32; rows * c];
                for clip in &g {
                    let held = clip.off..clip.off + clip.rows();
                    if held.end > rows {
                        return Err("a voxel row outside its clip".into());
                    }
                    let scale = 1.0 / (clip.rows().max(1) as f32).sqrt();
                    for i in 0..c {
                        let group = i / d * d..(i / d + 1) * d;
                        let mut scores = vec![0.0f32; d];
                        for r in held.clone() {
                            let x = qs.row(r)[i];
                            for (s, y) in scores.iter_mut().zip(&ks.row(r)[group.clone()]) {
                                *s += x * y;
                            }
                        }
                        let scores: Vec<f32> = scores.iter().map(|s| s * scale).collect();
                        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let wts: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                        let den: f32 = wts.iter().sum();
                        for r in held.clone() {
                            out[r * c + i] = dot(&wts, &vs.row(r)[group.clone()]) / den;
                        }
                    }
                }
                self.put(o, rows, out)
            }
            // Transformer-XL relative-position attention, each head of each row over its
            // clip's keys (or its chunks'): the reference the CUDA kernel answers
            Attn::RelPos {
                q,
                k,
                v,
                grid,
                rel_k,
                bias_u,
                bias_v,
                heads,
                sm_scale,
                base,
                chunks,
                o,
            } => {
                let (qs, ks, vs) = (self.floats(q)?, self.floats(k)?, self.floats(v)?);
                let (w, u, vb) = (
                    self.floats(rel_k)?,
                    self.floats(bias_u)?,
                    self.floats(bias_v)?,
                );
                let g = clips(self.ints(grid)?.v);
                let (c, rows) = (qs.width, qs.rows);
                let heads = heads as usize;
                let d = c / heads.max(1);
                if heads * d != c || w.v.len() != c * c || u.v.len() != c || vb.v.len() != c {
                    return Err(format!(
                        "`attn.rel_pos`: {c}-wide rows against {heads} heads, a {} position \
                         projection and {} + {} bias values",
                        w.v.len(),
                        u.v.len(),
                        vb.v.len()
                    ));
                }
                let longest = g.iter().map(|clip| clip.rows()).max().unwrap_or(0);
                let rel = rel_pos_table(w.v, c, base, longest);
                let mut out = vec![0.0f32; rows * c];
                for clip in &g {
                    let n = clip.rows();
                    for i in 0..n {
                        let r = clip.off + i;
                        if r >= rows {
                            return Err("a voxel row outside its clip".into());
                        }
                        let (b, e) = poem_ir::Chunks::bounds(chunks, n as u32, i as u32);
                        let (b, e) = (clip.off + b as usize, clip.off + e as usize);
                        for h in 0..heads {
                            let cols = h * d..(h + 1) * d;
                            let qi = &qs.row(r)[cols.clone()];
                            let qu: Vec<f32> = qi
                                .iter()
                                .zip(&u.v[cols.clone()])
                                .map(|(a, b)| a + b)
                                .collect();
                            let qv: Vec<f32> = qi
                                .iter()
                                .zip(&vb.v[cols.clone()])
                                .map(|(a, b)| a + b)
                                .collect();
                            let scores: Vec<f32> = (b..e)
                                .map(|j| {
                                    // the table's row for distance `i - j`: `longest - 1 - (i - j)`
                                    let at = (longest - 1 + j - r) * c;
                                    let pos = &rel[at + h * d..at + (h + 1) * d];
                                    (dot(&qu, &ks.row(j)[cols.clone()]) + dot(&qv, pos)) * sm_scale
                                })
                                .collect();
                            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let wts: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                            let den: f32 = wts.iter().sum();
                            let o_row = &mut out[r * c + h * d..r * c + (h + 1) * d];
                            for (wt, j) in wts.iter().zip(b..e) {
                                for (acc, x) in o_row.iter_mut().zip(&vs.row(j)[cols.clone()]) {
                                    *acc += wt * x;
                                }
                            }
                            for x in o_row.iter_mut() {
                                *x /= den;
                            }
                        }
                    }
                }
                self.put(o, rows, out)
            }
            // each group's queries over its own keys and values, those its lane's mask admits
            // where the attention reads one and the lane states it, else every one
            Attn::Ragged {
                q,
                k,
                v,
                q_indptr,
                kv_indptr,
                mask:
                    mask @ (RaggedMask::None
                    | RaggedMask::GroupBlockDiagonal
                    | RaggedMask::Stated
                    | RaggedMask::RelativeBias { .. }),
                head_dim,
                kv_heads,
                sm_scale,
                o,
            } => {
                let (qs, ks, vs) = (self.floats(q)?, self.floats(k)?, self.floats(v)?);
                // a relative bias: a key `d` rows past its query (in its group) reads the
                // table's column `d + max_len - 1`, times the query's gate for the head
                let rel = match mask {
                    RaggedMask::RelativeBias {
                        table,
                        max_len,
                        gate,
                    } => {
                        let gate = gate.map(|gate| self.floats(gate)).transpose()?;
                        Some((self.floats(table)?, max_len as i64, gate))
                    }
                    _ => None,
                };
                let stated = match mask {
                    RaggedMask::Stated => self.group_mask(q_indptr, kv_indptr)?,
                    _ => None,
                };
                let (qi, ki) = (self.ints(q_indptr)?, self.ints(kv_indptr)?);
                let hd = head_dim as usize;
                let heads = qs.width / hd;
                let group = heads / (kv_heads as usize).max(1);
                // each query row's group, and its bounds: its own queries' and its keys'
                let mut bounds = vec![None; qs.rows];
                for g in 0..qi.v.len().saturating_sub(1) {
                    let (q0, q1) = (qi.v[g] as usize, qi.v[g + 1] as usize);
                    let (k0, k1) = (ki.v[g] as usize, ki.v[g + 1] as usize);
                    for at in bounds.iter_mut().take(q1.min(qs.rows)).skip(q0) {
                        *at = Some((g, q0, k0, k1));
                    }
                }
                let keys = bounds.iter().flatten().map(|&(.., k0, k1)| k1 - k0).max();
                let mut out = vec![0.0; qs.rows * qs.width];
                let fill = |(): &mut (), t: usize, out_t: &mut [f32]| {
                    let Some((g, q0, k0, k1)) = bounds[t] else {
                        return;
                    };
                    // (a group's cells, its queries by its keys, from its own byte)
                    let hidden = |s: usize| {
                        stated.as_ref().is_some_and(|mask| {
                            let cell = (t - q0) * (k1 - k0) + (s - k0);
                            mask.bits[mask.indptr[g] as usize + cell / 8] >> (cell % 8) & 1 == 0
                        })
                    };
                    for h in 0..heads {
                        let qh = &qs.row(t)[h * hd..(h + 1) * hd];
                        let kh = h / group.max(1);
                        let scores: Vec<f32> = (k0..k1)
                            .map(|s| {
                                if hidden(s) {
                                    return f32::NEG_INFINITY;
                                }
                                let b = rel.as_ref().map_or(0.0, |(tb, ml, gate)| {
                                    let d = (s - k0) as i64 - (t - q0) as i64;
                                    let b = tb.row(h)[(d + ml - 1).clamp(0, 2 * ml - 2) as usize];
                                    gate.as_ref().map_or(b, |gate| b * gate.row(t)[h])
                                });
                                dot(qh, &ks.row(s)[kh * hd..(kh + 1) * hd]) * sm_scale + b
                            })
                            .collect();
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        if max == f32::NEG_INFINITY {
                            continue;
                        }
                        let sum: f32 = scores.iter().map(|s| (s - max).exp()).sum();
                        let row = &mut out_t[h * hd..][..hd];
                        for (s, score) in (k0..k1).zip(&scores) {
                            let w = (score - max).exp() / sum;
                            for (o, v) in row.iter_mut().zip(&vs.row(s)[kh * hd..(kh + 1) * hd]) {
                                *o += w * v;
                            }
                        }
                    }
                };
                let work = 2 * qs.width * keys.unwrap_or(0);
                super::par::rows(&mut out, qs.width, work, || (), fill);
                let rows = qs.rows;
                self.put(o, rows, out)
            }
            _ => self.latent(op),
        }
    }

    /// The `frames` frames of `x`'s channels each clip of `grid` was left by the fire before,
    /// zeros at its sequence's start; none for a clip of a lane the op running keeps from.
    fn kept_frames(
        &self,
        cache: ValueId,
        x: ValueId,
        grid: ValueId,
        frames: u32,
    ) -> Result<Vec<Vec<f32>>, String> {
        let (c, _) = self.state_of(cache)?;
        let rows = self.rows.ok_or("carried frames outside a stream step")?;
        let width = self.floats(x)?.width;
        let of = clips(self.ints(grid)?.v);
        Ok(of
            .iter()
            .zip(&rows.clip)
            .map(|(clip, &lane)| {
                if !self.live[lane] {
                    return Vec::new();
                }
                let size = frames as usize * clip.h * clip.w * width;
                let first = rows.token.iter().position(|&l| l == lane);
                let held = &self.seats[rows.seats[lane]][c].hist;
                if first.is_some_and(|r| self.positions[r] == 0) || held.len() != size {
                    return vec![0.0; size];
                }
                held.clone()
            })
            .collect())
    }

    /// Leaves each clip's last `frames` frames, of the ones it was left and `x`'s, for the
    /// fire after.
    fn keep_frames(
        &mut self,
        cache: ValueId,
        x: ValueId,
        grid: ValueId,
        frames: u32,
    ) -> Result<(), String> {
        let (c, rests) = self.state_of(cache)?;
        let mut kept = self.kept_frames(cache, x, grid, frames)?;
        let rows = self.rows.ok_or("carried frames outside a stream step")?;
        let xs = self.floats(x)?;
        let of = clips(self.ints(grid)?.v);
        for (held, clip) in kept.iter_mut().zip(&of) {
            let size = held.len();
            held.extend_from_slice(&xs.v[clip.off * xs.width..][..clip.rows() * xs.width]);
            held.drain(..held.len() - size);
        }
        for (held, &lane) in kept.into_iter().zip(&rows.clip) {
            if self.live[lane] {
                self.seats[rows.seats[lane]][c].hist = held.into_iter().map(rests).collect();
            }
        }
        Ok(())
    }

    /// The latent's patches and cells over the step's clips; a VAE's grid ops over each clip's
    /// voxel rows.
    #[allow(clippy::too_many_lines)]
    pub(super) fn conv(&mut self, op: &Conv) -> Result<(), String> {
        let n = self.rows.map_or(0, |r| r.token.len());
        let total = |g: &[Clip]| g.iter().map(|c| c.rows()).sum::<usize>();
        match *op {
            Conv::Grid { grid, rule, y } => {
                let g = self.ints(grid)?;
                // (an empty clip is another lane's, which the rule need not map)
                let mut out = vec![0; g.v.len()];
                for (to, clip) in out.chunks_mut(4).zip(g.v.chunks(4)) {
                    if clip[..3].iter().all(|&n| n > 0) {
                        let y = rule.apply(clip).ok_or("a grid its rule does not map")?;
                        to.copy_from_slice(&y);
                    }
                }
                offsets(&mut out);
                let clips_n = out.len() / 4;
                self.put_ints(y, clips_n, 4, out);
                Ok(())
            }
            Conv::Conv3d {
                x,
                grid,
                w,
                bias,
                k,
                stride,
                pad,
                pad_back,
                causal_t,
                dilation,
                depthwise,
                pad_mode,
                cache,
                y_grid,
                y,
            } => {
                let kept = cache
                    .map(|cache| self.kept_frames(cache, x, grid, pad[0]))
                    .transpose()?;
                let (xs, ws) = (self.floats(x)?, self.floats(w)?);
                let b = self.opt_floats(bias)?;
                let (ig, og) = (clips(self.ints(grid)?.v), clips(self.ints(y_grid)?.v));
                for clip in ig.iter().filter(|clip| clip.rows() > 0) {
                    let extent = [clip.t, clip.h, clip.w].map(|n| u32::try_from(n).unwrap_or(0));
                    if let Some(why) =
                        poem_ir::PadMode::refusal(pad_mode, pad, pad_back, causal_t, extent)
                    {
                        return Err(format!("conv.conv3d: {why}"));
                    }
                }
                let (cin, cout) = (xs.width, ws.rows);
                let taps = (k[0] * k[1] * k[2]) as usize;
                if depthwise && (ws.width != taps || ws.rows != cin) {
                    return Err(format!(
                        "conv.conv3d: a depthwise kernel {} x {} for {cin} channels of {taps} taps",
                        ws.rows, ws.width
                    ));
                }
                if !depthwise && ws.width != taps * cin {
                    return Err(format!(
                        "conv.conv3d: a kernel of {} columns for {taps} taps of {cin}",
                        ws.width
                    ));
                }
                let rows = total(&og);
                // each output row's clip and its row in it
                let mut of = vec![None; rows];
                for (l, o) in og.iter().enumerate() {
                    for r in 0..o.rows() {
                        if let Some(at) = of.get_mut(o.off + r) {
                            *at = Some((l, r));
                        }
                    }
                }
                let mut out = vec![0.0f32; rows * cout];
                let fill = |patch: &mut Vec<f32>, row: usize, dst: &mut [f32]| {
                    let Some((l, r)) = of[row] else {
                        return;
                    };
                    let (o, i) = (og[l], ig[l]);
                    let (t, h, wd) = o.unravel(r);
                    patch.iter_mut().for_each(|p| *p = 0.0);
                    for tap in 0..taps {
                        let (kt, kh, kw) = (
                            tap / (k[1] * k[2]) as usize,
                            (tap / k[2] as usize) % k[1] as usize,
                            tap % k[2] as usize,
                        );
                        let at = |o: usize, s: u32, kk: usize, d: u32, p: u32| {
                            (o * s as usize + kk * d as usize) as i64 - i64::from(p)
                        };
                        // Past an edge: what its axis's mode reads there.
                        let inside = |at: i64, n: usize, mode: poem_ir::PadMode| mode.read(at, n);
                        let (Some(ih), Some(iw)) = (
                            inside(at(h, stride[1], kh, dilation[1], pad[1]), i.h, pad_mode[1]),
                            inside(at(wd, stride[2], kw, dilation[2], pad[2]), i.w, pad_mode[2]),
                        ) else {
                            continue;
                        };
                        let frame = at(t, stride[0], kt, dilation[0], pad[0]);
                        // Before a carried clip's first frame: the ones its last fire left.
                        if let (Some(kept), true) = (&kept, frame < 0) {
                            let back = (frame + i64::from(pad[0])) as usize;
                            let from = ((back * i.h + ih) * i.w + iw) * cin;
                            if let Some(held) = kept[l].get(from..from + cin) {
                                patch[tap * cin..(tap + 1) * cin].copy_from_slice(held);
                            }
                            continue;
                        }
                        let Some(it) = inside(frame, i.t, pad_mode[0]) else {
                            continue;
                        };
                        let src = i.ravel(it, ih, iw);
                        patch[tap * cin..(tap + 1) * cin].copy_from_slice(xs.row(src));
                    }
                    for (nn, d) in dst.iter_mut().enumerate() {
                        let acc = if depthwise {
                            (0..taps)
                                .map(|tap| ws.row(nn)[tap] * patch[tap * cin + nn])
                                .sum()
                        } else {
                            dot(ws.row(nn), patch)
                        };
                        *d = acc + b.as_ref().map_or(0.0, |b| b.v[nn]);
                    }
                };
                super::par::rows(
                    &mut out,
                    cout,
                    cout * ws.width,
                    || vec![0.0f32; taps * cin],
                    fill,
                );
                if let Some(cache) = cache {
                    self.keep_frames(cache, x, grid, pad[0])?;
                }
                self.put(y, rows, out)
            }
            Conv::CacheStore {
                x,
                grid,
                frames,
                cache,
                x_out,
            } => {
                self.keep_frames(cache, x, grid, frames)?;
                let xs = self.floats(x)?;
                let (rows, v) = (xs.rows, xs.v.to_vec());
                self.put(x_out, rows, v)
            }
            Conv::GroupNorm {
                x,
                grid,
                groups,
                weight,
                bias,
                eps,
                silu,
                y,
            } => {
                let (xs, ws, bs) = (self.floats(x)?, self.floats(weight)?, self.floats(bias)?);
                let g = clips(self.ints(grid)?.v);
                let c = xs.width;
                let cg = c / groups.max(1) as usize;
                let rows = xs.rows;
                let mut out = vec![0.0f32; rows * c];
                for clip in &g {
                    for gi in 0..groups as usize {
                        let cols = gi * cg..(gi + 1) * cg;
                        let (mut sum, mut cnt) = (0.0f64, 0usize);
                        for r in clip.off..clip.off + clip.rows() {
                            sum += xs.row(r)[cols.clone()]
                                .iter()
                                .map(|&v| f64::from(v))
                                .sum::<f64>();
                            cnt += cg;
                        }
                        let mean = sum / cnt.max(1) as f64;
                        let mut var = 0.0f64;
                        for r in clip.off..clip.off + clip.rows() {
                            var += xs.row(r)[cols.clone()]
                                .iter()
                                .map(|&v| (f64::from(v) - mean).powi(2))
                                .sum::<f64>();
                        }
                        let rstd = 1.0 / (var / cnt.max(1) as f64 + f64::from(eps)).sqrt();
                        for r in clip.off..clip.off + clip.rows() {
                            for col in cols.clone() {
                                let v = ((f64::from(xs.row(r)[col]) - mean) * rstd) as f32
                                    * ws.v[col]
                                    + bs.v[col];
                                out[r * c + col] = if silu { v * sigmoid(v) } else { v };
                            }
                        }
                    }
                }
                self.put(y, rows, out)
            }
            Conv::Upsample {
                x,
                grid,
                factor,
                keep_first_frame,
                y_grid,
                y,
            } => {
                let xs = self.floats(x)?;
                let (ig, og) = (clips(self.ints(grid)?.v), clips(self.ints(y_grid)?.v));
                let c = xs.width;
                let rows = total(&og);
                let mut out = vec![0.0f32; rows * c];
                let f = factor.map(|f| f.max(1) as usize);
                for (l, o) in og.iter().enumerate() {
                    for r in 0..o.rows() {
                        let (t, h, w) = o.unravel(r);
                        let ti = if keep_first_frame {
                            if t == 0 { 0 } else { (t - 1) / f[0] + 1 }
                        } else {
                            t / f[0]
                        };
                        let src = ig[l].ravel(ti, h / f[1], w / f[2]);
                        out[(o.off + r) * c..(o.off + r + 1) * c].copy_from_slice(xs.row(src));
                    }
                }
                self.put(y, rows, out)
            }
            // each frame's plane resampled bilinearly, torch's source index per axis
            Conv::ResizeBilinear {
                x,
                grid,
                align_corners,
                y_grid,
                y,
            } => {
                let xs = self.floats(x)?;
                let (ig, og) = (clips(self.ints(grid)?.v), clips(self.ints(y_grid)?.v));
                let c = xs.width;
                let rows = total(&og);
                let mut out = vec![0.0f32; rows * c];
                let taps = |n_in: usize, n_out: usize, o: usize| -> (usize, usize, f32) {
                    let src = if align_corners {
                        if n_out > 1 {
                            o as f32 * (n_in - 1) as f32 / (n_out - 1) as f32
                        } else {
                            0.0
                        }
                    } else {
                        ((o as f32 + 0.5) * n_in as f32 / n_out as f32 - 0.5).max(0.0)
                    };
                    let lo = (src as usize).min(n_in - 1);
                    (lo, (lo + 1).min(n_in - 1), src - lo as f32)
                };
                for (l, o) in og.iter().enumerate() {
                    let i = ig[l];
                    if i.t != o.t {
                        return Err(format!(
                            "`conv.resize_bilinear` resamples planes, not frames: lane {l} \
                             has {} frames for {}",
                            i.t, o.t
                        ));
                    }
                    if i.h == 0 || i.w == 0 {
                        continue;
                    }
                    for r in 0..o.rows() {
                        let (t, h, w) = o.unravel(r);
                        let (h0, h1, a) = taps(i.h, o.h, h);
                        let (w0, w1, b) = taps(i.w, o.w, w);
                        let (x00, x01) = (xs.row(i.ravel(t, h0, w0)), xs.row(i.ravel(t, h0, w1)));
                        let (x10, x11) = (xs.row(i.ravel(t, h1, w0)), xs.row(i.ravel(t, h1, w1)));
                        for (col, d) in out[(o.off + r) * c..(o.off + r + 1) * c]
                            .iter_mut()
                            .enumerate()
                        {
                            let top = x00[col] + (x01[col] - x00[col]) * b;
                            let bottom = x10[col] + (x11[col] - x10[col]) * b;
                            *d = top + (bottom - top) * a;
                        }
                    }
                }
                self.put(y, rows, out)
            }
            Conv::PixelShuffle {
                x,
                grid,
                r,
                trim_t,
                y_grid,
                y,
            } => {
                let xs = self.floats(x)?;
                let (ig, og) = (clips(self.ints(grid)?.v), clips(self.ints(y_grid)?.v));
                let [r1, r2, r3] = r.map(|v| v as usize);
                let rr = r1 * r2 * r3;
                let c = xs.width / rr;
                let rows = total(&og);
                let mut out = vec![0.0f32; rows * c];
                for (l, o) in og.iter().enumerate() {
                    for row in 0..o.rows() {
                        let (t, h, w) = o.unravel(row);
                        let ot = t + trim_t as usize;
                        let src = ig[l].ravel(ot / r1, h / r2, w / r3);
                        let block = ((ot % r1) * r2 + (h % r2)) * r3 + (w % r3);
                        for col in 0..c {
                            out[(o.off + row) * c + col] = xs.v[src * c * rr + col * rr + block];
                        }
                    }
                }
                self.put(y, rows, out)
            }
            Conv::PixelUnshuffle {
                x,
                grid,
                r,
                y_grid,
                y,
            } => {
                let xs = self.floats(x)?;
                let (ig, og) = (clips(self.ints(grid)?.v), clips(self.ints(y_grid)?.v));
                let [r1, r2, r3] = r.map(|v| v as usize);
                let rr = r1 * r2 * r3;
                let c = xs.width;
                let rows = total(&og);
                let mut out = vec![0.0f32; rows * c * rr];
                for (l, o) in og.iter().enumerate() {
                    for row in 0..o.rows() {
                        let (t, h, w) = o.unravel(row);
                        for col in 0..c * rr {
                            let (cin, block) = (col / rr, col % rr);
                            let (i1, i2, i3) = (block / (r2 * r3), (block / r3) % r2, block % r3);
                            let src = ig[l].ravel(t * r1 + i1, h * r2 + i2, w * r3 + i3);
                            out[(o.off + row) * c * rr + col] = xs.v[src * c + cin];
                        }
                    }
                }
                self.put(y, rows, out)
            }
            // each block's mean (`group` of its widened channels at a time) or, a max-down, each
            // channel's largest value over it; a clip's time axis padded at its front to whole
            // blocks, the padded frames read as nothing
            Conv::AvgDown {
                x,
                grid,
                factor,
                group: _,
                y_grid,
                y,
            }
            | Conv::MaxDown {
                x,
                grid,
                factor,
                y_grid,
                y,
            } => {
                let max = matches!(op, Conv::MaxDown { .. });
                let group = match *op {
                    Conv::AvgDown { group, .. } => group.max(1) as usize,
                    _ => 1,
                };
                let xs = self.floats(x)?;
                let (ig, og) = (clips(self.ints(grid)?.v), clips(self.ints(y_grid)?.v));
                let [r1, r2, r3] = factor.map(|v| v.max(1) as usize);
                let rr = r1 * r2 * r3;
                let c = xs.width;
                let c_out = if max { c } else { c * rr / group };
                let rows = total(&og);
                let mut out = vec![0.0f32; rows * c_out];
                let tap = |block: usize| (block / (r2 * r3), (block / r3) % r2, block % r3);
                for (l, o) in og.iter().enumerate() {
                    let i = ig[l];
                    let pad_t = (r1 - i.t % r1) % r1;
                    let at = |t: usize, h: usize, w: usize, block: usize| {
                        let (i1, i2, i3) = tap(block);
                        (t * r1 + i1)
                            .checked_sub(pad_t)
                            .map(|ti| i.ravel(ti, h * r2 + i2, w * r3 + i3))
                    };
                    for row in 0..o.rows() {
                        let (t, h, w) = o.unravel(row);
                        let dst = &mut out[(o.off + row) * c_out..(o.off + row + 1) * c_out];
                        if max {
                            for (cin, d) in dst.iter_mut().enumerate() {
                                *d = (0..rr)
                                    .filter_map(|block| at(t, h, w, block))
                                    .map(|src| xs.v[src * c + cin])
                                    .fold(f32::NEG_INFINITY, f32::max);
                            }
                            continue;
                        }
                        for (n, d) in dst.iter_mut().enumerate() {
                            let sum: f32 = (0..group)
                                .filter_map(|j| {
                                    let q = n * group + j;
                                    at(t, h, w, q % rr).map(|src| xs.v[src * c + q / rr])
                                })
                                .sum();
                            *d = sum / group as f32;
                        }
                    }
                }
                self.put(y, rows, out)
            }
            // each frame's windows in raster order, each window's rows in raster order, the
            // padding rows zero; the windows' bounds beside them
            Conv::Windows {
                x,
                grid,
                tiling,
                y,
                indptr,
            } => {
                let xs = self.floats(x)?;
                let g = clips(self.ints(grid)?.v);
                let c = xs.width;
                let (mut out, mut bounds) = (Vec::new(), vec![0i32]);
                for clip in &g {
                    let plane = [clip.h as u32, clip.w as u32];
                    let [wh, ww] = tiling.window(plane).map(|n| n as usize);
                    let [nh, nw] = tiling.across(plane).map(|n| n as usize);
                    for t in 0..clip.t {
                        for (a, b) in (0..nh).flat_map(|a| (0..nw).map(move |b| (a, b))) {
                            for (i, j) in (0..wh).flat_map(|i| (0..ww).map(move |j| (i, j))) {
                                let (h, w) = (a * wh + i, b * ww + j);
                                if h < clip.h && w < clip.w {
                                    out.extend_from_slice(xs.row(clip.ravel(t, h, w)));
                                } else {
                                    out.extend(std::iter::repeat_n(0.0, c));
                                }
                            }
                            bounds.push((out.len() / c.max(1)) as i32);
                        }
                    }
                }
                let rows = out.len() / c.max(1);
                self.put_ints(indptr, bounds.len(), 1, bounds);
                self.put(y, rows, out)
            }
            // a window-major row back at its raster row, the padding dropped
            Conv::Unwindows { x, grid, tiling, y } => {
                let xs = self.floats(x)?;
                let g = clips(self.ints(grid)?.v);
                let c = xs.width;
                let rows = total(&g);
                let mut out = vec![0.0f32; rows * c];
                let mut base = 0usize;
                for clip in &g {
                    let plane = [clip.h as u32, clip.w as u32];
                    let [wh, ww] = tiling.window(plane).map(|n| n as usize);
                    let [nh, nw] = tiling.across(plane).map(|n| n as usize);
                    for r in 0..clip.rows() {
                        let (t, h, w) = clip.unravel(r);
                        let window = (t * nh + h / wh) * nw + w / ww;
                        let src = base + window * wh * ww + (h % wh) * ww + w % ww;
                        out[(clip.off + r) * c..(clip.off + r + 1) * c]
                            .copy_from_slice(xs.row(src));
                    }
                    base += clip.t * nh * wh * nw * ww;
                }
                self.put(y, rows, out)
            }
            Conv::Patchify {
                x,
                grid,
                p,
                tgrid,
                y,
            } => {
                let (xs, g, tg) = (self.floats(x)?, self.ints(grid)?, self.ints(tgrid)?);
                let (g, tg) = (clips(g.v), clips(tg.v));
                let (r1, r2, r3) = (p[0] as usize, p[1] as usize, p[2] as usize);
                let r = r1 * r2 * r3;
                let c = xs.width;
                let mut out = vec![0.0; n * c * r];
                for row in 0..n {
                    let Some((l, og)) = clip_of(&tg, row) else {
                        continue;
                    };
                    let (t, h, w) = og.unravel(row - og.off);
                    for col in 0..c * r {
                        let (cin, block) = (col / r, col % r);
                        let (i1, i2, i3) = (block / (r2 * r3), (block / r3) % r2, block % r3);
                        let src = g[l].ravel(t * r1 + i1, h * r2 + i2, w * r3 + i3);
                        out[row * c * r + col] = xs.v[src * c + cin];
                    }
                }
                self.put(y, n, out)
            }
            Conv::Unpatchify {
                x,
                tgrid,
                p,
                grid,
                y,
            } => {
                let (xs, tg, g) = (self.floats(x)?, self.ints(tgrid)?, self.ints(grid)?);
                let (tg, g) = (clips(tg.v), clips(g.v));
                let (r1, r2, r3) = (p[0] as usize, p[1] as usize, p[2] as usize);
                let r = r1 * r2 * r3;
                let c = xs.width / r;
                let voxels = total(&g);
                let mut out = vec![0.0; voxels * c];
                for row in 0..voxels {
                    let Some((l, og)) = clip_of(&g, row) else {
                        continue;
                    };
                    let (t, h, w) = og.unravel(row - og.off);
                    let src = tg[l].ravel(t / r1, h / r2, w / r3);
                    let block = ((t % r1) * r2 + (h % r2)) * r3 + (w % r3);
                    for col in 0..c {
                        out[row * c + col] = xs.v[src * c * r + col * r + block];
                    }
                }
                self.put(y, voxels, out)
            }
            Conv::OfClip { x, grid, y } => {
                let (xs, boxes) = (self.ints(x)?, clips(self.ints(grid)?.v));
                let mut out = vec![-1; total(&boxes)];
                for (clip, of) in boxes.iter().zip(xs.v) {
                    out[clip.off..clip.off + clip.rows()].fill(*of);
                }
                let rows = out.len();
                self.vals[y.0 as usize] = Some(Held::Ints {
                    rows,
                    width: 1,
                    v: out,
                });
                Ok(())
            }
            Conv::Cells {
                tgrid,
                positions,
                axis,
                y,
            } => {
                let (tg, pos) = (self.ints(tgrid)?, self.ints(positions)?);
                let tg = clips(tg.v);
                let axis = axis as usize;
                let width = axis.max(2) + 1 + 3;
                let mut out = vec![0.0; n * width];
                for row in 0..n {
                    let o = &mut out[row * width..(row + 1) * width];
                    match clip_of(&tg, row) {
                        Some((_, g)) => {
                            let (t, h, w) = g.unravel(row - g.off);
                            o[..3].copy_from_slice(&[t as f32, h as f32, w as f32]);
                            o[width - 3..].copy_from_slice(&[g.t as f32, g.h as f32, g.w as f32]);
                        }
                        None => o[axis] = pos.v[row] as f32,
                    }
                }
                self.put(y, n, out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Clip, VoxelBox};

    /// Strips of `attn.voxel_window`'s rows, of any lengths and across a
    /// clip's end, laid end to end are its rows made at once, bit for bit.
    #[test]
    fn a_voxel_window_s_strips_are_its_whole() {
        let at = |[t, h, w]: [usize; 3], off| Clip { t, h, w, off };
        let clips = [at([5, 6, 4], 0), at([1, 3, 9], 120)];
        let (rows, width) = (147, 8);
        let plane = |seed: f32| -> Vec<f32> {
            (0..rows * width)
                .map(|i| (seed + i as f32 * 1.37).sin() * 3.0)
                .collect()
        };
        let (q, k, v) = (plane(1.0), plane(2.0), plane(3.0));
        let of = VoxelBox {
            window: [3, 5, 3],
            head_dim: 4,
            sm_scale: 0.5,
        };
        let strip = |rows| {
            of.strip([&q, &k, &v], width, &clips, rows)
                .expect("its rows")
        };
        let whole = strip(0..rows);
        let ends = [0, 1, 24, 100, 121, 146, rows];
        let laid: Vec<f32> = (ends.windows(2))
            .flat_map(|end| strip(end[0]..end[1]))
            .collect();
        let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert!(bits(&laid) == bits(&whole));
    }
}
