//! The one denoise loop every latent this driver serves steps: a picture's
//! (one frame of a clip), a waveform's and a clip's, with whatever streams
//! the model denoises beside them.
//!
//! The `denoise` reading is fired over the streams the caller lays out, a
//! lane each; each prompt (and its negative, under guidance) is a group of
//! them, each item's groups one after another. A stream that reads a latent
//! of its own is a sample ([`Sample`]), denoised from noise of its own (an
//! item's `j`-th sample keyed `[seed + item, j]`), on its stream's own grid
//! where the `schedule` reading reads one out for it, else the model's.
//! Each lane binds its inputs by name: a sample its latent, `timestep` its
//! sample's (or the model's), `target_timestep` the one the step lands on,
//! the caller's constants (`guidance`, a clip's `seconds_*`), and what the
//! prompt makes. Each sample steps by its lane's velocity, under
//! classifier-free guidance where asked, with the solver its release's
//! scheduler states ([`model::solver`]): Euler over a flow, DPM-Solver++ 2M
//! over a v model's sigmas ([`KDpm2m`]), UniPC over a flow ([`UniPc`]), or
//! the midpoint rule over one, two evaluations a step.

use std::collections::{BTreeMap, VecDeque};

use compat::{ApiError, images};
use inferlet::latent::prelude::*;
use inferlet::model::{InputAxis, ScheduleKind, Solver};

use crate::reference::Sights;
use crate::skips::{Branch, Skips};
use crate::stored::Stored;
use crate::{Failed, encode, encode_seen, lane, on};

/// The shape of a sample a stream denoises: a latent of voxels `[frames,
/// h, w, channels]` (a picture's is one frame), or rows `[rows, channels]`
/// (a waveform's, or a joint model's audio beside a clip).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Clip([u32; 4]),
    Rows([u32; 2]),
}

impl Shape {
    /// Its rows as its velocity reads out, and its channels.
    #[must_use]
    pub fn rows_and_width(self) -> (u32, u32) {
        match self {
            Shape::Clip([t, h, w, c]) => (t * h * w, c),
            Shape::Rows([rows, c]) => (rows, c),
        }
    }

    fn channel(self) -> Channel {
        match self {
            Shape::Clip(shape) => Channel::new(shape, dtype::f32),
            Shape::Rows(shape) => Channel::new(shape, dtype::f32),
        }
    }

    fn noise(self, key: Tensor) -> Tensor {
        match self {
            Shape::Clip(shape) => normal(key, shape),
            Shape::Rows(shape) => normal(key, shape),
        }
    }

    /// `x`, of this shape, times the one-element `by`.
    fn scaled(self, x: &Tensor, by: Tensor) -> Tensor {
        match self {
            Shape::Clip(shape) => x * &broadcast(by, shape),
            Shape::Rows(shape) => x * &broadcast(by, shape),
        }
    }

    fn reshaped(self, x: Tensor) -> Tensor {
        match self {
            Shape::Clip(shape) => reshape(x, shape),
            Shape::Rows(shape) => reshape(x, shape),
        }
    }
}

/// A sample a stream denoises: the input it binds it as, its shape, and the
/// output its velocity reads out as.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sample {
    pub input: String,
    pub shape: Shape,
    pub velocity: String,
}

/// One lane of a stream of the denoiser: its lane, the sample it denoises
/// where it reads one, and the inputs the caller gives it alone, by name (a
/// reference picture's latent and place); a stream that holds no sample and
/// is given nothing conditions its group on what the prompt makes.
pub struct Stream {
    pub name: String,
    pub decl: model::LaneDecl,
    pub sample: Option<Sample>,
    pub given: Vec<(String, Channel)>,
}

/// The denoiser's streams that bind inputs, as the model states them (its
/// `stream` switch, else `latents` alone), each with the sample `sample`
/// makes of its name, inputs and outputs.
pub fn streams(
    sample: impl Fn(&str, &model::LaneDecl) -> std::result::Result<Option<Sample>, String>,
) -> std::result::Result<Vec<Stream>, String> {
    let mut streams = Vec::new();
    for name in model::switch("stream").map_or_else(|| vec!["latents".into()], |s| s.values) {
        let Ok(decl) = lane("denoise", &name) else {
            continue;
        };
        if decl.inputs.is_empty() {
            continue;
        }
        let sample = sample(&name, &decl)?;
        streams.push(Stream {
            name,
            decl,
            sample,
            given: Vec::new(),
        });
    }
    Ok(streams)
}

/// What each of `texts` makes of the streams' inputs, by name: what the
/// model states (`conditions`), each encoding reading the prompt alone;
/// and, where a stream reads `context` and no condition makes it, its
/// `text` reading's rows over the prompt in its format's `template` as
/// `context` (and their count as `length`), and what else the reading reads
/// out of each row by the name of an input. Nothing where neither does.
/// `seen`, an edit's pictures the reading reads before each text. A text is
/// first cleaned as the model's release cleans one (`text.clean`).
pub fn prompted(
    pipe: &Pipeline,
    streams: &[Stream],
    template: &PromptTemplate,
    texts: &[&str],
    seen: Option<&Sights>,
    trace: &mut Option<Trace>,
) -> std::result::Result<Vec<BTreeMap<String, Channel>>, Failed> {
    let mut fires = Fires::default();
    let made = prompt_fires((pipe, &mut fires), streams, template, texts, seen, trace)?;
    fires.submit(pipe)?;
    Ok(made)
}

/// Passes built and not sent: what they make has its shape, so a request is
/// judged by it before anything runs. `sets`, the states they write.
#[derive(Default)]
pub struct Fires {
    pub passes: Vec<ForwardPass>,
    pub sets: Vec<WorkingSet>,
}

impl Fires {
    pub fn submit(self, pipe: &Pipeline) -> std::result::Result<(), Failed> {
        for pass in &self.passes {
            pass.submit(pipe)?;
        }
        Ok(())
    }
}

/// [`prompted`], its `text` reading's passes left in `fires` for the caller
/// to send; the model's `conditions` are encoded on `pipe`.
pub fn prompt_fires(
    (pipe, fires): (&Pipeline, &mut Fires),
    streams: &[Stream],
    template: &PromptTemplate,
    texts: &[&str],
    seen: Option<&Sights>,
    trace: &mut Option<Trace>,
) -> std::result::Result<Vec<BTreeMap<String, Channel>>, Failed> {
    let steps = compat::clean::stated(&model::meta_value()?)?;
    let cleaned: Vec<_> = (texts.iter())
        .map(|text| compat::clean::clean(text, &steps))
        .collect();
    let texts: &[&str] = &cleaned.iter().map(AsRef::as_ref).collect::<Vec<_>>();
    let stated = model::conditions()?;
    let inputs: Vec<&model::InputDecl> = streams.iter().flat_map(|s| &s.decl.inputs).collect();
    let mut made = if stated.is_empty() {
        texts.iter().map(|_| BTreeMap::new()).collect()
    } else {
        conditioned(pipe, &stated, &inputs, texts, trace)?
    };
    let Some(context) = (inputs.iter().copied())
        .find(|i| i.name == "context")
        .filter(|_| !stated.iter().any(|c| c.input == "context"))
    else {
        return Ok(made);
    };
    let encoded = match seen {
        None => encode(fires, context, &inputs, template, texts, trace)?,
        Some(seen) => (texts.iter())
            .map(|text| encode_seen(fires, context, &inputs, template, text, seen, trace))
            .collect::<std::result::Result<_, _>>()?,
    };
    for (inputs, encoded) in made.iter_mut().zip(encoded) {
        inputs.insert("context".into(), encoded.hidden);
        inputs.insert("length".into(), encoded.length);
        inputs.extend(encoded.beside);
    }
    Ok(made)
}

/// A lane input of `denoise` that nothing this driver makes binds: no
/// request is served, the program reading what no route gives it.
fn unbound(stream: &str, input: &str) -> Failed {
    Failed::Refused(crate::unservable(format!(
        "this deployment cannot serve its program: the program's `denoise` reads \
         `{input}` in its `{stream}` stream, which this driver does not bind"
    )))
}

/// A scalar the sampler binds, as a lane input or a one-row input.
#[derive(Clone, Copy)]
struct Scalar {
    lane: Channel,
    row: Channel,
}

impl Scalar {
    fn new(queued: bool) -> Scalar {
        let (lane, row) = (
            Channel::new([1], dtype::f32),
            Channel::new([1, 1], dtype::f32),
        );
        if queued {
            Scalar {
                lane: lane.queued(),
                row: row.queued(),
            }
        } else {
            Scalar { lane, row }
        }
    }

    /// `x` in every pass that binds it: a seed is each program's own, where a
    /// value the host puts is the first's alone.
    fn constant(x: f32) -> Scalar {
        Scalar {
            lane: Channel::from([x]),
            row: Channel::from_shaped([1, 1], [x]),
        }
    }

    fn of(&self, axis: InputAxis) -> &Channel {
        match axis {
            InputAxis::Lane => &self.lane,
            _ => &self.row,
        }
    }

    /// Puts `x`, a one-element tensor, as both.
    fn put(&self, x: &Tensor) {
        self.lane.put(reshape(x, [1]));
        self.row.put(reshape(x, [1, 1]));
    }

    fn replace(&self, x: &Tensor) {
        self.lane.take();
        self.row.take();
        self.put(x);
    }
}

/// A loop to run: the streams laid out a lane each, what each group's
/// prompt makes (`items` items, each `1 + cfg` of them: its prompt's, and
/// its negative's under guidance; a group each, and one more of the prompt's
/// under skip-layer guidance: [`Branch`]), the schedule over a latent of `cells`
/// cells, and the constants the lanes bind by name.
pub struct Denoise<'a> {
    pub streams: &'a [Stream],
    pub made: &'a [BTreeMap<String, Channel>],
    pub items: u32,
    pub seed: u32,
    pub sched: &'a SamplingSchedule,
    pub cells: u32,
    pub guidance: f32,
    /// The guidance each expert's steps run at where the model states one
    /// an expert (`sampling.guidance` a list, in its experts' order); empty
    /// where every step runs at `guidance` ([`step_guidance`]).
    pub by_expert: Vec<f32>,
    pub cfg: bool,
    /// The blocks its lanes skip, where the program reads them.
    pub skips: Option<Skips>,
    pub constants: Vec<(&'static str, f32)>,
    /// Channels of `made` the loop's prologue fills with zeros (a negative
    /// a model reads as zeros where a prompt's inputs go).
    pub zeroed: Vec<Channel>,
    /// The latents the loop's prologue mixes noise into before a lane reads
    /// them.
    pub noised: Vec<Noised>,
    /// What the first stream's samples start from in place of noise alone.
    pub from: Option<Started>,
    /// The reading its steps are fired in where it isn't the schedule's: an
    /// edit's, over a stored sequence.
    pub edit: Option<&'a str>,
    /// Each group's sequence already read, over which its steps draw
    /// ([`stored`](crate::stored), [`sequence`](crate::sequence)); empty for
    /// groups read whole each step.
    pub stored: Vec<Stored>,
}

impl<'a> Denoise<'a> {
    /// What each of an item's groups denoises, in their order.
    fn branches(&self) -> Vec<Branch> {
        let skipped = self.skips.as_ref().is_some_and(|s| s.beside.is_some());
        Branch::all(self.cfg, skipped)
    }

    /// The reading its lanes run on for a step of the schedule's `reading`.
    fn reading<'r>(&self, reading: &'r str) -> &'r str
    where
        'a: 'r,
    {
        self.edit.unwrap_or(reading)
    }
}

/// A latent `from` of `shape`, mixed as a flow does with `sigma` of noise
/// (keyed `key`) into `to`.
#[derive(Clone, Copy)]
pub struct Noised {
    pub from: Channel,
    pub to: Channel,
    pub shape: Shape,
    pub sigma: f32,
    pub key: [u32; 2],
}

/// What a loop leaves: each item's samples, a stream's latent at its index
/// (`None` for a stream that conditions), and the readings it fired.
pub struct Denoised {
    pub samples: Vec<Vec<Option<Channel>>>,
    pub readings: Vec<String>,
}

/// A latent a drawing starts from, noised to its schedule's first sigma, and
/// the cells drawn anew (`[rows, 1]`, 1 or 0) where a mask names them: the
/// others are the latent's after every step, noised to where it lands.
#[derive(Clone, Copy)]
pub struct Started {
    pub latent: Channel,
    pub drawn: Option<Channel>,
}

impl Started {
    /// The latent as `[rows, width]`, `noise` mixed in at `sigma`.
    fn noised(&self, noise: Tensor, sigma: Tensor, size: [u32; 2]) -> Tensor {
        let sigma = broadcast(sigma, size);
        &(&reshape(self.latent.read(), size) * &(1.0f32 - &sigma))
            + &(&reshape(noise, size) * &sigma)
    }
}

/// How a sample's grid steps: the solver's per-step tables.
#[derive(Clone, Copy)]
enum Tables {
    Euler,
    /// `c_in`, `c_skip`, `c_out`, `ratio`, `gain`, `mix` ([`KDpm2m`]), and
    /// the noise's scale.
    Dpm([Channel; 6], f32),
    /// `keep`, `last`, `d1`, `d2`, `now`, `px`, `pnow`, `pd1` ([`UniPc`]).
    UniPc([Channel; 8]),
    /// `from`, the sigma each evaluation steps from, and `half`, 1 for one
    /// half way along its step, which steps from the step's own start.
    Midpoint([Channel; 2]),
}

impl Tables {
    fn of(solver: Solver, sigmas: &[f32]) -> std::result::Result<Tables, String> {
        let fact = model::schedule()?;
        let kind = fact.as_ref().map_or(ScheduleKind::Flow, |f| f.kind);
        let table = |v: &[f32]| Channel::from(v.to_vec());
        match (solver, kind) {
            (Solver::Euler, ScheduleKind::Flow) => Ok(Tables::Euler),
            (Solver::Dpmpp2m, kind) => {
                let sigma_data = fact.as_ref().and_then(|f| f.sigma_data).unwrap_or(1.0);
                let s = KDpm2m::of(sigmas, sigma_data, kind)?;
                Ok(Tables::Dpm(
                    [
                        table(&s.c_in),
                        table(&s.c_skip),
                        table(&s.c_out),
                        table(&s.ratio),
                        table(&s.gain),
                        table(&s.mix),
                    ],
                    s.init,
                ))
            }
            (
                Solver::UniPc {
                    order,
                    bh2,
                    lower_order_final,
                },
                ScheduleKind::Flow,
            ) => {
                let s = UniPc::of(sigmas, order, bh2, lower_order_final);
                Ok(Tables::UniPc(
                    [
                        &s.keep, &s.last, &s.d1, &s.d2, &s.now, &s.px, &s.pnow, &s.pd1,
                    ]
                    .map(|v| table(v)),
                ))
            }
            (Solver::Midpoint, ScheduleKind::Flow) => {
                let from: Vec<f32> = (0..sigmas.len()).map(|i| sigmas[i - i % 2]).collect();
                let half: Vec<f32> = (0..sigmas.len()).map(|i| (i % 2) as f32).collect();
                Ok(Tables::Midpoint([table(&from), table(&half)]))
            }
            (solver, kind) => Err(format!(
                "{solver:?} steps a flow; this model's schedule is {kind:?} (`schedule.kind`): \
                 its release states the solver it samples with (`sampling.solver`)"
            )),
        }
    }
}

/// One item's sample of one stream, and what its solver carries from step
/// to step: the input the model reads of it where that is scaled (DPM's
/// `c_in · x`), and the last corrected sample and denoised latents (UniPC's,
/// DPM's last denoised in `last`, and the sample a midpoint's step began at).
#[derive(Clone, Copy)]
struct Seeded {
    item: u32,
    s: u32,
    j: u32,
    x: Channel,
    x_in: Option<Channel>,
    last: Option<Channel>,
    d1: Option<Channel>,
    d2: Option<Channel>,
    shape: Shape,
    grid: usize,
}

/// A grid the samples step on: the scale an Euler sample's noise starts at
/// (`first`, its first sigma as the model's start reads it), its sigmas, timesteps, tables and, for a stream's own,
/// the timestep its lanes read.
#[derive(Clone, Copy)]
struct Grid {
    first: f32,
    sigmas: Channel,
    ts: Channel,
    tables: Tables,
    t: Option<Scalar>,
}

/// A lane a denoise pass places: its index, its group, whether it is a
/// context lane, and its rows.
#[derive(Clone, Copy, Debug)]
struct Placed {
    lane: u32,
    group: u32,
    context: bool,
    rows: u32,
}

/// The attention mask of a model whose context rows attend causally, over
/// the lanes as `placed`: a row's columns are its group's rows, the group's
/// lanes in lane order, as the host packs them, up to its last context row.
/// A context row admits the context rows of its group up to its own. The
/// model's attention that reads the mask reads its context rows alone (a
/// latent row attends its whole group in one that reads none), so the
/// columns end at the widest group's last context row; a latent row's
/// admit its group's context rows. Each row of each lane in lane order, and
/// the columns each holds (a narrower group's past its own admit none).
fn causal_context_mask(placed: &mut [Placed]) -> (Vec<bool>, u32) {
    placed.sort_by_key(|p| p.lane);
    let placed = &*placed;
    let columns = |group: u32| -> Vec<bool> {
        let mut kinds: Vec<bool> = (placed.iter().filter(|p| p.group == group))
            .flat_map(|p| std::iter::repeat_n(p.context, p.rows as usize))
            .collect();
        kinds.truncate(
            kinds
                .iter()
                .rposition(|&context| context)
                .map_or(0, |at| at + 1),
        );
        kinds
    };
    let cols = (placed.iter().map(|p| columns(p.group).len() as u32))
        .max()
        .unwrap_or(0);
    let mut bits = Vec::new();
    for (i, lane) in placed.iter().enumerate() {
        let kinds = columns(lane.group);
        let start: u32 = (placed[..i].iter().filter(|p| p.group == lane.group))
            .map(|p| p.rows)
            .sum();
        for row in 0..lane.rows {
            let own = (start + row) as usize;
            bits.extend((0..cols as usize).map(|col| match kinds.get(col) {
                None => false,
                Some(&context) => context && (!lane.context || col <= own),
            }));
        }
    }
    (bits, cols)
}

/// What a lane input of a denoising pass binds that the loop makes itself:
/// the stream's sample, a timestep (its sample's grid's, else the model's),
/// the timestep the step lands on, or a constant (its index), each on its
/// input's axis. Anything else is what the prompt makes.
#[derive(Clone, Copy)]
enum Bound {
    Sample,
    Timestep(InputAxis),
    Target(InputAxis),
    Constant(usize, InputAxis),
    /// The blocks its group skips.
    Skips,
}

/// Binds the lanes of `part`'s groups (of `d`'s, a branch each) on `pass` for `reading`, a stream a
/// lane: each input a stream is given, else what the loop makes of it
/// ([`Bound`], from `chan`: a group, a stream, what it binds), else what its
/// group's prompt makes. `constant` names a constant's index; `lands`,
/// whether the step's landing timestep is bound. Returns the lanes placed
/// and the voxel clips they carry, as the engine counts a pass's
/// (`model.max-pass-clips()`), and their rows (`model.max-pass-voxels()`).
fn bind_part(
    pass: &ForwardPass,
    reading: &str,
    part: &[u32],
    d: &Denoise<'_>,
    constant: impl Fn(&str) -> Option<usize>,
    mut chan: impl FnMut(u32, usize, Bound) -> std::result::Result<Channel, Failed>,
    lands: bool,
) -> std::result::Result<(Vec<Placed>, Clips), Failed> {
    let (per, branches) = (d.streams.len() as u32, d.branches());
    let variants = branches.len() as u32;
    let (mut placed, mut clips) = (Vec::new(), Clips::default());
    for (pos, &g) in part.iter().enumerate() {
        let pos = pos as u32;
        // (a skipped group reads what its prompt's does)
        let negative = branches[(g % variants) as usize] == Branch::Unconditional;
        let of = g / variants * (1 + u32::from(d.cfg)) + u32::from(negative);
        let made = (d.made.get(of as usize))
            .ok_or_else(|| format!("no prompt's inputs for group {g} of {variants} an item"))?;
        for (s, stream) in d.streams.iter().enumerate() {
            let at = pos * per + s as u32;
            on(pass, at, d.reading(reading), &stream.name)?;
            if d.stored.is_empty() {
                pass.group(at, pos)?;
            }
            // A stream holding no sample and given nothing conditions its
            // group: the context rows the prompt made. A given latent's rows
            // are its cells.
            let given = |name: &str| {
                (stream.given.iter())
                    .find(|(n, _)| n == name)
                    .map(|(_, ch)| ch)
            };
            let context = stream.sample.is_none() && stream.given.is_empty();
            let rows = match (&stream.sample, given("latents")) {
                (Some(plan), _) => plan.shape.rows_and_width().0,
                (None, Some(latent)) => {
                    let shape = latent.shape();
                    let dims = shape.dims();
                    dims[..dims.len().saturating_sub(1)].iter().product()
                }
                (None, None) => made.get("context").map_or(0, |ctx| ctx.shape().dims()[0]),
            };
            placed.push(Placed {
                lane: at,
                group: pos,
                context,
                rows,
            });
            let mut reads = Vec::new();
            for input in &stream.decl.inputs {
                if let Some(ch) = given(&input.name) {
                    reads.push((input.axis, ch.shape()));
                    pass.input(at, &input.name, ch)?;
                    continue;
                }
                let name = input.name.as_str();
                let bound = match name {
                    _ if stream
                        .sample
                        .as_ref()
                        .is_some_and(|plan| plan.input == name) =>
                    {
                        Some(Bound::Sample)
                    }
                    "latents" => Some(Bound::Sample),
                    "timestep" => Some(Bound::Timestep(input.axis)),
                    "target_timestep" if lands => Some(Bound::Target(input.axis)),
                    _ if d.skips.as_ref().is_some_and(|s| s.input == name) => Some(Bound::Skips),
                    _ => constant(name).map(|at| Bound::Constant(at, input.axis)),
                };
                let ch = match bound {
                    Some(bound) => chan(g, s, bound)?,
                    None if made.contains_key(name) => made[name],
                    None => return Err(unbound(&stream.name, name)),
                };
                reads.push((input.axis, ch.shape()));
                pass.input(at, name, &ch)?;
            }
            clips.carry(reads.iter().map(|(axis, shape)| (*axis, shape.dims())));
        }
    }
    Ok((placed, clips))
}

/// The voxel clips a pass binds, and the rows of them all.
#[derive(Clone, Copy, Debug, Default)]
struct Clips {
    bound: u32,
    voxels: u32,
}

impl Clips {
    /// Counts the clip of a lane whose inputs lie over `inputs` (each its
    /// axis and dimensions, the last a voxel's values): one, however many of
    /// them are its voxels', which lie over the same clip (its latents, and
    /// the picture it opens on beside them).
    fn carry<'a>(&mut self, inputs: impl IntoIterator<Item = (InputAxis, &'a [u32])>) {
        let clip = (inputs.into_iter())
            .filter(|(axis, _)| *axis == InputAxis::Voxel)
            .map(|(_, dims)| dims[..dims.len().saturating_sub(1)].iter().product::<u32>())
            .max();
        if let Some(rows) = clip {
            self.bound += 1;
            self.voxels = self.voxels.saturating_add(rows);
        }
    }
}

/// The stream of a sequence that is its model's own whose one row, the
/// sequence's last before the picture drawn, is the step's timestep: read
/// before each step's latents, which read it as they do the rest.
const CLOCK: &str = "timestep";

/// Lays `pass`'s lanes, `placed` for the groups of `part`, over the
/// sequences those groups store: each lane's rows in the slots after its
/// sequence's (`clock`: in its last), at the place the sequence states or
/// their own, reading the sequence and one another. What a fire takes of
/// them and its epilogue puts back for the next: its ids, slots and
/// positions.
fn drawn_over(
    pass: &ForwardPass,
    placed: &[Placed],
    part: &[u32],
    stored: &[Stored],
    clock: bool,
) -> std::result::Result<[Channel; 3], String> {
    let (mut indptr, mut slots, mut positions) = (vec![0u32], Vec::new(), Vec::new());
    let (mut reach, mut sets) = (Vec::new(), Vec::new());
    for lane in placed {
        let over = (part.get(lane.group as usize))
            .and_then(|&g| stored.get(g as usize))
            .ok_or("a group draws over no stored sequence")?;
        let from = over.slots - u32::from(clock);
        let to = from + lane.rows;
        slots.extend(from..to);
        positions.extend((from..to).map(|slot| over.position.unwrap_or(slot)));
        indptr.push(slots.len() as u32);
        reach.push(to);
        sets.push(&over.set);
    }
    // (every step writes the same slots: rows stated final would be sealed,
    // and each step's written to pages of their own)
    pass.retractable()?;
    let words = Channel::from(vec![0i32; slots.len()]);
    let (slots, positions) = (Channel::from(slots), Channel::from(positions));
    pass.embed(&words, &Channel::from(indptr))?;
    pass.state(
        &sets,
        StateGeometry {
            positions: Some(&positions),
            slots: Some(&slots),
            kv_len: Some(&Channel::from(reach)),
            ..StateGeometry::default()
        },
    )?;
    Ok([words, slots, positions])
}

/// A fire that fits this deployment, or the refusal of one that doesn't.
type Fitted = std::result::Result<(), ApiError>;

/// Whether a fire of `(total, widest)` rows, as a pass counts them, and of
/// its clips fits this deployment for a step of `d` on `reading`: no more
/// rows than one fire carries, and no lane past a sequence where a lane of
/// its streams reads a state (a kv cache, a recurrent state); a stateless
/// one, no more than a fire and its inputs' stated most; no more clips, nor
/// rows of them, than one fire binds ([`most_clips`]). A size past it is the
/// request's to fix: a 400 naming both figures.
fn fit(
    d: &Denoise<'_>,
    reading: &str,
) -> std::result::Result<impl Fn((u32, u32), Clips) -> Fitted, Failed> {
    let seat = sequence_seat(
        d.streams.iter().any(|s| s.decl.state),
        model::max_sequence_tokens(),
    );
    let most = most_clips(d.streams, d.reading(reading))?;
    Ok(fits(model::max_pass_rows(), seat, most))
}

/// The clips one fire binds (`model.max-pass-clips()`), and the most rows of
/// them, the least of what `streams`' lanes on `reading` carry
/// (`model.max-pass-voxels()`).
fn most_clips(streams: &[Stream], reading: &str) -> std::result::Result<Clips, Failed> {
    let mut most = Clips {
        bound: model::max_pass_clips(),
        voxels: 0,
    };
    for stream in streams {
        let on = [("reading", reading), ("stream", &stream.name)];
        let rows = model::max_pass_voxels(&on.map(|(k, v)| (k.to_string(), v.to_string())))?;
        if rows > 0 && (most.voxels == 0 || rows < most.voxels) {
            most.voxels = rows;
        }
    }
    Ok(most)
}

/// [`fit`] for a deployment carrying `max` rows a fire, `seat` a lane's
/// sequence and `most` voxel clips a fire, and rows of them (0: unbounded).
fn fits(max: u32, seat: u32, most: Clips) -> impl Fn((u32, u32), Clips) -> Fitted {
    move |(total, widest), clips| {
        images::rows_fit(total, widest, max, seat)?;
        images::clips_fit(clips.bound, most.bound)?;
        images::pass_voxels_fit(clips.voxels, most.voxels)
    }
}

/// A pass built, and where it says it landed, on a lane that keeps a state.
type Built = (ForwardPass, Option<Channel>);

/// A step's fires: every group in one where it fits (`pass_of(groups,
/// None)`), else each group a fire of its own (`pass_of([g], Some(i))`),
/// as the release runs each its own forward; the refusal `fits` answers
/// where a fire of one group does not fit (the inner error). A fire is
/// weighed by the rows and the clips its pass binds as built (a guided
/// pair's, where one fire of the deployment binds one clip: fired apart).
fn split<P>(
    groups: &[u32],
    fits: &impl Fn((u32, u32), Clips) -> Fitted,
    mut pass_of: impl FnMut(
        &[u32],
        Option<usize>,
    ) -> std::result::Result<(P, (u32, u32), Clips), Failed>,
) -> std::result::Result<std::result::Result<Vec<P>, ApiError>, Failed> {
    let (whole, rows, clips) = pass_of(groups, None)?;
    if groups.len() < 2 || fits(rows, clips).is_ok() {
        return Ok(fits(rows, clips).map(|()| vec![whole]));
    }
    let mut parts = Vec::with_capacity(groups.len());
    for (i, &g) in groups.iter().enumerate() {
        let (pass, rows, clips) = pass_of(&[g], Some(i))?;
        if let Err(refused) = fits(rows, clips) {
            return Ok(Err(refused));
        }
        parts.push(pass);
    }
    Ok(Ok(parts))
}

/// The refusal [`denoise`] answers `d` with for its fires' rows on
/// `reading`, before a pass is sent: its passes built and split as the loop
/// builds and splits them, stand-ins of the samples' shapes bound, nothing
/// submitted. `None` where every fire fits.
pub fn refusal(d: &Denoise<'_>, reading: &str) -> std::result::Result<Option<ApiError>, Failed> {
    let groups: Vec<u32> = (0..d.items * d.branches().len() as u32).collect();
    let constants: Vec<&str> = std::iter::once("guidance")
        .chain(d.constants.iter().map(|(name, _)| *name))
        .collect();
    let lands =
        (d.streams.iter()).any(|s| s.decl.inputs.iter().any(|i| i.name == "target_timestep"));
    let fits = fit(d, reading)?;
    let built = split(&groups, &fits, |part, _| {
        let pass = ForwardPass::new();
        let constant = |name: &str| constants.iter().position(|c| *c == name);
        let (_, clips) = bind_part(
            &pass,
            reading,
            part,
            d,
            constant,
            |_, s, bound| {
                Ok(match bound {
                    Bound::Sample => (d.streams[s].sample.as_ref())
                        .ok_or("a stream reads `latents` and holds no sample")?
                        .shape
                        .channel(),
                    Bound::Timestep(axis) | Bound::Target(axis) | Bound::Constant(_, axis) => {
                        *Scalar::new(false).of(axis)
                    }
                    Bound::Skips => skips_of(d, Branch::Prompt, false)?,
                })
            },
            lands,
        )?;
        let rows = pass.rows()?;
        Ok(((), (rows.total, rows.widest_lane.unwrap_or(0)), clips))
    })?;
    Ok(built.err())
}

/// Runs `d`'s loop on `pipe`: every step's pass submitted, the samples left
/// in their channels.
#[expect(
    clippy::too_many_lines,
    reason = "one loop: its bindings, its prologue and epilogue, its passes"
)]
pub async fn denoise(pipe: &Pipeline, d: Denoise<'_>) -> std::result::Result<Denoised, Failed> {
    let solver = model::solver()?;
    let start = model::start()?;
    let causal_context = model::latent()?.is_some_and(|space| space.causal_context);
    // A two-stage solver evaluates each step at its start and its middle.
    let stages = matches!(solver, Solver::Midpoint).then(|| d.sched.halved());
    let sched = stages.as_ref().unwrap_or(d.sched);
    let num_steps = sched.steps();
    let mut ts = sched.timesteps();
    ts.push(0.0); // where the last step lands
    // (a lane drawn over a stored sequence keeps its set from step to step)
    let stateful = d.stored.is_empty() && d.streams.iter().any(|s| s.decl.state);
    let per = d.streams.len() as u32;
    let branches = d.branches();
    let variants = branches.len() as u32;
    let texts = 1 + u32::from(d.cfg);
    if d.made.len() != (d.items * texts) as usize {
        return Err(format!(
            "{} prompts' inputs for {} items of {texts} each",
            d.made.len(),
            d.items
        )
        .into());
    }
    if !d.stored.is_empty() && branches.contains(&Branch::Skipped) {
        return Err("a denoiser drawing over a stored sequence skips no block".into());
    }

    // The model's grid, then each sample's stream's own where the schedule
    // reads one out for it.
    let mut grids = vec![Grid {
        first: start.scale(sched.sigmas.first().copied().unwrap_or(1.0)),
        sigmas: Channel::from(sched.sigmas.clone()),
        ts: Channel::from(ts),
        tables: Tables::of(solver, &sched.sigmas)?,
        t: None,
    }];
    let mut grid_of = vec![0usize; d.streams.len()];
    for (s, stream) in d.streams.iter().enumerate() {
        if stream.sample.is_none() {
            continue;
        }
        if let Some(mut read) =
            inferlet::latent::stream_schedule_sigmas(&stream.name, d.sched.steps(), d.cells).await?
        {
            if stages.is_some() {
                read.sigmas = inferlet::latent::halved(&read.sigmas);
                read.timesteps = inferlet::latent::halved(&read.timesteps);
            }
            let mut own_ts = read.timesteps[..num_steps as usize].to_vec();
            own_ts.push(0.0);
            grid_of[s] = grids.len();
            grids.push(Grid {
                first: start.scale(read.sigmas.first().copied().unwrap_or(1.0)),
                sigmas: Channel::from(read.sigmas.clone()),
                ts: Channel::from(own_ts),
                tables: Tables::of(solver, &read.sigmas)?,
                t: Some(Scalar::new(true)),
            });
        }
    }
    let samples: Vec<Seeded> = (0..d.items)
        .flat_map(|item| {
            d.streams
                .iter()
                .enumerate()
                .filter_map(|(s, stream)| Some((s, stream.sample.as_ref()?.shape)))
                .enumerate()
                .map(move |(j, (s, shape))| (item, j as u32, s, shape))
        })
        .map(|(item, j, s, shape)| {
            let grid = grid_of[s];
            let state = || Some(shape.channel().queued());
            let (x_in, last, d1, d2) = match grids[grid].tables {
                Tables::Euler => (None, None, None, None),
                Tables::Dpm(..) => (state(), state(), None, None),
                Tables::UniPc(_) => (None, state(), state(), state()),
                Tables::Midpoint(_) => (None, state(), None, None),
            };
            Seeded {
                item,
                s: s as u32,
                j,
                x: shape.channel().queued(),
                x_in,
                last,
                d1,
                d2,
                shape,
                grid,
            }
        })
        .collect();

    let k = Channel::new([1], dtype::u32).queued();
    let t = Scalar::new(true);
    // The timestep the step lands on, which a flow map reads beside its own.
    let lands = d
        .streams
        .iter()
        .any(|s| s.decl.inputs.iter().any(|i| i.name == "target_timestep"))
        .then(|| Scalar::new(true));
    let constants: Vec<(&str, Scalar)> = std::iter::once(("guidance", d.guidance))
        .chain(d.constants.iter().copied())
        .map(|(name, x)| (name, Scalar::constant(x)))
        .collect();
    let seeds: Vec<Channel> = (0..d.items)
        .map(|item| Channel::from([d.seed + item, 0u32]))
        .collect();
    let model_ts = grids[0].ts;

    let from = d.from;
    if from.is_some() && grids.len() > 1 {
        return Err("a drawing starts from what a request sends under one schedule".into());
    }
    let first = sched.sigmas.first().copied().unwrap_or(1.0);
    let (seeded, grids_pro, zeroed) = (samples.clone(), grids.clone(), d.zeroed.clone());
    let seeds_ep = seeds.clone();
    let noised = d.noised.clone();
    let prologue = move || {
        let zero = Tensor::constant([0u32]);
        for ch in &zeroed {
            ch.put(broadcast(Tensor::constant([0f32]), ch.shape()));
        }
        for n in &noised {
            let noise = n.shape.noise(Tensor::constant(n.key));
            n.to.put(&n.from.read() * (1.0 - n.sigma) + &noise * n.sigma);
        }
        for sample in &seeded {
            let key = scatter_set(
                seeds[sample.item as usize].read(),
                Tensor::constant([1u32]),
                Tensor::constant([sample.j]),
            );
            let noise = sample.shape.noise(key);
            let grid = &grids_pro[sample.grid];
            if let Some(from) = from.filter(|_| sample.j == 0) {
                for state in [sample.last, sample.d1, sample.d2].into_iter().flatten() {
                    state.put(&noise * 0.0);
                }
                let (rows, width) = sample.shape.rows_and_width();
                let start = match grid.tables {
                    // (a v model's sample is its latent and the noise added)
                    Tables::Dpm(tables, _) => {
                        let start = &reshape(from.latent.read(), [rows, width])
                            + &(&reshape(noise, [rows, width]) * first);
                        let start = sample.shape.reshaped(start);
                        let x_in = sample.x_in.expect("a DPM sample's input");
                        x_in.put(sample.shape.scaled(&start, at(&tables[0].read(), &zero)));
                        start
                    }
                    _ => {
                        let first = Tensor::constant([first]);
                        sample
                            .shape
                            .reshaped(from.noised(noise, first, [rows, width]))
                    }
                };
                sample.x.put(start);
                continue;
            }
            match grid.tables {
                // (the noise at the grid's first sigma: 1 for a flow from
                // pure noise, below it for an epsilon model's flow)
                Tables::Euler if grid.first == 1.0 => sample.x.put(noise),
                Tables::Euler => sample.x.put(&noise * grid.first),
                Tables::Dpm(tables, init) => {
                    let x0 = &noise * init;
                    let x_in = sample.x_in.expect("a DPM sample's input");
                    x_in.put(sample.shape.scaled(&x0, at(&tables[0].read(), &zero)));
                    sample.x.put(x0);
                    sample.last.expect("a DPM sample's last").put(&noise * 0.0);
                }
                Tables::UniPc(_) | Tables::Midpoint(_) => {
                    for state in [sample.last, sample.d1, sample.d2].into_iter().flatten() {
                        state.put(&noise * 0.0);
                    }
                    sample.x.put(noise);
                }
            }
        }
        k.put(&zero);
        t.put(&at(&model_ts.read(), &zero));
        for grid in &grids_pro {
            if let Some(own) = grid.t {
                own.put(&at(&grid.ts.read(), &zero));
            }
        }
        if let Some(lands) = lands {
            lands.put(&at(&model_ts.read(), &Tensor::constant([1u32])));
        }
    };
    let cfg = d.cfg;
    // Where one fire carries every group, a step is one pass; past it, each
    // group (a picture's conditional, its unconditional) is a pass of its
    // own, as the release runs each its own forward, its velocity kept
    // (`kept`) for the step the last pass takes.
    // (of an unguided step no unconditional, and of one that skips nothing no
    // group that would)
    let groups_of = |how: How| -> Vec<u32> {
        (0..d.items * variants)
            .filter(|g| match branches[(g % variants) as usize] {
                Branch::Prompt => true,
                Branch::Unconditional => how.guided.is_some(),
                Branch::Skipped => how.skipping,
            })
            .collect()
    };
    let beside = branches.iter().position(|b| *b == Branch::Skipped);
    let push = d.skips.as_ref().and_then(|s| Some(s.beside.as_ref()?.1));
    // Each branch's skips, at a step that skips none and one that does.
    let skips: Vec<[Channel; 2]> = match &d.skips {
        None => Vec::new(),
        Some(_) => (branches.iter())
            .map(|&b| Ok([skips_of(&d, b, false)?, skips_of(&d, b, true)?]))
            .collect::<std::result::Result<_, String>>()?,
    };
    let guidance = step_guidance(d.guidance, &d.by_expert, sched, denoisers())?;
    let kept: Vec<Vec<Channel>> = (samples.iter())
        .map(|sample| {
            let (rows, ch) = sample.shape.rows_and_width();
            (0..variants)
                .map(|_| Channel::new([rows, ch], dtype::f32).queued())
                .collect()
        })
        .collect();
    // Each stream's velocity, by its index.
    let velocities: Vec<String> = (d.streams.iter())
        .map(|s| {
            s.sample
                .as_ref()
                .map(|x| x.velocity.clone())
                .unwrap_or_default()
        })
        .collect();
    let epilogue_of = |part: Vec<u32>, last: bool, how: How| {
        let (stepped, grids_ep, velocities, kept, seeds) = (
            samples.clone(),
            grids.clone(),
            velocities.clone(),
            kept.clone(),
            seeds_ep.clone(),
        );
        move || {
            // A group's velocity: its lane's output where this pass holds it,
            // else what the pass that held it kept.
            let velocity_of = |n: usize, sample: &Seeded, variant: u32| {
                let g = sample.item * variants + variant;
                let rows = sample.shape.rows_and_width().0;
                match part.iter().position(|&held| held == g) {
                    Some(pos) => intrinsics::output_rows(
                        pos as u32 * per + sample.s,
                        &velocities[sample.s as usize],
                        rows,
                    ),
                    None => kept[n][variant as usize].take(),
                }
            };
            if !last {
                for (at, sample) in stepped.iter().enumerate() {
                    for variant in 0..variants {
                        if part.contains(&(sample.item * variants + variant)) {
                            kept[at][variant as usize].put(velocity_of(at, sample, variant));
                        }
                    }
                }
                return;
            }
            let step = k.take();
            let next = &step + 1u32;
            for (n, sample) in stepped.iter().enumerate() {
                let grid = &grids_ep[sample.grid];
                let (rows, ch) = sample.shape.rows_and_width();
                let prompt = velocity_of(n, sample, 0);
                let guided = how.guided.map(|scale| {
                    let uncond = velocity_of(n, sample, 1);
                    cfg_combine(&prompt, &uncond, &Tensor::constant([scale]))
                });
                // (pushed away from the prompt's without some blocks, from
                // which it is guided where no unconditional runs)
                let v = match beside.zip(push).filter(|_| how.skipping) {
                    None => guided.unwrap_or(prompt),
                    Some((at, scale)) => {
                        let skipped = velocity_of(n, sample, at as u32);
                        let from = guided.unwrap_or_else(|| &skipped * 1.0f32);
                        &from + &(&(&prompt - &skipped) * scale)
                    }
                };
                let sig = grid.sigmas.read();
                let xs = reshape(sample.x.take(), [rows, ch]);
                let by = |table: &Channel, i: &Tensor| broadcast(at(&table.read(), i), [rows, ch]);
                let x1 = match grid.tables {
                    Tables::Euler => {
                        let dt = &at(&sig, &next) - &at(&sig, &step);
                        euler_step(&xs, &v, &dt)
                    }
                    Tables::Dpm([c_in, c_skip, c_out, ratio, gain, mix], _) => {
                        let denoised = &(&by(&c_skip, &step) * &xs) + &(&by(&c_out, &step) * &v);
                        let last = sample.last.expect("a DPM sample's last");
                        let prev = reshape(last.take(), [rows, ch]);
                        let m = by(&mix, &step);
                        let blended = &(&denoised + &(&m * &denoised)) - &(&m * &prev);
                        let x1 = &(&by(&ratio, &step) * &xs) + &(&by(&gain, &step) * &blended);
                        last.put(sample.shape.reshaped(denoised));
                        let x_in = sample.x_in.expect("a DPM sample's input");
                        x_in.take();
                        x_in.put(sample.shape.reshaped(&x1 * &by(&c_in, &next)));
                        x1
                    }
                    Tables::UniPc([keep, last, d1, d2, now, px, pnow, pd1]) => {
                        let (prev, older, oldest) = (
                            sample.last.expect("a UniPC sample's last"),
                            sample.d1.expect("a UniPC sample's last denoised"),
                            sample.d2.expect("a UniPC sample's denoised before"),
                        );
                        let denoised = &xs - &(&broadcast(at(&sig, &step), [rows, ch]) * &v);
                        let x_prev = reshape(prev.take(), [rows, ch]);
                        let d_prev = reshape(older.take(), [rows, ch]);
                        let d_older = reshape(oldest.take(), [rows, ch]);
                        let corrected = &(&(&(&(&by(&keep, &step) * &xs)
                            + &(&by(&last, &step) * &x_prev))
                            + &(&by(&d1, &step) * &d_prev))
                            + &(&by(&d2, &step) * &d_older))
                            + &(&by(&now, &step) * &denoised);
                        let x1 = &(&(&by(&px, &step) * &corrected)
                            + &(&by(&pnow, &step) * &denoised))
                            + &(&by(&pd1, &step) * &d_prev);
                        prev.put(sample.shape.reshaped(corrected));
                        oldest.put(sample.shape.reshaped(d_prev));
                        older.put(sample.shape.reshaped(denoised));
                        x1
                    }
                    Tables::Midpoint([from, half]) => {
                        let began = sample.last.expect("a midpoint sample's start");
                        let last = reshape(began.take(), [rows, ch]);
                        let start = select(gt(by(&half, &step), 0.0f32), &last, &xs);
                        let dt = &at(&sig, &next) - &at(&from.read(), &step);
                        began.put(sample.shape.reshaped(&start * 1.0f32));
                        euler_step(&start, &v, &dt)
                    }
                };
                let covered = from.and_then(|from| Some((from, from.drawn?)));
                let x1 = match covered.filter(|_| sample.j == 0) {
                    None => x1,
                    Some((from, drawn)) => {
                        let noise = sample.shape.noise(seeds[sample.item as usize].read());
                        let kept = from.noised(noise, at(&sig, &next), [rows, ch]);
                        let drawn = broadcast(drawn.read(), [rows, ch]);
                        &(&kept * &(1.0f32 - &drawn)) + &(&x1 * &drawn)
                    }
                };
                sample.x.put(sample.shape.reshaped(x1));
            }
            t.replace(&at(&model_ts.read(), &next));
            for grid in &grids_ep {
                if let Some(own) = grid.t {
                    own.replace(&at(&grid.ts.read(), &next));
                }
            }
            if let Some(lands) = lands {
                // (past the last step, the terminal 0 once more)
                let after = min_elem(&next + 1u32, num_steps);
                lands.replace(&at(&model_ts.read(), &after));
            }
            k.put(&next);
        }
    };

    // A pass for each expert's reading (the schedule's `expert` row; one
    // `denoise` where it states none) and for the first step, which seeds
    // the samples, built once.
    let pass_of = |reading: &str,
                   first: bool,
                   part: &[u32],
                   last: bool,
                   how: How|
     -> std::result::Result<(Built, (u32, u32), Clips), Failed> {
        let pass = ForwardPass::new();
        let constant = |name: &str| constants.iter().position(|(c, _)| *c == name);
        let (mut placed, clips) = bind_part(
            &pass,
            reading,
            part,
            &d,
            constant,
            |g, s, bound| {
                let item = g / variants;
                let x = samples.iter().find(|x| x.item == item && x.s == s as u32);
                Ok(match (bound, x) {
                    (Bound::Sample, Some(x)) => x.x_in.unwrap_or(x.x),
                    (Bound::Sample, None) => {
                        return Err("a stream reads `latents` and holds no sample".into());
                    }
                    (Bound::Timestep(axis), Some(x)) => {
                        *grids[x.grid].t.as_ref().unwrap_or(&t).of(axis)
                    }
                    (Bound::Timestep(axis), None) => *t.of(axis),
                    (Bound::Target(axis), _) => *lands.as_ref().expect("lands").of(axis),
                    (Bound::Constant(at, axis), _) => *constants[at].1.of(axis),
                    (Bound::Skips, _) => skips[(g % variants) as usize][usize::from(how.skipping)],
                })
            },
            lands.is_some(),
        )?;
        if causal_context {
            let (bits, cols) = causal_context_mask(&mut placed);
            if let Some(rows) = (bits.len() as u32).checked_div(cols) {
                pass.mask(&Channel::from_shaped([rows, cols], bits))?;
            }
        }
        let over = (!d.stored.is_empty())
            .then(|| drawn_over(&pass, &placed, part, &d.stored, false))
            .transpose()?;
        let rows = pass.rows()?;
        let rows = (rows.total, rows.widest_lane.unwrap_or(0));
        if first {
            pass.prologue(prologue.clone());
        }
        let step = epilogue_of(part.to_vec(), last, how);
        let landed = stateful.then(|| Channel::new([1], dtype::u32));
        pass.epilogue(move || {
            step();
            // (every step lays the same rows in the same slots anew)
            for again in over.iter().flatten() {
                again.put(again.take());
            }
            if let Some(landed) = landed {
                landed.put(iota(1));
            }
        });
        Ok(((pass, landed), rows, clips))
    };
    // The pass before a part's: its sequences' timestep, a lane a group.
    let clocked = !d.stored.is_empty() && crate::lane("denoise", CLOCK).is_ok();
    let clock_of = |part: &[u32], first: bool| -> std::result::Result<Built, Failed> {
        let pass = ForwardPass::new();
        let placed: Vec<Placed> = (0..part.len() as u32)
            .map(|at| Placed {
                lane: at,
                group: at,
                context: false,
                rows: 1,
            })
            .collect();
        for lane in &placed {
            on(&pass, lane.lane, "denoise", CLOCK)?;
            pass.input(lane.lane, "timestep", t.of(InputAxis::Lane))?;
        }
        let over = drawn_over(&pass, &placed, part, &d.stored, true)?;
        if first {
            pass.prologue(prologue.clone());
        }
        pass.epilogue(move || {
            for again in &over {
                again.put(again.take());
            }
        });
        Ok((pass, None))
    };
    // A step's passes: the groups it runs (the release's guidance at 1 runs
    // no unconditional).
    let parts_of =
        |reading: &str, first: bool, how: How| -> std::result::Result<Vec<Built>, Failed> {
            let groups = &groups_of(how);
            let fits = fit(&d, reading)?;
            let parts = split(groups, &fits, |part, at| {
                let first = first && at.is_none_or(|i| i == 0);
                let last = at.is_none_or(|i| i + 1 == groups.len());
                let clock = clocked.then(|| clock_of(part, first)).transpose()?;
                let (pass, rows, clips) =
                    pass_of(reading, first && clock.is_none(), part, last, how)?;
                Ok((clock.into_iter().chain([pass]), rows, clips))
            })??;
            Ok(parts.into_iter().flatten().collect())
        };
    // (a step's passes, by its reading, whether it is the first, and how it
    // is guided)
    type Key = (String, bool, How);
    let mut passes: Vec<(Key, Vec<Built>)> = Vec::new();
    let mut flying = VecDeque::new();
    let mut readings = Vec::with_capacity(num_steps as usize);
    let key_of = |step: u32| -> Key {
        // (a step the schedule halves is one of the release's)
        let whole = num_steps / d.sched.steps().max(1);
        let how = How {
            guided: guided(cfg, guidance[step as usize]),
            skipping: (d.skips.as_ref())
                .is_some_and(|s| s.at(step / whole.max(1), d.sched.steps())),
        };
        (sched.reading(step), step == 0, how)
    };
    for step in 0..num_steps {
        let key = key_of(step);
        if stateful {
            // A lane that keeps a state (a recurrence over its rows) reads
            // each evaluation's rows from none: a pass and sets of its own,
            // held till it lands, two in flight.
            let parts = parts_of(&key.0, key.1, key.2)?;
            let run = groups_of(key.2);
            let lanes = run.len() * d.streams.len() / parts.len();
            for (pass, landed) in parts {
                let sets: Vec<WorkingSet> = (0..lanes).map(|_| WorkingSet::new()).collect();
                pass.state(&sets.iter().collect::<Vec<_>>(), StateGeometry::default())?;
                pass.submit(pipe)?;
                flying.push_back((pass, landed, sets));
                if flying.len() > 2
                    && let Some((_pass, Some(landed), _sets)) = flying.pop_front()
                {
                    landed.take_host::<Vec<u32>>().await?;
                }
            }
            readings.push(key.0);
            continue;
        }
        let i = match passes.iter().position(|(k, _)| *k == key) {
            Some(i) => i,
            None => {
                passes.push((key.clone(), parts_of(&key.0, key.1, key.2)?));
                passes.len() - 1
            }
        };
        for (pass, _) in &passes[i].1 {
            pass.submit(pipe)?;
        }
        // A pass no later step fires goes now: it closes as its last fire
        // lands, and its program's memory with it.
        passes.retain(|(k, _)| (step + 1..num_steps).any(|later| key_of(later) == *k));
        readings.push(key.0);
    }
    // What the solver carried and the velocities kept end with the loop: a
    // process keeps every channel it does not release, and the decode's
    // state wants their room (a fire in flight holds its own until it lands).
    let carried = (samples.iter()).flat_map(|x| [x.x_in, x.last, x.d1, x.d2]);
    for ch in (carried.flatten()).chain(kept.into_iter().flatten()) {
        ch.release();
    }
    let mut out = vec![vec![None; d.streams.len()]; d.items as usize];
    for sample in &samples {
        out[sample.item as usize][sample.s as usize] = Some(sample.x);
    }
    Ok(Denoised {
        samples: out,
        readings,
    })
}

/// How a step makes its velocity of its groups': the scale it is guided at
/// beside its unconditional, none where it runs none, and whether its lanes
/// skip what their branches do.
#[derive(Clone, Copy, PartialEq)]
struct How {
    guided: Option<f32>,
    skipping: bool,
}

/// What a lane of `branch` binds of the blocks it skips.
fn skips_of(
    d: &Denoise<'_>,
    branch: Branch,
    skipping: bool,
) -> std::result::Result<Channel, String> {
    let skips = d
        .skips
        .as_ref()
        .ok_or("no block of this model is skipped")?;
    Ok(Channel::from(skips.row(branch, skipping)))
}

/// The model's denoisers, its experts: its `denoise` reading and each
/// `denoise_{k+1}` beside it.
fn denoisers() -> usize {
    model::switch("reading").map_or(1, |readings| {
        (readings.values.iter())
            .filter(|r| {
                *r == "denoise"
                    || (r.strip_prefix("denoise_"))
                        .is_some_and(|k| !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()))
            })
            .count()
            .max(1)
    })
}

/// The guidance each of `sched`'s steps runs at: `guidance` at every step
/// where `by_expert` is empty, else the number of the expert the step fires
/// (`sched`'s `experts`), one for each of the model's `denoisers`, as Wan
/// 2.2's pipeline guides its high-noise expert's steps at `guidance_scale`
/// and its low-noise one's at `guidance_scale_2` (diffusers v0.43.0
/// `pipelines/wan/pipeline_wan.py`:597-604).
pub fn step_guidance(
    guidance: f32,
    by_expert: &[f32],
    sched: &SamplingSchedule,
    denoisers: usize,
) -> std::result::Result<Vec<f32>, String> {
    let steps = sched.steps() as usize;
    if by_expert.is_empty() {
        return Ok(vec![guidance; steps]);
    }
    if by_expert.len() != denoisers {
        return Err(format!(
            "`sampling.guidance` states {} numbers, one an expert; this model's experts are {denoisers}",
            by_expert.len()
        ));
    }
    Ok((0..steps)
        .map(|i| by_expert[sched.experts.get(i).copied().unwrap_or(0) as usize])
        .collect())
}

/// The scale a step runs its unconditional beside its conditional at, where
/// the loop is guided (`cfg`) and the step's own `guidance` is not 1; none
/// where the step runs its conditional alone.
fn guided(cfg: bool, guidance: f32) -> Option<f32> {
    (cfg && guidance != 1.0).then_some(guidance)
}

/// The rows a lane of a denoising pass holds at most as a sequence of the
/// deployment (`max_sequence`, its kv context): a lane reading a state
/// (`stateful`); 0, none, for one that keeps none, which a fire and its
/// inputs' stated most bound instead (an operator's `max_context` caps a
/// kv context, not a pass that keeps no state).
fn sequence_seat(stateful: bool, max_sequence: u32) -> u32 {
    if stateful { max_sequence } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wan 2.2 T2V-A14B at its card's 40 steps and 4.0 / 3.0: its schedule
    /// hands steps 0-12 to the high-noise expert (step 12's timestep, 875,
    /// on the boundary itself) and 13-39 to the low-noise one (backend-cpu's
    /// `wan_2_2_a14b_hands_each_step_to_diffusers_expert`), each step guided
    /// at its own expert's number; a request's one number guides them all,
    /// and a list not one an expert is refused naming both counts.
    #[test]
    fn each_step_is_guided_at_its_own_expert_s_number() {
        let sched = SamplingSchedule {
            sigmas: (0..=40).map(|i| 1.0 - i as f32 / 40.0).collect(),
            train_steps: 1000,
            timesteps: Vec::new(),
            experts: (0..40).map(|i| u32::from(i >= 13)).collect(),
        };
        let per = step_guidance(5.0, &[4.0, 3.0], &sched, 2).expect("one an expert");
        assert_eq!(per.len(), 40);
        assert!(per[..13].iter().all(|&g| g == 4.0), "{per:?}");
        assert!(per[13..].iter().all(|&g| g == 3.0), "{per:?}");
        assert_eq!(step_guidance(4.5, &[], &sched, 2), Ok(vec![4.5; 40]));
        // (an expert at 1 runs its conditional alone: [4, 1] guides steps
        // 0-12 and runs 13-39 a pass each)
        let per = step_guidance(5.0, &[4.0, 1.0], &sched, 2).expect("one an expert");
        let passes: Vec<Option<f32>> = per.iter().map(|&g| guided(true, g)).collect();
        assert!(passes[..13].iter().all(|&g| g == Some(4.0)), "{passes:?}");
        assert!(passes[13..].iter().all(Option::is_none), "{passes:?}");
        for wrong in [&[4.0][..], &[4.0, 3.0, 2.0]] {
            let refused = step_guidance(5.0, wrong, &sched, 2).expect_err("not one an expert");
            assert!(
                refused.contains(&format!("states {} numbers", wrong.len()))
                    && refused.contains("experts are 2"),
                "{refused}"
            );
        }
    }

    /// A stateless denoising lane past the kv context but within a fire
    /// passes; a lane reading a state past it is refused naming it.
    #[test]
    fn only_a_lane_keeping_state_is_held_to_a_sequence() {
        let (context, fire) = (4096, 17867);
        assert!(images::rows_fit(9216 + 300, 9216, fire, sequence_seat(false, context)).is_ok());
        let refused = images::rows_fit(9216 + 300, 9216, fire, sequence_seat(true, context));
        assert!(format!("{:?}", refused.unwrap_err()).contains("4096"));
        // past the fire, either is refused naming the fire
        let past = images::rows_fit(fire + 1, 9216, fire, sequence_seat(false, context));
        assert!(format!("{:?}", past.unwrap_err()).contains("17867"));
    }

    /// A clip and the picture it opens on lie over one clip of their lane,
    /// counted once; a lane of rows carries none, and each lane its own.
    #[test]
    fn a_lane_carries_its_clip_once_however_many_inputs_read_it() {
        use InputAxis::{Lane, Row, Voxel};
        let mut clips = Clips::default();
        let clip = [49, 44, 80, 16];
        clips.carry([(Voxel, &clip[..]), (Voxel, &clip[..]), (Lane, &[1][..])]);
        clips.carry([(Row, &[403, 128][..]), (Lane, &[1][..])]);
        assert_eq!((clips.bound, clips.voxels), (1, 49 * 44 * 80));
        clips.carry([(Voxel, &clip[..])]);
        assert_eq!((clips.bound, clips.voxels), (2, 2 * 49 * 44 * 80));
    }

    /// A guided pair (a prompt's group and its negative's, a clip each)
    /// where one fire of the deployment binds one clip goes as two fires,
    /// each its own group in order, the last its step's; where it binds two,
    /// or states no bound, as one, as before. A fire is weighed by the clips
    /// its pass binds as built: a group with a reference (flux3's `cond`
    /// stream, a latent beside its own) binds two, its pair four, and a
    /// group alone past the seat, guided or not, is refused naming both
    /// before any fire.
    #[test]
    fn a_guided_pair_past_the_clips_a_fire_binds_is_fired_apart() {
        let clips = |bound, voxels| Clips { bound, voxels };
        // (`groups` the groups, `each` the clips a group's lanes bind)
        let fires = |groups: &[u32], seat: u32, each: u32| {
            let fits = fits(17867, 0, clips(seat, 0));
            split(groups, &fits, |part, at| {
                let n = part.len() as u32;
                Ok((
                    (part.to_vec(), at),
                    (6240 * n, 6240),
                    clips(each * n, 24_960 * n),
                ))
            })
            .unwrap_or_else(|_| panic!("a part is built"))
        };
        let apart = vec![(vec![0], Some(0)), (vec![1], Some(1))];
        let whole = vec![(vec![0, 1], None)];
        assert_eq!(fires(&[0, 1], 1, 1).unwrap(), apart);
        assert_eq!(fires(&[0, 1], 2, 1).unwrap(), whole);
        assert_eq!(fires(&[0, 1], 0, 1).unwrap(), whole);
        // (unguided, one clip: one fire at seat 1, as main serves it)
        assert_eq!(fires(&[0], 1, 1).unwrap(), vec![(vec![0], None)]);
        // (with a reference: two clips a group)
        assert_eq!(fires(&[0, 1], 4, 2).unwrap(), whole);
        assert_eq!(fires(&[0, 1], 2, 2).unwrap(), apart);
        for groups in [&[0, 1][..], &[0]] {
            let refused = format!("{:?}", fires(groups, 1, 2).unwrap_err());
            assert!(
                refused.contains("2 pictures or clips") && refused.contains("at most 1"),
                "{refused}"
            );
        }
        // (rows past a fire still split as they did: clips unbounded)
        // (and so do voxel rows past one; a group's alone past it is refused)
        for (rows, voxels, held) in [
            (6240, 0, true),
            (12480, 24_960, true),
            (12480, 24_959, false),
        ] {
            let fits = fits(rows, 0, clips(0, voxels));
            let parts = split(&[0, 1], &fits, |part, at| {
                let n = part.len() as u32;
                Ok(((part.to_vec(), at), (6240 * n, 6240), clips(n, 24_960 * n)))
            })
            .unwrap_or_else(|_| panic!("a part is built"));
            match parts {
                Ok(parts) => assert!(held && parts == apart),
                Err(refused) => assert!(!held && format!("{refused:?}").contains("24960 latents")),
            }
        }
    }

    fn lane(lane: u32, group: u32, context: bool, rows: u32) -> Placed {
        Placed {
            lane,
            group,
            context,
            rows,
        }
    }

    #[test]
    fn a_lane_input_nothing_binds_is_refused_as_unservable_by_name() {
        let Failed::Refused(why) = unbound("latents", "step_id") else {
            panic!("an unbound input is the deployment's, not a failure");
        };
        assert_eq!(why.status, 501);
        assert!(
            why.message().contains("`step_id` in its `latents` stream"),
            "{}",
            why.message()
        );
    }

    #[test]
    fn a_causal_context_mask_reads_the_lanes_as_placed() {
        // Group 0 its latents lane ahead of its context lane, group 1 the
        // other way round and one row wider, stated out of lane order.
        let mut placed = [
            lane(3, 1, false, 2),
            lane(0, 0, false, 2),
            lane(2, 1, true, 2),
            lane(1, 0, true, 1),
        ];
        assert_eq!(
            laid(&mut placed),
            [
                // group 0: its context row past its latents', itself alone
                "..1", "..1", "..1",
                // group 1: context rows causal over themselves, latents rows all of them
                "1..", "11.", "11.", "11.",
            ]
        );
    }

    /// The mask's rows, a string a row: `1` where it admits a column.
    fn laid(placed: &mut [Placed]) -> Vec<String> {
        let (bits, cols) = causal_context_mask(placed);
        bits.chunks(cols as usize)
            .map(|row| row.iter().map(|&b| if b { '1' } else { '.' }).collect())
            .collect()
    }

    /// A prompt's rows are the mask's columns, causal; a picture's rows,
    /// thousands, add rows and no column: one lane's, then a guided pair's
    /// whose prompts differ in length, the longer either first or second.
    #[test]
    fn a_causal_context_mask_spans_the_widest_prompt_alone() {
        let mut one = [lane(0, 0, true, 3), lane(1, 0, false, 4096)];
        let rows = laid(&mut one);
        assert_eq!(rows.len(), 3 + 4096);
        assert_eq!(rows[..3], ["1..", "11.", "111"]);
        assert!(rows[3..].iter().all(|row| row == "111"));
        for (first, second) in [(2, 3), (3, 2)] {
            let mut pair = [
                lane(0, 0, true, first),
                lane(1, 0, false, 4096),
                lane(2, 1, true, second),
                lane(3, 1, false, 4096),
            ];
            let rows = laid(&mut pair);
            let causal = |n: u32| -> Vec<String> {
                (0..n)
                    .map(|r| {
                        (0..3)
                            .map(|c| if c <= r && c < n { '1' } else { '.' })
                            .collect()
                    })
                    .collect()
            };
            let all = |n: u32| {
                (0..3)
                    .map(|c| if c < n { '1' } else { '.' })
                    .collect::<String>()
            };
            let at = (first + 4096) as usize;
            assert_eq!(rows.len(), at + second as usize + 4096);
            assert_eq!(rows[..first as usize], causal(first)[..]);
            assert!(
                rows[first as usize..at]
                    .iter()
                    .all(|row| *row == all(first))
            );
            assert_eq!(rows[at..at + second as usize], causal(second)[..]);
            assert!(
                rows[at + second as usize..]
                    .iter()
                    .all(|row| *row == all(second))
            );
        }
    }
}
