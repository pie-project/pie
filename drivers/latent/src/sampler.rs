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
//! over a v model's sigmas ([`KDpm2m`]), or UniPC over a flow
//! ([`UniPc`]).

use std::collections::BTreeMap;

use compat::{ApiError, images};
use inferlet::latent::prelude::*;
use inferlet::model::{InputAxis, ScheduleKind, Solver};

use crate::{Failed, encode, lane, on};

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
/// model states (`conditions`), each encoding reading the prompt as given;
/// and, where a stream reads `context` and no condition makes it, its
/// `text` reading's rows over the prompt in its format's `template` as
/// `context` (and their count as `length`). Nothing where neither does.
pub fn prompted(
    pipe: &Pipeline,
    streams: &[Stream],
    template: &PromptTemplate,
    texts: &[&str],
    trace: &mut Option<Trace>,
) -> std::result::Result<Vec<BTreeMap<String, Channel>>, Failed> {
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
    let encoded = encode(pipe, context, template, texts, trace)?;
    for (inputs, (ctx, len)) in made.iter_mut().zip(encoded) {
        inputs.insert("context".into(), ctx);
        inputs.insert("length".into(), len);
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

    fn constant(x: f32) -> Scalar {
        let s = Scalar::new(false);
        s.lane.put([x]);
        s.row.put([x]);
        s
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

/// A guidance pass beside a step's conditional ([`Denoise::guides`]): its
/// group reads the negative prompt's inputs (`switch` `None`: classifier-
/// free guidance) or the prompt's with its lanes' `guide` switch set to
/// `switch`, and each stream's velocity moves by `weights[s] · (c − pass)`,
/// `s` the stream's index.
#[derive(Clone, Debug, PartialEq)]
pub struct Guide {
    pub switch: Option<String>,
    pub weights: Vec<f32>,
}

/// A loop to run: the streams laid out a lane each, what each group's
/// prompt makes (`items` items, each [`Denoise::variants`] groups: its
/// prompt's, then its negative's under guidance, or each of `guides`'s),
/// the schedule over a latent of `cells` cells, and the constants the
/// lanes bind by name.
pub struct Denoise<'a> {
    pub streams: &'a [Stream],
    pub made: &'a [BTreeMap<String, Channel>],
    pub items: u32,
    pub seed: u32,
    pub sched: &'a SamplingSchedule,
    pub cells: u32,
    pub guidance: f32,
    pub cfg: bool,
    /// The guidance passes, where the model states them past classifier-free
    /// guidance alone ([`guides_of`]): each item's groups past its first, in
    /// this order. Empty: `cfg`'s pair, `v_u + guidance · (v_c − v_u)`.
    pub guides: &'a [Guide],
    /// Each stream's guidance rescale (diffusers' `rescale_noise_cfg`), by
    /// its index: 0, or none stated, leaves the guided velocity as it is.
    pub rescale: &'a [f32],
    pub constants: Vec<(&'static str, f32)>,
    /// Channels of `made` the loop's prologue fills with zeros (a negative
    /// a model reads as zeros where a prompt's inputs go).
    pub zeroed: Vec<Channel>,
}

/// A model's guidance passes and each stream's rescale ([`guides_of`]).
pub type Guides = (Vec<Guide>, Vec<f32>);

/// The guidance a model states past classifier-free guidance alone
/// (`latent.guides`), for `streams` as they are laid out (each a name and
/// whether it holds a sample), at the request's
/// `guidance`: its passes ([`Guide`]) and each stream's rescale, by index.
/// `None` where it states none, or where what it states is classifier-free
/// guidance alone once weighed (a lone negative pass of one weight on every
/// sampled stream, nothing rescaled), which [`Denoise::cfg`] runs as it
/// always has.
///
/// Stated as `{"passes": [{"leaves": l, "weights": {stream: w}}],
/// "rescale": {stream: r}}`: `leaves` is `negative` (the negative prompt's
/// group) or a value of the program's `guide` switch, its lanes' (the prompt's
/// group, that part left out); `w` the weight on `(c − pass)`. The request's
/// `guidance` is the negative's pass on the picture's stream (`latents`):
/// its weight there is `guidance − 1`, its others as stated. A pass of weight
/// 0 on every stream is not fired.
pub fn guides_of(
    meta: &serde_json::Value,
    streams: &[(&str, bool)],
    guidance: f32,
) -> std::result::Result<Option<Guides>, String> {
    let Some(stated) = meta.pointer("/latent/guides") else {
        return Ok(None);
    };
    let by_stream = |table: Option<&serde_json::Value>, what: &str| {
        let table = table.and_then(serde_json::Value::as_object);
        (streams.iter())
            .map(|&(name, _)| match table.and_then(|t| t.get(name)) {
                None => Ok(0.0),
                Some(w) => (w.as_f64())
                    .map(|w| w as f32)
                    .ok_or_else(|| format!("`latent.guides` states {what} {w} for `{name}`")),
            })
            .collect::<std::result::Result<Vec<f32>, String>>()
    };
    let passes = (stated.get("passes").and_then(serde_json::Value::as_array))
        .ok_or("`latent.guides` states no `passes`")?;
    let mut guides = Vec::new();
    for pass in passes {
        let leaves = (pass.get("leaves").and_then(serde_json::Value::as_str))
            .ok_or_else(|| format!("a guidance pass leaving out nothing it names: {pass}"))?;
        let mut weights = by_stream(pass.get("weights"), "the weight")?;
        let switch = (leaves != "negative").then(|| leaves.to_string());
        if switch.is_none()
            && let Some(at) = streams.iter().position(|&(name, _)| name == "latents")
        {
            weights[at] = guidance - 1.0;
        }
        if weights.iter().any(|&w| w != 0.0) {
            guides.push(Guide { switch, weights });
        }
    }
    let rescale = by_stream(stated.get("rescale"), "the rescale")?;
    let sampled: Vec<usize> = (0..streams.len()).filter(|&s| streams[s].1).collect();
    let plain = match guides.as_slice() {
        [] => true,
        [
            Guide {
                switch: None,
                weights,
            },
        ] => sampled.iter().all(|&s| weights[s] == weights[sampled[0]]),
        _ => false,
    };
    if plain && sampled.iter().all(|&s| rescale[s] <= 0.0) {
        return Ok(None);
    }
    Ok(Some((guides, rescale)))
}

/// Each of `streams`'s names, and whether it holds a sample ([`guides_of`]).
#[must_use]
pub fn named(streams: &[Stream]) -> Vec<(&str, bool)> {
    (streams.iter())
        .map(|s| (s.name.as_str(), s.sample.is_some()))
        .collect()
}

impl Denoise<'_> {
    /// The groups an item takes: its prompt's, and a group each guidance
    /// pass beside it.
    #[must_use]
    pub fn variants(&self) -> u32 {
        1 + if self.guides.is_empty() {
            u32::from(self.cfg)
        } else {
            self.guides.len() as u32
        }
    }
}

/// What a loop leaves: each item's samples, a stream's latent at its index
/// (`None` for a stream that conditions), and the readings it fired.
pub struct Denoised {
    pub samples: Vec<Vec<Option<Channel>>>,
    pub readings: Vec<String>,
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
/// DPM's last denoised in `last`).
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
}

/// Binds the lanes of `part`'s groups (of `d`'s, `1 + cfg` an item) on `pass` for `reading`, a stream a
/// lane: each input a stream is given, else what the loop makes of it
/// ([`Bound`], from `chan`: a group, a stream, what it binds), else what its
/// group's prompt makes. `constant` names a constant's index; `lands`,
/// whether the step's landing timestep is bound. Returns the lanes placed
/// and the voxel clips bound: one each voxel input a lane is given, as the
/// engine counts a pass's clips (`model.max-pass-clips()`).
fn bind_part(
    pass: &ForwardPass,
    reading: &str,
    part: &[u32],
    d: &Denoise<'_>,
    constant: impl Fn(&str) -> Option<usize>,
    mut chan: impl FnMut(u32, usize, Bound) -> std::result::Result<Channel, Failed>,
    lands: bool,
) -> std::result::Result<(Vec<Placed>, u32), Failed> {
    let (per, variants) = (d.streams.len() as u32, d.variants());
    let (mut placed, mut clips) = (Vec::new(), 0u32);
    for (pos, &g) in part.iter().enumerate() {
        let pos = pos as u32;
        let made = (d.made.get(g as usize))
            .ok_or_else(|| format!("no prompt's inputs for group {g} of {variants} an item"))?;
        for (s, stream) in d.streams.iter().enumerate() {
            let at = pos * per + s as u32;
            on(pass, at, reading, &stream.name)?;
            // A guidance pass's lanes set the switch it leaves a part out by.
            let guide = (g % variants)
                .checked_sub(1)
                .and_then(|i| d.guides.get(i as usize));
            if let Some(switch) = guide.and_then(|guide| guide.switch.as_deref()) {
                pass.switch(at, "guide", switch)?;
            }
            pass.group(at, pos)?;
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
            for input in &stream.decl.inputs {
                clips += u32::from(input.axis == InputAxis::Voxel);
                if let Some(ch) = given(&input.name) {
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
                    _ => constant(name).map(|at| Bound::Constant(at, input.axis)),
                };
                let ch = match bound {
                    Some(bound) => chan(g, s, bound)?,
                    None if made.contains_key(name) => made[name],
                    None => return Err(unbound(&stream.name, name)),
                };
                pass.input(at, name, &ch)?;
            }
        }
    }
    Ok((placed, clips))
}

/// Whether a fire of `(total, widest)` rows, as a pass counts them, and of
/// `clips` voxel clips fits this deployment: no more rows than one fire
/// carries, and no lane past a sequence where a lane of `streams` reads a
/// state (a kv cache, a recurrent state); a stateless one, no more than a
/// fire and its inputs' stated most; no more clips than one fire binds
/// (`model.max-pass-clips()`). A size past it is the request's to fix: a
/// 400 naming both figures.
fn fit(streams: &[Stream]) -> impl Fn((u32, u32), u32) -> std::result::Result<(), ApiError> {
    let seat = sequence_seat(
        streams.iter().any(|s| s.decl.state),
        model::max_sequence_tokens(),
    );
    fits(model::max_pass_rows(), seat, model::max_pass_clips())
}

/// [`fit`] for a deployment carrying `max` rows a fire, `seat` a lane's
/// sequence and `clips` voxel clips a fire (0: unbounded).
fn fits(
    max: u32,
    seat: u32,
    clips: u32,
) -> impl Fn((u32, u32), u32) -> std::result::Result<(), ApiError> {
    move |(total, widest), bound| {
        images::rows_fit(total, widest, max, seat)?;
        images::clips_fit(bound, clips)
    }
}

/// A step's fires: every group in one where it fits (`pass_of(groups,
/// None)`), else each group a fire of its own (`pass_of([g], Some(i))`),
/// as the release runs each its own forward; the refusal `fits` answers
/// where a fire of one group does not fit (the inner error). A fire is
/// weighed by the rows and the clips its pass binds as built (a guided
/// pair's, where one fire of the deployment binds one clip: fired apart).
fn split<P>(
    groups: &[u32],
    fits: &impl Fn((u32, u32), u32) -> std::result::Result<(), ApiError>,
    mut pass_of: impl FnMut(&[u32], Option<usize>) -> std::result::Result<(P, (u32, u32), u32), Failed>,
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
    let variants = d.variants();
    let groups: Vec<u32> = (0..d.items * variants).collect();
    let constants: Vec<&str> = std::iter::once("guidance")
        .chain(d.constants.iter().map(|(name, _)| *name))
        .collect();
    let lands =
        (d.streams.iter()).any(|s| s.decl.inputs.iter().any(|i| i.name == "target_timestep"));
    let fits = fit(d.streams);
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
    let num_steps = d.sched.steps();
    let mut ts = d.sched.timesteps();
    ts.push(0.0); // where the last step lands
    let per = d.streams.len() as u32;
    let variants = d.variants();
    if d.made.len() != (d.items * variants) as usize {
        return Err(format!(
            "{} prompts' inputs for {} items of {variants} groups",
            d.made.len(),
            d.items
        )
        .into());
    }

    // The model's grid, then each sample's stream's own where the schedule
    // reads one out for it.
    let mut grids = vec![Grid {
        first: start.scale(d.sched.sigmas.first().copied().unwrap_or(1.0)),
        sigmas: Channel::from(d.sched.sigmas.clone()),
        ts: Channel::from(ts),
        tables: Tables::of(solver, &d.sched.sigmas)?,
        t: None,
    }];
    let mut grid_of = vec![0usize; d.streams.len()];
    for (s, stream) in d.streams.iter().enumerate() {
        if stream.sample.is_none() {
            continue;
        }
        if let Some(read) =
            inferlet::latent::stream_schedule_sigmas(&stream.name, num_steps, d.cells).await?
        {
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

    let (seeded, grids_pro, zeroed) = (samples.clone(), grids.clone(), d.zeroed.clone());
    let prologue = move || {
        let zero = Tensor::constant([0u32]);
        for ch in &zeroed {
            ch.put(broadcast(Tensor::constant([0f32]), ch.shape()));
        }
        for sample in &seeded {
            let key = scatter_set(
                seeds[sample.item as usize].read(),
                Tensor::constant([1u32]),
                Tensor::constant([sample.j]),
            );
            let noise = sample.shape.noise(key);
            let grid = &grids_pro[sample.grid];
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
                Tables::UniPc(_) => {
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
    let (cfg, guidance) = (d.cfg, d.guidance);
    let (guides, rescale) = (d.guides.to_vec(), d.rescale.to_vec());
    // Where one fire carries every group, a step is one pass; past it, each
    // group (a picture's conditional, its unconditional) is a pass of its
    // own, as the release runs each its own forward, its velocity kept
    // (`kept`) for the step the last pass takes.
    let groups: Vec<u32> = (0..d.items * variants).collect();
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
    let epilogue_of = |part: Vec<u32>, last: bool| {
        let (stepped, grids_ep, velocities, kept, guides, rescale) = (
            samples.clone(),
            grids.clone(),
            velocities.clone(),
            kept.clone(),
            guides.clone(),
            rescale.clone(),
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
                let v = velocity_of(n, sample, 0);
                let sig = grid.sigmas.read();
                let xs = reshape(sample.x.take(), [rows, ch]);
                // The guided velocity: cfg's pair as it always was, else the
                // conditional moved by each pass's weight on its difference,
                // rescaled where the stream states it (`guided`).
                let v = if !guides.is_empty() {
                    let s = sample.s as usize;
                    let passes: Vec<(f32, Tensor)> = (guides.iter().enumerate())
                        .map(|(i, guide)| {
                            let w = guide.weights.get(s).copied().unwrap_or(0.0);
                            (w, velocity_of(n, sample, 1 + i as u32))
                        })
                        .collect();
                    let r = rescale.get(s).copied().unwrap_or(0.0);
                    let sigma = broadcast(at(&sig, &step), [rows, ch]);
                    guided(&v, &passes, r, &xs, &sigma, (rows, ch))
                } else if cfg {
                    let uncond = velocity_of(n, sample, 1);
                    cfg_combine(&v, &uncond, &Tensor::constant([guidance]))
                } else {
                    v
                };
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
                   last: bool|
     -> std::result::Result<(ForwardPass, (u32, u32), u32), Failed> {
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
        let rows = pass.rows()?;
        let rows = (rows.total, rows.widest_lane.unwrap_or(0));
        if first {
            pass.prologue(prologue.clone());
        }
        pass.epilogue(epilogue_of(part.to_vec(), last));
        Ok((pass, rows, clips))
    };
    let fits = fit(d.streams);
    let parts_of = |reading: &str, first: bool| -> std::result::Result<Vec<ForwardPass>, Failed> {
        Ok(split(&groups, &fits, |part, at| match at {
            None => pass_of(reading, first, part, true),
            Some(i) => pass_of(reading, first && i == 0, part, i + 1 == groups.len()),
        })??)
    };
    let mut passes: Vec<((String, bool), Vec<ForwardPass>)> = Vec::new();
    let mut readings = Vec::with_capacity(num_steps as usize);
    for step in 0..num_steps {
        let key = (d.sched.reading(step), step == 0);
        let i = match passes.iter().position(|(k, _)| *k == key) {
            Some(i) => i,
            None => {
                passes.push((key.clone(), parts_of(&key.0, key.1)?));
                passes.len() - 1
            }
        };
        for pass in &passes[i].1 {
            pass.submit(pipe)?;
        }
        readings.push(key.0);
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

    /// LTX-2's stated passes, weighed at a request's `guidance`: three beside
    /// the conditional, the negative's weight on `latents` the request's less
    /// 1, the sound's as stated, the rescale by stream; a pass of weight 0 on
    /// every stream left out; and where what is left is cfg alone at one
    /// weight and nothing rescaled, none (the pair as it always ran).
    #[test]
    fn the_stated_guidance_passes_are_weighed_at_the_request_s_guidance() {
        let meta = serde_json::json!({"latent": {"guides": {
            "passes": [
                {"leaves": "negative", "weights": {"latents": 2.0, "audio": 6.0}},
                {"leaves": "perturbed", "weights": {"latents": 1.0, "audio": 1.0}},
                {"leaves": "isolated", "weights": {"latents": 2.0, "audio": 2.0}},
            ],
            "rescale": {"latents": 0.7, "audio": 0.7},
        }}});
        let streams = [("context", false), ("latents", true), ("audio", true)];
        let (guides, rescale) = guides_of(&meta, &streams, 4.0).unwrap().unwrap();
        assert_eq!(
            guides,
            [
                Guide {
                    switch: None,
                    weights: vec![0.0, 3.0, 6.0]
                },
                Guide {
                    switch: Some("perturbed".into()),
                    weights: vec![0.0, 1.0, 1.0]
                },
                Guide {
                    switch: Some("isolated".into()),
                    weights: vec![0.0, 2.0, 2.0]
                },
            ]
        );
        assert_eq!(rescale, [0.0, 0.7, 0.7]);

        let off = serde_json::json!({"latent": {"guides": {"passes": [
            {"leaves": "negative", "weights": {"latents": 2.0, "audio": 2.0}},
            {"leaves": "perturbed", "weights": {"latents": 0.0, "audio": 0.0}},
        ]}}});
        assert_eq!(guides_of(&off, &streams, 3.0).unwrap(), None, "cfg alone");
        let (guides, _) = guides_of(&off, &streams, 5.0).unwrap().unwrap();
        assert_eq!(guides.len(), 1, "cfg at two weights is no plain pair");
        assert_eq!(
            guides_of(&serde_json::json!({"latent": {}}), &streams, 3.0).unwrap(),
            None
        );
        assert!(
            guides_of(
                &serde_json::json!({"latent": {"guides": {}}}),
                &streams,
                3.0
            )
            .is_err()
        );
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
        // (`groups` the groups, `each` the clips a group's lanes bind)
        let fires = |groups: &[u32], seat: u32, each: u32| {
            let fits = fits(17867, 0, seat);
            split(groups, &fits, |part, at| {
                let n = part.len() as u32;
                Ok(((part.to_vec(), at), (6240 * n, 6240), each * n))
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
        let fits = fits(6240, 0, 0);
        let parts = split(&[0, 1], &fits, |part, at| {
            Ok(((part.to_vec(), at), (6240 * part.len() as u32, 6240), 0))
        })
        .unwrap_or_else(|_| panic!("a part is built"))
        .unwrap();
        assert_eq!(parts, apart);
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
