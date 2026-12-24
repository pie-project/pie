use crate::eta::{
    Channel, ForwardPass, Pipeline, broadcast, gather, max_elem, min_elem, normal, reduce_sum,
    reshape, sqrt,
};
use crate::model::{ScheduleFact, ScheduleKind};
use crate::pieces::{Mark, Pieces};
use eta_dsl::Tensor;

mod conditions;
pub use conditions::conditioned;

pub mod prelude {
    pub use super::{
        DenoiseLoop, Dpm2m, Dpm2mChannels, KDpm2m, PromptTemplate, ReadSchedule, SamplingSchedule,
        Trace, UniPc, apg, at, cfg_combine, conditioned, cut, cut_prompt, dynamic_shift,
        euler_step, guided, noise, rng_state,
    };
    pub use crate::eta::prelude::*;
}

/// How a model's text encoder reads a prompt: the text its release writes
/// around one, and how many rows of its own it cuts from the encoder's output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptTemplate {
    before: String,
    after: String,
    /// The leading rows of the encoder's output the denoiser does not read.
    pub drop: u32,
}

impl Default for PromptTemplate {
    /// The prompt's text alone.
    fn default() -> Self {
        Self {
            before: String::new(),
            after: String::new(),
            drop: 0,
        }
    }
}

impl PromptTemplate {
    /// `pattern` is text with one `{}` where the prompt goes.
    pub fn new(pattern: &str, drop: u32) -> Result<Self, String> {
        match pattern.split_once("{}") {
            Some((before, after)) if !after.contains("{}") => Ok(Self {
                before: before.into(),
                after: after.into(),
                drop,
            }),
            _ => Err(format!(
                "a prompt's template is a pattern with one `{{}}` where the prompt goes, not \
                 {pattern:?}"
            )),
        }
    }

    /// `prompt` as the template writes it, its text the request's.
    #[must_use]
    pub fn pieces(&self, prompt: &str) -> Pieces {
        let mut pieces = Pieces::new();
        pieces
            .control(&self.before)
            .data(prompt)
            .control(&self.after);
        pieces
    }

    /// The tokens the text encoder reads, in those its model states as roles:
    /// one `bos` first (a pattern may have written it), and `eos` last where
    /// the pattern writes nothing after the prompt (T5 reads the text alone).
    /// A role the model does not state adds nothing.
    ///
    /// # Errors
    ///
    /// What `encode` fails with.
    pub fn tokens<E>(
        &self,
        prompt: &str,
        (bos, eos): (Option<u32>, Option<u32>),
        encode: impl FnMut(&[(Mark, &str)]) -> Result<Vec<u32>, E>,
    ) -> Result<Vec<u32>, E> {
        let written = self.pieces(prompt).try_encode(encode)?.tokens;
        let first = written.first().copied();
        let mut ids: Vec<u32> = bos.filter(|&bos| first != Some(bos)).into_iter().collect();
        ids.extend(written);
        if self.after.is_empty() {
            ids.extend(eos);
        }
        Ok(ids)
    }

    /// The tokens the template writes after the prompt ([`tokens`]'s last):
    /// its text after the prompt, else the `eos` it ends with.
    ///
    /// # Errors
    ///
    /// What `encode` fails with.
    ///
    /// [`tokens`]: PromptTemplate::tokens
    pub fn suffix<E>(
        &self,
        eos: Option<u32>,
        mut encode: impl FnMut(&[(Mark, &str)]) -> Result<Vec<u32>, E>,
    ) -> Result<Vec<u32>, E> {
        if self.after.is_empty() {
            return Ok(eos.into_iter().collect());
        }
        encode(&[(Mark::Control, &self.after)])
    }
}

/// `ids`, ending in `suffix`, cut to at most `tokens` ids by the prompt's
/// own before it, as a release's tokenizer truncates the prompt and then
/// writes its template's suffix whole.
///
/// # Errors
///
/// `ids` do not end in `suffix`, or `suffix` alone is `tokens` or more.
pub fn cut_prompt(mut ids: Vec<u32>, tokens: u32, suffix: &[u32]) -> Result<Vec<u32>, String> {
    let tokens = tokens as usize;
    if ids.len() <= tokens {
        return Ok(ids);
    }
    if !ids.ends_with(suffix) || suffix.len() >= tokens {
        return Err(format!(
            "a prompt cut at {tokens} tokens keeps its template's {} after it, which its ids \
             do not end in or which leave no room",
            suffix.len()
        ));
    }
    ids.truncate(tokens - suffix.len());
    ids.extend_from_slice(suffix);
    Ok(ids)
}

/// `ids` cut to at most `tokens` ids, as a release's tokenizer truncates:
/// a cut keeps the `eos` the ids ended with.
#[must_use]
pub fn cut(mut ids: Vec<u32>, tokens: u32, eos: Option<u32>) -> Vec<u32> {
    let tokens = tokens as usize;
    if ids.len() > tokens {
        let ends = eos.filter(|&eos| ids.last() == Some(&eos));
        ids.truncate(tokens - usize::from(ends.is_some()));
        ids.extend(ends);
    }
    ids
}

/// What a sampler hands the host, recorded on request (`"trace": true`)
/// so two samplers can be held to the same inputs byte for byte: the
/// latent's shape, each image's noise seed, the schedule, the guidance,
/// each prompt's tokens, what the denoiser reads and every pass in order.
/// Each float is written as its bits (hex), so the record reads the same
/// however it is serialized.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Trace {
    pub latent: Vec<u32>,
    pub seeds: Vec<u32>,
    #[serde(serialize_with = "bits")]
    pub timesteps: Vec<f32>,
    #[serde(serialize_with = "bits")]
    pub sigmas: Vec<f32>,
    #[serde(serialize_with = "bit")]
    pub guidance: f32,
    pub cfg: bool,
    pub prompts: Vec<Vec<u32>>,
    pub denoise_inputs: Vec<String>,
    pub passes: Vec<String>,
}

fn bit<S: serde::Serializer>(x: &f32, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(&format!("{:08x}", x.to_bits()))
}

fn bits<S: serde::Serializer>(xs: &[f32], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(xs.iter().map(|x| format!("{:08x}", x.to_bits())))
}

/// The noise levels a sampler steps through, whatever integrates them (a
/// flow's Euler steps, DPM-Solver over a diffusion's sigmas): `sigmas`,
/// descending to a final 0, and the timestep the model reads at each.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingSchedule {
    pub sigmas: Vec<f32>,
    pub train_steps: u32,
    /// The timestep of each sigma as the model states it (its `schedule`
    /// reading's `timesteps`), one a sigma; empty where it states none and
    /// a timestep is the sigma times `train_steps`.
    pub timesteps: Vec<f32>,
    /// The expert each step fires (its `schedule` reading's `expert`): 0
    /// the `denoise` reading, `k` the `denoise_{k+1}`; empty where the
    /// model states one expert.
    pub experts: Vec<u32>,
}

impl SamplingSchedule {
    pub fn from_model(steps: u32, rows: Option<u32>) -> Result<SamplingSchedule, String> {
        let Some(schedule) = crate::model::schedule()? else {
            return Err("this model states no schedule; nothing here denoises".to_string());
        };
        SamplingSchedule::from_schedule(&schedule, steps, rows)
    }

    pub fn from_schedule(
        fact: &ScheduleFact,
        steps: u32,
        rows: Option<u32>,
    ) -> Result<SamplingSchedule, String> {
        if fact.kind != ScheduleKind::Flow {
            return Err(format!(
                "a schedule built from its fact here is a flow's; this model's is {:?}",
                fact.kind
            ));
        }
        let steps = steps.max(1);
        let mut sigmas: Vec<f32> = if fact.pinned_sigmas.is_empty() {
            let raw: Vec<f32> = (0..steps).map(|i| 1.0 - i as f32 / steps as f32).collect();
            let shift = match rows {
                Some(rows) if fact.shift > 0.0 => dynamic_shift(rows, fact.shift),
                _ => fact.shift,
            };
            raw.into_iter()
                .map(|sigma| shift_sigma(sigma, shift))
                .collect()
        } else {
            resample(&fact.pinned_sigmas, steps as usize)
        };
        sigmas.push(0.0);
        Ok(SamplingSchedule {
            sigmas,
            train_steps: fact.train_steps.max(1),
            timesteps: Vec::new(),
            experts: Vec::new(),
        })
    }

    /// The model's own schedule for `steps` steps over a latent of `cells`
    /// cells, fired from its `schedule` reading (the model computes it: a
    /// row of `sigmas`, and of `timesteps` where it states them, as wide as
    /// the lane's outputs); the stated schedule fact where the model has no
    /// such reading.
    pub async fn of_model(steps: u32, cells: u32) -> Result<SamplingSchedule, String> {
        let fact = crate::model::schedule()?;
        match (schedule_sigmas(steps, cells).await?, fact) {
            // The model's timesteps need no train steps of the host's.
            (Some(read), fact) if !read.timesteps.is_empty() => Ok(SamplingSchedule {
                sigmas: read.sigmas,
                train_steps: fact.map_or(1, |fact| fact.train_steps.max(1)),
                timesteps: read.timesteps,
                experts: read.experts,
            }),
            (Some(read), Some(fact)) => Ok(SamplingSchedule {
                sigmas: read.sigmas,
                train_steps: fact.train_steps.max(1),
                timesteps: Vec::new(),
                experts: read.experts,
            }),
            (Some(_), None) => Err(
                "this model's `schedule` reads out no `timesteps` and it states no train steps"
                    .to_string(),
            ),
            (None, Some(fact)) => SamplingSchedule::from_schedule(&fact, steps, None),
            (None, None) => Err("this model states no schedule; nothing here denoises".to_string()),
        }
    }

    /// The schedule from step `from` on: a partial denoise (img2img's
    /// strength) runs its last steps, sigmas and timesteps alike.
    #[must_use]
    pub fn skip(&self, from: usize) -> SamplingSchedule {
        let from = from.min(self.sigmas.len().saturating_sub(1));
        SamplingSchedule {
            sigmas: self.sigmas[from..].to_vec(),
            train_steps: self.train_steps,
            timesteps: self
                .timesteps
                .get(from..)
                .map_or_else(Vec::new, <[f32]>::to_vec),
            experts: self
                .experts
                .get(from..)
                .map_or_else(Vec::new, <[u32]>::to_vec),
        }
    }

    /// The reading step `i` fires: `denoise` for expert 0 (and where the
    /// model states one expert), `denoise_{k+1}` for expert `k`.
    #[must_use]
    pub fn reading(&self, i: u32) -> String {
        match self.experts.get(i as usize) {
            None | Some(0) => "denoise".to_string(),
            Some(k) => format!("denoise_{}", k + 1),
        }
    }

    #[must_use]
    pub fn from_sigmas(mut sigmas: Vec<f32>, train_steps: u32) -> SamplingSchedule {
        if sigmas.last().is_none_or(|&last| last != 0.0) {
            sigmas.push(0.0);
        }
        SamplingSchedule {
            sigmas,
            train_steps: train_steps.max(1),
            timesteps: Vec::new(),
            experts: Vec::new(),
        }
    }

    #[must_use]
    pub fn steps(&self) -> u32 {
        u32::try_from(self.sigmas.len().saturating_sub(1)).unwrap_or(u32::MAX)
    }

    #[must_use]
    pub fn dt(&self, i: u32) -> f32 {
        let i = i as usize;
        match (self.sigmas.get(i), self.sigmas.get(i + 1)) {
            (Some(&from), Some(&to)) => to - from,
            _ => 0.0,
        }
    }

    #[must_use]
    pub fn dts(&self) -> Vec<f32> {
        (0..self.steps()).map(|i| self.dt(i)).collect()
    }

    #[must_use]
    pub fn timestep(&self, i: u32) -> f32 {
        if let Some(&t) = self.timesteps.get(i as usize) {
            return t;
        }
        self.sigmas.get(i as usize).copied().unwrap_or(0.0) * self.train_steps as f32
    }

    #[must_use]
    pub fn timesteps(&self) -> Vec<f32> {
        (0..self.steps()).map(|i| self.timestep(i)).collect()
    }

    #[must_use]
    pub fn handover(&self, boundary: f32) -> u32 {
        self.sigmas[..self.sigmas.len().saturating_sub(1)]
            .iter()
            .position(|&sigma| sigma <= boundary)
            .map_or(self.steps(), |i| i as u32)
    }
}

/// What a model's `schedule` reading computes for one schedule: `steps + 1`
/// sigmas, the timestep of each where the reading states `timesteps`, and
/// the expert each step fires where it states `expert` (each empty where
/// it does not).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadSchedule {
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
    pub experts: Vec<u32>,
}

/// The most steps the model's `schedule` reading holds: its `sigmas` row,
/// one column a step and the terminal 0; `None` where it states no such
/// reading (a stated schedule fact resamples to any count).
#[must_use]
pub fn most_steps() -> Option<u32> {
    let lane = crate::model::lane_of(&[("reading", "schedule")]).ok()?;
    (lane.outputs.iter())
        .find(|o| o.name == "sigmas")
        .map(|o| o.width.saturating_sub(1))
}

/// The schedule the model's `schedule` reading computes for `steps` steps
/// over a latent of `cells` cells, or `None` when the model has no such
/// reading. One row of `sigmas` (and of `timesteps`, where stated), as wide
/// as the lane's output states, holds it: columns `0..steps` the schedule,
/// column `steps` its terminal 0. A count of steps the row cannot hold is
/// refused, naming that width.
pub async fn schedule_sigmas(steps: u32, cells: u32) -> Result<Option<ReadSchedule>, String> {
    read_schedule(steps, cells, None).await
}

/// The grid of its own a stream of the denoiser steps on, where the
/// model's `schedule` reading reads one out for it (`<stream>.sigmas`, and
/// `<stream>.timesteps` where stated: a joint model's audio at a shift of
/// its own), as [`schedule_sigmas`] reads the model's; `None` where it
/// reads none, the stream stepping on the model's grid.
pub async fn stream_schedule_sigmas(
    stream: &str,
    steps: u32,
    cells: u32,
) -> Result<Option<ReadSchedule>, String> {
    read_schedule(steps, cells, Some(stream)).await
}

async fn read_schedule(
    steps: u32,
    cells: u32,
    stream: Option<&str>,
) -> Result<Option<ReadSchedule>, String> {
    let Ok(lane) = crate::model::lane_of(&[("reading", "schedule")]) else {
        return Ok(None);
    };
    let named = |name: &str| stream.map_or_else(|| name.to_string(), |s| format!("{s}.{name}"));
    let width_of = |name: &str| {
        let name = named(name);
        lane.outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
    };
    let width = match (width_of("sigmas"), stream) {
        (Some(width), _) => width,
        (None, Some(_)) => return Ok(None),
        (None, None) => return Err("the `schedule` reading reads out no `sigmas`".into()),
    };
    let stated = |name: &str| match width_of(name) {
        None => Ok(false),
        Some(w) if w == width => Ok(true),
        Some(w) => Err(format!(
            "the `schedule` reading's `{name}` is {w} wide and its `sigmas` {width}"
        )),
    };
    let timesteps = stated("timesteps")?;
    // The experts a step fires are the model's, not a stream's.
    let experts = stream.is_none() && stated("expert")?;
    let steps = steps.max(1);
    if steps >= width {
        return Err(format!(
            "{steps} steps: this model's schedule holds at most {} (`sigmas` is {width} wide)",
            width - 1
        ));
    }
    let row = |x: f32| {
        let ch = Channel::new([1, 1], crate::eta::dtype::f32);
        ch.put([x]);
        ch
    };
    let pass = ForwardPass::new();
    pass.release_on_drop();
    pass.switch(0, "reading", "schedule")?;
    pass.input(0, "steps", &row(steps as f32))?;
    // A schedule whose shift is fixed reads no extent, and its lane none.
    if lane.inputs.iter().any(|i| i.name == "latent_cells") {
        pass.input(0, "latent_cells", &row(cells as f32))?;
    }
    let sig = Channel::new([1, width], crate::eta::dtype::f32);
    let ts = timesteps.then(|| Channel::new([1, width], crate::eta::dtype::f32));
    let ex = experts.then(|| Channel::new([1, width], crate::eta::dtype::f32));
    let (sigmas_at, timesteps_at) = (named("sigmas"), named("timesteps"));
    pass.epilogue(move || {
        sig.put(crate::eta::intrinsics::output_rows(0, &sigmas_at, 1));
        if let Some(ts) = ts {
            ts.put(crate::eta::intrinsics::output_rows(0, &timesteps_at, 1));
        }
        if let Some(ex) = ex {
            ex.put(crate::eta::intrinsics::output_rows(0, "expert", 1));
        }
    });
    let pipe = Pipeline::new();
    pass.submit(&pipe)?;
    let take = |ch: Channel| async move {
        let row: Vec<f32> = ch.take_host().await?;
        ch.release();
        Ok::<_, String>(row[..=steps as usize].to_vec())
    };
    let sigmas = take(sig).await?;
    let timesteps = match ts {
        Some(ts) => take(ts).await?,
        None => Vec::new(),
    };
    // An expert per step: the row's first `steps` columns, as whole numbers.
    let experts = match ex {
        Some(ex) => take(ex).await?[..steps as usize]
            .iter()
            .map(|&k| k.round().max(0.0) as u32)
            .collect(),
        None => Vec::new(),
    };
    Ok(Some(ReadSchedule {
        sigmas,
        timesteps,
        experts,
    }))
}

fn shift_sigma(sigma: f32, shift: f32) -> f32 {
    if shift <= 0.0 || shift == 1.0 {
        return sigma;
    }
    shift * sigma / (1.0 + (shift - 1.0) * sigma)
}

#[must_use]
pub fn dynamic_shift(rows: u32, base_mu: f32) -> f32 {
    // The flow-match resolution-dependent shift line (diffusers'
    // `calculate_shift`): `mu` runs from `base_mu` at 256 rows to 1.15 at 4096.
    const BASE_ROWS: f32 = 256.0;
    const MAX_ROWS: f32 = 4096.0;
    const MAX_MU: f32 = 1.15;
    let slope = (MAX_MU - base_mu) / (MAX_ROWS - BASE_ROWS);
    let mu = slope * rows as f32 + (base_mu - slope * BASE_ROWS);
    mu.exp()
}

fn resample(pinned: &[f32], steps: usize) -> Vec<f32> {
    if pinned.len() == steps || pinned.len() < 2 {
        return pinned.to_vec();
    }
    (0..steps)
        .map(|i| {
            let at = i as f32 * (pinned.len() - 1) as f32 / (steps.max(2) - 1) as f32;
            let lo = at.floor() as usize;
            let hi = (lo + 1).min(pinned.len() - 1);
            let frac = at - lo as f32;
            pinned[lo] * (1.0 - frac) + pinned[hi] * frac
        })
        .collect()
}

pub fn euler_step(x: &Tensor, v: &Tensor, dt: &Tensor) -> Tensor {
    let shape = x.shape();
    x + &(v * &broadcast(dt, shape))
}

pub fn cfg_combine(cond: &Tensor, uncond: &Tensor, s: &Tensor) -> Tensor {
    let shape = cond.shape();
    uncond + &(&(cond - uncond) * &broadcast(s, shape))
}

/// The velocity `c` guided by `passes` (each a weight and its pass's
/// velocity): `c + Σ w · (c − pass)`, a pass of weight 0 leaving it as it
/// is. Where `r` is past 0, rescaled as diffusers' `rescale_noise_cfg` is
/// on the denoised sample (LTX-2's pipeline guides there, `x0 = x − σ·v`):
/// the guided `x0` times `r · std(c's x0) / std(guided x0) + (1 − r)`, the
/// standard deviations unbiased over the stream's own `rows × ch` of this
/// request, then back to a velocity, `(x − x0) / σ`.
pub fn guided(
    c: &Tensor,
    passes: &[(f32, Tensor)],
    r: f32,
    x: &Tensor,
    sigma: &Tensor,
    (rows, ch): (u32, u32),
) -> Tensor {
    let mut g = c.clone();
    for (w, pass) in passes {
        if *w != 0.0 {
            g = &g + &(&(c - pass) * *w);
        }
    }
    if r <= 0.0 {
        return g;
    }
    let (c_x0, g_x0) = (x - &(sigma * c), x - &(sigma * &g));
    let ratio = &spread(&c_x0, (rows, ch)) / &max_elem(spread(&g_x0, (rows, ch)), 1e-12f32);
    let factor = broadcast(&(&ratio * r) + (1.0 - r), [rows, ch]);
    let x0 = &g_x0 * &factor;
    &(x - &x0) / sigma
}

/// The unbiased standard deviation of every one of `x`'s `rows × ch`
/// values (torch's `std`, `n − 1` beneath): a `[1]` tensor.
pub fn spread(x: &Tensor, (rows, ch): (u32, u32)) -> Tensor {
    let n = (rows * ch) as f32;
    let total = |t: &Tensor| reshape(reduce_sum(reshape(reduce_sum(t), [1, rows])), [1]);
    let mean = &total(x) * (1.0 / n);
    let d = x - &broadcast(mean, [rows, ch]);
    sqrt(&(&total(&(&d * &d)) * (1.0 / (n - 1.0).max(1.0))))
}

pub fn apg(cond: &Tensor, uncond: &Tensor, s: f32, eta: f32, norm_threshold: f32) -> Tensor {
    let shape = cond.shape();
    let rows = shape.dims()[0];
    let per_row = |x: &Tensor| broadcast(reshape(x, [rows, 1]), shape);
    let mut diff = cond - uncond;
    if norm_threshold > 0.0 {
        let norm = sqrt(reduce_sum(&(&diff * &diff)));
        let scale = min_elem(
            &(&Tensor::constant(norm_threshold) / &max_elem(&norm, 1e-12f32)),
            1.0f32,
        );
        diff = &diff * &per_row(&scale);
    }
    let dot = reduce_sum(&(&diff * cond));
    let cond_sq = max_elem(reduce_sum(&(cond * cond)), 1e-12f32);
    let parallel = cond * &per_row(&(&dot / &cond_sq));
    let orthogonal = &diff - &parallel;
    let guidance = &orthogonal + &(&parallel * eta);
    cond + &(&guidance * (s - 1.0))
}

#[must_use]
pub fn rng_state(seed: u32) -> [u32; 2] {
    [seed, 0]
}

pub fn noise(shape: impl eta_dsl::IntoShape, seed: &Tensor) -> Tensor {
    normal(seed, shape)
}

pub fn at(vector: &Tensor, index: &Tensor) -> Tensor {
    gather(vector, reshape(index, [1]))
}

/// A denoising loop's clock: one pass a step, [`DenoiseLoop::drive`] its epilogue.
pub struct DenoiseLoop {
    pipe: Pipeline,
    step: Channel,
    timestep: Channel,
    ts: Channel,
    dts: Channel,
    fires: u32,
}

impl DenoiseLoop {
    #[must_use]
    pub fn new(sched: &SamplingSchedule) -> DenoiseLoop {
        let mut ts = vec![sched.timestep(0)];
        ts.extend(sched.timesteps());
        ts.push(0.0);
        let mut dts = vec![0.0];
        dts.extend(sched.dts());
        dts.push(0.0);
        DenoiseLoop {
            pipe: Pipeline::new(),
            step: Channel::from([0u32]),
            timestep: Channel::from([ts[0]]),
            ts: Channel::from(ts),
            dts: Channel::from(dts),
            fires: sched.steps() + 1,
        }
    }

    #[must_use]
    pub fn fires(&self) -> u32 {
        self.fires
    }

    /// The timestep this fire runs at, the `timestep` input of every lane.
    #[must_use]
    pub fn timestep(&self) -> Channel {
        self.timestep
    }

    /// The step each fire takes.
    #[must_use]
    pub fn dts(&self) -> Channel {
        self.dts
    }

    /// `pass`'s epilogue: `body(k)` at fire `k`, then the clock moves on.
    pub fn drive(&self, pass: &ForwardPass, body: impl Fn(&Tensor) + 'static) {
        let (step, timestep, ts) = (self.step, self.timestep, self.ts);
        pass.epilogue(move || {
            let k = step.take();
            body(&k);
            let next = &k + 1u32;
            timestep.take();
            timestep.put(at(&ts.read(), &next));
            step.put(&next);
        });
    }

    pub fn fire(&self, pass: &ForwardPass) -> Result<(), String> {
        pass.submit(&self.pipe)
    }

    pub fn close(&self) {
        self.pipe.close();
    }
}

impl Drop for DenoiseLoop {
    fn drop(&mut self) {
        [self.step, self.timestep, self.ts, self.dts]
            .into_iter()
            .for_each(Channel::release);
    }
}

/// DPM-Solver++ 2M over a flow schedule, as per-fire scalar tables indexed
/// by `DenoiseLoop`'s fire `k` (fire 0 is the seed and steps nowhere; fire
/// `k` steps from `sigmas[k-1]` to `sigmas[k]`). With `x0 = x - sigma_s * v`
/// the update is `x <- ratio * x + gain * D`, `D = (1 + mix) * x0 - mix *
/// x0_prev`; the first step and the step onto sigma 0 are first order.
#[derive(Clone, Debug, PartialEq)]
pub struct Dpm2m {
    pub sigma_s: Vec<f32>,
    pub ratio: Vec<f32>,
    pub gain: Vec<f32>,
    pub mix: Vec<f32>,
}

impl Dpm2m {
    #[must_use]
    pub fn of(sched: &SamplingSchedule) -> Dpm2m {
        let s = &sched.sigmas;
        let lambda = |sigma: f32| ((1.0 - sigma).max(1e-12) / sigma.max(1e-12)).ln();
        let mut tables = Dpm2m {
            sigma_s: vec![s.first().copied().unwrap_or(1.0)],
            ratio: vec![0.0],
            gain: vec![0.0],
            mix: vec![0.0],
        };
        let mut h_prev: Option<f32> = None;
        for k in 1..s.len() {
            let (ss, st) = (s[k - 1], s[k]);
            let (alpha_s, alpha_t) = (1.0 - ss, 1.0 - st);
            let e = if st <= 0.0 {
                0.0
            } else {
                (st * alpha_s) / (ss * alpha_t)
            };
            let h = if st <= 0.0 {
                f32::INFINITY
            } else {
                lambda(st) - lambda(ss)
            };
            tables.sigma_s.push(ss);
            tables.ratio.push(if ss > 0.0 { st / ss } else { 0.0 });
            tables.gain.push(-alpha_t * (e - 1.0));
            tables.mix.push(match h_prev {
                Some(hp) if h.is_finite() && hp.is_finite() && hp != 0.0 => h / (2.0 * hp),
                _ => 0.0,
            });
            h_prev = Some(h);
        }
        tables
    }

    #[must_use]
    pub fn channels(&self) -> Dpm2mChannels {
        Dpm2mChannels {
            sigma_s: Channel::from(self.sigma_s.clone()),
            ratio: Channel::from(self.ratio.clone()),
            gain: Channel::from(self.gain.clone()),
            mix: Channel::from(self.mix.clone()),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Dpm2mChannels {
    pub sigma_s: Channel,
    pub ratio: Channel,
    pub gain: Channel,
    pub mix: Channel,
}

/// DPM-Solver++ 2M (k-diffusion's `sample_dpmpp_2m`) over a variance-
/// exploding sigma schedule, for a model preconditioned at `sigma_data`
/// (k-diffusion's `VDenoiser`), as per-step scalar tables:
/// step `k` runs the model on `c_in[k] · x` at `sigmas[k]`, reads the
/// denoised `D = c_skip[k] · x + c_out[k] · F`, and lands on `sigmas[k + 1]`
/// as `x <- ratio[k] · x + gain[k] · ((1 + mix[k]) · D - mix[k] · D_prev)`.
/// The first step and the step onto sigma 0 are first order. `c_in` holds
/// one entry past the last step (its sigma's, 0's), so a step can scale
/// the next one's input.
#[derive(Clone, Debug, PartialEq)]
pub struct KDpm2m {
    pub c_in: Vec<f32>,
    pub c_skip: Vec<f32>,
    pub c_out: Vec<f32>,
    pub ratio: Vec<f32>,
    pub gain: Vec<f32>,
    pub mix: Vec<f32>,
    /// The standard deviation of the noise a sample starts from:
    /// `sqrt(sigmas[0]² + sigma_data²)` (the scheduler's `init_noise_sigma`).
    pub init: f32,
}

impl KDpm2m {
    /// The tables over `sigmas` (descending, ending in 0) for a model of
    /// prediction `kind`, v.
    ///
    /// # Errors
    ///
    /// A flow schedule, which integrates its velocity instead.
    pub fn of(sigmas: &[f32], sigma_data: f32, kind: ScheduleKind) -> Result<KDpm2m, String> {
        let sign = match kind {
            ScheduleKind::V => -1.0,
            ScheduleKind::Flow => {
                return Err("DPM-Solver++ over sigmas preconditions a v model; a \
                            flow model integrates its velocity"
                    .into());
            }
        };
        let sd2 = sigma_data * sigma_data;
        let steps = sigmas.len().saturating_sub(1);
        let mut t = KDpm2m {
            c_in: sigmas.iter().map(|s| 1.0 / (s * s + sd2).sqrt()).collect(),
            c_skip: Vec::with_capacity(steps),
            c_out: Vec::with_capacity(steps),
            ratio: Vec::with_capacity(steps),
            gain: Vec::with_capacity(steps),
            mix: Vec::with_capacity(steps),
            init: sigmas.first().map_or(1.0, |s| (s * s + sd2).sqrt()),
        };
        let mut h_prev: Option<f32> = None;
        for k in 0..steps {
            let (s, next) = (sigmas[k], sigmas[k + 1]);
            t.c_skip.push(sd2 / (s * s + sd2));
            t.c_out.push(sign * s * sigma_data / (s * s + sd2).sqrt());
            let ratio = if s > 0.0 { next / s } else { 0.0 };
            t.ratio.push(ratio);
            t.gain.push(1.0 - ratio);
            // (h = log(sigma / sigma'), infinite onto sigma 0)
            let h = if next > 0.0 {
                (s / next).ln()
            } else {
                f32::INFINITY
            };
            t.mix.push(match h_prev {
                Some(hp) if h.is_finite() && hp.is_finite() && hp != 0.0 => h / (2.0 * hp),
                _ => 0.0,
            });
            h_prev = Some(h);
        }
        Ok(t)
    }
}

/// UniPC (diffusers' `UniPCMultistepScheduler`, `predict_x0`) over a flow's
/// sigmas, as per-step scalar tables over the denoised `D = x - sigma · v`
/// of the sample `x` the model read at `sigmas[k]`. Step `k` first corrects
/// that sample (UniC, from the last corrected sample `x_c'` and the last two
/// denoised), `x_c = keep[k] · x + last[k] · x_c' + d1[k] · D_{k-1} +
/// d2[k] · D_{k-2} + now[k] · D_k` (`x` itself at step 0), then predicts
/// the sample at `sigmas[k + 1]` (UniP), `x <- px[k] · x_c + pnow[k] · D_k +
/// pd1[k] · D_{k-1}`. Each step's order is the config's, lowered for the
/// first steps (warmup) and, under `lower_order_final`, the last.
#[derive(Clone, Debug, PartialEq)]
pub struct UniPc {
    pub keep: Vec<f32>,
    pub last: Vec<f32>,
    pub d1: Vec<f32>,
    pub d2: Vec<f32>,
    pub now: Vec<f32>,
    pub px: Vec<f32>,
    pub pnow: Vec<f32>,
    pub pd1: Vec<f32>,
}

impl UniPc {
    /// The tables over `sigmas` (descending, ending in 0) for a solver of
    /// `order` (1 or 2), of `B(h) = e^h - 1` where `bh2` and `h` otherwise.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the tables are computed in f64 and stepped at the f32 the guest computes in"
    )]
    pub fn of(sigmas: &[f32], order: u32, bh2: bool, lower_order_final: bool) -> UniPc {
        let sigma = |i: usize| f64::from(sigmas[i]);
        // (lambda = log(alpha / sigma), alpha = 1 - sigma: infinite at 0)
        let lambda = |i: usize| {
            let s = sigma(i);
            if s <= 0.0 {
                f64::INFINITY
            } else {
                (1.0 - s).ln() - s.ln()
            }
        };
        let steps = sigmas.len().saturating_sub(1);
        let zeros = || vec![0.0f32; steps];
        let mut t = UniPc {
            keep: zeros(),
            last: zeros(),
            d1: zeros(),
            d2: zeros(),
            now: zeros(),
            px: zeros(),
            pnow: zeros(),
            pd1: zeros(),
        };
        // One step from `s` to `t`: its `h`, `-h`, `h phi_1(-h)` and `B(h)`.
        let step = |s: usize, t: usize| {
            let h = lambda(t) - lambda(s);
            let hh = -h;
            let phi = hh.exp_m1();
            (h, hh, phi, if bh2 { phi } else { hh })
        };
        let mut orders: Vec<usize> = Vec::with_capacity(steps);
        for k in 0..steps {
            let mut o = (order as usize).min(k + 1);
            if lower_order_final {
                o = o.min(steps - k);
            }
            orders.push(o);
            // UniP, from `sigmas[k]` to `sigmas[k + 1]`.
            let (h, _, phi, b) = step(k, k + 1);
            let alpha = 1.0 - sigma(k + 1);
            t.px[k] = (sigma(k + 1) / sigma(k)) as f32;
            if o == 1 {
                t.pnow[k] = (-alpha * phi) as f32;
            } else {
                let rk = (lambda(k - 1) - lambda(k)) / h;
                t.pnow[k] = (-alpha * phi + alpha * b * 0.5 / rk) as f32;
                t.pd1[k] = (-alpha * b * 0.5 / rk) as f32;
            }
            // UniC, of the step that landed here, at the order it took.
            if k == 0 {
                t.keep[k] = 1.0;
                continue;
            }
            let (h, hh, phi, b) = step(k - 1, k);
            let alpha = 1.0 - sigma(k);
            let (r0, rl, rk) = if orders[k - 1] == 1 {
                (0.0, 0.5, 1.0)
            } else {
                let rk = (lambda(k - 2) - lambda(k - 1)) / h;
                // (R = [[1, 1], [rk, 1]], b_i = h phi_i(-h) i! / B(h))
                let b1 = (phi / hh - 1.0) / b;
                let b2 = ((phi / hh - 1.0) / hh - 0.5) * 2.0 / b;
                let r0 = (b1 - b2) / (1.0 - rk);
                (r0, b1 - r0, rk)
            };
            t.last[k] = (sigma(k) / sigma(k - 1)) as f32;
            t.d1[k] = (-alpha * phi + alpha * b * r0 / rk + alpha * b * rl) as f32;
            t.d2[k] = (-alpha * b * r0 / rk) as f32;
            t.now[k] = (-alpha * b * rl) as f32;
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A token a character, its code point.
    fn chars(run: &[(Mark, &str)]) -> Result<Vec<u32>, ()> {
        Ok(run
            .iter()
            .flat_map(|(_, text)| text.chars().map(u32::from))
            .collect())
    }

    // diffusers' UniPCMultistepScheduler of Wan 2.1's config (flow sigmas,
    // shift 3, order 2, bh2, lower order final) over 6 steps, stepping
    // `v = 0.7 sin(3x) + 0.1 k - 0.2 x`, lands where its tables do.
    #[test]
    fn unipc_steps_as_the_release_scheduler_does() {
        let sigmas = [
            0.999_999,
            0.937_570_3,
            0.857_326_5,
            0.750_374_8,
            0.600_719_45,
            0.376_404_5,
            0.0,
        ];
        let t = UniPc::of(&sigmas, 2, true, true);
        let model = |x: f64, k: usize| 0.7 * (3.0 * x).sin() + 0.1 * k as f64 - 0.2 * x;
        let landed: Vec<f64> = [0.3f64, -1.2, 0.8]
            .iter()
            .map(|&x0| {
                let (mut x, mut last, mut d1, mut d2) = (x0, 0.0, 0.0, 0.0);
                for k in 0..6 {
                    let c = |table: &[f32]| f64::from(table[k]);
                    let d = x - f64::from(sigmas[k]) * model(x, k);
                    let xc = c(&t.keep) * x
                        + c(&t.last) * last
                        + c(&t.d1) * d1
                        + c(&t.d2) * d2
                        + c(&t.now) * d;
                    x = c(&t.px) * xc + c(&t.pnow) * d + c(&t.pd1) * d1;
                    (last, d2, d1) = (xc, d1, d);
                }
                x
            })
            .collect();
        for (got, want) in landed.iter().zip([-0.199_317, -2.403_788, -0.089_892]) {
            assert!((got - want).abs() < 1e-4, "{landed:?}");
        }
    }

    #[test]
    fn a_solver_is_the_one_its_release_states() {
        let of = |meta: serde_json::Value| crate::meta::Solver::of(&meta);
        assert_eq!(of(serde_json::json!({})), Ok(crate::meta::Solver::Euler));
        assert_eq!(
            of(serde_json::json!({"sampling": {"solver": "dpmpp_2m"}})),
            Ok(crate::meta::Solver::Dpmpp2m)
        );
        let unipc = serde_json::json!({"sampling": {"solver": {
            "kind": "unipc", "order": 2, "variant": "bh2", "lower_order_final": true
        }}});
        assert_eq!(
            of(unipc),
            Ok(crate::meta::Solver::UniPc {
                order: 2,
                bh2: true,
                lower_order_final: true
            })
        );
        let unstated = serde_json::json!({"sampling": {"solver": {"kind": "unipc", "order": 2}}});
        assert!(of(unstated).unwrap_err().contains("`variant`"));
        assert!(of(serde_json::json!({"sampling": {"solver": "ddim"}})).is_err());
    }

    #[test]
    fn a_prompt_ends_as_its_template_does_or_in_one_stated_eos() {
        let bare = PromptTemplate::default();
        let eos = (None, Some(1));
        assert_eq!(PromptTemplate::new("{}", 0).unwrap(), bare);
        assert_eq!(bare.tokens("ab", eos, chars).unwrap(), [97, 98, 1]);
        assert_eq!(bare.tokens("", eos, chars).unwrap(), [1]);
        assert_eq!(bare.tokens("ab", (None, None), chars).unwrap(), [97, 98]);
        let turn = PromptTemplate::new("<{}>", 0).unwrap();
        assert_eq!(turn.tokens("ab", eos, chars).unwrap(), [60, 97, 98, 62]);
    }

    #[test]
    fn a_prompt_past_its_encoders_tokens_is_cut_keeping_its_eos() {
        // 129 tokens and an eos, cut to 128: the first 127, then the eos.
        let ids: Vec<u32> = (2..131).chain([1]).collect();
        assert_eq!(ids.len(), 130);
        let kept = cut(ids.clone(), 128, Some(1));
        assert_eq!(kept.len(), 128);
        assert_eq!(kept[..127], ids[..127]);
        assert_eq!(kept[127], 1);
        // No eos stated: the first 128.
        assert_eq!(cut(ids.clone(), 128, None), ids[..128]);
        // Within the limit: as it was.
        assert_eq!(cut(ids.clone(), 130, Some(1)), ids);
    }

    #[test]
    fn a_prompt_cut_keeps_the_template_s_suffix_and_totals_the_cut() {
        // krea2's: 34 rows of template, a 600-token prompt, 5 of suffix, cut at 546.
        let suffix = [151_645, 198, 151_644, 77_091, 198];
        let ids: Vec<u32> = (0..34).chain(1000..1600).chain(suffix).collect();
        let cut = cut_prompt(ids.clone(), 546, &suffix).unwrap();
        assert_eq!(cut.len(), 546);
        assert!(cut.ends_with(&suffix));
        assert_eq!(cut[..541], ids[..541]);
        // A prompt within the cut is as it was; ids not ending in the suffix are refused.
        assert_eq!(
            cut_prompt(ids[..100].to_vec(), 546, &[]).unwrap(),
            ids[..100]
        );
        assert!(cut_prompt(ids[..600].to_vec(), 546, &suffix).is_err());
    }

    #[test]
    fn dpm_solver_preconditions_a_v_model_and_lands_on_zero_first_order() {
        let t = KDpm2m::of(&[4.0, 2.0, 1.0, 0.0], 1.0, ScheduleKind::V).unwrap();
        assert!((t.init - 17f32.sqrt()).abs() < 1e-6);
        assert!((t.c_in[0] - 1.0 / 17f32.sqrt()).abs() < 1e-6);
        assert_eq!(t.c_in.len(), 4);
        assert!((t.c_skip[1] - 0.2).abs() < 1e-6);
        assert!((t.c_out[1] + 2.0 / 5f32.sqrt()).abs() < 1e-6);
        assert_eq!(t.ratio, vec![0.5, 0.5, 0.0]);
        assert_eq!(t.gain, vec![0.5, 0.5, 1.0]);
        // Equal log-steps mix half the last denoised in; the first step and
        // the one onto sigma 0 none.
        assert_eq!(t.mix, vec![0.0, 0.5, 0.0]);
        assert!(KDpm2m::of(&[1.0, 0.0], 1.0, ScheduleKind::Flow).is_err());
    }

    #[test]
    fn latent_every_case() {
        a_flow_schedule_ends_at_zero_and_steps_downhill();
        a_shift_bends_the_sigmas_up();
        pinned_sigmas_are_taken_and_resampled();
        the_dynamic_shift_interpolates_mu();
    }

    fn a_flow_schedule_ends_at_zero_and_steps_downhill() {
        let fact = ScheduleFact {
            kind: ScheduleKind::Flow,
            sigma_data: None,
            shift: 1.0,
            train_steps: 1000,
            boundary: None,
            pinned_sigmas: Vec::new(),
            stream_shifts: Vec::new(),
        };
        let sched = SamplingSchedule::from_schedule(&fact, 4, None).unwrap();
        assert_eq!(sched.sigmas, vec![1.0, 0.75, 0.5, 0.25, 0.0]);
        assert_eq!(sched.steps(), 4);
        assert_eq!(sched.dt(0), -0.25);
        assert_eq!(sched.timestep(0), 1000.0);
        assert_eq!(sched.dts().len(), 4);
    }

    fn a_shift_bends_the_sigmas_up() {
        let fact = ScheduleFact {
            kind: ScheduleKind::Flow,
            sigma_data: None,
            shift: 3.0,
            train_steps: 1000,
            boundary: Some(0.875),
            pinned_sigmas: Vec::new(),
            stream_shifts: Vec::new(),
        };
        let sched = SamplingSchedule::from_schedule(&fact, 4, None).unwrap();
        assert!(sched.sigmas[1] > 0.75, "{:?}", sched.sigmas);
        assert_eq!(sched.sigmas[0], 1.0);
        assert_eq!(*sched.sigmas.last().unwrap(), 0.0);
        assert!(sched.handover(0.875) >= 1);
    }

    fn pinned_sigmas_are_taken_and_resampled() {
        let fact = ScheduleFact {
            kind: ScheduleKind::Flow,
            sigma_data: None,
            shift: 1.0,
            train_steps: 1000,
            boundary: None,
            pinned_sigmas: vec![1.0, 0.5],
            stream_shifts: Vec::new(),
        };
        let sched = SamplingSchedule::from_schedule(&fact, 2, None).unwrap();
        assert_eq!(sched.sigmas, vec![1.0, 0.5, 0.0]);
        let sched = SamplingSchedule::from_schedule(&fact, 3, None).unwrap();
        assert_eq!(sched.sigmas, vec![1.0, 0.75, 0.5, 0.0]);
    }

    fn the_dynamic_shift_interpolates_mu() {
        assert!((dynamic_shift(256, 0.5) - 0.5f32.exp()).abs() < 1e-5);
        assert!((dynamic_shift(4096, 0.5) - 1.15f32.exp()).abs() < 1e-5);
    }
}

#[cfg(test)]
mod guided_tests {
    use super::{guided, spread};
    use crate::eta::prelude::*;

    /// `f` of `inputs` (each `[rows, width]`), as the host interpreter runs
    /// it, landing `out` values.
    fn run(
        inputs: &[Vec<f32>],
        (rows, width): (u32, u32),
        out: u32,
        f: fn(&[Tensor], (u32, u32)) -> Tensor,
    ) -> Vec<f32> {
        use eta_compiler::eval::interp::{Instance, NoKernels, PassInputs, Value};
        use eta_dsl::eta::registry::{Axis, EngineCaps, OutputDecl};
        use eta_dsl::eta::validate::bind;
        use eta_dsl::prelude::*;
        let leak = |c: Channel| -> &'static Channel { Box::leak(Box::new(c)) };
        let tok = leak(Channel::new([1], dtype::i32));
        let indptr = leak(Channel::from([0u32, 1]));
        let kv_len = leak(Channel::from([1u32]));
        let positions = leak(Channel::from([0u32]));
        let readout = leak(Channel::from([0u32]));
        let out_ch = leak(Channel::new([out], dtype::f32));
        let chans: Vec<&'static Channel> = inputs
            .iter()
            .map(|v| leak(Channel::from(v.clone())))
            .collect();
        tok.put([0i32]);
        let decl = OutputDecl {
            name: "logits".into(),
            axis: Axis::Row,
            width: 1,
            dtype: dtype::f32,
            layers: 0,
            readout: true,
        };
        let mut b = Builder::new(1, 4);
        b.outputs(vec![vec![decl.clone()]]);
        b.bind_port(Port::EmbedTokens, tok);
        b.bind_port(Port::EmbedIndptr, indptr);
        b.bind_port(Port::KvLen, kv_len);
        b.bind_port(Port::Positions, positions);
        b.bind_port(Port::Readout, readout);
        let read = chans.clone();
        b.stage(Stage::Epilogue, move || {
            tok.put(tok.take());
            positions.put(positions.take());
            let ts: Vec<Tensor> = read
                .iter()
                .map(|c| reshape(c.read(), [rows, width]))
                .collect();
            out_ch.put(reshape(f(&ts, (rows, width)), [out]));
        });
        out_ch.note_host_take();
        let traced = b.build().expect("the epilogue traces");
        let bound = bind(
            traced.container().clone(),
            vec![vec![decl]],
            EngineCaps::default(),
        )
        .expect("the trace binds");
        let order = traced.channel_order();
        let at_ch = |ch: &Channel| order.iter().position(|&gid| gid == ch.gid()).unwrap() as u32;
        let mut seeds = vec![
            (at_ch(tok), Value::I32(vec![0])),
            (at_ch(indptr), Value::U32(vec![0, 1])),
            (at_ch(kv_len), Value::U32(vec![1])),
            (at_ch(positions), Value::U32(vec![0])),
            (at_ch(readout), Value::U32(vec![0])),
        ];
        for (ch, v) in chans.iter().zip(inputs) {
            seeds.push((at_ch(ch), Value::F32(v.clone())));
        }
        let mut instance = Instance::new(&bound, &seeds).expect("the trace instantiates");
        let inputs = PassInputs {
            outputs: vec![("logits".into(), 0, Value::F32(vec![0.0]))],
        };
        instance
            .step(&bound, &inputs, &mut NoKernels)
            .expect("a step runs");
        let Value::F32(v) = instance.host_take(&bound, at_ch(out_ch)).unwrap() else {
            panic!("f32");
        };
        v
    }

    /// torch's `std` (unbiased) of `x`.
    fn torch_std(x: &[f64]) -> f64 {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        (x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)).sqrt()
    }

    /// The spread of a stream's values is torch's unbiased `std` over all of
    /// them, every row and column together: 1..=8 in two rows of four is
    /// `sqrt(6)`, not the biased `sqrt(5.25)`, nor a row's alone.
    #[test]
    fn a_stream_s_spread_is_its_unbiased_std_over_every_value() {
        let x: Vec<f32> = (1..=8).map(|i| i as f32).collect();
        let got = run(std::slice::from_ref(&x), (2, 4), 1, |t, shape| {
            spread(&t[0], shape)
        });
        assert!((f64::from(got[0]) - 6f64.sqrt()).abs() < 1e-6, "{got:?}");
        let wide: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        assert!((torch_std(&wide) - 6f64.sqrt()).abs() < 1e-12);
    }

    /// Three passes beside the conditional, LTX-2's (cfg 2, stg 1, modality
    /// 2 as weights on `c − pass`), rescaled at 0.7, are its pipeline's
    /// arithmetic: each delta on `x0 = x − σ·v`, the guided `x0` times
    /// `0.7 · std(c's x0) / std(guided x0) + 0.3`, back as `(x − x0) / σ`.
    /// A pass of weight 0 moves nothing; a rescale of 0 leaves `c + Σ`.
    #[test]
    fn guidance_passes_and_their_rescale_are_the_pipeline_s() {
        let (rows, width) = (3u32, 4u32);
        let n = (rows * width) as usize;
        let wave = |k: f32| -> Vec<f32> { (0..n).map(|i| ((i as f32 + k) * 0.37).sin()).collect() };
        let (x, c, p1, p2, p3) = (wave(0.0), wave(1.0), wave(2.5), wave(4.0), wave(5.5));
        let sigma = 0.6f64;
        let weights = [2.0f64, 1.0, 2.0];
        let wide = |v: &[f32]| v.iter().map(|&a| f64::from(a)).collect::<Vec<f64>>();
        let (xw, cw, ps) = (wide(&x), wide(&c), [wide(&p1), wide(&p2), wide(&p3)]);
        let x0 = |v: &[f64]| -> Vec<f64> { xw.iter().zip(v).map(|(x, v)| x - sigma * v).collect() };
        let c_x0 = x0(&cw);
        let mut g_x0 = c_x0.clone();
        for (w, p) in weights.iter().zip(&ps) {
            let p_x0 = x0(p);
            for i in 0..n {
                g_x0[i] += w * (c_x0[i] - p_x0[i]);
            }
        }
        let factor = 0.7 * torch_std(&c_x0) / torch_std(&g_x0) + 0.3;
        let want: Vec<f64> = (0..n).map(|i| (xw[i] - g_x0[i] * factor) / sigma).collect();

        let got = run(
            &[x, c, p1, p2, p3, vec![0.6; n]],
            (rows, width),
            rows * width,
            |t, shape| {
                let passes = [
                    (2.0, t[2].clone()),
                    (1.0, t[3].clone()),
                    (2.0, t[4].clone()),
                ];
                guided(&t[1], &passes, 0.7, &t[0], &t[5], shape)
            },
        );
        for i in 0..n {
            assert!(
                (f64::from(got[i]) - want[i]).abs() < 1e-4,
                "{i}: {} for {}",
                got[i],
                want[i]
            );
        }

        // Unrescaled, a weight-0 pass moves nothing: `c + 2 (c − p1)`.
        let got = run(
            &[wave(0.0), wave(1.0), wave(2.5), wave(4.0), vec![0.6; n]],
            (rows, width),
            rows * width,
            |t, shape| {
                let passes = [(2.0, t[2].clone()), (0.0, t[3].clone())];
                guided(&t[1], &passes, 0.0, &t[0], &t[4], shape)
            },
        );
        for i in 0..n {
            let want = 3.0 * cw[i] - 2.0 * ps[0][i];
            assert!((f64::from(got[i]) - want).abs() < 1e-5, "{i}");
        }
    }
}
