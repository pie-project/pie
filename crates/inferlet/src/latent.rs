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
        DenoiseLoop, Dpm2m, Dpm2mChannels, FlowMatchEuler, PromptTemplate, ReadSchedule, Trace,
        apg, at, cfg_combine, conditioned, dynamic_shift, euler_step, noise, rng_state,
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

#[derive(Clone, Debug, PartialEq)]
pub struct FlowMatchEuler {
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

impl FlowMatchEuler {
    pub fn from_model(steps: u32, rows: Option<u32>) -> Result<FlowMatchEuler, String> {
        let Some(schedule) = crate::model::schedule() else {
            return Err("this model states no schedule; nothing here denoises".to_string());
        };
        FlowMatchEuler::from_schedule(&schedule, steps, rows)
    }

    pub fn from_schedule(
        fact: &ScheduleFact,
        steps: u32,
        rows: Option<u32>,
    ) -> Result<FlowMatchEuler, String> {
        if fact.kind != ScheduleKind::Flow {
            return Err(format!(
                "FlowMatchEuler integrates a flow schedule; this model's is {:?}",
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
        Ok(FlowMatchEuler {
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
    pub async fn of_model(steps: u32, cells: u32) -> Result<FlowMatchEuler, String> {
        let fact = crate::model::schedule();
        match (schedule_sigmas(steps, cells).await?, fact) {
            // The model's timesteps need no train steps of the host's.
            (Some(read), fact) if !read.timesteps.is_empty() => Ok(FlowMatchEuler {
                sigmas: read.sigmas,
                train_steps: fact.map_or(1, |fact| fact.train_steps.max(1)),
                timesteps: read.timesteps,
                experts: read.experts,
            }),
            (Some(read), Some(fact)) => Ok(FlowMatchEuler {
                sigmas: read.sigmas,
                train_steps: fact.train_steps.max(1),
                timesteps: Vec::new(),
                experts: read.experts,
            }),
            (Some(_), None) => Err(
                "this model's `schedule` reads out no `timesteps` and it states no train steps"
                    .to_string(),
            ),
            (None, Some(fact)) => FlowMatchEuler::from_schedule(&fact, steps, None),
            (None, None) => Err("this model states no schedule; nothing here denoises".to_string()),
        }
    }

    /// The schedule from step `from` on: a partial denoise (img2img's
    /// strength) runs its last steps, sigmas and timesteps alike.
    #[must_use]
    pub fn skip(&self, from: usize) -> FlowMatchEuler {
        let from = from.min(self.sigmas.len().saturating_sub(1));
        FlowMatchEuler {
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
    pub fn from_sigmas(mut sigmas: Vec<f32>, train_steps: u32) -> FlowMatchEuler {
        if sigmas.last().is_none_or(|&last| last != 0.0) {
            sigmas.push(0.0);
        }
        FlowMatchEuler {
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

/// The schedule the model's `schedule` reading computes for `steps` steps
/// over a latent of `cells` cells, or `None` when the model has no such
/// reading. One row of `sigmas` (and of `timesteps`, where stated), as wide
/// as the lane's output states, holds it: columns `0..steps` the schedule,
/// column `steps` its terminal 0. A count of steps the row cannot hold is
/// refused, naming that width.
pub async fn schedule_sigmas(steps: u32, cells: u32) -> Result<Option<ReadSchedule>, String> {
    let Ok(lane) = crate::model::lane_of(&[("reading", "schedule")]) else {
        return Ok(None);
    };
    let width_of = |name: &str| {
        lane.outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
    };
    let width = width_of("sigmas").ok_or("the `schedule` reading reads out no `sigmas`")?;
    let stated = |name: &str| match width_of(name) {
        None => Ok(false),
        Some(w) if w == width => Ok(true),
        Some(w) => Err(format!(
            "the `schedule` reading's `{name}` is {w} wide and its `sigmas` {width}"
        )),
    };
    let (timesteps, experts) = (stated("timesteps")?, stated("expert")?);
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
    pass.epilogue(move || {
        sig.put(crate::eta::intrinsics::output_rows(0, "sigmas", 1));
        if let Some(ts) = ts {
            ts.put(crate::eta::intrinsics::output_rows(0, "timesteps", 1));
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
    pub fn new(sched: &FlowMatchEuler) -> DenoiseLoop {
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
    pub fn of(sched: &FlowMatchEuler) -> Dpm2m {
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
    fn a_prompt_starts_with_one_stated_bos() {
        let bos = (Some(60), None);
        let bare = PromptTemplate::default();
        assert_eq!(bare.tokens("ab", bos, chars).unwrap(), [60, 97, 98]);
        assert_eq!(bare.tokens("", bos, chars).unwrap(), [60]);
        // A pattern that writes it already, and one that does not.
        let wrote = PromptTemplate::new("<{}>", 0).unwrap();
        assert_eq!(wrote.tokens("a", bos, chars).unwrap(), [60, 97, 62]);
        let not = PromptTemplate::new("[{}]", 0).unwrap();
        assert_eq!(not.tokens("a", bos, chars).unwrap(), [60, 91, 97, 93]);
    }

    #[test]
    fn a_template_takes_one_prompt_and_the_prompt_s_braces_are_its_text() {
        for pattern in ["", "no place", "{} and {}"] {
            assert!(PromptTemplate::new(pattern, 0).is_err(), "{pattern:?}");
        }
        let turn = PromptTemplate::new("<{}>", 0).unwrap();
        assert_eq!(turn.pieces("a {} b").text(), "<a {} b>");
    }

    #[test]
    fn a_stated_timestep_is_read_as_stated_and_skips_with_its_sigma() {
        let sched = FlowMatchEuler {
            sigmas: vec![1.0, 0.5, 0.0],
            train_steps: 1000,
            timesteps: vec![999.0, 480.0, 0.0],
            experts: vec![0, 1],
        };
        assert_eq!(sched.reading(0), "denoise");
        assert_eq!(sched.reading(1), "denoise_2");
        assert_eq!(sched.skip(1).reading(0), "denoise_2");
        assert_eq!(
            FlowMatchEuler::from_sigmas(vec![1.0], 1).reading(0),
            "denoise"
        );
        assert_eq!(sched.timesteps(), vec![999.0, 480.0]);
        let tail = sched.skip(1);
        assert_eq!(tail.sigmas, vec![0.5, 0.0]);
        assert_eq!(tail.timesteps(), vec![480.0]);
        let computed = FlowMatchEuler::from_sigmas(vec![1.0, 0.5], 1000);
        assert_eq!(computed.timesteps(), vec![1000.0, 500.0]);
        assert_eq!(computed.skip(1).timesteps(), vec![500.0]);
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
            shift: 1.0,
            train_steps: 1000,
            boundary: None,
            pinned_sigmas: Vec::new(),
            stream_shifts: Vec::new(),
        };
        let sched = FlowMatchEuler::from_schedule(&fact, 4, None).unwrap();
        assert_eq!(sched.sigmas, vec![1.0, 0.75, 0.5, 0.25, 0.0]);
        assert_eq!(sched.steps(), 4);
        assert_eq!(sched.dt(0), -0.25);
        assert_eq!(sched.timestep(0), 1000.0);
        assert_eq!(sched.dts().len(), 4);
    }

    fn a_shift_bends_the_sigmas_up() {
        let fact = ScheduleFact {
            kind: ScheduleKind::Flow,
            shift: 3.0,
            train_steps: 1000,
            boundary: Some(0.875),
            pinned_sigmas: Vec::new(),
            stream_shifts: Vec::new(),
        };
        let sched = FlowMatchEuler::from_schedule(&fact, 4, None).unwrap();
        assert!(sched.sigmas[1] > 0.75, "{:?}", sched.sigmas);
        assert_eq!(sched.sigmas[0], 1.0);
        assert_eq!(*sched.sigmas.last().unwrap(), 0.0);
        assert!(sched.handover(0.875) >= 1);
    }

    fn pinned_sigmas_are_taken_and_resampled() {
        let fact = ScheduleFact {
            kind: ScheduleKind::Flow,
            shift: 1.0,
            train_steps: 1000,
            boundary: None,
            pinned_sigmas: vec![1.0, 0.5],
            stream_shifts: Vec::new(),
        };
        let sched = FlowMatchEuler::from_schedule(&fact, 2, None).unwrap();
        assert_eq!(sched.sigmas, vec![1.0, 0.5, 0.0]);
        let sched = FlowMatchEuler::from_schedule(&fact, 3, None).unwrap();
        assert_eq!(sched.sigmas, vec![1.0, 0.75, 0.5, 0.0]);
    }

    fn the_dynamic_shift_interpolates_mu() {
        assert!((dynamic_shift(256, 0.5) - 0.5f32.exp()).abs() < 1e-5);
        assert!((dynamic_shift(4096, 0.5) - 1.15f32.exp()).abs() < 1e-5);
    }
}
