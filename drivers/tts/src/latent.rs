//! Speech as continuous latents: an autoregressive stack of LMs reads the
//! text, then speaks a patch of latent frames a step, each drawn by a local
//! flow decoder (Euler over the model's schedule, classifier-free guided)
//! from the stack's conditioning rows and the patch before it. The patch, encoded, is the stack's next row; the stack's first
//! reading says when speech stops. The model's decoder then turns the
//! latent frames into audio, a piece at a time as they come.
//!
//! What a model states for it is its meta's `latent` ([`Meta`]): its
//! readings by role and the flow's facts. The rows each reading takes and
//! reads out are its lanes': an output of one reading feeds the input of
//! the same name of the next.

use crate::sampler::Sampling;
use crate::speech::Pacing;
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::model;
use inferlet::pieces::{Mark, encode_marked};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// What a latent speech model states of its speech: its readings by role,
/// and how its flow draws a patch.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Latent {
    /// The autoregressive stack, its readings in order: each reads out its
    /// row of the flow's conditioning (`mu`), the first a stop's logits
    /// (`stop_logits`) beside it.
    pub stack: Vec<String>,
    /// The reading that encodes a patch as the stack's next row.
    pub encode: String,
    /// The flow decoder's reading, its velocity over a patch.
    pub flow: String,
    /// The reading whose row is the flow's times.
    pub schedule: String,
    /// The reading that turns latent frames into audio.
    pub decode: String,
    /// A patch's frames.
    pub patch: usize,
    /// How the flow samples a patch.
    pub sampling: Sampling,
    /// The patches spoken before a stop is heeded.
    pub min_patches: usize,
    /// The most patches a text token's, and beside them.
    pub patches_per_token: usize,
    pub patches_plus: usize,
    /// The most patches a clip speaks, as the release's `max_len`.
    pub max_patches: usize,
    /// The token that opens the speech after the text, as the vocabulary
    /// spells it.
    pub open: String,
}

/// The meta of a latent speech model: its `latent`, the decoder's pacing
/// (in latent frames: its causal reach, and a stream's first and later
/// pieces), the audio's rate and a latent frame's samples.
#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    pub latent: Latent,
    pub pacing: Pacing,
    pub rate: u32,
    pub frame_samples: u32,
}

impl Meta {
    /// Whether `meta` states latent speech.
    pub fn states(meta: &Value) -> bool {
        meta.get("latent").is_some()
    }

    /// The latent speech `meta` states, refused by the key it lacks.
    ///
    /// # Errors
    ///
    /// A key `meta` does not state, or states unreadably.
    pub fn of(meta: &Value) -> Result<Meta> {
        let stated = |key: &str| {
            meta.get(key)
                .cloned()
                .ok_or_else(|| format!("this model's meta states no `{key}`"))
        };
        let read = |key: &str| -> Result<Value> { stated(key) };
        let latent: Latent = serde_json::from_value(read("latent")?)
            .map_err(|why| format!("this model's meta `latent`: {why}"))?;
        if latent.stack.is_empty() || latent.patch == 0 || latent.sampling.steps == 0 {
            return Err("this model's meta `latent` states no stack, patch or steps".into());
        }
        Ok(Meta {
            latent,
            pacing: serde_json::from_value(read("pacing")?)
                .map_err(|why| format!("this model's meta `pacing`: {why}"))?,
            rate: serde_json::from_value(read("rate")?)
                .map_err(|why| format!("this model's meta `rate`: {why}"))?,
            frame_samples: serde_json::from_value(read("frame_samples")?)
                .map_err(|why| format!("this model's meta `frame_samples`: {why}"))?,
        })
    }
}

/// Rows of named values, each `width` wide.
#[derive(Clone, Debug, Default)]
struct Rows {
    by: BTreeMap<String, (u32, Vec<f32>)>,
}

impl Rows {
    fn get(&self, name: &str) -> Result<&(u32, Vec<f32>)> {
        self.by
            .get(name)
            .ok_or_else(|| format!("no reading before reads out `{name}`"))
    }

    /// Row `row` of `name`.
    fn row(&self, name: &str, row: usize) -> Result<&[f32]> {
        let (w, v) = self.get(name)?;
        let w = *w as usize;
        v.get(row * w..(row + 1) * w)
            .ok_or_else(|| format!("`{name}` has no row {row}"))
    }

    fn last(&self, name: &str) -> Result<&[f32]> {
        let (w, v) = self.get(name)?;
        self.row(name, (v.len() / *w as usize).saturating_sub(1))
    }
}

/// Each lane of `at`'s readout of every output `lane` states, `rows` rows
/// each, landed on the host: one epilogue a pass.
fn read_out(
    pass: &ForwardPass,
    lane: &Lane,
    at: &[u32],
    rows: u32,
) -> Vec<Vec<(String, u32, Channel)>> {
    let outs: Vec<Vec<(String, u32, bool, Channel)>> = at
        .iter()
        .map(|_| {
            lane.decl
                .outputs
                .iter()
                .map(|o| {
                    (
                        o.name.clone(),
                        o.width,
                        o.readout,
                        Channel::new([rows, o.width], dtype::f32),
                    )
                })
                .collect()
        })
        .collect();
    let landed = outs.clone();
    let at = at.to_vec();
    pass.epilogue(move || {
        for (&lane, outs) in at.iter().zip(&landed) {
            for (name, width, readout, ch) in outs {
                // A read-out output is the lane's readout rows.
                let out = if *readout {
                    intrinsics::output(lane, name)
                } else {
                    intrinsics::output_rows(lane, name, rows)
                };
                ch.put(reshape(out, [rows, *width]));
            }
        }
    });
    outs.into_iter()
        .map(|o| o.into_iter().map(|(n, w, _, c)| (n, w, c)).collect())
        .collect()
}

async fn landed(outs: Vec<(String, u32, Channel)>) -> Result<Rows> {
    let mut rows = Rows::default();
    for (name, width, ch) in outs {
        let v: Vec<f32> = ch.take_host::<Vec<f32>>().await?;
        rows.by.insert(name, (width, v));
    }
    Ok(rows)
}

/// A KV reading of the stack: its working set, the rows it holds.
struct Kv {
    ws: WorkingSet,
    reserved: u32,
    held: u32,
}

impl Kv {
    fn new() -> Kv {
        Kv {
            ws: WorkingSet::new(),
            reserved: 0,
            held: 0,
        }
    }

    /// `lane` over `count` rows after those held, `tokens` its embedded ids
    /// where it embeds, each other input of it its row of `inputs`: every
    /// row read out.
    async fn fire(
        &mut self,
        lane: &Lane,
        tokens: &[u32],
        count: u32,
        inputs: &Rows,
        pipe: &Pipeline,
    ) -> Result<Rows> {
        let (from, to) = (self.held, self.held + count);
        if to > self.reserved {
            self.ws.reserve(to).context("reserve KV slots")?;
            self.reserved = to;
        }
        let pass = ForwardPass::new();
        lane.switch(&pass, 0)?;
        if lane.decl.embeds {
            pass.embed(
                &Channel::from_iter(tokens.iter().map(|&t| t as i32)),
                &Channel::from([0u32, count]),
            )?;
        }
        let bound = bind_rows(&pass, lane, 0, count, inputs)?;
        let slots = Channel::from_iter(from..to);
        let kv_len = Channel::from([to]);
        pass.state(
            &[&self.ws],
            StateGeometry {
                positions: Some(&slots),
                slots: Some(&slots),
                kv_len: Some(&kv_len),
                fold: Fold::All,
                ..StateGeometry::default()
            },
        )?;
        pass.readout(&Channel::from_iter(0..count))?;
        let outs = read_out(&pass, lane, &[0], count).remove(0);
        pass.submit(pipe)
            .with_context(|| format!("the `{}` fire", lane.reading))?;
        let rows = landed(outs).await?;
        drop(bound);
        self.held = to;
        Ok(rows)
    }
}

/// Binds each input `lane` takes on lane `at` of `pass`, `count` rows, from
/// the rows of its name in `inputs`.
fn bind_rows(
    pass: &ForwardPass,
    lane: &Lane,
    at: u32,
    count: u32,
    inputs: &Rows,
) -> Result<Vec<Channel>> {
    let mut bound = Vec::new();
    for decl in &lane.decl.inputs {
        let (width, values) = inputs.get(&decl.name)?;
        // A lane input is one row a lane.
        let rows = if decl.axis == model::InputAxis::Lane {
            1
        } else {
            count
        };
        if *width != decl.width || values.len() != (rows * width) as usize {
            return Err(format!(
                "`{}` reads `{}` as {rows} rows of {}, and {} values of {width} are at hand",
                lane.reading,
                decl.name,
                decl.width,
                values.len()
            ));
        }
        let ch = if decl.axis == model::InputAxis::Lane {
            Channel::from_shaped([*width], values.as_slice())
        } else {
            Channel::from_shaped([rows, *width], values.as_slice())
        };
        pass.input(at, &decl.name, &ch)?;
        bound.push(ch);
    }
    Ok(bound)
}

/// A KV-less pass of one lane a group, each lane's rows its inputs', read
/// out at `readout` (the pass's rows, lane after lane).
async fn fire_groups(
    lane: &Lane,
    lanes: &[Rows],
    count: u32,
    readout: &[u32],
    per_lane: u32,
    pipe: &Pipeline,
) -> Result<Vec<Rows>> {
    let pass = ForwardPass::new();
    let mut bound = Vec::new();
    for (at, inputs) in lanes.iter().enumerate() {
        let at = at as u32;
        lane.switch(&pass, at)?;
        pass.group(at, at)?;
        bound.extend(bind_rows(&pass, lane, at, count, inputs)?);
    }
    if lane.decl.embeds {
        let n = lanes.len() as u32;
        pass.embed(
            &Channel::from_iter(std::iter::repeat_n(0i32, (n * count) as usize)),
            &Channel::from_iter((0..=n).map(|i| i * count)),
        )?;
    }
    pass.readout(&Channel::from_iter(readout.iter().copied()))?;
    let at: Vec<u32> = (0..lanes.len() as u32).collect();
    let outs = read_out(&pass, lane, &at, per_lane);
    pass.submit(pipe)
        .with_context(|| format!("the `{}` fire", lane.reading))?;
    let mut rows = Vec::with_capacity(outs.len());
    for o in outs {
        rows.push(landed(o).await?);
    }
    drop(bound);
    Ok(rows)
}

/// Gaussian draws, seeded.
struct Noise {
    state: u64,
}

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let (u, v) = (self.uniform(), self.uniform());
                ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
            })
            .collect()
    }
}

/// The text a model reads, as its ids: the text, then the marker that opens
/// the speech.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prompt {
    pub tokens: Vec<u32>,
    pub text: usize,
}

/// A latent speech model, as the bound model states it.
pub struct Voice {
    meta: Meta,
    first: [Lane; 2],
    rest: Vec<Lane>,
    encode: Lane,
    flow: Lane,
    schedule: Lane,
    decode: Lane,
    width: u32,
    mu: u32,
}

impl Voice {
    /// The model's latent speech: its readings, and the widths they read.
    ///
    /// # Errors
    ///
    /// A reading the model lacks, or widths its lanes do not agree on.
    pub fn bind(meta: &Meta) -> Result<Voice> {
        let l = &meta.latent;
        let first = [
            Lane::on(&l.stack[0], Some("text"))?,
            Lane::on(&l.stack[0], Some("audio"))?,
        ];
        let rest = l.stack[1..]
            .iter()
            .map(|r| Lane::on(r, Some("audio")))
            .collect::<Result<Vec<_>>>()?;
        let flow = Lane::of(&l.flow)?;
        let width = flow.input("noisy_feat")?.width;
        let mu = flow.input("mu")?.width;
        for lane in first.iter().chain(&rest) {
            if lane.width("mu")? != mu {
                return Err(format!(
                    "`{}` reads out `mu` {} wide, and the flow takes it {mu} wide",
                    lane.reading,
                    lane.width("mu")?
                ));
            }
        }
        first[0].width("stop_logits")?;
        let decode = Lane::of(&l.decode)?;
        if decode.input("latents")?.width != width {
            return Err("the decoder's latents are not the flow's frames".into());
        }
        Ok(Voice {
            meta: meta.clone(),
            first,
            rest,
            encode: Lane::of(&l.encode)?,
            flow,
            schedule: Lane::of(&l.schedule)?,
            decode,
            width,
            mu,
        })
    }

    /// The rate it speaks at.
    pub fn rate(&self) -> u32 {
        self.meta.rate
    }

    /// `text` as the model reads it, every character of it text.
    ///
    /// # Errors
    ///
    /// A model of no one tokenizer, or nothing to say.
    pub fn prompt(&self, text: &str) -> Result<Prompt> {
        // The opener is one token of the vocabulary, not always one the
        // tokenizer adds (a template can then not spell it): found by its
        // text.
        let open = &self.meta.latent.open;
        let open = inferlet::tokenizer::token_id(open)
            .ok_or_else(|| format!("the tokenizer spells no one token `{open}`"))?;
        let mut tokens = encode_marked(&[(Mark::Data, text)])?;
        if tokens.is_empty() {
            return Err("nothing to say".into());
        }
        let text = tokens.len();
        tokens.push(open);
        Ok(Prompt { text, tokens })
    }

    /// The most patches `prompt` speaks: the model's bound for its text,
    /// at most `most`.
    pub fn patches(&self, prompt: &Prompt, most: usize) -> usize {
        let l = &self.meta.latent;
        (l.patches_per_token * prompt.text + l.patches_plus).min(most)
    }

    /// A patch drawn by the flow, conditioned on `mus` (the stack's rows) and
    /// the patch before (`cond`), from `noise`.
    async fn draw(
        &self,
        mus: &[Vec<f32>],
        cond: &[f32],
        times: &[f32],
        mut x: Vec<f32>,
        pipe: &Pipeline,
    ) -> Result<Vec<f32>> {
        let l = &self.meta.latent;
        let (p, w, m) = (l.patch, self.width as usize, self.mu as usize);
        let s = mus.len();
        let count = s + 1 + 2 * p;
        let guidance = &l.sampling;
        // Each lane's rows: the stack's conditioning, the time, the patch
        // before, the noisy patch.
        let lane_rows = |guided: bool, x: &[f32], t: f32| {
            let mut rows = Rows::default();
            let mut mu = vec![0f32; count * m];
            if guided {
                for (j, row) in mus.iter().enumerate() {
                    mu[j * m..(j + 1) * m].copy_from_slice(row);
                }
            }
            let mut cond_feat = vec![0f32; count * w];
            cond_feat[(s + 1) * w..(s + 1 + p) * w].copy_from_slice(cond);
            let mut noisy = vec![0f32; count * w];
            noisy[(s + 1 + p) * w..].copy_from_slice(x);
            let part = |from: usize, to: usize| -> Vec<f32> {
                (0..count)
                    .map(|r| if (from..to).contains(&r) { 1.0 } else { 0.0 })
                    .collect()
            };
            rows.by.insert("mu".into(), (m as u32, mu));
            rows.by.insert("cond_feat".into(), (w as u32, cond_feat));
            rows.by.insert("noisy_feat".into(), (w as u32, noisy));
            rows.by.insert("is_time".into(), (1, part(s, s + 1)));
            rows.by
                .insert("is_cond".into(), (1, part(s + 1, s + 1 + p)));
            rows.by
                .insert("is_noisy".into(), (1, part(s + 1 + p, count)));
            rows.by.insert("t".into(), (1, vec![t]));
            rows.by.insert("dt".into(), (1, vec![0.0]));
            rows
        };
        let readout: Vec<u32> = (s + 1 + p..count).map(|r| r as u32).collect();
        for k in 1..times.len() {
            let t = times[k - 1];
            if !guidance.moves(k, times.len()) {
                continue;
            }
            // The guided and unguided velocities, a fire each.
            let mut out = Vec::with_capacity(2);
            for guided in [true, false] {
                let lane = [lane_rows(guided, &x, t)];
                let mut v =
                    fire_groups(&self.flow, &lane, count as u32, &readout, p as u32, pipe).await?;
                out.push(v.remove(0));
            }
            let (vc, vu) = (&out[0].get("velocity")?.1, &out[1].get("velocity")?.1);
            guidance.step(&mut x, times[k] - t, vc, vu);
        }
        Ok(x)
    }

    /// The patch's encoding, the stack's next row.
    async fn encode(&self, patch: &[f32], pipe: &Pipeline) -> Result<Rows> {
        let (p, w) = (self.meta.latent.patch, self.width as usize);
        let mut inputs = Rows::default();
        let mut feat = vec![0f32; w];
        feat.extend_from_slice(patch);
        inputs.by.insert("patch_feat".into(), (w as u32, feat));
        inputs.by.insert(
            "is_cls".into(),
            (1, (0..=p).map(|r| if r == 0 { 1.0 } else { 0.0 }).collect()),
        );
        let mut out = fire_groups(&self.encode, &[inputs], (p + 1) as u32, &[0], 1, pipe).await?;
        Ok(out.remove(0))
    }

    /// The stack over `count` rows: the first reading's `tokens` (or its
    /// input rows `fed`), each next reading's inputs the outputs before it.
    /// Answers each reading's `mu` (the last row) and the stop's logits.
    async fn stack(
        &self,
        kvs: &mut [Kv],
        first: &Lane,
        tokens: &[u32],
        count: u32,
        fed: Rows,
        pipe: &Pipeline,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        let mut rows = kvs[0].fire(first, tokens, count, &fed, pipe).await?;
        let stop = rows.last("stop_logits")?.to_vec();
        let mut mus = vec![rows.last("mu")?.to_vec()];
        for (lane, kv) in self.rest.iter().zip(&mut kvs[1..]) {
            let zeros = vec![0u32; count as usize];
            rows = kv.fire(lane, &zeros, count, &rows, pipe).await?;
            mus.push(rows.last("mu")?.to_vec());
        }
        Ok((mus, stop))
    }

    /// `prompt` spoken, at most `most` patches, its audio handed to `sink` a
    /// piece at a time as it is decoded, each a run of mono samples at
    /// [`Voice::rate`] in [-1, 1]. Answers the patches spoken.
    pub async fn speak(
        &self,
        prompt: &Prompt,
        most: usize,
        seed: u64,
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<usize> {
        let pipe = Pipeline::new();
        let l = &self.meta.latent;
        let (p, w) = (l.patch, self.width as usize);
        let mut noise = Noise {
            state: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1,
        };
        let times = l.sampling.times(&self.schedule).await?;
        let mut kvs: Vec<Kv> = (0..=self.rest.len()).map(|_| Kv::new()).collect();
        let n = prompt.tokens.len() as u32;
        let (mut mus, mut stop) = self
            .stack(
                &mut kvs,
                &self.first[0],
                &prompt.tokens,
                n,
                Rows::default(),
                &pipe,
            )
            .await?;
        let mut frames = Frames::new(self, &self.meta);
        let mut cond = vec![0f32; p * w];
        let mut spoken = 0;
        for i in 0..most {
            let patch = self
                .draw(&mus, &cond, &times, noise.normal(p * w), &pipe)
                .await?;
            frames.latents.extend_from_slice(&patch);
            spoken += 1;
            let stops = stop.len() >= 2 && stop[1] > stop[0];
            if (i > l.min_patches && stops) || i + 1 == most {
                break;
            }
            if let Some(piece) = frames.due(&pipe).await? {
                sink(&piece)?;
            }
            let fed = self.encode(&patch, &pipe).await?;
            (mus, stop) = self
                .stack(&mut kvs, &self.first[1], &[0], 1, fed, &pipe)
                .await?;
            cond = patch;
        }
        let piece = frames.hear(&pipe).await?;
        pipe.close();
        if !piece.is_empty() {
            sink(&piece)?;
        }
        Ok(spoken)
    }
}

/// The decoder turning latent frames into audio as they come: the frames
/// not yet heard behind `context` already decoded.
struct Frames<'v> {
    voice: &'v Voice,
    pacing: Pacing,
    frame_samples: u32,
    latents: Vec<f32>,
    heard: usize,
}

impl<'v> Frames<'v> {
    fn new(voice: &'v Voice, meta: &Meta) -> Frames<'v> {
        Frames {
            voice,
            pacing: meta.pacing,
            frame_samples: meta.frame_samples,
            latents: Vec::new(),
            heard: 0,
        }
    }

    fn frames(&self) -> usize {
        self.latents.len() / self.voice.width as usize
    }

    /// The next piece, once enough frames are pending.
    async fn due(&mut self, pipe: &Pipeline) -> Result<Option<Vec<f32>>> {
        let pending = self.frames() - self.heard;
        let least = if self.heard == 0 {
            self.pacing.first
        } else {
            self.pacing.least
        };
        if pending < least {
            return Ok(None);
        }
        Ok(Some(self.hear(pipe).await?))
    }

    /// The audio of the frames not yet heard, clamped to [-1, 1].
    async fn hear(&mut self, pipe: &Pipeline) -> Result<Vec<f32>> {
        let to = self.frames();
        if to == self.heard {
            return Ok(Vec::new());
        }
        let from = self.heard.saturating_sub(self.pacing.context);
        let w = self.voice.width;
        let t = (to - from) as u32;
        let samples = t * self.frame_samples;
        let decode = &self.voice.decode;
        let pass = ForwardPass::new();
        decode.switch(&pass, 0)?;
        let frames = Channel::from_shaped(
            [t, 1, 1, w],
            &self.latents[from * w as usize..to * w as usize],
        );
        pass.input(0, "latents", &frames)?;
        // The audio is the decoder's first channel.
        let channels = decode.width("audio")?;
        let out = Channel::new([samples, 1], dtype::f32);
        pass.epilogue(move || {
            let all = reshape(
                intrinsics::output_rows(0, "audio", samples),
                [samples * channels],
            );
            out.put(reshape(
                gather(&all, iota(samples) * channels),
                [samples, 1],
            ));
        });
        pass.submit(pipe).context("the latent decode")?;
        let wave: Vec<f32> = out.take_host::<Vec<f32>>().await?;
        let skip = (self.heard - from) * self.frame_samples as usize;
        self.heard = to;
        Ok(wave[skip..].iter().map(|x| x.clamp(-1.0, 1.0)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `models/voxcpm2.poem`'s meta.
    const VOXCPM2: &str = r#"{
        "latent": {"stack": ["base_lm", "residual_lm"], "encode": "feat_encode",
            "flow": "feat_decode", "schedule": "schedule", "decode": "vae.decode",
            "patch": 4, "sampling": {"steps": 10, "schedule": {"sway": 1.0}, "guidance": 2.0,
            "form": "from_uncond",
            "zero_star": true, "zero_init": 0.04}, "min_patches": 2, "patches_per_token": 6, "patches_plus": 10,
            "max_patches": 2000,
            "open": "<|audio_start|>"},
        "pacing": {"context": 24, "first": 16, "least": 32},
        "rate": 48000,
        "frame_samples": 1920
    }"#;

    #[test]
    fn a_latent_meta_is_read_whole_or_refused_by_what_it_lacks() {
        let meta: Value = serde_json::from_str(VOXCPM2).unwrap();
        assert!(Meta::states(&meta));
        let m = Meta::of(&meta).unwrap();
        assert_eq!(m.latent.stack, ["base_lm", "residual_lm"]);
        assert_eq!((m.rate, m.latent.patch, m.pacing.context), (48_000, 4, 24));
        let mut lacking = meta.clone();
        lacking.as_object_mut().unwrap().remove("pacing");
        assert!(Meta::of(&lacking).unwrap_err().contains("`pacing`"));
        let mut empty = meta;
        empty["latent"]["stack"] = serde_json::json!([]);
        assert!(Meta::of(&empty).unwrap_err().contains("no stack"));
        assert!(!Meta::states(&serde_json::json!({"codec": {}})));
    }

    #[test]
    fn noise_is_standard_normal() {
        let mut n = Noise { state: 7 };
        let v = n.normal(20_000);
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / v.len() as f32;
        assert!(
            mean.abs() < 0.03 && (var - 1.0).abs() < 0.05,
            "{mean} {var}"
        );
    }
}
