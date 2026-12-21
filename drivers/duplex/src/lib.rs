//! The duplex inferlet: a live full-duplex spoken conversation, as the
//! model's release holds one. The client launches it and streams the
//! user's audio in over the session; it answers each frame of it with a
//! frame of the model's audio and text, the model listening while it
//! speaks.
//!
//! A frame is one row of the model's trunk: the model's text token, its
//! audio latent and the user's audio latent summed (the `duplex` reading).
//! Its hidden state gives the next frame's text (its logits, drawn here)
//! and audio latent (the `audio.head` reading), which the codec decodes
//! (`audio.decode`); the user's audio is encoded a frame at a time
//! (`audio.encode`). Each codec stream carries its convolutions' context
//! across fires. The prompt is a card (a system turn, no audio), then a
//! voice reference (its latents on the model's stream, each frame silent
//! but the last, which ends the silence). The frame, tokens and draws are
//! the model's meta ([`meta::Duplex`]).
//!
//! The session:
//! - launch input: [`Launch`]; `reference`, a launch file (f32 PCM at the model's rate), the voice;
//! - each file the client sends: the user's audio, mono f32 little-endian
//!   at the model's rate, any length: each whole frame is answered;
//! - each frame out: a file `frame-<n>.f32` (its audio, mono f32
//!   little-endian) and a message `{"frame", "token", "text", "latent"}`;
//! - an empty file ends the conversation.

pub mod draw;
pub mod meta;

use draw::{Detokenizer, DryState, Rng, TextDraw};
use inferlet::eta::prelude::*;
use inferlet::model;
use meta::Duplex;
use serde::{Deserialize, Serialize};

/// What a launch says of its conversation; each draw's figure the model's
/// own where it says none.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Launch {
    /// The card's text, the model's character.
    pub card: String,
    /// The model opens the conversation.
    pub speak_first: bool,
    pub seed: Option<u64>,
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub guidance: Option<f32>,
    pub eop_bias: Option<f32>,
    /// The text's repetition penalty, on unless `false`.
    pub dry: Option<bool>,
    pub max_frames: Option<usize>,
}

#[derive(Serialize)]
pub struct Output {
    pub frames: usize,
}

/// A frame out.
#[derive(Serialize)]
struct Said<'a> {
    frame: usize,
    token: u32,
    text: &'a str,
    latent: &'a [f32],
}

/// A lane of reading `reading`.
struct Lane {
    reading: &'static str,
    decl: model::LaneDecl,
}

impl Lane {
    fn of(reading: &'static str) -> Result<Lane> {
        let decl = model::lane_of(&[("reading", reading)])
            .map_err(|why| format!("this model has no `{reading}` lane: {why}"))?;
        Ok(Lane { reading, decl })
    }

    fn input(&self, name: &str) -> Result<u32> {
        self.decl
            .inputs
            .iter()
            .find(|i| i.name == name)
            .map(|i| i.width)
            .ok_or_else(|| format!("the `{}` lane takes no input `{name}`", self.reading))
    }

    fn output(&self, name: &str) -> Result<u32> {
        self.decl
            .outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
            .ok_or_else(|| format!("the `{}` lane writes no `{name}`", self.reading))
    }

    fn pass(&self) -> Result<ForwardPass> {
        let pass = ForwardPass::new();
        pass.switch(0, "reading", self.reading)?;
        Ok(pass)
    }
}

fn one(text: &str) -> Result<u32> {
    match model::encode(text).as_slice() {
        [id] => Ok(*id),
        ids => Err(format!("`{text}` encodes to {ids:?}, not one token")),
    }
}

/// A codec stream, one way: its convolutions' context held across fires.
struct Codec {
    lane: Lane,
    input: &'static str,
    output: &'static str,
    ws: WorkingSet,
    /// Rows in a frame, rows out a frame.
    rows_in: u32,
    rows_out: u32,
}

impl Codec {
    fn new(
        reading: &'static str,
        input: &'static str,
        output: &'static str,
        rows_in: u32,
        rows_out: u32,
    ) -> Result<Codec> {
        Ok(Codec {
            lane: Lane::of(reading)?,
            input,
            output,
            ws: WorkingSet::new(),
            rows_in,
            rows_out,
        })
    }

    /// `frames` frames of `x` coded, carrying on from the frames before.
    async fn code(&self, x: &[f32], frames: u32, pipe: &Pipeline) -> Result<Vec<f32>> {
        let width = self.lane.input(self.input)?;
        let out_width = self.lane.output(self.output)?;
        let (t, rows) = (frames * self.rows_in, frames * self.rows_out);
        let pass = self.lane.pass()?;
        pass.input(0, self.input, &Channel::from_shaped([t, 1, 1, width], x))?;
        pass.state(&[&self.ws], StateGeometry::default())?;
        let out = Channel::new([rows, out_width], dtype::f32);
        let name = self.output;
        pass.epilogue(move || out.put(intrinsics::output_rows(0, name, rows)));
        pass.submit(pipe)
            .map_err(|why| format!("the `{}` fire: {why}", self.lane.reading))?;
        out.take_host::<Vec<f32>>().await
    }
}

/// The trunk's state over the conversation's rows.
struct Trunk {
    lane: Lane,
    ws: WorkingSet,
    rows: u32,
    latent: usize,
    vocab: u32,
    hidden: u32,
}

/// A run of rows: each a token and both streams' latents and masks.
#[derive(Default)]
struct Rows {
    tokens: Vec<u32>,
    model: Vec<f32>,
    user: Vec<f32>,
    model_mask: Vec<f32>,
    user_mask: Vec<f32>,
}

impl Rows {
    fn push(&mut self, token: u32, model: Option<&[f32]>, user: Option<&[f32]>, latent: usize) {
        self.tokens.push(token);
        for (to, mask, x) in [
            (&mut self.model, &mut self.model_mask, model),
            (&mut self.user, &mut self.user_mask, user),
        ] {
            match x {
                Some(x) => to.extend_from_slice(x),
                None => to.extend(std::iter::repeat_n(0.0, latent)),
            }
            mask.push(if x.is_some() { 1.0 } else { 0.0 });
        }
    }

    fn len(&self) -> usize {
        self.tokens.len()
    }
}

impl Trunk {
    /// `rows` after those before: the last one's logits, and its hidden on
    /// the device for the head.
    fn fire(
        &mut self,
        rows: &Rows,
        from: usize,
        to: usize,
        hidden: &Channel,
        pipe: &Pipeline,
    ) -> Result<Channel> {
        let n = (to - from) as u32;
        let l = self.latent;
        let at = self.rows;
        self.ws.reserve(at + n)?;
        let pass = self.lane.pass()?;
        pass.embed(
            &Channel::from_iter(rows.tokens[from..to].iter().map(|&t| t as i32)),
            &Channel::from([0u32, n]),
        )?;
        let w = l as u32;
        pass.input(
            0,
            "model_latent",
            &Channel::from_shaped([n, w], &rows.model[from * l..to * l]),
        )?;
        pass.input(
            0,
            "user_latent",
            &Channel::from_shaped([n, w], &rows.user[from * l..to * l]),
        )?;
        pass.input(
            0,
            "model_mask",
            &Channel::from_shaped([n, 1], &rows.model_mask[from..to]),
        )?;
        pass.input(
            0,
            "user_mask",
            &Channel::from_shaped([n, 1], &rows.user_mask[from..to]),
        )?;
        let slots = Channel::from_iter(at..at + n);
        let kv_len = Channel::from([at + n]);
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
        pass.readout(&Channel::from([n - 1]))?;
        let (vocab, width) = (self.vocab, self.hidden);
        let logits = Channel::new([vocab], dtype::f32);
        let out = logits;
        let h = *hidden;
        pass.epilogue(move || {
            out.put(intrinsics::output(0, "logits"));
            h.put(reshape(intrinsics::output(0, "hidden"), [1, width]));
        });
        pass.submit(pipe)
            .map_err(|why| format!("the `duplex` fire: {why}"))?;
        self.rows = at + n;
        Ok(logits)
    }
}

/// The conversation, as the release's session holds it.
struct Conversation {
    d: Duplex,
    rate: u32,
    trunk: Trunk,
    head: Lane,
    decode: Codec,
    encode: Codec,
    pipe: Pipeline,
    rng: Rng,
    sampling: meta::Sampling,
    dry: Option<DryState>,
    pad: u32,
    eop: u32,
    eos: u32,
    /// Draws left whose text must be said (`speak_first`).
    force_text: usize,
    /// The last frame's token and latent: the next row's.
    token: u32,
    latent: Vec<f32>,
    index: usize,
    max_frames: usize,
}

impl Conversation {
    fn open(launch: &Launch) -> Result<Conversation> {
        let (d, rate) = Duplex::of(&inferlet::meta::meta_value()?)?;
        let lane = Lane::of("duplex")?;
        let latent = lane.input("model_latent")? as usize;
        let trunk = Trunk {
            vocab: lane.output("logits")?,
            hidden: lane.output("hidden")?,
            lane,
            ws: WorkingSet::new(),
            rows: 0,
            latent,
        };
        let decode = Codec::new(
            "audio.decode",
            "latents",
            "waveform",
            1,
            d.frame_samples as u32,
        )?;
        let encode = Codec::new(
            "audio.encode",
            "waveform",
            "latents",
            d.frame_samples as u32,
            1,
        )?;
        let s = d.sampling;
        let sampling = meta::Sampling {
            temperature: launch.temperature.unwrap_or(s.temperature),
            top_k: launch.top_k.unwrap_or(s.top_k),
            top_p: launch.top_p.unwrap_or(s.top_p),
            guidance: launch.guidance.unwrap_or(s.guidance),
            eop_bias: launch.eop_bias.unwrap_or(s.eop_bias),
            ..s
        };
        let (pad, eop, eos) = (one(&d.pad)?, one(&d.eop)?, one(&d.eos)?);
        let dry = (launch.dry != Some(false)).then(|| DryState::new(s.dry, vec![pad, eop, eos]));
        let seed = launch.seed.unwrap_or_else(inferlet::monotonic_now_ns);
        Ok(Conversation {
            max_frames: launch.max_frames.unwrap_or(d.max_frames),
            head: Lane::of("audio.head")?,
            d,
            rate,
            trunk,
            decode,
            encode,
            pipe: Pipeline::new(),
            rng: Rng::new(seed),
            sampling,
            dry,
            pad,
            eop,
            eos,
            force_text: 0,
            token: pad,
            latent: vec![0.0; latent],
            index: 0,
        })
    }

    /// Latents drawn around the codec's means: one spread a draw, each
    /// held at bf16 (the codec's `sample`).
    fn around(&mut self, means: &[f32]) -> Vec<f32> {
        let scale = draw::bf16(self.rng.normal());
        let noise = self.rng.normals_bf16(means.len());
        let k = draw::bf16(self.d.latent_noise);
        means
            .iter()
            .zip(noise)
            .map(|(&m, e)| draw::bf16(draw::bf16(m) + draw::bf16(draw::bf16(scale * k) * e)))
            .collect()
    }

    /// The latent of digital silence: the last of `silence_frames` frames
    /// of it encoded from no state.
    async fn silence(&self) -> Result<Vec<f32>> {
        let fresh = Codec::new(
            "audio.encode",
            "waveform",
            "latents",
            self.d.frame_samples as u32,
            1,
        )?;
        let zeros = vec![0.0; self.d.frame_samples];
        let mut last = Vec::new();
        for _ in 0..self.d.silence_frames.max(1) {
            last = fresh.code(&zeros, 1, &self.pipe).await?;
        }
        Ok(last)
    }

    /// The prompt: the card, the reference, then (`speak_first`) an opening
    /// turn; its last row answered as frame 0.
    async fn start(
        &mut self,
        card: &str,
        reference: Option<Vec<f32>>,
        speak_first: bool,
    ) -> Result<Frame> {
        let l = self.trunk.latent;
        let fs = self.d.frame_samples;
        let mut rows = Rows::default();
        if !card.is_empty() {
            let text = format!("{}{card}{}", self.d.card.open, self.d.card.close);
            for t in model::encode(&text) {
                rows.push(t, None, None, l);
            }
        }
        let mut room = None;
        if let Some(clip) = reference.filter(|c| !c.is_empty()) {
            let frames = clip.len().div_ceil(fs);
            let mut padded = clip.clone();
            padded.resize(frames * fs, 0.0);
            let fresh = Codec::new("audio.encode", "waveform", "latents", fs as u32, 1)?;
            // A frame a fire, its context carried by the codec's tails.
            let mut means = Vec::with_capacity(frames * l);
            for frame in padded.chunks(fs) {
                means.extend(fresh.code(frame, 1, &self.pipe).await?);
            }
            let latents = self.around(&means);
            for f in 0..frames {
                let token = if f + 1 == frames { self.eop } else { self.pad };
                rows.push(token, Some(&latents[f * l..(f + 1) * l]), None, l);
            }
            // The speaker's noise floor: the latent of its quietest whole frame.
            let whole = clip.len() / fs;
            if whole > 0 {
                let energy = |f: usize| {
                    clip[f * fs..(f + 1) * fs]
                        .iter()
                        .map(|x| x * x)
                        .sum::<f32>()
                };
                let quiet = (0..whole)
                    .min_by(|&a, &b| energy(a).total_cmp(&energy(b)))
                    .unwrap_or(0);
                room = Some(latents[quiet * l..(quiet + 1) * l].to_vec());
            }
        }
        let grid: &[u32] = if speak_first {
            &[self.pad, self.eop]
        } else if rows.len() == 0 {
            &[self.pad]
        } else {
            &[]
        };
        if !grid.is_empty() {
            let silence = self.silence().await?;
            let room = room.unwrap_or_else(|| silence.clone());
            for &t in grid {
                rows.push(t, Some(&room), Some(&silence), l);
            }
        }
        self.force_text = usize::from(speak_first);
        let hidden = Channel::new([1, self.trunk.hidden], dtype::f32).queued();
        let mut logits = None;
        let mut from = 0;
        while from < rows.len() {
            let to = (from + self.d.prefill).min(rows.len());
            logits = Some(self.trunk.fire(&rows, from, to, &hidden, &self.pipe)?);
            from = to;
        }
        let logits = logits.ok_or("the prompt is empty")?;
        self.emit(logits, hidden).await
    }

    /// One frame of the user's audio heard: the next frame said.
    async fn step(&mut self, user: &[f32]) -> Result<Frame> {
        let l = self.trunk.latent;
        let means = self.encode.code(user, 1, &self.pipe).await?;
        let heard = self.around(&means[..l]);
        let mut rows = Rows::default();
        let latent = self.latent.clone();
        rows.push(self.token, Some(&latent), Some(&heard), l);
        let hidden = Channel::new([1, self.trunk.hidden], dtype::f32).queued();
        let logits = self.trunk.fire(&rows, 0, 1, &hidden, &self.pipe)?;
        self.emit(logits, hidden).await
    }

    /// The next frame off the trunk's last row: its text drawn here, its
    /// latent by the head, its audio decoded.
    async fn emit(&mut self, logits: Channel, hidden: Channel) -> Result<Frame> {
        let l = self.trunk.latent as u32;
        let noise = self.rng.normals_bf16(l as usize);
        let pass = self.head.pass()?;
        pass.embed(&Channel::from([self.pad as i32]), &Channel::from([0u32, 1]))?;
        pass.input(0, "lm_hidden", &hidden)?;
        pass.input(0, "noise", &Channel::from_shaped([1, l], noise.as_slice()))?;
        pass.input(
            0,
            "guidance",
            &Channel::from_shaped([1, 1], &[self.sampling.guidance][..]),
        )?;
        let latent = Channel::new([1, l], dtype::f32);
        let out = latent;
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "latent", 1)));
        pass.submit(&self.pipe)
            .map_err(|why| format!("the `audio.head` fire: {why}"))?;

        let mut logits: Vec<f32> = logits.take_host::<Vec<f32>>().await?;
        let banned: Vec<u32> = if self.force_text > 0 {
            self.force_text -= 1;
            vec![self.pad, self.eop, self.eos]
        } else {
            Vec::new()
        };
        let exact = [self.pad, self.eop];
        let by = TextDraw {
            by: self.sampling,
            exact: &exact,
            eop: self.eop,
            banned: &banned,
        };
        let token = draw::text(&mut logits, &by, self.dry.as_ref(), &mut self.rng);
        let latent: Vec<f32> = latent.take_host::<Vec<f32>>().await?;
        let audio = self.decode.code(&latent, 1, &self.pipe).await?;
        if let Some(dry) = self.dry.as_mut() {
            dry.update(token);
        }
        self.token = token;
        self.latent = latent.clone();
        let frame = Frame {
            index: self.index,
            token,
            latent,
            audio: audio.iter().map(|x| x.clamp(-1.0, 1.0)).collect(),
        };
        self.index += 1;
        Ok(frame)
    }
}

/// A frame the model said.
struct Frame {
    index: usize,
    token: u32,
    latent: Vec<f32>,
    audio: Vec<f32>,
}

/// The reference clip: its quiet ends trimmed, at most its last
/// `max_seconds` (the release's `prepare_reference`).
fn trimmed(clip: &[f32], by: meta::Reference, rate: u32) -> Vec<f32> {
    let w = by.window.max(1);
    let count = clip.len() / w;
    let floor = 10f32.powf(by.floor_dbfs / 20.0);
    let loud: Vec<usize> = (0..count)
        .filter(|&i| {
            let ms = clip[i * w..(i + 1) * w].iter().map(|x| x * x).sum::<f32>() / w as f32;
            (ms + 1e-12).sqrt() > floor
        })
        .collect();
    let kept = match (count, loud.first(), loud.last()) {
        (0, _, _) => clip,
        (_, Some(&a), Some(&b)) => {
            &clip[(a * w).saturating_sub(by.margin)..((b + 1) * w + by.margin).min(clip.len())]
        }
        _ => &clip[..0],
    };
    let most = (by.max_seconds * rate as f32) as usize;
    kept[kept.len().saturating_sub(most)..].to_vec()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The voice the launch attached: f32 PCM at the model's rate, as the
/// user's audio comes.
fn reference() -> Option<Vec<f32>> {
    inferlet::session::file("reference").map(|blob| f32s(&blob.bytes()))
}

fn send(frame: &Frame, text: &str) -> Result<()> {
    let bytes: Vec<u8> = frame.audio.iter().flat_map(|x| x.to_le_bytes()).collect();
    let blob = inferlet::frames::Blob::from_bytes(&bytes, "application/octet-stream");
    inferlet::session::send_file(&blob, Some(&format!("frame-{:06}.f32", frame.index)));
    let said = Said {
        frame: frame.index,
        token: frame.token,
        text,
        latent: &frame.latent,
    };
    inferlet::session::send(&serde_json::to_string(&said).map_err(|e| e.to_string())?);
    Ok(())
}

#[inferlet::main]
async fn main(launch: Launch) -> Result<Output> {
    let mut talk = Conversation::open(&launch)?;
    let reference = match reference() {
        Some(clip) => Some(trimmed(&clip, talk.d.reference, talk.rate)),
        None => None,
    };
    let silent = vec![talk.pad, talk.eop];
    let mut words = Detokenizer::new(|t: &[u32]| model::decode(t).unwrap_or_default(), silent);
    let mut frame = talk
        .start(&launch.card, reference, launch.speak_first)
        .await?;
    send(&frame, &words.push(frame.token))?;
    let fs = talk.d.frame_samples;
    let mut heard: Vec<f32> = Vec::new();
    // Input-driven: every whole frame of the user's is answered as it comes.
    'talk: while talk.index < talk.max_frames {
        let Some(blob) = inferlet::session::receive_file().await else {
            break;
        };
        let bytes = blob.bytes();
        if bytes.is_empty() {
            break;
        }
        heard.extend(f32s(&bytes));
        let whole = heard.len() / fs;
        for f in 0..whole {
            frame = talk.step(&heard[f * fs..(f + 1) * fs]).await?;
            send(&frame, &words.push(frame.token))?;
            if talk.index >= talk.max_frames {
                break 'talk;
            }
        }
        heard.drain(..whole * fs);
    }
    talk.pipe.close();
    Ok(Output { frames: talk.index })
}
