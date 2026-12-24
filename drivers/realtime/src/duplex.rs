//! One net that listens while it speaks (`meta.duplex`, [`Duplex`]). A
//! frame is one row of its trunk: its text token, its own audio latent and
//! the user's, summed. The row's hidden state gives the next frame: its
//! text, drawn here off the logits, and its audio latent, by the head.
//!
//! The model stays a frame ahead of the user. A frame is one fire (the
//! `frame` reading): the user's samples encoded, the row, the next latent
//! drawn and decoded. The prompt is rows of the `duplex` reading but its
//! last, a `first`, which says the first frame.

use crate::draw::{DryState, Rng, TextDraw, bf16, text};
use crate::meta::{Card, Duplex, Reference, Sampling};
use inferlet::eta::prelude::*;
use inferlet::model;

/// A lane of reading `reading`.
pub struct Lane {
    reading: &'static str,
    decl: model::LaneDecl,
}

impl Lane {
    pub fn of(reading: &'static str) -> Result<Lane> {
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

    fn fire(&self, pass: &ForwardPass, on: &Pipeline) -> Result<()> {
        pass.submit(on)
            .map_err(|why| format!("the `{}` fire: {why}", self.reading))
    }
}

/// A clip's latents, a frame at a time: the convolutions' context held
/// across fires.
pub struct Ear {
    lane: Lane,
    ws: WorkingSet,
    samples: u32,
    latent: u32,
}

impl Ear {
    pub fn new(samples: usize) -> Result<Ear> {
        let lane = Lane::of("audio.encode")?;
        let latent = lane.output("latents")?;
        Ok(Ear {
            lane,
            ws: WorkingSet::new(),
            samples: samples as u32,
            latent,
        })
    }

    /// The latent mean of the next frame.
    pub async fn hear(&self, frame: &[f32], on: &Pipeline) -> Result<Vec<f32>> {
        let pass = self.lane.pass()?;
        pass.release_on_drop();
        let x = Channel::from_shaped([self.samples, 1, 1, 1], frame);
        pass.input(0, "waveform", &x)?;
        pass.state(&[&self.ws], StateGeometry::default())?;
        let out = Channel::new([1, self.latent], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "latents", 1)));
        self.lane.fire(&pass, on)?;
        out.take_host::<Vec<f32>>().await
    }

    /// `clip`'s latent means, a row a frame, its last frame padded.
    async fn clip(&self, clip: &[f32], on: &Pipeline) -> Result<Vec<f32>> {
        let mut means = Vec::new();
        let mut frame = Vec::new();
        for samples in clip.chunks(self.samples as usize) {
            frame.clear();
            frame.extend_from_slice(samples);
            frame.resize(self.samples as usize, 0.0);
            means.extend(self.hear(&frame, on).await?);
        }
        Ok(means)
    }
}

/// Rows for the trunk: each a token, and each stream's latents `[rows,
/// width]` with a mask, `1` where the row carries that stream.
pub struct Rows<'a> {
    pub tokens: &'a [u32],
    pub model: &'a Channel,
    pub user: &'a Channel,
    pub model_mask: &'a [f32],
    pub user_mask: &'a [f32],
}

/// What a row that says a frame reads beside its streams.
pub struct Row<'a> {
    pub token: u32,
    /// What the frame's latent is drawn from.
    pub noise: &'a [f32],
    pub guidance: f32,
}

/// The trunk's state over the conversation's rows, and both audio streams'.
pub struct Trunk {
    lane: Lane,
    first: Lane,
    frame: Lane,
    pub ws: WorkingSet,
    rows: u32,
    pub latent: usize,
    vocab: u32,
}

impl Trunk {
    pub fn new() -> Result<Trunk> {
        let lane = Lane::of("duplex")?;
        Ok(Trunk {
            latent: lane.input("model_latent")? as usize,
            vocab: lane.output("logits")?,
            lane,
            first: Lane::of("first")?,
            frame: Lane::of("frame")?,
            ws: WorkingSet::new(),
            rows: 0,
        })
    }

    /// `rows` read, after those before.
    pub fn read(&mut self, rows: &Rows<'_>, on: &Pipeline) -> Result<()> {
        let n = rows.tokens.len() as u32;
        let at = self.rows;
        self.ws.reserve(at + n)?;
        let pass = self.lane.pass()?;
        pass.release_on_drop();
        let tokens = Channel::from_iter(rows.tokens.iter().map(|&t| t as i32));
        pass.embed(&tokens, &Channel::from([0u32, n]))?;
        pass.input(0, "model_latent", rows.model)?;
        pass.input(0, "user_latent", rows.user)?;
        let mask = |mask: &[f32]| Channel::from_shaped([n, 1], mask);
        pass.input(0, "model_mask", &mask(rows.model_mask))?;
        pass.input(0, "user_mask", &mask(rows.user_mask))?;
        let slots = Channel::from_iter(at..at + n);
        let kv_len = Channel::from([at + n]);
        let geometry = StateGeometry {
            positions: Some(&slots),
            slots: Some(&slots),
            kv_len: Some(&kv_len),
            fold: Fold::All,
            ..StateGeometry::default()
        };
        pass.state(&[&self.ws], geometry)?;
        self.lane.fire(&pass, on)?;
        self.rows = at + n;
        Ok(())
    }

    /// The prompt's last row read and the first frame said, of `samples`:
    /// `model` and `user`, each stream's latent where the row carries it.
    pub fn first(
        &mut self,
        row: &Row<'_>,
        model: Option<&[f32]>,
        user: Option<&[f32]>,
        samples: usize,
        on: &Pipeline,
    ) -> Result<Said> {
        let l = self.latent as u32;
        let zero = vec![0.0; self.latent];
        let latent = |x: Option<&[f32]>| Channel::from_shaped([1, l], x.unwrap_or(&zero));
        let mask = |x: Option<&[f32]>| Channel::from_shaped([1, 1], &[f32::from(x.is_some())][..]);
        let inputs = vec![
            ("draw", Channel::from_shaped([1, 1, 1, l], row.noise)),
            ("model_latent", latent(model)),
            ("model_mask", mask(model)),
            ("user_latent", latent(user)),
            ("user_mask", mask(user)),
        ];
        self.say(true, row, inputs, samples, on)
    }

    /// `heard`, the user's samples, read with the frame the model said last
    /// (its latent, `model`), and the next said. `offset`: the heard
    /// latent's draw about its mean.
    pub fn frame(
        &mut self,
        row: &Row<'_>,
        model: Channel,
        heard: &[f32],
        offset: &[f32],
        on: &Pipeline,
    ) -> Result<Said> {
        let (l, n) = (self.latent as u32, heard.len() as u32);
        let inputs = vec![
            ("waveform", Channel::from_shaped([n, 1, 1, 1], heard)),
            ("offset", Channel::from_shaped([1, l], offset)),
            ("model_latent", model),
            ("noise", Channel::from_shaped([1, l], row.noise)),
        ];
        self.say(false, row, inputs, heard.len(), on)
    }

    /// `row` read by its reading with `inputs`, and the frame after it said:
    /// its logits and its samples for the host, and its latent, `[1, width]`,
    /// for the row after. (A process keeps the channels it makes until it
    /// lets them go: a fire's inputs once it is on its way.)
    fn say(
        &mut self,
        first: bool,
        row: &Row<'_>,
        mut inputs: Vec<(&str, Channel)>,
        samples: usize,
        on: &Pipeline,
    ) -> Result<Said> {
        let (at, l, n) = (self.rows, self.latent as u32, samples as u32);
        self.ws.reserve(at + 1)?;
        let lane = if first { &self.first } else { &self.frame };
        let pass = lane.pass()?;
        let (token, ends) = (Channel::from([row.token as i32]), Channel::from([0u32, 1]));
        pass.embed(&token, &ends)?;
        let guidance = Channel::from_shaped([1, 1], &[row.guidance][..]);
        inputs.push(("guidance", guidance));
        for (name, x) in &inputs {
            pass.input(0, name, x)?;
        }
        let slots = Channel::from([at]);
        let kv_len = Channel::from([at + 1]);
        let geometry = StateGeometry {
            positions: Some(&slots),
            slots: Some(&slots),
            kv_len: Some(&kv_len),
            fold: Fold::All,
            ..StateGeometry::default()
        };
        pass.state(&[&self.ws], geometry)?;
        let last = Channel::from([0u32]);
        pass.readout(&last)?;
        let said = Said {
            logits: Channel::new([self.vocab], dtype::f32),
            latent: Channel::new([1, l], dtype::f32).queued(),
            audio: Channel::new([n, 1], dtype::f32),
        };
        pass.epilogue(move || {
            said.logits.put(intrinsics::output(0, "logits"));
            said.latent.put(intrinsics::output_rows(0, "latent", 1));
            said.audio.put(intrinsics::output_rows(0, "waveform", n));
        });
        lane.fire(&pass, on)?;
        let bound = [token, ends, slots, kv_len, last];
        (inputs.into_iter().map(|(_, x)| x).chain(bound)).for_each(Channel::release);
        self.rows = at + 1;
        Ok(said)
    }
}

/// What a frame's fire makes.
#[derive(Clone, Copy)]
pub struct Said {
    pub logits: Channel,
    pub latent: Channel,
    pub audio: Channel,
}

/// What a conversation is opened with.
pub struct Opening<'a> {
    /// The card's text: who the model is.
    pub card: &'a str,
    /// The voice it speaks with, at the model's rate.
    pub voice: Option<&'a [f32]>,
    /// Whether it speaks before it is spoken to.
    pub speak_first: bool,
    pub seed: u64,
}

/// A frame the model said.
pub struct Frame {
    pub token: u32,
    pub audio: Vec<f32>,
}

/// The tokens a conversation turns on.
#[derive(Clone, Copy)]
pub struct Tokens {
    /// A frame that says nothing.
    pub pad: u32,
    /// The one that ends the silence before the model speaks.
    pub eop: u32,
    pub eos: u32,
}

pub struct Conversation {
    d: Duplex,
    pub tokens: Tokens,
    sampling: Sampling,
    trunk: Trunk,
    on: Pipeline,
    rng: Rng,
    dry: DryState,
    /// Draws left whose text must be said (`speak_first`).
    said_next: usize,
    /// The last frame's token and latent: the next row's.
    token: u32,
    latent: Option<Channel>,
    /// Frames said so far.
    pub frames: usize,
}

fn one(text: &str) -> Result<u32> {
    match model::encode(text).as_slice() {
        [id] => Ok(*id),
        ids => Err(format!("`{text}` encodes to {ids:?}, not one token")),
    }
}

impl Conversation {
    /// The conversation opened and its first frame said: the card, the
    /// voice, then, where the model speaks first or has neither, a turn of
    /// silence.
    pub async fn open(d: &Duplex, with: Opening<'_>) -> Result<(Conversation, Frame)> {
        let tokens = Tokens {
            pad: one(&d.pad)?,
            eop: one(&d.eop)?,
            eos: one(&d.eos)?,
        };
        let trunk = Trunk::new()?;
        let silent = vec![tokens.pad, tokens.eop, tokens.eos];
        let mut talk = Conversation {
            trunk,
            on: Pipeline::new(),
            rng: Rng::new(with.seed),
            dry: DryState::new(d.sampling.dry, silent),
            sampling: d.sampling,
            d: d.clone(),
            tokens,
            said_next: usize::from(with.speak_first),
            token: tokens.pad,
            latent: None,
            frames: 0,
        };
        let frame = talk.prompt(&with).await?;
        Ok((talk, frame))
    }

    /// The offset of a heard latent from its mean: one spread a draw, each
    /// held at bf16 (the codec's `sample`).
    fn spread(&mut self, rows: usize) -> Vec<f32> {
        let scale = bf16(bf16(self.rng.normal()) * bf16(self.d.latent_noise));
        let noise = self.rng.normals_bf16(rows * self.trunk.latent);
        noise.into_iter().map(|e| bf16(scale * e)).collect()
    }

    async fn prompt(&mut self, with: &Opening<'_>) -> Result<Frame> {
        let (l, fs) = (self.trunk.latent, self.d.frame_samples);
        let Tokens { pad, eop, .. } = self.tokens;
        let mut tokens = Vec::new();
        if !with.card.is_empty() {
            let Card { open, close } = &self.d.card;
            tokens = model::encode(&format!("{open}{}{close}", with.card));
        }
        let card = tokens.len();
        let voice = with.voice.unwrap_or_default();
        let mut latents = Ear::new(fs)?.clip(voice, &self.on).await?;
        let offset = self.spread(latents.len() / l);
        for (x, e) in latents.iter_mut().zip(offset) {
            *x = bf16(bf16(*x) + e);
        }
        let heard = latents.len() / l;
        tokens.extend((0..heard).map(|f| if f + 1 == heard { eop } else { pad }));
        // Positions before any speech carry the speaker's noise floor (the
        // voice's quietest frame), and silence on the user's side.
        let turn: &[u32] = match (with.speak_first, tokens.is_empty()) {
            (true, _) => &[pad, eop],
            (false, true) => &[pad],
            (false, false) => &[],
        };
        let mut user = vec![0.0; tokens.len() * l];
        if !turn.is_empty() {
            let zeros = vec![0.0; fs * self.d.silence_frames.max(1)];
            let silence = Ear::new(fs)?.clip(&zeros, &self.on).await?;
            let silence = &silence[silence.len() - l..];
            let room = match quietest(voice, fs) {
                Some(f) => latents[f * l..(f + 1) * l].to_vec(),
                None => silence.to_vec(),
            };
            for &t in turn {
                tokens.push(t);
                latents.extend(&room);
                user.extend(silence);
            }
        }
        let mut model = vec![0.0; card * l];
        model.extend(latents);
        let spoken = tokens.len() - turn.len();
        let model_mask: Vec<f32> = (0..tokens.len()).map(|i| f32::from(i >= card)).collect();
        let user_mask: Vec<f32> = (0..tokens.len()).map(|i| f32::from(i >= spoken)).collect();
        let last = tokens.len() - 1;
        for from in (0..last).step_by(self.d.prefill) {
            let to = (from + self.d.prefill).min(last);
            let shape = [(to - from) as u32, l as u32];
            let rows = Rows {
                tokens: &tokens[from..to],
                model: &Channel::from_shaped(shape, &model[from * l..to * l]),
                user: &Channel::from_shaped(shape, &user[from * l..to * l]),
                model_mask: &model_mask[from..to],
                user_mask: &user_mask[from..to],
            };
            self.trunk.read(&rows, &self.on)?;
        }
        let noise = self.rng.normals_bf16(l);
        let row = Row {
            token: tokens[last],
            noise: &noise,
            guidance: self.sampling.guidance,
        };
        let model = (last >= card).then_some(&model[last * l..]);
        let user = (last >= spoken).then_some(&user[last * l..]);
        let said = self.trunk.first(&row, model, user, fs, &self.on)?;
        self.say(said).await
    }

    /// The rows the model has read.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.trunk.rows as usize
    }

    /// One frame of the user's audio heard: the next frame said.
    pub async fn step(&mut self, user: &[f32]) -> Result<Frame> {
        let offset = self.spread(1);
        let noise = self.rng.normals_bf16(self.trunk.latent);
        let model = self.latent.take().ok_or("the conversation is not open")?;
        let row = Row {
            token: self.token,
            noise: &noise,
            guidance: self.sampling.guidance,
        };
        let said = self.trunk.frame(&row, model, user, &offset, &self.on)?;
        self.say(said).await
    }

    /// The frame a fire said, its text drawn off the logits.
    async fn say(&mut self, said: Said) -> Result<Frame> {
        let mut logits: Vec<f32> = said.logits.take_host::<Vec<f32>>().await?;
        said.logits.release();
        let Tokens { pad, eop, eos } = self.tokens;
        let banned: &[u32] = if self.said_next > 0 {
            self.said_next -= 1;
            &[pad, eop, eos]
        } else {
            &[]
        };
        let by = TextDraw {
            by: self.sampling,
            exact: &[pad, eop],
            eop,
            banned,
        };
        let token = text(&mut logits, &by, Some(&self.dry), &mut self.rng);
        self.dry.update(token);
        (self.token, self.latent) = (token, Some(said.latent));
        self.frames += 1;
        let mut audio: Vec<f32> = said.audio.take_host::<Vec<f32>>().await?;
        said.audio.release();
        audio.iter_mut().for_each(|x| *x = x.clamp(-1.0, 1.0));
        Ok(Frame { token, audio })
    }
}

/// The whole frame of `clip` with the least energy.
fn quietest(clip: &[f32], frame: usize) -> Option<usize> {
    let energy = |samples: &[f32]| samples.iter().map(|x| x * x).sum::<f32>();
    let frames = clip.chunks_exact(frame).map(energy).enumerate();
    frames.min_by(|a, b| a.1.total_cmp(&b.1)).map(|(f, _)| f)
}

/// A voice clip as the release prepares one: its quiet ends trimmed, at
/// most its last `max_seconds`.
#[must_use]
pub fn trimmed(clip: &[f32], by: Reference, rate: u32) -> &[f32] {
    let w = by.window.max(1);
    let floor = 10f32.powf(by.floor_dbfs / 20.0);
    let loud = |window: &[f32]| {
        let mean = window.iter().map(|x| x * x).sum::<f32>() / w as f32;
        (mean + 1e-12).sqrt() > floor
    };
    let mut heard = clip.chunks_exact(w).map(loud).enumerate();
    let mut heard = heard.by_ref().filter(|(_, loud)| *loud).map(|(i, _)| i);
    let kept = match (clip.len() < w, heard.next()) {
        (true, _) => clip,
        (false, None) => &[],
        (false, Some(first)) => {
            let last = heard.last().unwrap_or(first);
            let end = ((last + 1) * w + by.margin).min(clip.len());
            &clip[(first * w).saturating_sub(by.margin)..end]
        }
    };
    let most = (by.max_seconds * rate as f32) as usize;
    &kept[kept.len().saturating_sub(most)..]
}
