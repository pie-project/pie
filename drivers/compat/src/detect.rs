//! Streaming turn detection: whose turn it is in a talk, one decision a
//! chunk of its audio, by a model whose meta states `turns`.
//!
//! [`Detector`] runs the model. A chunk's log-mel frames, with those before
//! them that its window holds, go through `audio.conv` and `audio.encode`
//! afresh; the chunk's own rows are spoken into the `text` reading, between
//! its markers and beside whether the assistant is speaking, on one working
//! set that lasts the context. The logits at the last row over the labels
//! are the model's say.
//!
//! [`Chain`] turns their probabilities into the decision a duplex agent acts
//! on, by the thresholds `turns.decode` states: an event is said once two
//! chunks together hold it, the turn's grammar is kept (an eager end is
//! confirmed, resumed or timed out), and a long context is started over at a
//! quiet moment.

use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, one};
use inferlet::model::InputAxis;
use media::mel::{self, Spec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// What a chunk is labelled, in the order the model's logits are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    Silent,
    Speak,
    ThirdParty,
    Taken,
    Backchannel,
    EndEager,
    Resumed,
    End,
}

use Label::{Backchannel, End, EndEager, Resumed, Silent, Speak, Taken, ThirdParty};

impl Label {
    pub const ALL: [Label; 8] = [
        Silent,
        Speak,
        ThirdParty,
        Taken,
        Backchannel,
        EndEager,
        Resumed,
        End,
    ];
    const EVENTS: std::ops::Range<usize> = 3..8;

    pub fn is_background(self) -> bool {
        matches!(self, Silent | Speak | ThirdParty)
    }

    pub fn is_voice(self) -> bool {
        matches!(self, Speak | Taken | Resumed | Backchannel)
    }

    /// What a chunk of this label is where its event is not said.
    fn background(self) -> Label {
        match self {
            End | EndEager => Silent,
            Taken | Resumed | Backchannel => Speak,
            same => same,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Rules {
    theta: f64,
    theta_ev: f64,
    tol: usize,
    voice_rearm: Vec<Label>,
    k_confirm: u32,
    pub max_silent_chunks: u32,
    confirm_extra_chunks: u32,
    pub soft_reset_chunks: u32,
    pub hard_reset_chunks: u32,
    reset_quiet_chunks: u32,
}

impl Rules {
    /// These rules where a context holds `chunks` at the most: it starts
    /// over by its last, and at a pause from its middle on.
    fn within(&mut self, chunks: u32) {
        self.hard_reset_chunks = self.hard_reset_chunks.min(chunks.max(1));
        self.soft_reset_chunks = self.soft_reset_chunks.min(self.hard_reset_chunks / 2);
    }
}

/// Where an event was last said, and since when it has been held.
#[derive(Clone, Copy, Default)]
struct Said {
    anchor: Option<usize>,
    held: usize,
    voice_since: bool,
}

#[derive(Default)]
struct Aggregator {
    k: usize,
    prev: [f64; 8],
    said: [Said; 8],
}

impl Aggregator {
    fn step(&mut self, rules: &Rules, raw: Label, probs: &[f64; 8]) -> Label {
        let k = self.k;
        let mut best: Option<(f64, usize)> = None;
        for e in Label::EVENTS {
            let score = probs[e] + self.prev[e];
            let said = &mut self.said[e];
            let rearmed = said.voice_since && rules.voice_rearm.contains(&Label::ALL[e]);
            let open = said.anchor.is_some() && k - said.held <= rules.tol && !rearmed;
            if open {
                if probs[e] >= rules.theta_ev {
                    said.held = k;
                }
            } else if score >= rules.theta && best.is_none_or(|(b, _)| score > b) {
                best = Some((score, e));
            }
        }
        let out = match best {
            Some((_, e)) => {
                self.said[e] = Said {
                    anchor: Some(k),
                    held: k,
                    voice_since: false,
                };
                Label::ALL[e]
            }
            None => raw.background(),
        };
        if out.is_voice() {
            for said in &mut self.said {
                said.voice_since |= said.anchor.is_some_and(|a| k > a);
            }
        }
        self.prev = *probs;
        self.k += 1;
        out
    }
}

#[derive(Default)]
struct Turn {
    open: bool,
    /// An eager end awaits its confirmation.
    pending: bool,
    no_onset: u32,
    since_eager: u32,
    voice_since_commit: bool,
}

impl Turn {
    fn arm(&mut self) {
        self.pending = true;
        self.since_eager = 0;
    }

    fn commit(&mut self) -> Label {
        *self = Turn::default();
        End
    }

    fn step(&mut self, rules: &Rules, label: Label) -> Label {
        self.voice_since_commit |= label.is_voice();
        if !self.open {
            return match label {
                EndEager | End if !self.voice_since_commit => Silent,
                Taken | Resumed => {
                    (self.open, self.no_onset) = (true, 0);
                    if label == Taken { Taken } else { Speak }
                }
                EndEager => {
                    self.open = true;
                    self.arm();
                    EndEager
                }
                End => self.commit(),
                other => other,
            };
        }
        if self.pending {
            if label.is_voice() {
                (self.pending, self.no_onset) = (false, 0);
                return Resumed;
            }
            if label == End {
                return self.commit();
            }
            self.since_eager += 1;
            self.no_onset += 1;
            if self.since_eager >= rules.k_confirm + rules.confirm_extra_chunks {
                return self.commit();
            }
            return if label == EndEager { Silent } else { label };
        }
        match label {
            EndEager => self.arm(),
            End => return self.commit(),
            _ if label.is_voice() => {
                self.no_onset = 0;
                return Speak;
            }
            _ => {
                self.no_onset += 1;
                if rules.max_silent_chunks > 0 && self.no_onset >= rules.max_silent_chunks {
                    return self.commit();
                }
            }
        }
        label
    }
}

/// The chain over a session, its context's length counted with it.
pub struct Chain {
    rules: Rules,
    aggregator: Aggregator,
    turn: Turn,
    no_onset: u32,
    /// The chunks the model's context holds.
    pub context: u32,
    background: Label,
}

impl Chain {
    pub fn new(rules: Rules) -> Chain {
        Chain {
            rules,
            aggregator: Aggregator::default(),
            turn: Turn::default(),
            no_onset: 0,
            context: 0,
            background: Silent,
        }
    }

    /// The decision for a chunk labelled `raw` of `probs`, and the
    /// background label a new context starts by, where one is due after it.
    pub fn step(&mut self, raw: Label, probs: &[f64; 8]) -> (Label, Option<Label>) {
        let said = self.aggregator.step(&self.rules, raw, probs);
        let event = self.turn.step(&self.rules, said);
        self.no_onset = match event {
            End => 0,
            voiced if voiced.is_voice() => 0,
            _ => self.no_onset + 1,
        };
        if raw.is_background() {
            self.background = raw;
        }
        self.context += 1;
        let quiet = self.context > self.rules.soft_reset_chunks
            && !self.turn.open
            && self.no_onset >= self.rules.reset_quiet_chunks;
        if !quiet && self.context < self.rules.hard_reset_chunks {
            return (event, None);
        }
        self.context = 0;
        if !self.turn.open {
            self.aggregator = Aggregator::default();
            self.turn = Turn::default();
        }
        (event, Some(self.background))
    }
}

/// The model's `meta.turns`: a chunk's frames, what is written around its
/// rows, and what decides on them.
#[derive(Deserialize)]
pub struct Turns {
    frames: usize,
    window: usize,
    /// The rows of the window's that are the chunk's.
    rows: [u32; 2],
    pub preroll: usize,
    slot: String,
    open: String,
    close: String,
    playing: String,
    idle: String,
    labels: BTreeMap<Label, String>,
    pub decode: Rules,
}

/// What the detector hears of `meta.audio`.
#[derive(Deserialize)]
pub struct Ear {
    pub rate: u32,
    mels: usize,
    n_fft: usize,
    hop: usize,
    floor: f32,
    chunk: usize,
}

/// A detector bound to its model, and the context it hears in.
pub struct Detector {
    pub turns: Turns,
    pub ear: Ear,
    spec: Spec,
    /// `[slot, open, close, playing, idle]` and the labels' tokens.
    marks: [u32; 5],
    labels: [u32; 8],
    conv: Lane,
    encode: Lane,
    text: Lane,
    spoken: Lane,
    pipe: Pipeline,
    trunk: WorkingSet,
    /// The token the next chunk opens with.
    next: u32,
    /// The context's last frames, each its bands, at most a window's.
    frames: Vec<f32>,
}

impl Detector {
    pub fn bind() -> Result<Detector> {
        let meta = inferlet::meta::meta_value()?;
        let part = |key: &str| {
            meta.get(key)
                .cloned()
                .ok_or_else(|| format!("this model detects no turns: its meta states no `{key}`"))
        };
        let mut turns: Turns = serde_json::from_value(part("turns")?)
            .map_err(|why| format!("the model's `meta.turns` does not read: {why}"))?;
        // (a chunk is its slot, its rows between their marks and its state)
        let chunk = turns.rows[1] - turns.rows[0] + 4;
        match model::max_sequence_tokens() {
            0 => {}
            seat => turns.decode.within(seat / chunk),
        }
        let ear: Ear = serde_json::from_value(part("audio")?)
            .map_err(|why| format!("the model's `meta.audio` does not read: {why}"))?;
        let mut labels = [0; 8];
        for (id, label) in labels.iter_mut().zip(Label::ALL) {
            let text = turns.labels.get(&label);
            *id = one(text.ok_or("the model's `turns.labels` lacks one")?)?;
        }
        Ok(Detector {
            spec: Spec {
                rate: ear.rate,
                mels: ear.mels,
                n_fft: ear.n_fft,
                hop: ear.hop,
                window: ear.n_fft,
                symmetric: false,
                preemphasis: None,
                edge: mel::Edge::Within,
                spectrum: mel::Spectrum::Power,
                bank: mel::Bank::Slaney,
                scale: mel::Scale::Floored(ear.floor),
                trim: 0,
            },
            marks: [
                one(&turns.slot)?,
                one(&turns.open)?,
                one(&turns.close)?,
                one(&turns.playing)?,
                one(&turns.idle)?,
            ],
            conv: Lane::of("audio.conv")?,
            encode: Lane::of("audio.encode")?,
            text: Lane::on("text", Some("text"))?,
            spoken: Lane::on("text", Some("audio"))?,
            pipe: Pipeline::new(),
            trunk: WorkingSet::new(),
            next: labels[0],
            labels,
            frames: Vec::new(),
            turns,
            ear,
        })
    }

    /// The samples a chunk goes on by, and those it reads.
    pub fn chunk(&self) -> (usize, usize) {
        let step = self.turns.frames * self.ear.hop;
        (step, step + self.ear.n_fft - self.ear.hop)
    }

    /// Starts the context over, opening with `label`.
    pub fn restart(&mut self, label: Label) {
        self.trunk = WorkingSet::new();
        self.next = self.labels[label as usize];
        self.frames.clear();
    }

    /// The labels' logits for the chunk of `samples`.
    pub async fn hear(&mut self, samples: &[f32], playing: bool) -> Result<Vec<f32>> {
        let (mels, window) = (self.ear.mels, self.turns.window);
        let (new, held) = mel::log_mel(samples, self.spec);
        for t in 0..held {
            self.frames.extend((0..mels).map(|m| new[m * held + t]));
        }
        let kept = (self.frames.len() / mels).min(window);
        self.frames.drain(..self.frames.len() - kept * mels);

        // The window, zeros where the context has no frame yet, a chunk of
        // the convolutions a frame of the clip.
        let (len, blank) = (self.ear.chunk, window - kept);
        let mut x = vec![0.0f32; window * mels];
        for (t, frame) in self.frames.chunks_exact(mels).enumerate() {
            let (block, at) = ((blank + t) / len, (blank + t) % len);
            for (m, v) in frame.iter().enumerate() {
                x[(block * mels + m) * len + at] = *v;
            }
        }
        let mel = self.conv.input_on(InputAxis::Voxel)?;
        let x = Channel::from_shaped([(window / len) as u32, mels as u32, len as u32, 1], x);
        let [first, rows] = self.turns.rows;
        let stem = Channel::new([rows, self.conv.width("features")?], dtype::f32).queued();
        let pass = self.conv.pass()?;
        pass.release_on_drop();
        pass.input(0, &mel.name, &x)?;
        pass.epilogue(move || stem.put(intrinsics::output_rows(0, "features", rows)));
        pass.submit(&self.pipe).context("the convolutions")?;

        let (clip, heard) = (
            WorkingSet::new(),
            Channel::new([rows - first, self.encode.width("hidden")?], dtype::f32).queued(),
        );
        let pass = self.encode.pass()?;
        pass.release_on_drop();
        self.encode.stand_in(&pass, rows)?;
        pass.input(0, &self.encode.input_on(InputAxis::Row)?.name, &stem)?;
        pass.state(&[&clip], StateGeometry::folding())?;
        pass.epilogue(move || {
            let last = iota(rows - first) + broadcast(first, [rows - first]);
            heard.put(gather(intrinsics::output_rows(0, "hidden", rows), last));
        });
        pass.submit(&self.pipe).context("the encoder")?;

        let [slot, open, close, plays, idle] = self.marks;
        self.tell(&[self.next, open], |_| Ok(()))?;
        let pass = self.spoken.pass()?;
        pass.release_on_drop();
        self.spoken.stand_in(&pass, rows - first)?;
        pass.input(0, &self.spoken.input_on(InputAxis::Row)?.name, &heard)?;
        pass.state(&[&self.trunk], StateGeometry::folding())?;
        let done = Channel::new([1], dtype::u32);
        pass.epilogue(move || done.put(iota(1)));
        pass.submit(&self.pipe).context("the chunk's rows")?;

        let (said, labels) = (Channel::new([8], dtype::f32), Channel::from(self.labels));
        let last = Channel::from([1u32]);
        let marks = self.tell(&[close, if playing { plays } else { idle }], |pass| {
            pass.readout(&last)?;
            pass.epilogue(move || {
                let logits = reshape(intrinsics::output(0, "logits"), [intrinsics::vocab()]);
                said.put(gather(logits, labels.take()));
            });
            Ok(())
        })?;
        self.next = slot;
        let logits = said.take_host::<Vec<f32>>().await;
        // Its channels are read: they go with it.
        drop(marks);
        logits
    }

    /// Two tokens into the trunk, read by what `read` adds.
    fn tell(
        &self,
        tokens: &[u32; 2],
        read: impl FnOnce(&ForwardPass) -> Result<()>,
    ) -> Result<ForwardPass> {
        let pass = self.text.pass()?;
        pass.release_on_drop();
        let tokens = Channel::from(tokens.map(|t| t as i32));
        let indptr = Channel::from([0u32, 2]);
        pass.embed(&tokens, &indptr)?;
        pass.state(&[&self.trunk], StateGeometry::folding())?;
        read(&pass)?;
        pass.submit(&self.pipe).context("the chunk's marks")?;
        Ok(pass)
    }
}

/// The labels' probabilities, of their logits.
pub fn softmax(logits: &[f32]) -> [f64; 8] {
    let top = logits.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f64> = logits.iter().map(|v| f64::from(v - top).exp()).collect();
    let sum: f64 = e.iter().sum();
    // To five decimals, as the release's own thresholds read them.
    std::array::from_fn(|i| (e[i] / sum * 1e5).round() / 1e5)
}
