//! Streaming turn detection: a talk's audio in, whose turn it is out, one
//! decision a chunk (320 ms).
//!
//! The model is read by its meta's `turns`. A chunk's log-mel frames, with
//! those before them that its window holds, go through `audio.conv` and
//! `audio.encode` afresh; the chunk's own rows are spoken into the `text`
//! reading, between its markers and beside whether the assistant is
//! speaking, on one working set that lasts the session. The logits at the
//! last row over the labels are the model's say, which [`chain`] turns into
//! decisions.

mod chain;

use std::collections::BTreeMap;

use chain::{Chain, Label, Rules};
use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, one};
use inferlet::model::InputAxis;
use inferlet::{monotonic_now_ns, session};
use media::mel::{self, Spec};
use serde::{Deserialize, Serialize};

#[derive(Default, Deserialize)]
#[serde(default)]
struct Input {
    /// When the assistant speaks, in seconds: `2.0-5.5;8-9`.
    reply: String,
    /// The context's most chunks before it starts over, at a quiet moment
    /// and at any; the model's where not given.
    soft_reset: Option<u32>,
    hard_reset: Option<u32>,
}

/// A live run's message.
#[derive(Deserialize)]
#[serde(default)]
#[derive(Default)]
struct Heard {
    pcm: String,
    playing: bool,
    end: bool,
}

#[derive(Serialize)]
struct Decision {
    chunk: usize,
    /// Where the chunk ends, in seconds.
    t: f64,
    playing: bool,
    event: Label,
    raw: Label,
    probs: BTreeMap<Label, f64>,
    /// The model's context starts over after this chunk.
    reset: bool,
    ms: f64,
}

#[derive(Deserialize)]
struct Turns {
    frames: usize,
    window: usize,
    /// The rows of the window's that are the chunk's.
    rows: [u32; 2],
    preroll: usize,
    slot: String,
    open: String,
    close: String,
    playing: String,
    idle: String,
    labels: BTreeMap<Label, String>,
    decode: Rules,
}

#[derive(Deserialize)]
struct Ear {
    rate: u32,
    mels: usize,
    n_fft: usize,
    hop: usize,
    floor: f32,
    chunk: usize,
}

struct Detector {
    turns: Turns,
    ear: Ear,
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
    fn bind() -> Result<Detector> {
        let meta = inferlet::meta::meta_value()?;
        let part = |key: &str| {
            meta.get(key)
                .cloned()
                .ok_or_else(|| format!("this model detects no turns: its meta states no `{key}`"))
        };
        let turns: Turns = serde_json::from_value(part("turns")?)
            .map_err(|why| format!("the model's `meta.turns` does not read: {why}"))?;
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
    fn chunk(&self) -> (usize, usize) {
        let step = self.turns.frames * self.ear.hop;
        (step, step + self.ear.n_fft - self.ear.hop)
    }

    /// Starts the context over, opening with `label`.
    fn restart(&mut self, label: Label) {
        self.trunk = WorkingSet::new();
        self.next = self.labels[label as usize];
        self.frames.clear();
    }

    /// The labels' logits for the chunk of `samples`.
    async fn hear(&mut self, samples: &[f32], playing: bool) -> Result<Vec<f32>> {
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
        rows_of(&self.encode, &pass, rows)?;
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
        rows_of(&self.spoken, &pass, rows - first)?;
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

/// Binds `lane`'s `rows` token rows, which its input stands in for.
fn rows_of(lane: &Lane, pass: &ForwardPass, rows: u32) -> Result<()> {
    if lane.decl.embeds {
        let (pads, ends) = (vec![0i32; rows as usize], [0u32, rows]);
        pass.embed(&Channel::from(pads), &Channel::from(ends))?;
    }
    Ok(())
}

/// What the run hears: a file's samples, whole, or a client's as they come.
struct Talk {
    samples: Vec<f32>,
    live: bool,
    playing: bool,
    spans: Vec<(f64, f64)>,
}

impl Talk {
    fn open(input: &Input, rate: u32) -> Result<Talk> {
        let file = session::file("audio");
        let spans = input
            .reply
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let spans = spans.map(|s| {
            let ends = s
                .split_once('-')
                .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
            ends.ok_or_else(|| format!("`{s}` is no span of seconds, such as `2.0-5.5`"))
        });
        Ok(Talk {
            live: file.is_none(),
            samples: match file {
                Some(file) => {
                    media::clip::wav(&file.bytes(), rate).map_err(|e| format!("audio: {e}"))?
                }
                None => Vec::new(),
            },
            playing: false,
            spans: spans.collect::<Result<_>>()?,
        })
    }

    /// At least `until` samples heard, or false: the talk has ended.
    async fn reach(&mut self, until: usize) -> Result<bool> {
        while self.samples.len() < until {
            let message = if self.live {
                session::receive().await
            } else {
                None
            };
            let Some(message) = message else {
                return Ok(false);
            };
            let heard: Heard =
                serde_json::from_str(&message).map_err(|why| format!("a message: {why}"))?;
            if heard.end {
                self.live = false;
            }
            self.playing = heard.playing;
            let pcm = compat::image::base64(&heard.pcm).map_err(|why| format!("`pcm`: {why}"))?;
            let pcm = pcm.as_chunks::<2>().0.iter();
            let pcm = pcm.map(|b| i16::from_le_bytes(*b));
            self.samples.extend(pcm.map(|v| f32::from(v) / 32768.0));
        }
        Ok(true)
    }

    /// Whether the assistant speaks through half of `[from, to)` seconds.
    fn plays(&self, from: f64, to: f64) -> bool {
        let half = (to - from) / 2.0;
        self.playing
            || self
                .spans
                .iter()
                .any(|&(a, b)| to.min(b) - from.max(a) >= half)
    }
}

fn softmax(logits: &[f32]) -> [f64; 8] {
    let top = logits.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f64> = logits.iter().map(|v| f64::from(v - top).exp()).collect();
    let sum: f64 = e.iter().sum();
    // To five decimals, as the release's own thresholds read them.
    std::array::from_fn(|i| (e[i] / sum * 1e5).round() / 1e5)
}

#[inferlet::main]
async fn main(input: Input) -> Result<String> {
    let mut model = Detector::bind()?;
    let mut rules = model.turns.decode.clone();
    rules.soft_reset_chunks = input.soft_reset.unwrap_or(rules.soft_reset_chunks);
    rules.hard_reset_chunks = input.hard_reset.unwrap_or(rules.hard_reset_chunks);
    let mut chain = Chain::new(rules);
    let mut talk = Talk::open(&input, model.ear.rate)?;
    let (step, reads) = model.chunk();
    let preroll = model.turns.preroll;
    // Silence ahead of the talk settles the model; nothing is decided on it.
    talk.samples.splice(0..0, vec![0.0; preroll * step]);
    chain.context = preroll as u32;

    // `talk.samples` from the chunk's own first on.
    let mut at = 0;
    while talk.reach(reads).await? {
        let (from, seconds) = (
            at as f64 - preroll as f64,
            step as f64 / f64::from(model.ear.rate),
        );
        let playing = at >= preroll && talk.plays(from * seconds, (from + 1.0) * seconds);
        let began = monotonic_now_ns();
        let logits = model.hear(&talk.samples[..reads], playing).await?;
        talk.samples.drain(..step);
        at += 1;
        if at <= preroll {
            continue;
        }
        let probs = softmax(&logits);
        let raw = (0..8).fold(0, |best, i| if logits[i] > logits[best] { i } else { best });
        let raw = Label::ALL[raw];
        let (event, restart) = chain.step(raw, &probs);
        if let Some(label) = restart {
            model.restart(label);
        }
        let decision = Decision {
            chunk: at - 1 - preroll,
            t: (from + 1.0) * seconds,
            playing,
            event,
            raw,
            probs: Label::ALL.into_iter().zip(probs).collect(),
            reset: restart.is_some(),
            ms: (monotonic_now_ns() - began) as f64 / 1e6,
        };
        let line = serde_json::to_string(&decision).map_err(|e| e.to_string())?;
        session::send(&format!("{line}\n"));
    }
    Ok(String::new())
}
