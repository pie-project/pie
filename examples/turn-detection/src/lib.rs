//! Streaming turn detection: a talk's audio in, whose turn it is out, one
//! decision a chunk (320 ms).
//!
//! The model runs by its meta's `turns` ([`compat::detect`]).

use std::collections::BTreeMap;

use compat::detect::{Chain, Detector, Label, softmax};
use inferlet::eta::prelude::*;
use inferlet::{monotonic_now_ns, session};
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
                    media::clip::at_rate(&file.bytes(), rate, |_| media::clip::Filter::HANN)
                        .map_err(|e| format!("audio: {e}"))?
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
