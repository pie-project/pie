//! The conversation's own loop: what the client, the detector, the chat
//! model and the voice each bring goes to the [`Talk`], and what it asks is
//! done.

use super::ear::{self, Chunk, Ear};
use super::legs::Leg;
use super::set::Set;
use super::talk::{Do, Talk, Thought, Voiced};
use crate::wire::{Ask, Event, Wire};
use compat::detect::Detector;
use futures::StreamExt;
use futures::channel::mpsc;
use futures::future::{AbortHandle, Abortable, LocalBoxFuture};
use futures::stream::FuturesUnordered;
use media::clip::{Filter, Resampler};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::task::Poll;

/// The chunks of the client's audio that may wait for the detector of one
/// that sends faster than time goes, by `AHEAD` nanoseconds: it is held back
/// there, and the conversation's clock with it. One that keeps time never
/// is: a detector that is late hears it late, and the assistant speaks on.
const WAIT: usize = 3;
const AHEAD: u64 = 500_000_000;

/// What came.
enum Came {
    /// The client's, and when; none past its last.
    Client(Option<(Event, u64)>),
    Thought(u64, Thought),
    Voiced(u64, Voiced),
    Chunk(Chunk),
    /// The detector ended, which ends the conversation.
    Deaf(String),
}

/// What the route and its worker give a conversation.
pub struct Legs<'a> {
    pub chat: &'a Leg,
    pub speech: &'a Leg,
    /// The rate of the client's audio, both ways.
    pub rate: u32,
    pub model: String,
    pub set: Set,
    pub max_lag_ms: Option<u64>,
}

struct Live<'a> {
    wire: &'a mut Wire,
    legs: &'a Legs<'a>,
    set: Set,
    talk: Talk,
    ear: mpsc::UnboundedSender<Ear>,
    to: Resampler,
    playing: bool,
    tells: mpsc::UnboundedSender<Came>,
    tasks: FuturesUnordered<LocalBoxFuture<'a, ()>>,
    ends: BTreeMap<u64, AbortHandle>,
    /// When each chunk's audio was due, by the clock of the audio.
    due: VecDeque<u64>,
    last: u64,
    heard: u64,
    /// The detector's rate, and a chunk's seconds.
    rate: u32,
    chunk: f64,
}

/// Holds the conversation until the client leaves.
pub async fn run(
    wire: &mut Wire,
    detector: Detector,
    legs: &Legs<'_>,
    mut hears: mpsc::Receiver<(Event, u64)>,
) {
    let (tells, mut told) = mpsc::unbounded();
    let (ear, listens) = mpsc::unbounded();
    let (step, _) = detector.chunk();
    let rate = detector.ear.rate;
    let chunk = step as f64 / f64::from(rate);
    let set = legs.set.clone();
    let talk = Talk::new(wire.name().to_string(), set.input, set.output, chunk);
    let mut live = Live {
        wire,
        legs,
        set: Set::new(legs.rate),
        talk,
        ear,
        to: Resampler::new(set.input.rate(), rate, Filter::SHARP),
        rate,
        playing: false,
        tells: tells.clone(),
        tasks: FuturesUnordered::new(),
        ends: BTreeMap::new(),
        due: VecDeque::new(),
        last: 0,
        heard: 0,
        chunk,
    };
    live.tasks.push(Box::pin(async move {
        let chunk = |chunk| _ = tells.unbounded_send(Came::Chunk(chunk));
        if let Err(why) = ear::listen(detector, listens, chunk).await {
            _ = tells.unbounded_send(Came::Deaf(why));
        }
    }));
    live.set(set);
    let session = live.told();
    (live.wire)
        .send("session.created", json!({"session": session}))
        .await;
    loop {
        let came = std::future::poll_fn(|cx| {
            while let Poll::Ready(Some(())) = live.tasks.poll_next_unpin(cx) {}
            if let Poll::Ready(Some(came)) = told.poll_next_unpin(cx) {
                return Poll::Ready(came);
            }
            if live.due.len() > WAIT && live.ahead() {
                return Poll::Pending;
            }
            hears.poll_next_unpin(cx).map(Came::Client)
        })
        .await;
        match came {
            Came::Client(None) => return,
            Came::Client(Some((event, at))) => live.asked(event, at).await,
            Came::Thought(step, thought) => live.talk.thought(step, thought),
            Came::Voiced(clip, voiced) => live.talk.voiced(clip, voiced),
            Came::Chunk(chunk) => {
                live.talk.turns(chunk.k, &chunk.turns, chunk.oldest);
                if let Some((lag, most)) = live.behind() {
                    let why = format!("the user is heard {lag} ms late, past the {most} it may be");
                    return live.end("behind", &why).await;
                }
            }
            Came::Deaf(why) => return live.end("server_error", &why).await,
        }
        live.go().await;
    }
}

impl Live<'_> {
    fn told(&self) -> Value {
        let id = self.wire.id("sess", 1);
        self.set.told(&id, &self.legs.model)
    }

    fn set(&mut self, set: Set) {
        self.talk.instructions.clone_from(&set.instructions);
        self.talk.voice.clone_from(&set.voice);
        if (set.input, set.output) != (self.set.input, self.set.output) {
            self.talk.format(set.input, set.output);
            self.to = Resampler::new(set.input.rate(), self.rate, Filter::SHARP);
        }
        self.set = set;
    }

    async fn end(&mut self, code: &str, why: &str) {
        self.talk.stop("failed", "session_ended");
        self.go().await;
        self.wire.error(true, code, why, None).await;
    }

    /// How late the last chunk was read, where that is past what it may be.
    fn behind(&mut self) -> Option<(u64, u64)> {
        let due = self.due.pop_front()?;
        let lag = inferlet::monotonic_now_ns().saturating_sub(due) / 1_000_000;
        self.legs
            .max_lag_ms
            .filter(|most| lag > *most)
            .map(|most| (lag, most))
    }

    /// Whether the client's audio runs ahead of time.
    fn ahead(&self) -> bool {
        self.last > inferlet::monotonic_now_ns() + AHEAD
    }

    /// The client's `samples`, come at `at`.
    fn audio(&mut self, samples: &[f32], at: u64) {
        let rate = f64::from(self.set.input.rate());
        let chunk = (self.chunk * rate) as u64;
        self.heard += samples.len() as u64;
        while self.heard >= chunk {
            self.heard -= chunk;
            self.last = (self.last + (self.chunk * 1e9) as u64).max(at);
            self.due.push_back(self.last);
        }
        _ = self.ear.unbounded_send(Ear::Audio(self.to.push(samples)));
        self.talk.hear(samples);
    }

    async fn asked(&mut self, event: Event, at: u64) {
        let refused = match event.ask {
            Ask::Audio(bytes) => match self.set.input.read(&bytes) {
                Ok(samples) => {
                    self.audio(&samples, at);
                    None
                }
                Err(why) => Some(why),
            },
            Ask::Update(update) => {
                match (self.set).updated(&update, self.legs.rate, self.talk.begun()) {
                    Ok(set) => {
                        self.set(set);
                        let session = self.told();
                        (self.wire)
                            .send("session.updated", json!({"session": session}))
                            .await;
                        None
                    }
                    Err(why) => Some(why),
                }
            }
            // What was heard is heard: the turns are told from it as it came.
            Ask::Clear => {
                (self.wire)
                    .send("input_audio_buffer.cleared", json!({}))
                    .await;
                None
            }
            Ask::Respond(with) => {
                let asks = |v: &Value| v.as_object().is_some_and(|o| !o.is_empty());
                if asks(&with) {
                    Some(
                        "`response.create` answers as the session is set: state nothing in it"
                            .into(),
                    )
                } else {
                    self.talk.respond().err()
                }
            }
            Ask::Item(item) => self.talk.item_created(item).err(),
            Ask::Cancel => {
                self.talk.stop("cancelled", "client_cancelled");
                None
            }
            Ask::Truncate { item, ms } => self.talk.truncate(&item, ms).err(),
            Ask::Commit => {
                Some("the user's turns are told by a model: nothing is committed".into())
            }
            Ask::ClearVideo => Some("this model watches nothing".into()),
            Ask::Refused(why) => Some(why),
        };
        if let Some(why) = refused {
            let about = event.id.as_deref();
            (self.wire)
                .error(false, "invalid_request", &why, about)
                .await;
        }
    }

    /// Does what the conversation asks.
    async fn go(&mut self) {
        for what in self.talk.take() {
            match what {
                Do::Tell(kind, event) => self.wire.send(&kind, event).await,
                Do::Think { step, messages } => {
                    let (tells, chat) = (self.tells.clone(), self.legs.chat);
                    let tools = self.set.tools.clone();
                    self.start(step, async move {
                        let tell = |t| _ = tells.unbounded_send(Came::Thought(step, t));
                        chat.think(messages, &tools, tell).await;
                    });
                }
                Do::Speak { clip, text } => {
                    let (tells, speech) = (self.tells.clone(), self.legs.speech);
                    let (voice, rate) = (self.set.voice.clone(), self.set.output.rate());
                    self.start(clip, async move {
                        let tell = |v| _ = tells.unbounded_send(Came::Voiced(clip, v));
                        speech.speak(&text, voice.as_deref(), rate, tell).await;
                    });
                }
                Do::Forgot(turns) => eprintln!(
                    "the conversation is longer than its chat model takes; oldest turns \
                     forgotten: {turns}"
                ),
                Do::Drop(gone) => {
                    for id in gone {
                        if let Some(end) = self.ends.remove(&id) {
                            end.abort();
                        }
                    }
                }
            }
        }
        let playing = self.talk.playing();
        if std::mem::replace(&mut self.playing, playing) != playing {
            _ = self.ear.unbounded_send(Ear::Playing(playing));
        }
    }
}

impl<'a> Live<'a> {
    fn start(&mut self, id: u64, work: impl Future<Output = ()> + 'a) {
        let (end, ends) = AbortHandle::new_pair();
        self.ends.retain(|_, end| !end.is_aborted());
        self.ends.insert(id, end);
        let work = Abortable::new(work, ends);
        self.tasks.push(Box::pin(async move { _ = work.await }));
    }
}
