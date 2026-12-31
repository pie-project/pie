//! The realtime driver: a live spoken conversation over a WebSocket at
//! `/v1/realtime`, in OpenAI's realtime events. The model's meta says how it
//! converses: one net that listens while it speaks (`meta.duplex`,
//! [`duplex`]), one that hears whose turn it is (`meta.turns`,
//! [`cascade`]), a chat model and a voice reached by their own routes to
//! answer, or one that watches frames and writes (`meta.watch`, [`watch`]).
//!
//! Audio both ways is 16-bit mono at the model's rate, base64 in
//! `input_audio_buffer.append` and `response.output_audio.delta`. The
//! conversation begins with the first audio, or with a `response.create`,
//! which has the model speak first; `instructions` (its card) and `voice`
//! are read then.
//!
//! The session's clock is the audio that comes: each whole frame of it is
//! answered as it does. A client that is late is waited for. A driver that
//! is late works off what queued faster than it is spoken, leaves out silent
//! frames of its reply until the client is spoken to on time again, and once
//! further behind than `max_lag_ms` ends the session with an error `behind`.
//!
//! The route's args:
//! - `references`: the voices it speaks in, `{name: {audio}}`, `audio` a
//!   base64 sound file; `voices` maps OpenAI's names (or any) to them, and
//!   `default_voice` is the one an unnamed voice speaks in (else the only
//!   one). With none, the model speaks as it will.
//! - `instructions`: the card where a client sets none.
//! - `quiet_frames` (8): silent frames in a row that close a response.
//! - `max_lag_ms` (2000; for a model that hears turns, none: late, it is
//!   only late).
//! - `seed`: the draws', for a session that says the same again.
//! - `model`: the name a session tells.
//!
//! And of a model that hears turns, which takes `instructions`,
//! `default_voice`, `max_lag_ms` and `model` of those:
//! - `chat`: the chat model's route, `{url, headers, body}`, `body` the
//!   fields its requests carry (`model`, `temperature`).
//! - `speech`: the voice's, `rate` (24000) what it answers at.
//! - `rate` (24000): the client's audio, both ways, where it is PCM; a
//!   client may ask for a telephone's (`audio/pcmu`, `audio/pcma`).
//!
//! And of a model that watches, which takes `instructions`, `seed` and
//! `model` of those:
//! - `video`: how its frames are kept and its words drawn ([`watch::set::Video`]).

pub mod cascade;
pub mod draw;
pub mod duplex;
pub mod meta;
pub mod reply;
pub mod session;
pub mod watch;
pub mod wire;

use cascade::{legs::Leg, live, set};
use compat::detect::Detector;
use compat::vision::Vision;
use compat::{ApiError, voices};
use draw::Detokenizer;
use duplex::{Conversation, Frame, Opening};
use futures::channel::mpsc;
use futures::future::{Either, select};
use futures::{SinkExt, StreamExt};
use inferlet::media::Audio;
use inferlet::serve::{Blob, Request, Response};
use meta::Duplex;
use reply::{Part, Reply, Span};
use serde::Deserialize;
use serde_json::{Value, json};
use session::{Set, Voices};
use std::collections::BTreeMap;
use wire::{Ask, Event, Format, Wire};

/// The seconds of audio read ahead of the conversation: past it, the client
/// is held back.
const AHEAD: f64 = 10.0;

/// How late a model that speaks as it listens may be, where the route does
/// not say.
const MOST_LAG_MS: u64 = 2000;

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Args {
    pub references: BTreeMap<String, Reference>,
    pub voices: BTreeMap<String, String>,
    pub default_voice: Option<String>,
    pub instructions: String,
    pub quiet_frames: usize,
    pub max_lag_ms: Option<u64>,
    pub seed: Option<u64>,
    pub model: Option<String>,
    pub chat: Option<Leg>,
    pub speech: Option<Leg>,
    pub rate: Option<u32>,
    pub video: watch::set::Video,
}

impl Default for Args {
    fn default() -> Args {
        Args {
            references: BTreeMap::new(),
            voices: BTreeMap::new(),
            default_voice: None,
            instructions: String::new(),
            quiet_frames: 8,
            max_lag_ms: None,
            seed: None,
            model: None,
            chat: None,
            speech: None,
            rate: None,
            video: watch::set::Video::default(),
        }
    }
}

/// A voice the route states: a clip of it, a base64 sound file.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub audio: String,
}

#[inferlet::driver]
async fn serve(req: Request, args: Args) -> Result<Response, ApiError> {
    let refused = |status, why: String| ApiError::openai(why, None).with_status(status);
    if req.path.trim_end_matches('/') != "/v1/realtime" {
        let why = format!("this model serves /v1/realtime, not `{}`", req.path);
        return Err(refused(404, why));
    }
    let failed = |why: String| ApiError::openai_server(why);
    let none = |why| failed(format!("this model holds no live conversation: {why}"));
    let meta = inferlet::meta::meta_value().map_err(none)?;
    if !req.websocket {
        return Err(refused(426, "a realtime session is a WebSocket".into()));
    }
    let name = || (args.model.clone()).unwrap_or_else(inferlet::model::name);
    if meta.get("turns").is_some() {
        let (Some(chat), Some(speech)) = (&args.chat, &args.speech) else {
            let why = "this model hears turns alone: its route's args name a `chat` and a \
                       `speech` route to answer by";
            return Err(failed(why.into()));
        };
        let detector = Detector::bind().map_err(none)?;
        let legs = live::Legs {
            chat,
            speech,
            rate: args.rate.unwrap_or(24_000),
            model: name(),
            set: set::Set {
                instructions: args.instructions.clone(),
                voice: args.default_voice.clone(),
                ..set::Set::new(args.rate.unwrap_or(24_000))
            },
            max_lag_ms: args.max_lag_ms,
        };
        let mut wire = opened(&req)?;
        let ahead = (AHEAD * f64::from(legs.rate)) as usize * 2 / PART;
        let (hearing, hears) = hearing(req, PART, ahead);
        {
            let talking = live::run(&mut wire, detector, &legs, hears);
            futures::pin_mut!(hearing, talking);
            if let Either::Left(((), talking)) = select(hearing, talking).await {
                talking.await;
            }
        }
        return Ok(wire.finish());
    }
    if meta.get("watch").is_some() {
        let stated = watch::set::Watch::of(&meta).map_err(none)?;
        let vision = Vision::of_model().map_err(none)?;
        let vision = vision.ok_or_else(|| none("it reads no pictures".into()))?;
        let set = watch::set::Set {
            instructions: args.instructions.clone(),
            video: args.video.clone().checked().map_err(failed)?,
        };
        let seed = args.seed.unwrap_or_else(inferlet::monotonic_now_ns);
        let mut wire = opened(&req)?;
        let (hearing, hears) = hearing(req, PART, EVENTS);
        {
            let watching = async {
                let what = (&stated, &vision);
                match watch::live::Live::open(&mut wire, what, name(), set, seed) {
                    Ok(mut live) => live.run(hears).await,
                    Err(why) => wire.error(true, "server_error", &why, None).await,
                }
            };
            futures::pin_mut!(hearing, watching);
            // Whoever watches with it has left: nothing that waits is read.
            select(hearing, watching).await;
        }
        return Ok(wire.finish());
    }
    let (d, rate) = Duplex::of(&meta).map_err(none)?;
    let voice = match &args.default_voice {
        Some(name) => Some(voices::reference(name, &args.voices, None, &args.references)?.0),
        None if args.references.len() == 1 => args.references.keys().next().map(String::as_str),
        None => None,
    };
    let set = Set {
        instructions: args.instructions.clone(),
        voice: voice.map(str::to_string),
    };
    let wire = opened(&req)?;
    let ahead = (AHEAD * f64::from(rate) / d.frame_samples as f64) as usize;
    let (hearing, hears) = hearing(req, d.frame_samples * 2, ahead);
    let mut live = Live {
        wire,
        model: name(),
        args: &args,
        d: &d,
        rate,
        set,
        talk: None,
        frame: Vec::new(),
        due: 0,
        late: 0,
        span: Span::new(args.quiet_frames),
        reply: None,
        replies: 0,
    };
    {
        // The client's end drops the queue, which ends the talk; the talk's
        // own end leaves the rest of the client's unread.
        let talking = live.run(hears);
        futures::pin_mut!(hearing, talking);
        if let Either::Left(((), talking)) = select(hearing, talking).await {
            talking.await;
        }
    }
    Ok(live.wire.finish())
}

/// The events of a watched stream waiting at most.
const EVENTS: usize = 512;

/// The bytes a client's audio is read in at most, where no frame says.
const PART: usize = 3840;

/// The socket opened, its events to come.
fn opened(req: &Request) -> Result<Wire, ApiError> {
    // A browser offers the protocol by name, and its key beside it.
    let offered = req.header("sec-websocket-protocol").unwrap_or_default();
    let named = offered.split(',').any(|p| p.trim() == "realtime");
    let headers: Vec<(String, String)> = named
        .then(|| ("sec-websocket-protocol".to_string(), "realtime".to_string()))
        .into_iter()
        .collect();
    let out = Response::stream(101, &headers)
        .map_err(|_| ApiError::openai_server("the host opens no stream".to_string()))?;
    Ok(Wire::new(out))
}

/// The client's events as they come, each with when: its audio in parts of
/// `part` bytes, `ahead` events waiting at most.
fn hearing(
    req: Request,
    part: usize,
    ahead: usize,
) -> (impl Future<Output = ()>, mpsc::Receiver<(Event, u64)>) {
    let (mut heard, hears) = mpsc::channel::<(Event, u64)>(ahead);
    let hearing = async move {
        while let Some(message) = req.body.next().await {
            let Event { id, ask } = Event::read(&message);
            let now = inferlet::monotonic_now_ns();
            match ask {
                Ask::Audio(bytes) => {
                    for part in bytes.chunks(part) {
                        let ask = Ask::Audio(part.to_vec());
                        let id = id.clone();
                        if heard.send((Event { id, ask }, now)).await.is_err() {
                            return;
                        }
                    }
                }
                ask => {
                    if heard.send((Event { id, ask }, now)).await.is_err() {
                        return;
                    }
                }
            }
        }
    };
    (hearing, hears)
}

/// How the text of a talk's tokens is read.
type Words = Detokenizer<fn(&[u32]) -> String>;

/// A session.
struct Live<'a> {
    wire: Wire,
    model: String,
    args: &'a Args,
    d: &'a Duplex,
    rate: u32,
    set: Set,
    talk: Option<(Conversation, Words)>,
    /// The user's samples short of a frame.
    frame: Vec<f32>,
    /// When the last frame heard was due, by the clock of the audio.
    due: u64,
    /// How late the client hears the reply, that silence left out makes up.
    late: u64,
    span: Span,
    reply: Option<Reply>,
    replies: u64,
}

/// Why a session ends before its client does.
struct End {
    code: &'static str,
    why: String,
}

impl Live<'_> {
    async fn run(&mut self, mut hears: mpsc::Receiver<(Event, u64)>) {
        let session = self.told();
        self.wire
            .send("session.created", json!({"session": session}))
            .await;
        while let Some((event, at)) = hears.next().await {
            if let Err(End { code, why }) = self.take(event, at).await {
                self.close(true).await;
                self.wire.error(true, code, &why, None).await;
                return;
            }
        }
    }

    fn told(&self) -> Value {
        let id = self.wire.id("sess", 1);
        self.set.told(&id, &self.model, self.rate)
    }

    async fn take(&mut self, event: Event, at: u64) -> Result<(), End> {
        let id = event.id.as_deref();
        match event.ask {
            Ask::Update(update) => {
                let among = Voices {
                    voices: &self.args.voices,
                    default: self.args.default_voice.as_deref(),
                    references: &self.args.references,
                };
                let begun = self.talk.is_some();
                match self.set.updated(&update, self.rate, begun, &among) {
                    Ok(set) => {
                        self.set = set;
                        let session = self.told();
                        self.wire
                            .send("session.updated", json!({"session": session}))
                            .await;
                    }
                    Err(why) => self.refuse(&why, id).await,
                }
            }
            Ask::Clear => {
                self.frame.clear();
                self.wire
                    .send("input_audio_buffer.cleared", json!({}))
                    .await;
            }
            Ask::Respond(with) => {
                let asks = |v: &Value| v.as_object().is_some_and(|o| !o.is_empty());
                if self.talk.is_some() {
                    let why = "this model decides itself when to speak, once the conversation \
                               has begun";
                    self.refuse(why, id).await;
                } else if asks(&with) {
                    let why = "`response.create` begins the conversation as the session is set: \
                               state nothing in it";
                    self.refuse(why, id).await;
                } else {
                    self.begin(true).await?;
                }
            }
            Ask::Audio(bytes) => {
                let samples = match Format::Pcm(self.rate).read(&bytes) {
                    Ok(samples) => samples,
                    Err(why) => {
                        self.refuse(&why, id).await;
                        return Ok(());
                    }
                };
                if self.talk.is_none() {
                    self.begin(false).await?;
                }
                self.frame.extend(samples);
                while self.frame.len() >= self.d.frame_samples {
                    let rest = self.frame.split_off(self.d.frame_samples);
                    let user = std::mem::replace(&mut self.frame, rest);
                    self.hear(&user, at).await?;
                }
            }
            Ask::Commit => {
                let why = "this model takes no turns: it hears audio as it comes";
                self.refuse(why, id).await;
            }
            Ask::Cancel | Ask::Truncate { .. } => {
                let why = "this model hears itself speak, and stops when it is spoken over";
                self.refuse(why, id).await;
            }
            Ask::Item(_) => {
                let why = "this model holds a conversation by voice alone: it takes no items";
                self.refuse(why, id).await;
            }
            Ask::ClearVideo => self.refuse("this model watches nothing", id).await,
            Ask::Refused(why) => self.refuse(&why, id).await,
        }
        Ok(())
    }

    async fn refuse(&mut self, why: &str, about: Option<&str>) {
        let code = "invalid_request";
        self.wire.error(false, code, why, about).await;
    }

    /// Begins the conversation as the session is set.
    async fn begin(&mut self, speak_first: bool) -> Result<(), End> {
        let clip = match &self.set.voice {
            Some(name) => self.voice(name).map_err(|why| End {
                code: "voice",
                why: format!("the voice `{name}`: {why}"),
            })?,
            None => Vec::new(),
        };
        let voice = duplex::trimmed(&clip, self.d.reference, self.rate);
        let opening = Opening {
            card: &self.set.instructions,
            voice: Some(voice),
            speak_first,
            seed: (self.args.seed).unwrap_or_else(inferlet::monotonic_now_ns),
        };
        let (talk, frame) = Conversation::open(self.d, opening).await.map_err(fired)?;
        let decode: fn(&[u32]) -> String = |t| inferlet::model::decode(t).unwrap_or_default();
        let silent = vec![talk.tokens.pad, talk.tokens.eop];
        self.talk = Some((talk, Detokenizer::new(decode, silent)));
        self.due = inferlet::monotonic_now_ns();
        self.say(&frame).await;
        Ok(())
    }

    /// The clip of the route's voice `name`, at the model's rate.
    fn voice(&self, name: &str) -> Result<Vec<f32>, String> {
        let stated = &self.args.references[name];
        let wav = compat::image::base64(&stated.audio)?;
        let clip = Audio::decode(&Blob::from_bytes(&wav, "audio/wav"))?;
        clip.samples(0, clip.length())
    }

    /// A whole frame of the user's, come at `at`: the next said.
    async fn hear(&mut self, user: &[f32], at: u64) -> Result<(), End> {
        let long = self.d.frame_samples as u64 * 1_000_000_000 / u64::from(self.rate);
        self.due = (self.due + long).max(at);
        let Some((talk, _)) = &mut self.talk else {
            return Ok(());
        };
        if talk.frames >= self.d.max_frames {
            let minutes = self.d.max_frames as f64 * long as f64 / 6e10;
            return Err(End {
                code: "session_expired",
                why: format!("the conversation is as long as it may be: {minutes:.0} minutes"),
            });
        }
        let frame = talk.step(user).await.map_err(fired)?;
        let lag = inferlet::monotonic_now_ns().saturating_sub(self.due);
        self.late = self.late.max(lag.saturating_sub(long));
        self.say(&frame).await;
        let (lag, most) = (lag / 1_000_000, self.args.max_lag_ms.unwrap_or(MOST_LAG_MS));
        if lag > most {
            return Err(End {
                code: "behind",
                why: format!(
                    "the conversation is {lag} ms behind its audio, past the {most} it may be"
                ),
            });
        }
        Ok(())
    }

    /// Tells the client `frame`, where it is of a response.
    async fn say(&mut self, frame: &Frame) {
        let Some((talk, words)) = &mut self.talk else {
            return;
        };
        let text = words.push(frame.token);
        let context = talk.rows();
        let floor = 10f32.powf(self.d.reference.floor_dbfs / 20.0);
        let mean = frame.audio.iter().map(|x| x * x).sum::<f32>() / frame.audio.len() as f32;
        let silent = frame.token == talk.tokens.pad && mean.sqrt() <= floor;
        let part = (self.span).frame(frame.token != talk.tokens.pad, mean.sqrt() > floor);
        let long = self.d.frame_samples as u64 * 1_000_000_000 / u64::from(self.rate);
        match part {
            // Past a reply, the next is heard on time.
            Part::None => return self.late = 0,
            Part::Next if silent && self.late >= long => return self.late -= long,
            _ => {}
        }
        if part == Part::First {
            self.replies += 1;
            let voice = self.set.voice.clone();
            let reply = Reply::open(&mut self.wire, self.replies, self.rate, voice).await;
            self.reply = Some(reply);
        }
        if let Some(reply) = &mut self.reply {
            reply.frame(&mut self.wire, &frame.audio, &text).await;
        }
        if part == Part::Last
            && let Some(reply) = self.reply.take()
        {
            reply.close(&mut self.wire, false, context).await;
        }
    }

    /// Closes the response being said, where one is.
    async fn close(&mut self, cut: bool) {
        let context = self.talk.as_ref().map_or(0, |(talk, _)| talk.rows());
        if let Some(reply) = self.reply.take() {
            reply.close(&mut self.wire, cut, context).await;
        }
    }
}

/// A fire that failed, as the session's end.
fn fired(why: String) -> End {
    End {
        code: "server_error",
        why,
    }
}
