//! A conversation a detector, a chat model and a voice hold together, as its
//! state alone: what happens goes in, what is to be done comes out
//! ([`Do`]). The detector's turns drive it. A user who takes the floor stops
//! the assistant at once, and the history keeps the words they heard; one
//! who seems to be done has a reply drafted, thrown away where they go on
//! and played where they do not. A tool call goes to the client, and the
//! turn goes on once every result is in.

use super::playout::{Out, Playout};
use super::turns::Turn;
use super::words::{Sentences, Spoken, heard, join};
use crate::wire::Format;
use compat::image::to_base64;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::rc::Rc;

/// Sentences synthesized at once, the one being played among them.
const VOICED: usize = 4;

/// The seconds, on the conversation's clock, a reply may stand still before
/// it is started again.
const STUCK: f64 = 12.0;

/// The bytes of history a chat request carries at most, the user's audio
/// nearly all of them: past it the oldest turns are forgotten down to
/// `KEPT` of it, so what a chat model keeps of the rest serves the turns
/// after. (At 24 kHz, a quarter of an hour of the user's own speech; a chat
/// route takes `[server] max_upload` in all.)
const MOST: usize = 56 << 20;
const KEPT: f64 = 0.8;

/// What the conversation asks of its driver.
#[derive(Debug, PartialEq)]
pub enum Do {
    /// Tell the client: an event's type, and the rest of it.
    Tell(String, Value),
    /// Ask the chat model, its answer told by [`Talk::thought`].
    Think { step: u64, messages: Vec<Rc<Value>> },
    /// Say a sentence, its audio told by [`Talk::voiced`].
    Speak { clip: u64, text: String },
    /// Forget these steps and clips: nothing of them is wanted.
    Drop(Vec<u64>),
    /// Say that so many of the oldest turns are forgotten.
    Forgot(usize),
}

/// What a step of the chat model brings.
#[derive(Clone, Debug, PartialEq)]
pub enum Thought {
    /// It is at work: nothing to say yet.
    Working,
    Text(String),
    /// Its whole answer is in, its tool calls among it.
    Done(Vec<Call>),
    Failed(String),
    /// The conversation is longer than it takes.
    TooLong(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// What a sentence's synthesis brings.
#[derive(Clone, Debug, PartialEq)]
pub enum Voiced {
    /// Samples at the client's rate.
    Audio(Vec<f32>),
    Done,
    Failed(String),
}

/// An event of a response, in step with its audio.
#[derive(Debug, PartialEq)]
pub enum Said {
    Created(u64),
    /// A sentence of response `n` begins.
    Words(u64, String),
    Ended(u64),
}

struct Entry {
    id: u64,
    message: Rc<Value>,
    calls: Vec<String>,
    bytes: usize,
}

impl Entry {
    fn new(id: u64, message: Value, calls: Vec<String>) -> Entry {
        let audio = message["content"][0]["input_audio"]["data"].as_str();
        let text = || message["content"].as_str().map_or(0, str::len);
        Entry {
            bytes: audio.map_or_else(text, str::len),
            id,
            message: Rc::new(message),
            calls,
        }
    }
}

struct Clip {
    id: u64,
    text: String,
    asked: bool,
    audio: VecDeque<Vec<f32>>,
    /// Its audio is all in.
    whole: bool,
    playing: bool,
}

/// One answer of the chat model within a reply.
struct Step {
    id: u64,
    sentences: Sentences,
    text: Vec<String>,
    clips: VecDeque<Clip>,
    calls: Option<Vec<Call>>,
    words: Vec<Spoken>,
    /// The response its words are of.
    response: Option<u64>,
}

/// The assistant's turn, from its first step to its last word.
struct Reply {
    /// The user's turn it answers.
    user: Option<u64>,
    step: Step,
    /// The words of the steps before, by their entries of the history.
    said: Vec<(u64, Vec<Spoken>)>,
    /// The tool calls whose results it waits for.
    waits: Vec<String>,
    /// The model has nothing more to say or call.
    finished: bool,
    failed: Option<String>,
    /// It is not begun again where it fails.
    again: bool,
    /// When it last came on.
    moved: f64,
}

/// The response the client is being told.
struct Air {
    n: u64,
    outputs: Vec<Value>,
    message: Option<(usize, String)>,
}

/// An item of the assistant's a client may cut: the entry it is, and its
/// words.
struct Told {
    item: String,
    entry: u64,
    words: Vec<Spoken>,
}

/// The user's audio, as it came.
struct Caller {
    rate: u32,
    first: u64,
    samples: VecDeque<i16>,
}

pub struct Talk {
    /// What the conversation's ids are told apart by.
    name: String,
    pub instructions: String,
    pub tools: Vec<Value>,
    pub voice: Option<String>,
    caller: Caller,
    /// The seconds of a detector's chunk.
    chunk: f64,
    out: Playout<Said>,
    output: Format,
    history: Vec<Entry>,
    most: usize,
    reply: Option<Reply>,
    draft: Option<Reply>,
    /// Where the user's open turn began.
    turn: Option<f64>,
    user: String,
    air: Option<Air>,
    told: Option<Told>,
    /// The client's last item was a tool's result, whose `response.create`
    /// asks for what goes on by itself.
    answered: bool,
    ids: u64,
    does: Vec<Do>,
}

impl Talk {
    /// A conversation named `name`, the client's audio in `input` and its own
    /// in `output`, turns told in chunks of `chunk` seconds.
    #[must_use]
    pub fn new(name: String, input: Format, output: Format, chunk: f64) -> Talk {
        Talk {
            name,
            instructions: String::new(),
            tools: Vec::new(),
            voice: None,
            caller: Caller {
                rate: input.rate(),
                first: 0,
                samples: VecDeque::new(),
            },
            chunk,
            out: Playout::new(output.rate()),
            output,
            history: Vec::new(),
            most: MOST,
            reply: None,
            draft: None,
            turn: None,
            user: String::new(),
            air: None,
            told: None,
            answered: false,
            ids: 0,
            does: Vec::new(),
        }
    }

    /// Changes the formats, no audio having come or gone.
    pub fn format(&mut self, input: Format, output: Format) {
        self.caller.rate = input.rate();
        self.out = Playout::new(output.rate());
        self.output = output;
    }

    /// What is to be done since it was last asked.
    pub fn take(&mut self) -> Vec<Do> {
        std::mem::take(&mut self.does)
    }

    /// Whether the assistant holds the floor: from the commit of a reply to
    /// its last word.
    #[must_use]
    pub fn playing(&self) -> bool {
        self.out.playing() || self.reply.as_ref().is_some_and(|r| !r.finished)
    }

    /// Whether audio has come or gone, past which its formats stand.
    #[must_use]
    pub fn begun(&self) -> bool {
        self.caller.first > 0 || !self.caller.samples.is_empty() || !self.out.unused()
    }

    /// The user's `samples`: the clock goes on by them.
    pub fn hear(&mut self, samples: &[f32]) {
        let sample = |x: &f32| (x * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        self.caller.samples.extend(samples.iter().map(sample));
        let heard = self.caller.first + self.caller.samples.len() as u64;
        self.out.now = heard as f64 / f64::from(self.caller.rate);
        self.go_on();
    }

    /// Chunk `k` is read: its turns, and the first chunk one may still begin
    /// at.
    pub fn turns(&mut self, k: u64, turns: &[Turn], oldest: u64) {
        let end = (k + 1) as f64 * self.chunk;
        for turn in turns {
            match *turn {
                Turn::Start { from } => self.floor_taken(from as f64 * self.chunk),
                Turn::Eager => {
                    if let (Some(start), None) = (self.turn, &self.draft) {
                        let audio = self.caller.cut(start, end);
                        self.draft = Some(self.begin(Some(audio)));
                    }
                }
                Turn::Resumed => self.drop_draft(),
                Turn::End => self.turn_ended(end),
            }
        }
        if self.turn.is_none() {
            self.caller.forget(oldest as f64 * self.chunk);
        }
        let stuck = self.reply.as_ref().is_some_and(|r| {
            let still = self.out.now - r.moved.max(self.out.end());
            !r.finished && r.waits.is_empty() && !r.again && still > STUCK
        });
        if stuck {
            self.stop("failed", "stuck");
            self.once_more();
        }
        self.go_on();
    }

    fn floor_taken(&mut self, start: f64) {
        self.turn = Some(start);
        self.user = self.item();
        self.stop("cancelled", "turn_detected");
        let at = (start * 1e3) as u64;
        let user = self.user.clone();
        let started = json!({"audio_start_ms": at, "item_id": user});
        self.tell("input_audio_buffer.speech_started", started);
    }

    fn turn_ended(&mut self, end: f64) {
        let Some(start) = self.turn.take() else {
            return;
        };
        let item = json!({
            "id": self.user, "object": "realtime.item", "type": "message", "role": "user",
            "status": "completed", "content": [{"type": "input_audio", "transcript": null}],
        });
        let at = (end * 1e3) as u64;
        let user = json!({"item_id": self.user, "audio_end_ms": at});
        self.tell("input_audio_buffer.speech_stopped", user);
        let user = json!({"item_id": self.user, "previous_item_id": null});
        self.tell("input_audio_buffer.committed", user);
        self.added(item);
        self.stop("cancelled", "turn_detected");
        let draft = match self.draft.take() {
            Some(draft) => draft,
            None => {
                let audio = self.caller.cut(start, end);
                self.begin(Some(audio))
            }
        };
        self.commit(draft);
    }

    /// A reply begun, to the user's turn where `audio` is one.
    fn begin(&mut self, audio: Option<Value>) -> Reply {
        let user = audio.map(|message| self.remember(message, Vec::new()));
        Reply {
            user,
            step: self.think(),
            said: Vec::new(),
            waits: Vec::new(),
            finished: false,
            failed: None,
            again: false,
            moved: self.out.now,
        }
    }

    /// The bytes of the history.
    fn bytes(&self) -> usize {
        self.history.iter().map(|e| e.bytes).sum()
    }

    /// Forgets the oldest turns until `KEPT` of `most` bytes are left, but
    /// never the last: whole ones, each from a word of the user's to the
    /// next, its answer, its calls and their results with it. A message of
    /// the system's stays. Answers how many went.
    fn forget_past(&mut self, most: usize) -> usize {
        let kept = (most as f64 * KEPT) as usize;
        let (mut bytes, mut from, mut turns) = (self.bytes(), 0, 0);
        for at in 1..self.history.len() {
            if self.history[at].message["role"] == "user" {
                bytes -= self.history[from..at]
                    .iter()
                    .map(|e| e.bytes)
                    .sum::<usize>();
                (from, turns) = (at, turns + 1);
                if bytes <= kept {
                    break;
                }
            }
        }
        let mut at = 0;
        self.history.retain(|entry| {
            at += 1;
            at > from || entry.message["role"] == "system"
        });
        if turns > 0 {
            self.does.push(Do::Forgot(turns));
        }
        turns
    }

    /// The chat model takes less than the history: the oldest turns are
    /// forgotten and it is asked again, or, where the last alone is too long,
    /// that one is, unanswered.
    fn too_long(&mut self, step: u64, why: &str) {
        // What it was asked with is more than it takes, now and later.
        let most = self.bytes();
        let again = match self.forget_past(most) {
            0 => {
                let last = (self.history.iter()).rposition(|e| e.message["role"] == "user");
                self.history.truncate(last.unwrap_or(0));
                None
            }
            _ => {
                self.most = self.most.min(most);
                Some(self.think())
            }
        };
        let now = self.out.now;
        let of = [&mut self.reply, &mut self.draft];
        let Some(reply) = of.into_iter().flatten().find(|r| r.step.id == step) else {
            return;
        };
        reply.moved = now;
        match again {
            Some(step) => reply.step = step,
            None => {
                let why = format!(
                    "the turn alone is longer than the chat model takes, and goes unanswered: {why}"
                );
                (reply.failed, reply.again) = (Some(why), true);
            }
        }
    }

    fn think(&mut self) -> Step {
        if self.bytes() > self.most {
            self.forget_past(self.most);
        }
        let id = self.id();
        let mut messages = Vec::new();
        if !self.instructions.is_empty() {
            messages.push(Rc::new(
                json!({"role": "system", "content": self.instructions}),
            ));
        }
        messages.extend(self.history.iter().map(|e| e.message.clone()));
        self.does.push(Do::Think { step: id, messages });
        Step {
            id,
            sentences: Sentences::default(),
            text: Vec::new(),
            clips: VecDeque::new(),
            calls: None,
            words: Vec::new(),
            response: None,
        }
    }

    fn commit(&mut self, mut reply: Reply) {
        reply.moved = self.out.now;
        self.reply = Some(reply);
        self.go_on();
    }

    fn drop_draft(&mut self) {
        if let Some(draft) = self.draft.take() {
            self.history.retain(|e| Some(e.id) != draft.user);
            self.forget(&draft);
        }
    }

    fn forget(&mut self, reply: &Reply) {
        let clips = reply.step.clips.iter().map(|clip| clip.id);
        let gone = std::iter::once(reply.step.id).chain(clips).collect();
        self.does.push(Do::Drop(gone));
    }

    /// Falls silent at once: what was not heard is not said.
    pub fn stop(&mut self, status: &str, reason: &str) {
        let now = self.out.now;
        self.out.stop();
        if let Some(mut reply) = self.reply.take() {
            self.forget(&reply);
            for (id, words) in &reply.said {
                let last = words.last().map_or(0.0, |w| w.start + w.seconds);
                if last > now {
                    self.cut(*id, words, now);
                }
            }
            let words = std::mem::take(&mut reply.step.words);
            let said = heard(&words, now);
            if !said.is_empty() {
                let entry = self.remember(json!({"role": "assistant", "content": said}), vec![]);
                self.mark(reply.step.response, entry, words);
            }
        }
        self.end(status, Some(reason));
    }

    /// The entry `id` said `words`, heard until `until`.
    fn cut(&mut self, id: u64, words: &[Spoken], until: f64) {
        let said = heard(words, until);
        self.history.retain_mut(|entry| {
            if entry.id != id {
                return true;
            }
            Rc::make_mut(&mut entry.message)["content"] = said.clone().into();
            !said.is_empty() || !entry.calls.is_empty()
        });
    }

    /// A client heard `ms` of the audio of its `item`, and no more.
    ///
    /// # Errors
    /// The item is not the last the assistant said.
    pub fn truncate(&mut self, item: &str, ms: u64) -> Result<(), String> {
        let on_air = self.air.as_ref().map(|air| self.item_of(air.n));
        if on_air.as_deref() == Some(item) {
            self.stop("cancelled", "client_cancelled");
        }
        let Some(told) = self.told.take_if(|told| told.item == item) else {
            return Err(format!("`{item}` is not the last item the assistant said"));
        };
        // Its audio is one after another in the item, whatever stood between
        // two sentences as they were played.
        let mut at = 0.0;
        let words: Vec<Spoken> = (told.words.iter().cloned())
            .map(|w| {
                let start = at;
                at += w.seconds;
                Spoken { start, ..w }
            })
            .collect();
        self.cut(told.entry, &words, ms as f64 / 1e3);
        self.told = Some(told);
        let cut = json!({"item_id": item, "content_index": 0, "audio_end_ms": ms});
        self.tell("conversation.item.truncated", cut);
        Ok(())
    }

    /// What step `step` of the chat model brings.
    pub fn thought(&mut self, step: u64, thought: Thought) {
        let now = self.out.now;
        let Some(reply) = [&mut self.reply, &mut self.draft]
            .into_iter()
            .flatten()
            .find(|r| r.step.id == step)
        else {
            return;
        };
        reply.moved = now;
        if let Thought::TooLong(why) = &thought {
            self.too_long(step, why);
            return self.go_on();
        }
        let whole = match thought {
            Thought::Working => Vec::new(),
            Thought::Text(text) => reply.step.sentences.push(&text),
            Thought::Done(calls) => {
                reply.step.calls = Some(calls);
                reply.step.sentences.finish().into_iter().collect()
            }
            Thought::Failed(why) => {
                reply.failed.get_or_insert(format!("the chat model: {why}"));
                Vec::new()
            }
            Thought::TooLong(_) => Vec::new(),
        };
        for text in whole {
            self.ids += 1;
            reply.step.text.push(text.clone());
            reply.step.clips.push_back(Clip {
                id: self.ids,
                text,
                asked: false,
                audio: VecDeque::new(),
                whole: false,
                playing: false,
            });
        }
        self.go_on();
    }

    /// What sentence `clip` brings.
    pub fn voiced(&mut self, clip: u64, voiced: Voiced) {
        let now = self.out.now;
        for reply in [&mut self.reply, &mut self.draft].into_iter().flatten() {
            let Some(clip) = reply.step.clips.iter_mut().find(|c| c.id == clip) else {
                continue;
            };
            reply.moved = now;
            match voiced {
                Voiced::Audio(samples) => clip.audio.push_back(samples),
                Voiced::Done => clip.whole = true,
                Voiced::Failed(why) => {
                    let why = format!("no speech for `{}`: {why}", clip.text);
                    reply.failed.get_or_insert(why);
                }
            }
            break;
        }
        self.go_on();
    }

    /// Does what now can be: a reply plays as its audio comes, and the client
    /// is told what falls due.
    fn go_on(&mut self) {
        for reply in [&mut self.reply, &mut self.draft].into_iter().flatten() {
            for clip in reply.step.clips.iter_mut().take(VOICED) {
                if !std::mem::replace(&mut clip.asked, true) {
                    self.does.push(Do::Speak {
                        clip: clip.id,
                        text: clip.text.clone(),
                    });
                }
            }
        }
        if let Some(mut reply) = self.reply.take() {
            if let Some(why) = reply.failed.take() {
                let error = json!({"type": "server_error", "code": "reply_failed",
                    "message": why, "param": null, "event_id": null});
                self.tell("error", json!({"error": error}));
                let again = !reply.again && reply.waits.is_empty();
                self.reply = Some(reply);
                self.stop("failed", "failed");
                if again {
                    self.once_more();
                }
                return;
            }
            self.play(&mut reply);
            self.reply = Some(reply);
        }
        self.sent();
        if self.reply.as_ref().is_some_and(|r| r.finished) && self.out.done() {
            self.reply = None;
        }
    }

    /// The reply that failed, begun again from the history as it stands.
    fn once_more(&mut self) {
        if self.turn.is_none() {
            let reply = self.begin(None);
            self.commit(Reply {
                again: true,
                ..reply
            });
        }
    }

    fn play(&mut self, reply: &mut Reply) {
        if reply.finished || !reply.waits.is_empty() {
            return;
        }
        let step = &mut reply.step;
        while let Some(clip) = step.clips.front_mut() {
            while let Some(samples) = clip.audio.pop_front() {
                if samples.is_empty() {
                    continue;
                }
                if !clip.playing {
                    clip.playing = true;
                    let n = *step.response.get_or_insert_with(|| {
                        self.ids += 1;
                        self.out.tell(Said::Created(self.ids));
                        self.ids
                    });
                    self.out.tell(Said::Words(n, clip.text.clone()));
                    let start = self.out.audio(&samples);
                    step.words.push(Spoken::new(clip.text.clone(), start));
                } else {
                    self.out.audio(&samples);
                }
                if let Some(word) = step.words.last_mut() {
                    word.seconds = word.seconds.max(self.out.end() - word.start);
                }
            }
            if !clip.whole {
                return;
            }
            if clip.playing
                && let Some(word) = step.words.last_mut()
            {
                word.seconds = self.out.end() - word.start;
            }
            step.clips.pop_front();
        }
        let Some(calls) = step.calls.take() else {
            return;
        };
        // The step is over: what it said and called is remembered.
        let text = join(step.text.iter().map(String::as_str));
        let words = std::mem::take(&mut step.words);
        if !text.is_empty() || !calls.is_empty() {
            let mut message = json!({"role": "assistant", "content": text});
            if !calls.is_empty() {
                let call = |c: &Call| {
                    json!({"id": c.id, "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments}})
                };
                message["tool_calls"] = calls.iter().map(call).collect();
            }
            let ids = calls.iter().map(|c| c.id.clone()).collect();
            let entry = self.remember(message, ids);
            self.mark(step.response, entry, words.clone());
            reply.said.push((entry, words));
        }
        // The calls go out now, into the response on the air, not behind the
        // words still playing.
        self.sent();
        let n = match (step.response, &self.air) {
            (Some(n), _) => n,
            (None, Some(air)) if !calls.is_empty() => air.n,
            (None, _) => {
                self.ids += 1;
                self.out.tell(Said::Created(self.ids));
                self.sent();
                self.ids
            }
        };
        self.call(&calls);
        reply.finished = calls.is_empty();
        reply.waits = calls.into_iter().map(|c| c.id).collect();
        self.out.tell(Said::Ended(n));
    }

    fn call(&mut self, calls: &[Call]) {
        for call in calls {
            let item = self.item();
            let Some(air) = &mut self.air else {
                return;
            };
            let at = air.outputs.len() + usize::from(air.message.is_some());
            let mut whole = json!({"id": item, "object": "realtime.item", "type": "function_call",
                "status": "completed", "call_id": call.id, "name": call.name,
                "arguments": call.arguments});
            air.outputs.push(whole.clone());
            let response = format!("resp_{}{}", self.name, air.n);
            let done = whole.clone();
            whole["status"] = "in_progress".into();
            whole["arguments"] = "".into();
            let place = |mut event: Value| {
                event["response_id"] = response.clone().into();
                event["output_index"] = at.into();
                event
            };
            self.tell("response.output_item.added", place(json!({"item": whole})));
            let of = |mut event: Value| {
                event["item_id"] = item.clone().into();
                event["call_id"] = call.id.clone().into();
                place(event)
            };
            let kind = "response.function_call_arguments";
            let delta = of(json!({"delta": call.arguments}));
            self.tell(&format!("{kind}.delta"), delta);
            let all = of(json!({"name": call.name, "arguments": call.arguments}));
            self.tell(&format!("{kind}.done"), all);
            let event = place(json!({"item": done.clone()}));
            self.tell("response.output_item.done", event);
            self.added(done);
        }
    }

    /// Tells the client what falls due.
    fn sent(&mut self) {
        while let Some(out) = self.out.pop() {
            match out {
                Out::Tell(Said::Created(n)) => {
                    self.air = Some(Air {
                        n,
                        outputs: Vec::new(),
                        message: None,
                    });
                    let response = self.response("in_progress", None);
                    self.tell("response.created", json!({"response": response}));
                }
                Out::Tell(Said::Words(n, text)) => self.worded(n, &text),
                Out::Tell(Said::Ended(n)) => {
                    if self.air.as_ref().is_some_and(|air| air.n == n) {
                        self.end("completed", None);
                    }
                }
                Out::Audio(samples) => {
                    let delta = json!({"delta": self.output.write(&samples)});
                    self.of_message("response.output_audio.delta", delta);
                }
            }
        }
    }

    fn worded(&mut self, n: u64, text: &str) {
        let Some(air) = self.air.as_mut().filter(|air| air.n == n) else {
            return;
        };
        let opens = air.message.is_none();
        let index = air.outputs.len();
        let (_, said) = air.message.get_or_insert((index, String::new()));
        let whole = join([said.as_str(), text].into_iter().filter(|t| !t.is_empty()));
        let delta = whole[said.len()..].to_string();
        *said = whole;
        if opens {
            let item = self.message_item("in_progress", "");
            let response = format!("resp_{}{n}", self.name);
            let added = json!({"response_id": response, "output_index": index, "item": item});
            self.tell("response.output_item.added", added);
            self.tell(
                "conversation.item.added",
                json!({"previous_item_id": null, "item": item}),
            );
            let part = json!({"part": {"type": "audio", "transcript": ""}});
            self.of_message("response.content_part.added", part);
        }
        let delta = json!({"delta": delta});
        self.of_message("response.output_audio_transcript.delta", delta);
    }

    /// An event of the message on the air.
    fn of_message(&mut self, kind: &str, mut event: Value) {
        let Some(air) = &self.air else { return };
        let Some((index, _)) = &air.message else {
            return;
        };
        event["response_id"] = format!("resp_{}{}", self.name, air.n).into();
        event["item_id"] = self.item_of(air.n).into();
        event["output_index"] = (*index).into();
        event["content_index"] = 0.into();
        self.tell(kind, event);
    }

    /// Ends the response on the air.
    fn end(&mut self, status: &str, reason: Option<&str>) {
        let Some(air) = &self.air else { return };
        if let Some((index, said)) = air.message.clone() {
            let whole = match status {
                "completed" => "completed",
                _ => "incomplete",
            };
            let item = self.message_item(whole, &said);
            let response = format!("resp_{}{}", self.name, air.n);
            self.of_message("response.output_audio.done", json!({}));
            let transcript = json!({"transcript": said});
            self.of_message("response.output_audio_transcript.done", transcript);
            let part = json!({"part": {"type": "audio", "transcript": said}});
            self.of_message("response.content_part.done", part);
            let done = json!({"response_id": response, "output_index": index, "item": item});
            self.tell("response.output_item.done", done);
            self.tell(
                "conversation.item.done",
                json!({"previous_item_id": null, "item": item}),
            );
            if let Some(air) = &mut self.air {
                air.outputs.insert(index, item);
            }
        }
        let response = self.response(status, reason);
        self.air = None;
        self.tell("response.done", json!({"response": response}));
    }

    fn response(&self, status: &str, reason: Option<&str>) -> Value {
        let air = self.air.as_ref();
        let details = reason.map(|reason| json!({"type": status, "reason": reason}));
        json!({
            "object": "realtime.response",
            "id": format!("resp_{}{}", self.name, air.map_or(0, |air| air.n)),
            "conversation_id": format!("conv_{}1", self.name),
            "status": status,
            "status_details": details,
            "output": air.map_or(&[][..], |air| &air.outputs),
            "output_modalities": ["audio"],
            "max_output_tokens": "inf",
            "audio": {"output": {"format": self.output.told(), "voice": self.voice}},
            "usage": null,
            "metadata": null,
        })
    }

    fn message_item(&self, status: &str, said: &str) -> Value {
        let content = match status {
            "in_progress" => json!([]),
            _ => json!([{"type": "output_audio", "transcript": said}]),
        };
        json!({
            "id": self.item_of(self.air.as_ref().map_or(0, |air| air.n)),
            "object": "realtime.item", "type": "message", "role": "assistant",
            "status": status, "content": content,
        })
    }

    /// An item the client adds: a text message, or a tool's result.
    ///
    /// # Errors
    /// It is neither, or answers no call.
    pub fn item_created(&mut self, mut item: Value) -> Result<(), String> {
        if item["id"].is_null() {
            item["id"] = self.item().into();
        }
        let text = |v: &Value| match v {
            Value::String(text) => text.clone(),
            v => v.to_string(),
        };
        let results = item["type"] == "function_call_output";
        if results {
            let call = item["call_id"].as_str().unwrap_or_default().to_string();
            let output = text(&item["output"]);
            let Some(at) = (self.history.iter()).position(|e| e.calls.contains(&call)) else {
                return Err(format!("no tool call `{call}` was made"));
            };
            let results = |e: &&Entry| e.message["role"] == "tool";
            let at = at + 1 + self.history[at + 1..].iter().take_while(results).count();
            let message = json!({"role": "tool", "tool_call_id": call, "content": output});
            let id = self.id();
            self.history.insert(at, Entry::new(id, message, Vec::new()));
            self.added(item);
            self.went_on(&call);
        } else {
            let role = item["role"].as_str().unwrap_or_default().to_string();
            let parts = item["content"].as_array().cloned().unwrap_or_default();
            let said: Vec<&str> = (parts.iter())
                .filter_map(|p| p["text"].as_str().or(p["transcript"].as_str()))
                .collect();
            let said = said.join(" ").trim().to_string();
            if item["type"] != "message"
                || !["user", "assistant", "system"].contains(&role.as_str())
                || said.is_empty()
            {
                return Err("an item is a `message` of text, or a `function_call_output`".into());
            }
            self.remember(json!({"role": role, "content": said}), Vec::new());
            self.added(item);
        }
        self.answered = results;
        Ok(())
    }

    /// The result of `call` is in: with the last, the turn goes on.
    fn went_on(&mut self, call: &str) {
        let Some(mut reply) = self.reply.take_if(|r| r.waits.iter().any(|w| w == call)) else {
            return;
        };
        reply.waits.retain(|w| w != call);
        if reply.waits.is_empty() {
            reply.step = self.think();
            reply.moved = self.out.now;
        }
        self.reply = Some(reply);
    }

    /// The client asks for a response.
    ///
    /// # Errors
    /// One is being made, or the user has the floor.
    pub fn respond(&mut self) -> Result<(), String> {
        if std::mem::take(&mut self.answered) {
            return Ok(());
        }
        if self.reply.is_some() || self.draft.is_some() {
            return Err("the conversation has a response in progress".into());
        }
        if self.turn.is_some() {
            return Err("the user is speaking: the turn's end is answered by itself".into());
        }
        let reply = self.begin(None);
        self.commit(reply);
        Ok(())
    }

    /// What response `response` said, a client may yet cut.
    fn mark(&mut self, response: Option<u64>, entry: u64, words: Vec<Spoken>) {
        if let Some(n) = response {
            let item = self.item_of(n);
            self.told = Some(Told { item, entry, words });
        }
    }

    fn remember(&mut self, message: Value, calls: Vec<String>) -> u64 {
        let id = self.id();
        self.history.push(Entry::new(id, message, calls));
        id
    }

    fn added(&mut self, item: Value) {
        for kind in ["conversation.item.added", "conversation.item.done"] {
            self.tell(kind, json!({"previous_item_id": null, "item": item}));
        }
    }

    fn tell(&mut self, kind: &str, event: Value) {
        self.does.push(Do::Tell(kind.into(), event));
    }

    fn id(&mut self) -> u64 {
        self.ids += 1;
        self.ids
    }

    fn item(&mut self) -> String {
        let id = self.id();
        self.item_of(id)
    }

    /// The id of response `n`'s message, or of the `n`th item.
    fn item_of(&self, n: u64) -> String {
        format!("item_{}{n}", self.name)
    }
}

impl Caller {
    fn at(&self, seconds: f64) -> usize {
        let at = (seconds * f64::from(self.rate)) as u64;
        (at.saturating_sub(self.first) as usize).min(self.samples.len())
    }

    /// The user's turn from `start` to `end`, as the message of a chat: a WAV
    /// at the rate it came in.
    fn cut(&self, start: f64, end: f64) -> Value {
        let range = self.at(start)..self.at(end).max(self.at(start));
        let bytes = (range.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + bytes as usize);
        wav.extend(b"RIFF");
        wav.extend((36 + bytes).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend([1, 0, 1, 0]);
        wav.extend(self.rate.to_le_bytes());
        wav.extend((self.rate * 2).to_le_bytes());
        wav.extend([2, 0, 16, 0]);
        wav.extend(b"data");
        wav.extend(bytes.to_le_bytes());
        wav.extend(self.samples.range(range).flat_map(|s| s.to_le_bytes()));
        let audio = json!({"data": to_base64(&wav), "format": "wav"});
        json!({"role": "user", "content": [{"type": "input_audio", "input_audio": audio}]})
    }

    /// Lets go of what came before `seconds`.
    fn forget(&mut self, seconds: f64) {
        let gone = self.at(seconds);
        self.samples.drain(..gone);
        self.first += gone as u64;
    }
}

#[cfg(test)]
#[path = "talk_tests.rs"]
mod tests;
