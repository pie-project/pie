//! A session of a model that watches. Its loop is the release's: a token at
//! a time, and after each whatever came meanwhile is read before the next,
//! first the questions, then the frames; after a silence it waits for
//! something to come. A room that is nearly full is read afresh from the
//! conversation's words and its last seconds of frames, at a silence where
//! one comes in time, and the client is told from which second on.

use super::draw;
use super::net::Net;
use super::set::{Set, Watch, one};
use super::stream::{Seen, Stream};
use super::told::{Cut, Reply};
use crate::draw::Rng;
use crate::wire::{Ask, Event, Wire};
use compat::request::Still;
use compat::vision::Vision;
use futures::channel::mpsc;
use futures::{FutureExt, StreamExt};
use inferlet::media::Picture;
use inferlet::tokenizer::{TextDecoder, special_id, token_text};
use serde_json::{Value, json};
use std::collections::VecDeque;

/// Why a session ends before its client does.
pub struct End {
    pub code: &'static str,
    pub why: String,
}

impl From<String> for End {
    fn from(why: String) -> End {
        let code = "server_error";
        End { code, why }
    }
}

/// A frame that came: its second and its picture.
struct Frame {
    at: f64,
    picture: Picture,
}

pub struct Live<'a> {
    pub wire: &'a mut Wire,
    pub model: String,
    pub watch: &'a Watch,
    pub vision: &'a Vision,
    pub set: Set,
    pub rng: Rng,
    net: Net,
    silence: u32,
    stream: Stream,
    /// The stream's frames' pictures, as many as it holds.
    pictures: VecDeque<Picture>,
    /// What came and is not read yet.
    frames: VecDeque<Frame>,
    questions: VecDeque<String>,
    /// Whether the stream has its opening, whether the model's turn has no
    /// token yet, and whether it is silent, waiting.
    begun: bool,
    opens: bool,
    waits: bool,
    /// The clock an unstamped frame is told by, and the last frame's second.
    since: Option<u64>,
    last: f64,
    words: TextDecoder,
    reply: Option<Reply>,
    replies: u64,
    items: u64,
}

impl<'a> Live<'a> {
    /// A session, its room not laid yet.
    ///
    /// # Errors
    /// The model states what its tokenizer does not spell, or a room its
    /// context does not hold.
    pub fn open(
        wire: &'a mut Wire,
        (watch, vision): (&'a Watch, &'a Vision),
        model: String,
        set: Set,
        seed: u64,
    ) -> Result<Live<'a>, String> {
        let most = inferlet::model::max_sequence_tokens();
        let net = Net::new(one(&watch.frame[1])?, set.video.room, most)?;
        Ok(Live {
            silence: one(&watch.silence)?,
            wire,
            model,
            watch,
            vision,
            set,
            rng: Rng::new(seed),
            net,
            stream: Stream::default(),
            pictures: VecDeque::new(),
            frames: VecDeque::new(),
            questions: VecDeque::new(),
            begun: false,
            opens: false,
            waits: false,
            since: None,
            last: 0.0,
            words: TextDecoder::new(),
            reply: None,
            replies: 0,
            items: 0,
        })
    }

    /// Holds the session until the client leaves or it cannot go on.
    pub async fn run(&mut self, mut hears: mpsc::Receiver<(Event, u64)>) {
        // A client that is greeted is read at once; one its room was refused
        // is told so in the greeting's place.
        if let Err(why) = self.net.lay().await {
            let room = self.net.room;
            let why = format!("no room for this session's frames ({room} rows): {why}");
            self.wire.error(true, "no_room", &why, None).await;
            return;
        }
        let session = self.told();
        self.tell("session.created", json!({"session": session}))
            .await;
        loop {
            let nothing = self.frames.is_empty() && self.questions.is_empty();
            let came = match nothing && (self.waits || !self.begun) {
                true => hears.next().await,
                false => match hears.next().now_or_never() {
                    Some(came) => came,
                    None => {
                        if let Err(End { code, why }) = self.step().await {
                            self.close(Some(Cut::Ended)).await;
                            self.wire.error(true, code, &why, None).await;
                            return;
                        }
                        continue;
                    }
                },
            };
            let Some((event, at)) = came else {
                return;
            };
            if let Err(why) = self.asked(event.ask, at).await {
                let about = event.id.as_deref();
                (self.wire)
                    .error(false, "invalid_request", &why, about)
                    .await;
            }
        }
    }

    async fn tell(&mut self, kind: &str, event: Value) {
        self.wire.send(kind, event).await;
    }

    fn window(&self) -> f64 {
        (self.set.video.window_seconds).unwrap_or(self.watch.window_seconds)
    }

    fn told(&self) -> Value {
        let id = self.wire.id("sess", 1);
        self.set
            .told(&id, &self.model, self.net.room, self.window())
    }

    /// What the client asks, come at `at`.
    async fn asked(&mut self, ask: Ask, at: u64) -> Result<(), String> {
        match ask {
            Ask::Update(update) => {
                self.set = self.set.updated(&update, self.begun)?;
                let session = self.told();
                self.tell("session.updated", json!({"session": session}))
                    .await;
            }
            Ask::Item(item) => self.item(&item, at).await?,
            // The model answers as it is asked: this begins a stream that
            // nothing came of yet.
            Ask::Respond(with) => {
                if with.as_object().is_some_and(|with| !with.is_empty()) {
                    return Err("`response.create` answers as the session is set: state \
                                nothing in it"
                        .into());
                }
                self.begin()?;
            }
            Ask::Cancel => {
                if self.begun && !self.waits {
                    self.stream.silent(self.silence, self.opens);
                    (self.opens, self.waits) = (false, true);
                    self.close(Some(Cut::Cancelled)).await;
                }
            }
            Ask::ClearVideo => {
                self.close(Some(Cut::Cancelled)).await;
                self.stream = Stream::default();
                self.pictures.clear();
                self.frames.clear();
                self.questions.clear();
                (self.begun, self.waits) = (false, false);
                self.net.afresh();
                self.tell("input_video.cleared", json!({})).await;
            }
            Ask::Audio(_) | Ask::Clear | Ask::Commit | Ask::Truncate { .. } => {
                return Err("this model hears nothing: a question is an `input_text`".into());
            }
            Ask::Refused(why) => return Err(why),
        }
        Ok(())
    }

    /// A user's message: its frames, each with the second it was seen
    /// (`timestamp`; none: as the clock has it), and its questions.
    async fn item(&mut self, item: &Value, at: u64) -> Result<(), String> {
        if item["type"] != "message" || item["role"] != "user" {
            return Err("an item here is a user's `message`".into());
        }
        let parts = item["content"]
            .as_array()
            .ok_or("the item states no `content`")?;
        let (mut frames, mut questions) = (Vec::new(), Vec::new());
        let mut last = self.frames.back().map_or(self.last, |frame| frame.at);
        for part in parts {
            match part["type"].as_str() {
                Some("input_text") => {
                    let text = part["text"].as_str().unwrap_or_default();
                    if text.is_empty() {
                        return Err("an `input_text` holds its `text`".into());
                    }
                    questions.push(text.to_string());
                }
                Some("input_image") => {
                    let since = *self.since.get_or_insert(at);
                    let clock = at.saturating_sub(since) as f64 / 1e9;
                    let at = match &part["timestamp"] {
                        Value::Null => clock.max(last),
                        stated => stated.as_f64().ok_or("`timestamp` is a frame's second")?,
                    };
                    if at < last {
                        return Err(format!(
                            "a frame of second {at} came after one of second {last}"
                        ));
                    }
                    last = at;
                    let url = part["image_url"].as_str().unwrap_or_default();
                    let compat::image::Picture::Bytes(bytes) = compat::image::url(url)? else {
                        return Err("a frame comes in its event, as a `data:` URL".into());
                    };
                    let (_, picture) = self.vision.read(&Still::Encoded(bytes))?;
                    if picture.rows() > self.net.room / 2 {
                        return Err(format!(
                            "a frame of {} rows is more than half the {} held for them",
                            picture.rows(),
                            self.net.room
                        ));
                    }
                    frames.push(Frame { at, picture });
                }
                _ => return Err("a part is an `input_text` or an `input_image`".into()),
            }
        }
        self.items += 1;
        let id = match item["id"].as_str() {
            Some(id) => id.to_string(),
            None => self.wire.id("item", self.items),
        };
        let kinds: Vec<Value> = parts
            .iter()
            .map(|part| json!({"type": part["type"]}))
            .collect();
        let added = json!({"id": id, "object": "realtime.item", "type": "message",
            "status": "completed", "role": "user", "content": kinds});
        self.tell("conversation.item.added", json!({"item": added}))
            .await;
        self.questions.extend(questions);
        self.frames.extend(frames);
        while self.frames.len() > self.set.video.waiting
            && let Some(frame) = self.frames.pop_front()
        {
            self.tell("input_video.dropped", json!({"timestamp": frame.at}))
                .await;
        }
        Ok(())
    }

    /// Opens the stream, with the question that came before it.
    fn begin(&mut self) -> Result<(), String> {
        if self.begun {
            return Ok(());
        }
        let question = self.questions.pop_front().unwrap_or_default();
        let opening = (self.watch).opening(&self.set.instructions, &question)?;
        self.stream.say(&opening);
        (self.begun, self.opens, self.waits) = (true, true, false);
        Ok(())
    }

    /// Reads what came and says a token.
    async fn step(&mut self) -> Result<(), End> {
        let started = inferlet::monotonic_now_ns();
        match self.begun {
            false => self.begin()?,
            true => self.splice().await?,
        }
        if self.stream.rows().tokens.len() > self.net.text {
            self.cut(true).await?;
        }
        let all = !draw::from_some(&self.set.video);
        let scored = self.net.read(&self.stream, &self.pictures, all).await?;
        let text = &self.stream.rows().tokens;
        let token = draw::token(scored, text, &self.set.video, &mut self.rng);
        self.said(token).await?;
        let pace = (1e9 / self.set.video.tokens_per_second) as u64;
        let took = inferlet::monotonic_now_ns() - started;
        // (a silence is waited out by what comes next)
        if !self.waits && took < pace {
            inferlet::sleep(std::time::Duration::from_nanos(pace - took)).await;
        }
        Ok(())
    }

    /// Puts what came into the stream: each question a turn, met in silence
    /// with the newest frame. Those that waited before it, as behind a cut,
    /// stand ahead of the question, each met in silence as if it had come
    /// alone: of several at once the model says nothing.
    async fn splice(&mut self) -> Result<(), End> {
        if self.questions.is_empty() {
            return self.see(self.frames.len()).await;
        }
        self.close(Some(Cut::Asked)).await;
        while self.frames.len() > 1 {
            self.see(1).await?;
            self.stream.silent(self.silence, false);
        }
        for question in std::mem::take(&mut self.questions) {
            self.stream.say(&self.watch.asking(&question)?);
        }
        (self.opens, self.waits) = (true, false);
        if !self.frames.is_empty() {
            self.stream.silent(self.silence, true);
            self.opens = false;
        }
        self.see(1).await
    }

    /// Puts the first `most` of the frames that wait into the stream.
    async fn see(&mut self, most: usize) -> Result<(), End> {
        let met = most.min(self.frames.len());
        for Frame { at, picture } in self.frames.drain(..met).collect::<Vec<_>>() {
            let rows = picture.rows();
            if self.stream.seen() + rows > self.net.room {
                self.cut(true).await?;
            }
            let (tokens, pad) = self.watch.seeing(at)?;
            let Picture::Still(image) = &picture else {
                return Err(End::from(
                    "this model reads each frame as one still".to_string(),
                ));
            };
            let side = image.grid().h.max(image.grid().w);
            self.stream.see(Seen { at, rows, side }, &tokens, pad);
            self.pictures.push_back(picture);
            (self.last, self.waits) = (at, false);
        }
        Ok(())
    }

    /// `token` drawn: kept, and told where it is a word's.
    async fn said(&mut self, token: u32) -> Result<(), End> {
        if token == self.silence {
            self.stream.silent(token, self.opens);
            (self.opens, self.waits) = (false, true);
            self.close(None).await;
            let (room, text) = (self.net.room, self.net.text);
            let nearly = self.stream.seen() > room - room / 8
                || self.stream.rows().tokens.len() > text - text / 8;
            return if nearly {
                self.cut(false).await
            } else {
                Ok(())
            };
        }
        self.stream.say(&[token]);
        self.opens = false;
        if special_id(&token_text(token).0) == Some(token) {
            return Ok(());
        }
        let text = self.words.feed(&[token]);
        if self.reply.is_none() && !text.is_empty() {
            (self.replies, self.items) = (self.replies + 1, self.items + 1);
            self.reply = Some(Reply::open(self.wire, self.replies, self.items).await);
        }
        if let Some(reply) = &mut self.reply {
            reply.say(self.wire, &text).await;
        }
        Ok(())
    }

    async fn close(&mut self, cut: Option<Cut>) {
        let rest = self.words.finish();
        self.words.reset();
        if let Some(mut reply) = self.reply.take() {
            if !rest.is_empty() {
                reply.say(self.wire, &rest).await;
            }
            let context = self.stream.rows().tokens.len();
            reply.close(self.wire, cut, context).await;
        }
    }

    /// Reads the stream afresh from its words and its last seconds of
    /// frames, half the room at most; `needed`: it cannot go on without.
    async fn cut(&mut self, needed: bool) -> Result<(), End> {
        let started = inferlet::monotonic_now_ns();
        let mut from = self.last - self.window();
        let mut kept = self.stream.since(from);
        while kept.seen() > self.net.room / 2
            && let Some(first) = kept.frames().first().map(|place| place.seen.at)
        {
            from = first.next_up();
            kept = kept.since(from);
        }
        let freed = |before: usize, after: usize, whole: usize| before - after >= whole / 8;
        let (rows, was) = (kept.rows().tokens.len(), self.stream.rows().tokens.len());
        let (seen, before) = (kept.seen() as usize, self.stream.seen() as usize);
        if !needed
            && !freed(was, rows, self.net.text)
            && !freed(before, seen, self.net.room as usize)
        {
            return Ok(());
        }
        if rows > self.net.text - self.net.text / 8 {
            let why = format!(
                "the conversation's words alone are {rows} tokens, and the session holds {} \
                 beside its frames: raise `[engine] max_context`, state a smaller `video.room`, \
                 or clear the stream",
                self.net.text
            );
            return Err(End {
                code: "context_length_exceeded",
                why,
            });
        }
        let left = self.stream.frames().len() - kept.frames().len();
        self.pictures.drain(..left);
        self.stream = kept;
        self.net.afresh();
        self.net.catch_up(&self.stream, &self.pictures).await?;
        let first = self.stream.frames().first().map(|place| place.seen.at);
        let took = (inferlet::monotonic_now_ns() - started) / 1_000_000;
        let told = json!({"remembered_from": first, "frames": self.stream.frames().len(),
            "forgotten": left, "took_ms": took});
        self.tell("input_video.forgotten", told).await;
        Ok(())
    }
}
