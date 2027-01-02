//! The sampled tokens classified by the message they are in, by the
//! recipient its header names: `self` is reasoning, `user` and `commentary`
//! are content, and a message to anyone else, where the request has tools,
//! holds calls. A header is never text. Spark may leave a message with no
//! mark, writing the next one's `to=NAME<|message|>` right after its text.

pub use inferlet::demux::Event;
use inferlet::tokenizer::TextDecoder;

use crate::formats::muse::calls;

/// The tokens that frame messages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    pub start: u32,
    pub message: u32,
    /// A message ends and the turn goes on.
    pub eom: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Kind {
    Reasoning,
    Content,
    /// A message to a tool, its text so far.
    Call(String),
    /// A message to the developer, which no one is shown.
    Dropped,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Place {
    Header(Vec<u8>),
    Message(Kind),
}

pub struct Demux {
    bytes: fn(u32) -> Vec<u8>,
    marks: Marks,
    /// The request's tools that can be called.
    tools: Vec<String>,
    /// The decoder of the message's text.
    text: TextDecoder,
    /// `None` is a raw prompt's continuation: every token is content.
    place: Option<Place>,
    /// The end of the message's text that may be the next one's header.
    held: String,
    /// Spark's routes: a message that names no one is reasoning, and one to
    /// the `developer` is dropped.
    spark: bool,
    pub reasoning_text: String,
}

/// Where the end of `text` begins that a `<|message|>` after it would make a
/// header: `to=NAME`, or what may grow into one.
fn header_at(text: &str) -> Option<usize> {
    let said = text.trim_end();
    let named = |c: char| c.is_ascii_alphanumeric() || "_.-".contains(c);
    if let Some(at) = said.rfind("to=") {
        return said[at + 3..].chars().all(named).then_some(at);
    }
    (["to", "t"].iter())
        .find(|start| text.ends_with(**start))
        .map(|start| text.len() - start.len())
}

impl Demux {
    /// The answer begins inside a header: the cue wrote `<|start|>assistant`.
    /// `bytes` are a token's.
    pub fn new(bytes: fn(u32) -> Vec<u8>, marks: Marks, tools: Vec<String>, raw: bool) -> Self {
        Self {
            bytes,
            marks,
            tools,
            text: TextDecoder::new(),
            place: (!raw).then(|| Place::Header(Vec::new())),
            held: String::new(),
            spark: false,
            reasoning_text: String::new(),
        }
    }

    /// It reads Spark's messages where `spark`.
    #[must_use]
    pub fn spark(mut self, spark: bool) -> Self {
        self.spark = spark;
        self
    }

    /// Classify one token. A stop token that ends the turn is not fed.
    pub fn feed(&mut self, token: u32) -> Vec<Event> {
        let marks = self.marks;
        let mut events = Vec::new();
        let headed = self.headed();
        match &mut self.place {
            Some(Place::Header(header)) if token == marks.message => {
                let header = std::mem::take(header);
                let kind = self.kind(&String::from_utf8_lossy(&header));
                self.place = Some(Place::Message(kind));
            }
            Some(Place::Header(header)) if token != marks.start && token != marks.eom => {
                header.extend((self.bytes)(token));
            }
            Some(_) if token == marks.start || token == marks.eom => {
                self.close(&mut events);
                // After a message's end, text with no header of its own is
                // content.
                self.place = Some(if token == marks.start {
                    Place::Header(Vec::new())
                } else {
                    Place::Message(Kind::Content)
                });
            }
            Some(Place::Message(_)) if token == marks.message && headed => {
                let header = std::mem::take(&mut self.held);
                self.close(&mut events);
                self.place = Some(Place::Message(self.kind(&header)));
            }
            _ => {
                let text = self.text.feed_bytes(&(self.bytes)(token));
                self.write(text, &mut events);
            }
        }
        events
    }

    /// The generation ended, and its turn with it where `stopped` (a stop
    /// token): a call the turn ended on is made, one cut short is not.
    pub fn finish(&mut self, stopped: bool) -> Vec<Event> {
        let mut events = Vec::new();
        match &self.place {
            // An answer with no header at all is still an answer.
            Some(Place::Header(header)) => {
                let text = String::from_utf8_lossy(header);
                if !text.is_empty() && !text.contains("to=") {
                    events.push(Event::Text(text.into_owned()));
                }
            }
            Some(Place::Message(Kind::Call(_))) if !stopped => {}
            _ => self.close(&mut events),
        }
        events
    }

    /// Whether the text held back is a header whole.
    fn headed(&self) -> bool {
        self.spark && self.held.trim_end().len() > 3 && self.held.starts_with("to=")
    }

    /// What a message is, by its header (`assistant to=user`).
    fn kind(&self, header: &str) -> Kind {
        let to = header.split_once("to=").map(|(_, to)| {
            let ends = |c: char| c.is_whitespace() || c == '<';
            to.split(ends).next().unwrap_or_default()
        });
        match to {
            Some("self") => Kind::Reasoning,
            None | Some("") if self.spark => Kind::Reasoning,
            Some("developer") if self.spark => Kind::Dropped,
            Some(to) if !self.tools.is_empty() && !matches!(to, "" | "user" | "commentary") => {
                Kind::Call(String::new())
            }
            _ => Kind::Content,
        }
    }

    fn write(&mut self, text: String, events: &mut Vec<Event>) {
        let mut text = std::mem::take(&mut self.held) + &text;
        if self.place.is_some()
            && let Some(at) = header_at(&text)
        {
            self.held = text.split_off(at);
        }
        self.say(text, events);
    }

    fn say(&mut self, text: String, events: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        match &mut self.place {
            Some(Place::Message(Kind::Dropped)) => {}
            Some(Place::Message(Kind::Call(written))) => written.push_str(&text),
            Some(Place::Message(Kind::Reasoning)) => {
                self.reasoning_text.push_str(&text);
                events.push(Event::Reasoning(text));
            }
            _ => events.push(Event::Text(text)),
        }
    }

    /// The message ended: a message to a tool makes the calls it spells, and
    /// one that spells none is content.
    fn close(&mut self, events: &mut Vec<Event>) {
        let rest = std::mem::take(&mut self.held) + &self.text.finish();
        self.say(rest, events);
        match &self.place {
            Some(Place::Message(Kind::Reasoning)) => events.push(Event::ReasoningEnd),
            Some(Place::Message(Kind::Call(written))) => match calls(written, &self.tools) {
                Some(calls) => events.extend(
                    calls
                        .into_iter()
                        .map(|(name, arguments)| Event::ToolCall { name, arguments }),
                ),
                None if !written.is_empty() => events.push(Event::Text(written.clone())),
                None => {}
            },
            _ => {}
        }
    }
}

impl crate::turn::Unnamed for Demux {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        Demux::feed(self, token)
    }

    fn finish(&mut self, stopped: bool) -> Vec<Event> {
        Demux::finish(self, stopped)
    }

    fn reasoning(&mut self) -> String {
        std::mem::take(&mut self.reasoning_text)
    }
}
