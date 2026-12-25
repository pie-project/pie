//! What the model says, told as OpenAI's responses. A model that listens
//! while it speaks says a frame at a time, most of them silence, and takes
//! no turns: a response here opens with the first frame that has text and
//! closes once `quiet` frames in a row have none and make no sound
//! ([`Span`]). The silence between two is not sent.

use crate::wire::{Wire, to_pcm16};
use serde_json::{Value, json};

/// Whether a response is open, by the frames said.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Silent frames in a row that close one.
    pub quiet: usize,
    /// Silent frames in a row so far; none while no response is open.
    silent: Option<usize>,
}

/// What a frame is to the response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Between responses.
    None,
    First,
    Next,
    /// The silent frame that closes it.
    Last,
}

impl Span {
    #[must_use]
    pub fn new(quiet: usize) -> Span {
        Span {
            quiet: quiet.max(1),
            silent: None,
        }
    }

    pub fn frame(&mut self, text: bool, sound: bool) -> Part {
        match self.silent {
            None if !text => Part::None,
            None => {
                self.silent = Some(0);
                Part::First
            }
            Some(_) if text || sound => {
                self.silent = Some(0);
                Part::Next
            }
            Some(silent) if silent + 1 >= self.quiet => {
                self.silent = None;
                Part::Last
            }
            Some(silent) => {
                self.silent = Some(silent + 1);
                Part::Next
            }
        }
    }
}

/// The response being said.
pub struct Reply {
    n: u64,
    rate: u32,
    voice: Option<String>,
    said: String,
    /// Whether it was silent since the last text: a space before the next.
    paused: bool,
    frames: usize,
}

impl Reply {
    /// Opens the session's `n`th response.
    pub async fn open(wire: &mut Wire, n: u64, rate: u32, voice: Option<String>) -> Reply {
        let reply = Reply {
            n,
            rate,
            voice,
            said: String::new(),
            paused: false,
            frames: 0,
        };
        let response = reply.response(wire, "in_progress", 0);
        wire.send("response.created", json!({"response": response}))
            .await;
        let item = reply.item(wire, "in_progress");
        let added =
            json!({"response_id": wire.id("resp", n), "output_index": 0, "item": item.clone()});
        wire.send("response.output_item.added", added).await;
        let last = (n > 1).then(|| wire.id("item", n - 1));
        let added = json!({"previous_item_id": last, "item": item});
        wire.send("conversation.item.added", added).await;
        let part = json!({"part": {"type": "audio", "transcript": ""}});
        reply.tell(wire, "response.content_part.added", part).await;
        reply
    }

    /// A frame of it: its audio, and the text that came with it.
    pub async fn frame(&mut self, wire: &mut Wire, audio: &[f32], text: &str) {
        self.frames += 1;
        if text.trim().is_empty() {
            self.paused |= !text.is_empty();
        } else {
            let paused = std::mem::take(&mut self.paused);
            let text = match (self.said.is_empty(), paused) {
                (true, _) => text.trim_start().to_string(),
                (false, true) => format!(" {}", text.trim_start()),
                (false, false) => text.to_string(),
            };
            self.said.push_str(&text);
            let delta = json!({"delta": text});
            self.tell(wire, "response.output_audio_transcript.delta", delta)
                .await;
        }
        let delta = json!({"delta": to_pcm16(audio)});
        self.tell(wire, "response.output_audio.delta", delta).await;
    }

    /// Closes it: whole, or (`cut`) ended with the session. `context`: the
    /// rows of the conversation it was said after.
    pub async fn close(self, wire: &mut Wire, cut: bool, context: usize) {
        let status = if cut { "incomplete" } else { "completed" };
        self.tell(wire, "response.output_audio.done", json!({}))
            .await;
        let transcript = json!({"transcript": self.said});
        self.tell(wire, "response.output_audio_transcript.done", transcript)
            .await;
        let part = json!({"part": {"type": "audio", "transcript": self.said}});
        self.tell(wire, "response.content_part.done", part).await;
        let item = self.item(wire, status);
        let done = json!({"response_id": wire.id("resp", self.n), "output_index": 0, "item": item.clone()});
        wire.send("response.output_item.done", done).await;
        let last = (self.n > 1).then(|| wire.id("item", self.n - 1));
        let done = json!({"previous_item_id": last, "item": item});
        wire.send("conversation.item.done", done).await;
        let response = self.response(wire, status, context);
        wire.send("response.done", json!({"response": response}))
            .await;
    }

    /// An event of its one content part.
    async fn tell(&self, wire: &mut Wire, kind: &str, mut event: Value) {
        event["response_id"] = wire.id("resp", self.n).into();
        event["item_id"] = wire.id("item", self.n).into();
        event["output_index"] = 0.into();
        event["content_index"] = 0.into();
        wire.send(kind, event).await;
    }

    fn item(&self, wire: &Wire, status: &str) -> Value {
        let content = match status {
            "in_progress" => json!([]),
            _ => json!([{"type": "output_audio", "transcript": self.said}]),
        };
        json!({
            "id": wire.id("item", self.n),
            "object": "realtime.item",
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": content,
        })
    }

    fn response(&self, wire: &Wire, status: &str, context: usize) -> Value {
        let done = status != "in_progress";
        let output = match done {
            true => json!([self.item(wire, status)]),
            false => json!([]),
        };
        // A frame is a row of the model's, its text and its audio in one.
        let usage = done.then(|| {
            json!({
                "total_tokens": context + self.frames,
                "input_tokens": context,
                "output_tokens": self.frames,
            })
        });
        let format = json!({"type": "audio/pcm", "rate": self.rate});
        json!({
            "object": "realtime.response",
            "id": wire.id("resp", self.n),
            "conversation_id": wire.id("conv", 1),
            "status": status,
            "status_details": null,
            "output": output,
            "output_modalities": ["audio"],
            "max_output_tokens": "inf",
            "audio": {"output": {"format": format, "voice": self.voice}},
            "usage": usage,
            "metadata": null,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pause within speech keeps the response open, sound alone does too,
    /// and neither opens one.
    #[test]
    fn a_response_spans_the_pauses_of_speech() {
        let mut span = Span::new(2);
        let frames = [
            (false, true, Part::None),
            (true, false, Part::First),
            (false, false, Part::Next),
            (false, true, Part::Next),
            (false, false, Part::Next),
            (false, false, Part::Last),
            (false, false, Part::None),
            (true, true, Part::First),
        ];
        for (i, (text, sound, part)) in frames.into_iter().enumerate() {
            assert_eq!(span.frame(text, sound), part, "frame {i}");
        }
    }
}
