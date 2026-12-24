//! OpenAI's realtime events over the session's socket: what a client sends
//! ([`Event`]), and what it is told ([`Wire`]).

use compat::image::{base64, to_base64};
use inferlet::serve::{BodyStream, Message};
use serde_json::{Value, json};

/// What a client asks, as this driver reads it.
#[derive(Clone, Debug, PartialEq)]
pub enum Ask {
    /// `session.update`, its `session`.
    Update(Value),
    /// `input_audio_buffer.append`: samples, 16-bit mono, as `[-1, 1)`.
    Audio(Vec<f32>),
    /// `input_audio_buffer.clear`.
    Clear,
    /// `response.create`, its `response`.
    Respond(Value),
    /// `conversation.item.create`, its `item`.
    Item(Value),
    /// `response.cancel`.
    Cancel,
    /// `conversation.item.truncate`: of `item`, `ms` were heard.
    Truncate { item: String, ms: u64 },
    /// `input_audio_buffer.commit`.
    Commit,
    /// An event this driver does not serve, or not one it can read.
    Refused(String),
}

/// An event a client sent, and the id it gave it.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub id: Option<String>,
    pub ask: Ask,
}

impl Event {
    /// The event `message` holds.
    #[must_use]
    pub fn read(message: &Message) -> Event {
        let bytes = match message {
            Message::Text(text) => text.as_bytes(),
            Message::Binary(bytes) => bytes,
        };
        let mut event: Value = match serde_json::from_slice(bytes) {
            Ok(event) => event,
            Err(why) => {
                let ask = Ask::Refused(format!("the event is not JSON: {why}"));
                return Event { id: None, ask };
            }
        };
        let id = event["event_id"].as_str().map(str::to_string);
        let kind = event["type"].as_str().unwrap_or_default().to_string();
        let ask = match kind.as_str() {
            "session.update" => Ask::Update(event["session"].take()),
            "input_audio_buffer.append" => match pcm16(event["audio"].as_str()) {
                Ok(samples) => Ask::Audio(samples),
                Err(why) => Ask::Refused(why),
            },
            "input_audio_buffer.clear" => Ask::Clear,
            "response.create" => Ask::Respond(event["response"].take()),
            "" => Ask::Refused("the event states no `type`".into()),
            "input_audio_buffer.commit" => Ask::Commit,
            "conversation.item.create" => Ask::Item(event["item"].take()),
            "response.cancel" => Ask::Cancel,
            "conversation.item.truncate" => Ask::Truncate {
                item: event["item_id"].as_str().unwrap_or_default().into(),
                ms: event["audio_end_ms"].as_u64().unwrap_or(0),
            },
            _ => Ask::Refused(format!("`{kind}` is not served by this model")),
        };
        Event { id, ask }
    }
}

/// Base64 16-bit little-endian samples.
fn pcm16(audio: Option<&str>) -> Result<Vec<f32>, String> {
    let bytes = base64(audio.ok_or("the event states no `audio`")?)?;
    let (samples, rest) = bytes.as_chunks::<2>();
    if !rest.is_empty() {
        return Err(format!(
            "`audio` is {} bytes, not whole 16-bit samples",
            bytes.len()
        ));
    }
    let sample = |b: &[u8; 2]| f32::from(i16::from_le_bytes(*b)) / 32768.0;
    Ok(samples.iter().map(sample).collect())
}

/// `samples` as base64 16-bit little-endian.
#[must_use]
pub fn to_pcm16(samples: &[f32]) -> String {
    let sample = |x: &f32| ((x * 32767.0).round() as i16).to_le_bytes();
    to_base64(&samples.iter().flat_map(sample).collect::<Vec<u8>>())
}

/// The events of one session, numbered as they go out.
pub struct Wire {
    out: BodyStream,
    /// What this session's ids are told apart by.
    session: String,
    sent: u64,
}

impl Wire {
    #[must_use]
    pub fn new(out: BodyStream) -> Wire {
        let id = inferlet::runtime::instance_id();
        let session = id.chars().filter(char::is_ascii_alphanumeric).collect();
        Wire {
            out,
            session,
            sent: 0,
        }
    }

    /// What this session's ids are told apart by.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.session
    }

    /// The id of this session's `n`th `kind`.
    #[must_use]
    pub fn id(&self, kind: &str, n: u64) -> String {
        format!("{kind}_{}{n}", self.session)
    }

    /// Sends `event`, of `kind`, waiting for room as one task.
    pub async fn send(&mut self, kind: &str, mut event: Value) {
        self.sent += 1;
        event["type"] = kind.into();
        event["event_id"] = self.id("event", self.sent).into();
        self.out.ready().await;
        self.out.write(&Message::Text(event.to_string()));
    }

    /// Tells the client it asked for something it does not get, or (`ours`)
    /// that the session failed.
    pub async fn error(&mut self, ours: bool, code: &str, why: &str, about: Option<&str>) {
        let kind = match ours {
            true => "server_error",
            false => "invalid_request_error",
        };
        let error =
            json!({"type": kind, "code": code, "message": why, "param": null, "event_id": about});
        self.send("error", json!({"error": error})).await;
    }

    #[must_use]
    pub fn finish(self) -> inferlet::Response {
        BodyStream::finish(self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_go_and_come_as_sixteen_bits() {
        let sent = to_pcm16(&[0.0, 1.0, -1.0]);
        assert_eq!(sent, "AAD/fwGA");
        let event = json!({"type": "input_audio_buffer.append", "event_id": "e", "audio": sent});
        let read = Event::read(&Message::Text(event.to_string()));
        assert_eq!(read.id.as_deref(), Some("e"));
        let top = 32767.0 / 32768.0;
        assert_eq!(read.ask, Ask::Audio(vec![0.0, top, -top]));
        assert!(pcm16(Some("AAAA")).unwrap_err().contains("3 bytes"));
    }
}
