//! The two routes a conversation goes to: a chat model's
//! (`/v1/chat/completions`, streamed) and a voice's (`/v1/audio/speech`,
//! 16-bit mono), wherever they are served.

use super::talk::{Call, Thought, Voiced};
use compat::fetch::{self, Answer};
use media::clip::{Filter, Resampler};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::rc::Rc;

/// A route as the driver's args state it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Leg {
    pub url: String,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Fields its requests carry beside the driver's own: the model's name,
    /// how it samples, a reference clip.
    #[serde(default)]
    pub body: Map<String, Value>,
    /// The rate a voice answers at.
    #[serde(default = "rate")]
    pub rate: u32,
}

fn rate() -> u32 {
    24_000
}

impl Leg {
    /// Asks with `body`'s fields and, where any, `messages`, each written
    /// out as it is sent: a long conversation's hold its audio.
    ///
    /// # Errors
    /// It did not answer, or refused: `Past` a conversation too long for it.
    async fn ask(&self, body: Value, messages: Vec<Rc<Value>>) -> Result<Answer, Refused> {
        let mut whole = self.body.clone();
        if let Value::Object(own) = body {
            whole.extend(own);
        }
        let mut head = Value::Object(whole).to_string();
        let mut tail = "";
        if !messages.is_empty() {
            head.truncate(head.len() - 1);
            head.push_str(",\"messages\":[");
            tail = "]}";
        }
        let parts = messages.into_iter().enumerate().map(|(i, message)| {
            let comma = if i > 0 { "," } else { "" };
            format!("{comma}{message}").into_bytes()
        });
        let parts = std::iter::once(head.into_bytes()).chain(parts);
        let parts = parts.chain(std::iter::once(tail.into()));
        let headers: Vec<(&str, &str)> = (self.headers.iter())
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let answer = fetch::post(&self.url, &headers, parts).await;
        // Where it is served is the log's to know, not the client's.
        let answer = answer.map_err(|why| {
            eprintln!("{why}");
            Refused::Failed("it did not answer".into())
        })?;
        if (200..300).contains(&answer.status) {
            return Ok(answer);
        }
        let status = answer.status;
        let said = answer.text(2000).await;
        eprintln!("`{}` answered {status}: {said}", self.url);
        let error = serde_json::from_str::<Value>(&said).unwrap_or(Value::Null);
        let why = match error["error"]["message"].as_str() {
            Some(why) => why.to_string(),
            None => format!("it answered {status}"),
        };
        Err(match status == 413 || past(&error["error"]) {
            true => Refused::Past(why),
            false => Refused::Failed(why),
        })
    }

    /// Has the chat model answer `messages`, able to call `tools`; `tell` is
    /// told what it brings as it comes.
    pub async fn think(&self, messages: Vec<Rc<Value>>, tools: &[Value], tell: impl Fn(Thought)) {
        let mut body = json!({"stream": true});
        if !tools.is_empty() {
            body["tools"] = tools.into();
        }
        let done = match self.ask(body, messages).await {
            Ok(answer) => read(answer, &tell).await,
            Err(why) => Err(why),
        };
        tell(match done {
            Ok(calls) => Thought::Done(calls),
            Err(Refused::Past(why)) => Thought::TooLong(why),
            Err(Refused::Failed(why)) => Thought::Failed(why),
        });
    }

    /// Has the voice say `text`, at `rate`.
    pub async fn speak(&self, text: &str, voice: Option<&str>, rate: u32, tell: impl Fn(Voiced)) {
        let mut body = json!({"input": text, "response_format": "pcm", "stream_format": "audio"});
        if let Some(voice) = voice {
            body["voice"] = voice.into();
        }
        let said = async {
            let answer = self.ask(body, Vec::new()).await;
            let mut answer = answer.map_err(Refused::why)?;
            let mut to = Resampler::new(self.rate, rate, Filter::SHARP);
            let (mut odd, mut any) = (Vec::new(), false);
            while let Some(bytes) = answer.next().await? {
                odd.extend(bytes);
                let whole = odd.len() / 2 * 2;
                let rest = odd.split_off(whole);
                let samples = odd.as_chunks::<2>().0.iter();
                let samples: Vec<f32> = samples
                    .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
                    .collect();
                odd = rest;
                let samples = to.push(&samples);
                any |= !samples.is_empty();
                tell(Voiced::Audio(samples));
            }
            let last = to.finish();
            any |= !last.is_empty();
            tell(Voiced::Audio(last));
            any.then_some(()).ok_or("it answered no audio".to_string())
        };
        tell(match said.await {
            Ok(()) => Voiced::Done,
            Err(why) => Voiced::Failed(why),
        });
    }
}

/// Why a route gives no answer.
#[derive(Debug, PartialEq)]
pub enum Refused {
    /// What it was asked is longer than it takes.
    Past(String),
    Failed(String),
}

impl Refused {
    fn why(self) -> String {
        match self {
            Refused::Past(why) | Refused::Failed(why) => why,
        }
    }
}

/// Whether `error`, as an OpenAI route states one, is of a prompt longer than
/// its model's context: by its code, or by the words of a server that states
/// none.
fn past(error: &Value) -> bool {
    let words = error["message"].as_str().unwrap_or_default();
    error["code"] == "context_length_exceeded" || words.contains("maximum context length")
}

async fn read(mut answer: Answer, tell: &impl Fn(Thought)) -> Result<Vec<Call>, Refused> {
    let mut chat = Chat::default();
    while let Some(bytes) = answer.next().await.map_err(Refused::Failed)? {
        for thought in chat.push(&bytes)? {
            tell(thought);
        }
    }
    Ok(chat.calls)
}

/// A streamed chat completion, read as its bytes come.
#[derive(Default)]
pub struct Chat {
    line: Vec<u8>,
    calls: Vec<Call>,
}

impl Chat {
    /// What `bytes` bring.
    ///
    /// # Errors
    /// The model's error, told in the stream.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<Thought>, Refused> {
        let mut thoughts = Vec::new();
        for &byte in bytes {
            if byte != b'\n' {
                self.line.push(byte);
                continue;
            }
            let line = std::mem::take(&mut self.line);
            let Some(data) = line.strip_prefix(b"data:") else {
                continue;
            };
            // `[DONE]` is no JSON.
            let Ok(event) = serde_json::from_slice::<Value>(data.trim_ascii()) else {
                continue;
            };
            if !event["error"].is_null() {
                let why = (event["error"]["message"].as_str())
                    .map_or_else(|| event["error"].to_string(), str::to_string);
                return Err(match past(&event["error"]) {
                    true => Refused::Past(why),
                    false => Refused::Failed(why),
                });
            }
            let delta = &event["choices"][0]["delta"];
            match delta["content"].as_str().filter(|text| !text.is_empty()) {
                Some(text) => thoughts.push(Thought::Text(text.into())),
                None if delta.is_object() => thoughts.push(Thought::Working),
                None => {}
            }
            for part in delta["tool_calls"].as_array().into_iter().flatten() {
                self.called(part);
            }
        }
        Ok(thoughts)
    }

    fn called(&mut self, part: &Value) {
        let at = part["index"]
            .as_u64()
            .map_or(self.calls.len(), |i| i as usize);
        let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
        while self.calls.len() <= at.min(255) {
            self.calls.push(Call {
                id: format!("call_{}", self.calls.len()),
                name: String::new(),
                arguments: String::new(),
            });
        }
        let Some(call) = self.calls.get_mut(at) else {
            return;
        };
        if let Some(id) = part["id"].as_str().filter(|id| !id.is_empty()) {
            call.id = id.into();
        }
        call.name.push_str(&text(&part["function"]["name"]));
        call.arguments
            .push_str(&text(&part["function"]["arguments"]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_streamed_chat_is_read_however_its_bytes_are_cut() {
        let events = [
            json!({"choices": [{"delta": {"reasoning_content": "Hm."}}]}),
            json!({"choices": [{"delta": {"content": "Hé "}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function":
                {"name": "look", "arguments": ""}}]}}]}),
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function":
                {"arguments": "{\"a\":1}"}}]}}]}),
        ];
        let events = events.map(|e| format!("data: {e}\r\n\r\n")).concat() + "data: [DONE]\n\n";
        for cut in [1, 7, 1000] {
            let mut chat = Chat::default();
            let read = events.as_bytes().chunks(cut);
            let read: Vec<Thought> = read.flat_map(|b| chat.push(b).unwrap()).collect();
            let text = Thought::Text("Hé ".into());
            let working = Thought::Working;
            assert_eq!(read, [working.clone(), text, working.clone(), working]);
            let (id, name) = ("c".into(), "look".into());
            let arguments = "{\"a\":1}".into();
            let call = Call {
                id,
                name,
                arguments,
            };
            assert_eq!(chat.calls, [call]);
        }
        let error = b"data: {\"error\": {\"message\": \"full\"}}\n";
        let failed = Refused::Failed("full".into());
        assert_eq!(Chat::default().push(error), Err(failed));
        let error = json!({"error": {"message": "m", "code": "context_length_exceeded"}});
        let error = format!("data: {error}\n");
        let past = Refused::Past("m".into());
        assert_eq!(Chat::default().push(error.as_bytes()), Err(past));
    }
}
