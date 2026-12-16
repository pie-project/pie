//! The turns driver: models whose chat template writes each message by a
//! pattern its role has (phi-4, Falcon-Instruct), stated in the
//! deployment's `driver_args` ([`template::Template`]), and base models,
//! which state no pattern and serve completions. Over the OpenAI, Anthropic
//! and Gemini APIs.
//!
//! Its model is a [`Family`] to [`chat::serve`], which serves each request:
//! what the template cannot hold (tools, above all) is refused, the prompt
//! is the template's ([`prompt`]), and every token of the answer is
//! content.

pub mod prompt;
pub use chat::formats::turns as template;

use chat::serve::{Event, Family, Opened, Read};

use inferlet::grammar::Grammar;
use inferlet::guide::Guide;
use inferlet::tokenizer::TextDecoder;
use inferlet::trigger::{self, Trigger};
use inferlet_wire::{
    ChatProtocol, ChatRequest, Envelope, Finish, Host, ResponseFormat, emit_error,
};

use crate::template::Template;

#[inferlet::main]
async fn main(input: String) -> Result<String, String> {
    chat::serve::main::<Model>(input).await
}

/// What the template says of the loaded model.
struct Model {
    template: Template,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The token its tokenizer opens a text on, if any.
    bos: Option<u32>,
}

/// How many tokens [`prompt::build`] puts ahead of a completion's text.
fn prefix_tokens(req: &ChatRequest, model: &Model) -> usize {
    match (&req.raw_prompt, model.bos) {
        (Some(raw), Some(bos)) => usize::from(inferlet::model::encode(raw).first() != Some(&bos)),
        _ => 0,
    }
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, stops: &[u32]) -> Result<Option<Guide>, String> {
    let grammar = match &req.response_format {
        ResponseFormat::Text => return Ok(None),
        ResponseFormat::StructuralTag(tag) => {
            tag.validate()?;
            let structures = tag
                .structures
                .iter()
                .map(|s| trigger::Structure {
                    begin: s.begin.clone(),
                    schema: s.schema.clone(),
                    end: s.end.clone(),
                })
                .collect();
            // A grammar could end where the turn could: at a stop token
            // (the host's list named each stop twice, as its stops and its seal).
            let mut ends = stops.to_vec();
            ends.extend(stops);
            let tag = Trigger::new(structures, tag.triggers.clone(), ends);
            return Ok(Some(Guide::by(tag)));
        }
        ResponseFormat::JsonObject => Grammar::json(),
        ResponseFormat::JsonSchema(schema) => Grammar::from_json_schema(schema)
            .map_err(|e| format!("response_format schema: {e:?}"))?,
    };
    Ok(Some(Guide::whole(&grammar, stops)))
}

/// What the template cannot hold is the request's mistake: a 400 in its
/// protocol's shape, with the reason.
fn admit(template: &Template, protocol: &ChatProtocol, req: &ChatRequest) -> Result<(), String> {
    match template.refuses(req) {
        Some(why) => Err(emit_error(protocol.invalid(why))),
        None => Ok(()),
    }
}

impl Family for Model {
    type Read = Plain;

    fn load(envelope: &Envelope) -> Result<Self, String> {
        // The deployment's template: its config, never the model.
        let template = Template::of_args(&envelope.driver_args)?;
        Ok(Self {
            stops: template.stop_ids(inferlet::tokenizer::token_id)?,
            template,
            bos: inferlet::model::role("bos"),
        })
    }

    fn admit(&self, protocol: &ChatProtocol, req: &ChatRequest) -> Result<(), String> {
        admit(&self.template, protocol, req)
    }

    fn prefix_tokens(&self, req: &ChatRequest) -> usize {
        prefix_tokens(req, self)
    }

    fn stops(&self) -> &[u32] {
        &self.stops
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        _host: &Host,
    ) -> Result<Opened<Plain>, String> {
        // A grammar that cannot be built is the request's mistake, a 400 in
        // its protocol's shape; what the template cannot hold is too.
        let guide = guide(req, &self.stops).map_err(|e| emit_error(protocol.invalid(e)))?;
        let prompt = prompt::build(
            req,
            &self.template,
            self.bos,
            inferlet::pieces::encode_marked,
        )
        .map_err(|e| emit_error(protocol.invalid(e)))?;
        Ok(Opened {
            prompt,
            guide,
            read: Plain::new(req, |token| inferlet::model::token_bytes(&[token]).concat()),
        })
    }
}

/// An answer read as text alone: each token's bytes, decoded.
struct Plain {
    /// The bytes a token stands for, each kept: a completion's first space
    /// parts it from its prompt, where a tokenizer's decode may drop it.
    bytes: fn(u32) -> Vec<u8>,
    decoder: TextDecoder,
    /// Drop the whitespace a chat's answer opens on: the cue ends where the
    /// model writes it. A completion keeps its own.
    strip_leading: bool,
}

impl Plain {
    fn new(req: &ChatRequest, bytes: fn(u32) -> Vec<u8>) -> Self {
        Self {
            bytes,
            decoder: TextDecoder::new(),
            strip_leading: req.raw_prompt.is_none() && req.prompt_tokens.is_none(),
        }
    }

    /// `text` as content, the leading whitespace of a chat's answer dropped.
    fn text(&mut self, text: &str) -> Vec<Event> {
        let text = if self.strip_leading {
            text.trim_start()
        } else {
            text
        };
        if text.is_empty() {
            return Vec::new();
        }
        self.strip_leading = false;
        vec![Event::Text(text.to_string())]
    }
}

impl Read for Plain {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        let text = self.decoder.feed_bytes(&(self.bytes)(token));
        self.text(&text)
    }

    fn finish(&mut self, cut: bool, _finish: Option<Finish>) -> Vec<Event> {
        if cut {
            return Vec::new();
        }
        let rest = self.decoder.finish();
        self.text(&rest)
    }

    fn reasoning(&mut self) -> String {
        String::new()
    }
}

#[cfg(test)]
mod golden;

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use super::*;
    use inferlet_wire::{Message, Role, parse_chat};
    use serde_json::{Value, json};
    use tokenizer::{Specials, Tokenizer};

    /// The answer to `body` at `path`, under `driver_args`: the error's
    /// status and message, or none.
    fn answer(driver_args: &Value, path: &str, body: Value) -> Option<(u64, String)> {
        let envelope = Envelope::parse(&json!({"path": path, "body": body}).to_string()).unwrap();
        let (protocol, req) = parse_chat(&envelope).unwrap();
        let template = Template::of_args(driver_args).unwrap();
        let error = admit(&template, &protocol, &req).err()?;
        let error: Value = serde_json::from_str(&error).unwrap();
        let message = error["body"]["error"]["message"].as_str().unwrap();
        Some((error["status"].as_u64().unwrap(), message.into()))
    }

    #[test]
    fn what_the_template_cannot_hold_is_a_400_with_the_reason() {
        let base = json!({"stop": "</s>"});
        let chat = json!({"stop": "</s>", "user": "U {}", "assistant": "A {}", "cue": "A"});
        let say = json!([{"role": "user", "content": "hi"}]);
        for stream in [false, true] {
            for (path, body) in [
                (
                    "/v1/chat/completions",
                    json!({"messages": say, "stream": stream}),
                ),
                (
                    "/v1/messages",
                    json!({"messages": say, "max_tokens": 4, "stream": stream}),
                ),
            ] {
                let (status, why) = answer(&base, path, body.clone()).unwrap();
                assert_eq!(status, 400, "{path}");
                assert!(why.contains("no chat template"), "{path}: {why}");
                assert_eq!(answer(&chat, path, body), None, "{path}");
            }
            let tools = json!([{"type": "function", "function": {"name": "f"}}]);
            let body = json!({"messages": say, "tools": tools, "stream": stream});
            let (status, why) = answer(&chat, "/v1/chat/completions", body).unwrap();
            assert_eq!(status, 400);
            assert!(why.contains("`tools`"), "{why}");
            let body = json!({"prompt": "hi", "stream": stream});
            assert_eq!(answer(&base, "/v1/completions", body), None);
        }
    }

    /// A vocabulary in Llama 2's style, whose decode drops a text's first
    /// space: `<unk>`, the 256 bytes, then these.
    fn llama2() -> Tokenizer {
        let bytes = (0..=255u8).map(|b| format!("<0x{b:02X}>"));
        let pieces = ["\u{2581}Paris", "\u{2581}is", "\u{2581}"].map(String::from);
        let vocab: serde_json::Map<_, _> = (["<unk>".to_string()].into_iter())
            .chain(bytes)
            .chain(pieces)
            .enumerate()
            .map(|(id, piece)| (piece, json!(id)))
            .collect();
        let replace = |from: &str, to: &str| json!({"type": "Replace", "pattern": {"String": from}, "content": to});
        json!({
            "added_tokens": [{"id": 0, "content": "<unk>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": "\u{2581}"}, replace(" ", "\u{2581}")]},
            "pre_tokenizer": null,
            "decoder": {"type": "Sequence", "decoders": [replace("\u{2581}", " "),
                {"type": "ByteFallback"}, {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
            "model": {"type": "BPE", "unk_token": "<unk>", "fuse_unk": true,
                "byte_fallback": true, "vocab": vocab, "merges": []}
        })
        .to_string()
        .parse()
        .unwrap()
    }

    #[test]
    fn a_completion_keeps_its_first_space_and_a_chat_answer_opens_on_its_word() {
        static T: LazyLock<Tokenizer> = LazyLock::new(llama2);
        let content = |req: &ChatRequest, ids: &[u32]| {
            let read = |_: &Host| Plain::new(req, |id| T.id_to_text(id).unwrap().into_owned());
            chat::serve::answer(req, read, ids.iter().copied(), None).content
        };
        let byte = |b: u8| 1 + u32::from(b);
        let ids = [257, 258, 259, byte(0xC3), byte(0xA9)];
        assert_eq!(T.decode(&ids, Specials::Keep), "Paris is \u{e9}");
        let chat = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        assert_eq!(content(&chat, &ids), "Paris is \u{e9}");
        let mut raw = ChatRequest::new(Vec::new());
        raw.raw_prompt = Some("The capital of France is".into());
        assert_eq!(content(&raw, &ids), " Paris is \u{e9}");
        let mut tokens = ChatRequest::new(Vec::new());
        tokens.prompt_tokens = Some(vec![1, 2]);
        assert_eq!(content(&tokens, &ids), " Paris is \u{e9}");
    }
}
