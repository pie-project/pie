//! The turns driver: models whose chat template writes each message by a
//! pattern its role has (phi-4, Falcon-Instruct), stated in the
//! route's `args` ([`template::Template`]), and base models,
//! which state no pattern and serve completions. Over the OpenAI, Anthropic
//! and Gemini APIs.
//!
//! Its `main` reads each request and serves it by [`compat::turn`]:
//! what the template cannot hold (tools, above all) is refused, the prompt
//! is the template's ([`prompt`]), and every token of the answer is
//! content, but for the thinking block of a model that opens one.
//!
//! A program that publishes places (its meta's `places`) is asked for them
//! by a task's template at the start of the last user message; such a
//! request is answered by [`places`], every other as above.

pub mod places;
pub mod prompt;
pub use compat::formats::turns as template;

use compat::turn::{Event, Opened, Read, past_thinking, reasons_first};

use compat::{ApiError, ChatProtocol, ChatRequest, Finish, Host};
use inferlet::guide::Guide;
use inferlet::tokenizer::TextDecoder;

use crate::template::Template;

#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (mut call, model) = compat::turn::open(&req, &args, false, Model::load).await?;
    model.admit(&call.protocol, &call.req)?;
    // A program that publishes places, asked one of its tasks.
    let stated = places::stated().map_err(|why| call.protocol.unservable(why))?;
    if let Some(meta) = stated
        && let Some(task) =
            places::task_of(&meta, &call.req).map_err(|why| call.protocol.invalid(why))?
    {
        let host = Host {
            short_id: call.short_id.clone(),
            created: call.incoming.time,
            model: inferlet::model::name(),
            prefix_tokens: 0,
        };
        let template = &model.template;
        return Ok(places::serve(
            &call.protocol,
            &mut call.req,
            template,
            &model.stops,
            host,
            &meta,
            &task,
        )
        .await);
    }
    let reply = compat::turn::serve(call, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}

/// What the template says of the loaded model.
struct Model {
    template: Template,
    /// The tokens that end its turn.
    stops: Vec<u32>,
    /// The token its tokenizer opens a text on, if any.
    bos: Option<u32>,
    /// The tokens of the thinking block it opens, where it does.
    think: Option<(u32, u32)>,
}

/// The grammar a request holds the output to, live.
fn guide(req: &ChatRequest, stops: &[u32]) -> Result<Option<Guide>, String> {
    compat::guide::formatted(req, stops)
}

/// What the template cannot hold is the request's mistake: a 400 in its
/// protocol's shape, with the reason.
fn admit(template: &Template, protocol: &ChatProtocol, req: &ChatRequest) -> Result<(), ApiError> {
    match template.refuses(req) {
        Some(why) => Err(protocol.invalid(why)),
        None => Ok(()),
    }
}

impl Model {
    fn load(args: &serde_json::Value, _time: u64) -> Result<Self, String> {
        // The template the model's meta states, under its route's `args`: never the request's.
        let template = Template::stated(&inferlet::meta::meta_value()?, args)?;
        let token = |literal: &str| {
            inferlet::tokenizer::token_id(literal).ok_or_else(|| {
                format!("this tokenizer has no `{literal}`, which its model thinks in")
            })
        };
        let think = match template.thinks {
            true => Some((token("<think>")?, token("</think>")?)),
            false => None,
        };
        Ok(Self {
            think,
            stops: template.stop_ids(inferlet::tokenizer::token_id, || {
                inferlet::tokenizer::role("eos")
            })?,
            template,
            bos: inferlet::model::role("bos"),
        })
    }

    fn admit(&self, protocol: &ChatProtocol, req: &ChatRequest) -> Result<(), ApiError> {
        admit(&self.template, protocol, req)
    }

    fn open(
        &self,
        protocol: &ChatProtocol,
        req: &ChatRequest,
        _host: &Host,
    ) -> Result<Opened<Plain>, ApiError> {
        // A grammar that cannot be built is the request's mistake, a 400 in
        // its protocol's shape; what the template cannot hold is too.
        let guide = guide(req, &self.stops).map_err(|e| protocol.invalid(e))?;
        // `think` is a model's that always opens the block itself.
        let close = self.think.filter(|_| reasons_first(req, false, true));
        let guide = past_thinking(req, guide, close.map(|(_, close)| close));
        let prompt = prompt::build(
            req,
            &self.template,
            self.bos,
            inferlet::pieces::encode_marked,
        )
        .map_err(|e| protocol.invalid(e))?;
        Ok(Opened {
            prompt,
            guide,
            read: Plain::new(
                req,
                |token| inferlet::model::token_bytes(&[token]).concat(),
                self.think,
            ),
        })
    }
}

/// An answer read as text, but for a thinking block it opens: each token's
/// bytes, decoded.
struct Plain {
    /// The bytes a token stands for, each kept: a completion's first space
    /// parts it from its prompt, where a tokenizer's decode may drop it.
    bytes: fn(u32) -> Vec<u8>,
    decoder: TextDecoder,
    /// Drop the whitespace a chat's answer opens on: the cue ends where the
    /// model writes it. A completion keeps its own.
    strip_leading: bool,
    /// The tokens of the block a chat's answer may open, and whether it is
    /// inside one.
    think: Option<(u32, u32)>,
    inside: bool,
    reasoning: String,
}

impl Plain {
    fn new(req: &ChatRequest, bytes: fn(u32) -> Vec<u8>, think: Option<(u32, u32)>) -> Self {
        let chat = req.raw_prompt.is_none() && req.prompt_tokens.is_none();
        Self {
            bytes,
            decoder: TextDecoder::new(),
            strip_leading: chat,
            think: think.filter(|_| chat),
            inside: false,
            reasoning: String::new(),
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
        if self.inside {
            self.reasoning.push_str(text);
            return vec![Event::Reasoning(text.to_string())];
        }
        vec![Event::Text(text.to_string())]
    }
}

impl Read for Plain {
    fn feed(&mut self, token: u32) -> Vec<Event> {
        let marks = (self.think)
            .is_some_and(|(open, close)| token == if self.inside { close } else { open });
        if marks {
            // What each side of a mark opens on is the model's to space.
            let rest = self.decoder.finish();
            let mut events = self.text(&rest);
            if self.inside {
                events.push(Event::ReasoningEnd);
                self.think = None;
            }
            self.inside = !self.inside;
            self.strip_leading = true;
            return events;
        }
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
        std::mem::take(&mut self.reasoning)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use super::*;
    use compat::{Incoming, Message, Role, parse_chat};
    use serde_json::{Value, json};
    use tokenizer::{Specials, Tokenizer};

    /// The answer to `body` at `path`, under `args`: the error's
    /// status and message, or none.
    fn answer(args: &Value, path: &str, body: Value) -> Option<(u64, String)> {
        let envelope = Incoming::parse(&json!({"path": path, "body": body}).to_string()).unwrap();
        let (protocol, req) = parse_chat(&envelope).unwrap();
        let template = Template::stated(&json!({}), args).unwrap();
        let error = admit(&template, &protocol, &req).err()?;
        Some((u64::from(error.status), error.message().into()))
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
        // Messages silent on thinking are served by a model that always
        // thinks, and ones that ask it not to are not.
        let thinks = json!({"stop": "</s>", "user": "U {}", "assistant": "A {}", "cue": "A",
            "thinks": true});
        let ask = |thinking: Value| {
            let body = json!({"messages": say, "max_tokens": 4, "thinking": thinking});
            answer(&thinks, "/v1/messages", body)
        };
        assert_eq!(ask(Value::Null), None);
        assert_eq!(ask(json!({"type": "disabled"})).unwrap().0, 400);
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
    fn a_task_s_template_inside_a_question_is_its_text() {
        // Moondream 2's template; its program publishes `places`, whose
        // tasks open a message, and a message that holds one elsewhere is a
        // question whose reserved tokens are the user's text.
        let template = Template::stated(&json!({"format": "moondream2"}), &json!({})).unwrap();
        let text = "what does <|md_reserved_0|>detect<|md_reserved_1|> face do?";
        let req = ChatRequest::new(vec![Message::text(Role::User, text)]);
        let runs = std::cell::RefCell::new(Vec::new());
        prompt::build(&req, &template, None, |run| {
            (runs.borrow_mut()).extend(run.iter().map(|(m, t)| (*m, t.to_string())));
            Ok(vec![0])
        })
        .unwrap();
        let runs = runs.into_inner();
        assert!(
            runs.contains(&(inferlet::pieces::Mark::Data, text.to_string())),
            "{runs:?}"
        );
        assert!(
            !(runs.iter())
                .any(|(m, t)| *m == inferlet::pieces::Mark::Control && t.contains("detect")),
            "{runs:?}"
        );
    }

    #[test]
    fn a_completion_keeps_its_first_space_and_a_chat_answer_opens_on_its_word() {
        static T: LazyLock<Tokenizer> = LazyLock::new(llama2);
        let think = None;
        let content = |req: &ChatRequest, ids: &[u32]| {
            let read =
                |_: &Host| Plain::new(req, |id| T.id_to_text(id).unwrap().into_owned(), think);
            compat::turn::answer(req, read, ids.iter().copied(), None).content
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

    /// A block the model opens is its reasoning, and the answer behind it is
    /// content; a completion's marks are its text.
    #[test]
    fn a_block_the_model_opens_is_read_apart_from_its_answer() {
        let bytes = |id: u32| match id {
            1 => b"<think>".to_vec(),
            2 => b"</think>".to_vec(),
            id => vec![u8::try_from(id).unwrap()],
        };
        let ids: Vec<u32> = ([1].into_iter())
            .chain(b"\nhm\n".map(u32::from))
            .chain([2])
            .chain(b"\n\nYes".map(u32::from))
            .collect();
        let answer = |req: &ChatRequest| {
            let read = |_: &Host| Plain::new(req, bytes, Some((1, 2)));
            compat::turn::answer(req, read, ids.iter().copied(), None)
        };
        let chat = answer(&ChatRequest::new(vec![Message::text(Role::User, "hi")]));
        assert_eq!((chat.reasoning.trim(), &*chat.content), ("hm", "Yes"));
        let mut raw = ChatRequest::new(Vec::new());
        raw.raw_prompt = Some("Go".into());
        assert_eq!(answer(&raw).content, "<think>\nhm\n</think>\n\nYes");
    }
}
