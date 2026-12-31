//! A request rendered to tokens: the opening system turn (the system
//! message and the tools), the conversation, then the generation cue. A
//! user turn's pictures stand where the client put them among its texts, each
//! as the span its family spells.

use crate::request::Still;
use crate::{ChatRequest, Effort, Message, Part, Role, Thinking};
use inferlet::media;
use inferlet::pieces::{Mark, Pieces, Span};

use crate::hear::{Clip, Ear};

use super::{Template, ToolSyntax};

pub struct Prompt<P = media::Picture> {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<P>,
    /// Where each picture's run starts in `tokens`.
    pub at: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
    /// Each clip, where the first of its rows sits in `tokens`.
    pub clips: Vec<(u32, Clip)>,
    /// It ends inside a thinking block the cue opened.
    pub thinking: bool,
    /// How many tokens stand ahead of a completion's text.
    pub prefix: usize,
}

/// Whether `req` is answered with thinking, by its template's default where
/// it says neither. Whether its prompt ends inside the block is
/// [`Prompt::thinking`].
pub fn thinks(req: &ChatRequest, t: &Template) -> bool {
    match req.thinking {
        Thinking::ModelDefault => t.variant.think_default,
        Thinking::Enabled => true,
        // Refused by name where asked for ([`build`]).
        Thinking::Disabled => t.variant.always_thinks,
    }
}

/// The reasoning effort the system turn states, `xhigh` where the request
/// states none: none for a request the model answers without thinking.
fn effort(req: &ChatRequest, t: &Template) -> Option<Effort> {
    thinks(req, t).then(|| req.effort.unwrap_or(Effort::Xhigh))
}

/// The prompt, each picture read as the variant's vision reads it and each
/// clip as the model's meta states it hears one: a model that reads or hears
/// none refuses one.
pub fn build(req: &ChatRequest, t: &Template) -> Result<Prompt, String> {
    let vision = t.variant.vision.as_ref();
    let sounds = req.messages.iter().any(|m| !m.clips.is_empty());
    let ear = if sounds { Ear::of_model()? } else { None };
    write(
        req,
        t,
        |bytes| {
            let (span, image) = vision
                .ok_or("this model reads no pictures")?
                .picture(bytes)?;
            Ok((span, image.into()))
        },
        |bytes| {
            ear.as_ref()
                .ok_or("this model hears no audio")?
                .listen(bytes)
        },
    )
}

/// The prompt, each picture read by `see`: its span and its handle.
pub fn build_with<P>(
    req: &ChatRequest,
    t: &Template,
    see: impl Fn(&Still) -> Result<(Span, P), String>,
) -> Result<Prompt<P>, String> {
    write(req, t, see, |_| Err("no clip is heard here".into()))
}

/// What a span of the prompt holds.
enum Held<P> {
    Picture(P),
    Clip(Clip),
}

fn write<P>(
    req: &ChatRequest,
    t: &Template,
    see: impl Fn(&Still) -> Result<(Span, P), String>,
    listen: impl Fn(&[u8]) -> Result<(Span, Clip), String>,
) -> Result<Prompt<P>, String> {
    let mut p = Pieces::new();
    let mut held = Vec::new();
    let mut thinking = false;
    let mut prefix = 0;
    if let Some(ids) = &req.prompt_tokens {
        p.tokens(ids.clone()).close();
    } else if let Some(raw) = &req.raw_prompt {
        let (tokens, ahead) = t.raw(raw)?;
        p.tokens(tokens).close();
        prefix = ahead;
    } else {
        let messages = &req.messages;
        if t.variant.tools == ToolSyntax::HermesXml
            && messages.iter().skip(1).any(|m| m.role == Role::System)
        {
            return Err("this model takes a system message only as the first".into());
        }
        if t.variant.tools == ToolSyntax::None
            && (!req.tools.is_empty()
                || messages
                    .iter()
                    .any(|m| m.role == Role::Tool || !m.tool_calls.is_empty()))
        {
            return Err("this model's template writes no tools, calls or results".into());
        }
        if t.variant.always_thinks && req.asks_not_to_think() {
            return Err("Disabling thinking is not supported.".into());
        }
        // The template opens on one system turn: the first system message
        // and the tools (described even under `tool_choice: none`, because
        // the conversation may replay calls to them).
        let lead = messages
            .iter()
            .take_while(|m| m.role == Role::System)
            .count();
        let system = messages.first().filter(|_| lead > 0);
        let system = system.map(|m| m.content.as_str());
        t.open(&mut p, system, &req.tools, effort(req, t));
        let later = if t.variant.later_systems { lead } else { 1 };
        for m in messages.iter().take(later).skip(1) {
            t.system(&mut p, &m.content);
        }

        // Turns after the last user query are the current tool loop, which
        // the template replays with their reasoning.
        let last_query = messages.iter().rposition(|m| m.role == Role::User);
        let mut at = lead;
        while at < messages.len() {
            let m = &messages[at];
            match m.role {
                Role::System if !t.variant.later_systems => {}
                Role::System => t.system(&mut p, &m.content),
                Role::User => {
                    p.control("<|im_start|>user\n");
                    for run in runs(m, t.variant.trims) {
                        match run {
                            Run::Text(said) => {
                                p.data(&said);
                            }
                            Run::Said(mark, said) => {
                                p.push(mark, said);
                            }
                            Run::Picture(bytes) => {
                                let (span, image) = see(bytes)?;
                                p.span(span);
                                held.push(Held::Picture(image));
                            }
                            Run::Clip(bytes) => {
                                let (span, clip) = listen(bytes)?;
                                p.span(span);
                                held.push(Held::Clip(clip));
                            }
                        }
                    }
                    p.control("<|im_end|>\n").close();
                }
                Role::Assistant => {
                    let current = last_query.is_some_and(|q| at > q);
                    let last = at + 1 == messages.len();
                    t.assistant(&mut p, m, current, last, req.preserve_thinking);
                }
                Role::Tool => {
                    // The template writes consecutive results in one turn.
                    let run: Vec<&str> = messages[at..]
                        .iter()
                        .take_while(|m| m.role == Role::Tool)
                        .map(|m| m.content.as_str())
                        .collect();
                    at += run.len() - 1;
                    t.answers(&mut p, &run);
                }
            }
            at += 1;
        }
        t.cue(&mut p, thinks(req, t));
        thinking = t.cue_opens(thinks(req, t));
    }
    let encoded = crate::prompt::nonempty(t.encode(&p)?, || t.bos)?;
    let (mut images, mut at, mut clips) = (Vec::new(), Vec::new(), Vec::new());
    for (held, start) in held.into_iter().zip(encoded.media) {
        match held {
            Held::Picture(image) => {
                images.push(image);
                at.push(start);
            }
            Held::Clip(clip) => clips.push((start, clip)),
        }
    }
    Ok(Prompt {
        tokens: encoded.tokens,
        images,
        at,
        clips,
        ends: encoded.ends,
        thinking,
        prefix,
    })
}

/// What a user turn holds, in order: a picture's or a clip's bytes, the
/// text between two of them, joined as the template joins it, or what the
/// release writes about a video's frames.
enum Run<'a> {
    Text(String),
    Said(Mark, &'a str),
    Picture(&'a Still),
    Clip(&'a [u8]),
}

/// The runs of `m`, without the outer spaces of the whole where the template
/// trims a message: those beside a picture or a clip stay.
fn runs(m: &Message, trims: bool) -> Vec<Run<'_>> {
    let mut runs: Vec<Run> = Vec::new();
    for part in &m.parts {
        match (part, runs.last_mut()) {
            (Part::Text(text), Some(Run::Text(run))) => run.push_str(text),
            (Part::Text(text), _) => runs.push(Run::Text(text.clone())),
            (Part::Image(i), _) => runs.push(Run::Picture(&m.images[*i])),
            (Part::Said(mark, text), _) => runs.push(Run::Said(*mark, text)),
            (Part::Video(_), _) => {}
            (Part::Audio(i), _) => runs.push(Run::Clip(&m.clips[*i])),
        }
    }
    if trims {
        if let Some(Run::Text(first)) = runs.first_mut() {
            *first = first.trim_start().to_string();
        }
        if let Some(Run::Text(last)) = runs.last_mut() {
            last.truncate(last.trim_end().len());
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::super::tests::encode;
    use super::super::{Specials, Variant};
    use super::*;

    #[test]
    fn a_raw_prompt_ends_inside_no_thinking_block() {
        let t = Template::new(
            encode,
            Specials {
                im_start: 1000,
                im_end: 1001,
                endoftext: 1002,
                think: Some((1003, 1004)),
            },
            Variant::stated(
                &serde_json::json!({"format": "qwen35"}),
                &serde_json::json!({}),
            )
            .unwrap(),
        )
        .unwrap();
        let asked = || ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        let thinking = |req: &ChatRequest| build(req, &t).unwrap().thinking;
        assert!(thinking(&asked()), "the cue opens the block");
        let mut raw = asked();
        raw.raw_prompt = Some("1 + 1 =".into());
        assert!(!thinking(&raw), "no cue follows a raw prompt");
        let mut tokens = asked();
        tokens.prompt_tokens = Some(vec![1, 2]);
        assert!(!thinking(&tokens), "nor a prompt of tokens");
    }

    /// The template of `format`, over the bytes of a text.
    fn of(format: &str) -> Template {
        let model = serde_json::json!({ "format": format });
        let specials = Specials {
            im_start: 1000,
            im_end: 1001,
            endoftext: 1002,
            think: Some((1003, 1004)),
        };
        let variant = Variant::stated(&model, &serde_json::json!({})).unwrap();
        Template::new(encode, specials, variant).unwrap()
    }

    #[test]
    fn a_request_that_says_neither_thinks_by_the_template_s_default() {
        for (format, default) in [("qwen35", true), ("qwen35_small", false)] {
            let t = of(format);
            for (asked, thinks) in [
                (Thinking::ModelDefault, default),
                (Thinking::Enabled, true),
                (Thinking::Disabled, false),
            ] {
                let mut req = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
                req.thinking = asked;
                assert_eq!(build(&req, &t).unwrap().thinking, thinks, "{format}");
            }
        }
    }

    /// QwQ's template drops every past turn's reasoning, the current tool
    /// loop's too, where Qwen 3's Thinkings replay that one; and its tools
    /// open on an empty system text's blank line.
    #[test]
    fn a_template_that_replays_no_loop_drops_its_reasoning() {
        let mut call = Message::text(Role::Assistant, "Look.");
        call.reasoning = Some("hm".into());
        let mut req = ChatRequest::new(vec![Message::text(Role::User, "hi"), call]);
        let written = |format, req: &ChatRequest| build(req, &of(format)).unwrap().tokens;
        let blocks = |tokens: &[u32]| tokens.iter().filter(|t| **t == 1003).count();
        assert_eq!(blocks(&written("qwen3_thinking", &req)), 2);
        assert_eq!(blocks(&written("qwq", &req)), 1);
        req.messages.truncate(1);
        assert_eq!(written("qwq", &req), written("qwen3_thinking", &req));
        req.tools = vec!["{}".into()];
        let [ours, plain] = ["qwq", "qwen3_thinking"].map(|format| written(format, &req));
        assert_eq!(ours.len(), plain.len() + 2);
    }

    /// A release may write a clip's times between tokens of its own; the
    /// same words typed by the user stay words.
    #[test]
    fn what_a_release_says_of_a_video_holds_its_tokens() {
        let starts = |part| {
            let mut m = Message::text(Role::User, "hi");
            m.parts = vec![part, Part::Text(" hi".into())];
            let tokens = build(&ChatRequest::new(vec![m]), &of("qwen3_vl")).unwrap();
            tokens.tokens.iter().filter(|t| **t == 1000).count()
        };
        let marker = "<|im_start|>".to_string();
        let typed = starts(Part::Text(marker.clone()));
        assert_eq!(starts(Part::Said(Mark::Control, marker)), typed + 1);
    }

    #[test]
    fn a_template_that_always_thinks_refuses_a_request_not_to() {
        let t = of("qwen38_max");
        let mut req = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        assert!(build(&req, &t).is_ok());
        req.thinking = Thinking::Disabled;
        assert!(build(&req, &t).is_err());
    }

    /// Messages that say nothing of thinking are answered without by a model
    /// that can, and by one that always thinks as it always does.
    #[test]
    fn a_messages_request_silent_on_thinking_has_it_only_where_the_model_always_thinks() {
        let written = |format: &str, thinking: serde_json::Value| {
            let body = serde_json::json!({"model": "m", "max_tokens": 8, "thinking": thinking,
                "messages": [{"role": "user", "content": "hi"}]});
            let body = serde_json::json!({ "body": body }).to_string();
            let body = crate::Incoming::parse(&body).unwrap();
            let req = crate::parse_chat_as(&crate::ChatProtocol::Anthropic, &body).unwrap();
            build(&req, &of(format)).map(|prompt| prompt.thinking)
        };
        let (silent, off) = (
            serde_json::Value::Null,
            serde_json::json!({"type": "disabled"}),
        );
        assert_eq!(written("qwen35", silent.clone()), Ok(false));
        assert_eq!(written("qwen35", off.clone()), Ok(false));
        assert_eq!(written("qwen38_max", silent), Ok(true));
        assert!(written("qwen38_max", off).is_err());
    }

    /// Qwen 3.5's template but for `args`, over the bytes of a text.
    fn stated(args: serde_json::Value) -> Template {
        let model = serde_json::json!({"format": "qwen35"});
        Template::new(
            encode,
            Specials {
                im_start: 1000,
                im_end: 1001,
                endoftext: 1002,
                think: None,
            },
            Variant::stated(&model, &args).unwrap(),
        )
        .unwrap()
    }

    /// What `tokens` spell, over [`stated`]'s bytes.
    fn spelled(tokens: &[u32]) -> String {
        tokens
            .iter()
            .map(|&t| match t {
                1000 => "<|im_start|>".into(),
                1001 => "<|im_end|>".into(),
                9000.. => format!("[{}]", t - 9000),
                t => char::from(t as u8).to_string(),
            })
            .collect()
    }

    #[test]
    fn a_picture_stands_where_the_client_put_it() {
        let t = stated(serde_json::json!({"thinks": false, "trims": false}));
        let mut m = Message::text(Role::User, "a ");
        m.push_image(vec![7]);
        m.push_text(" b");
        m.push_image(vec![8]);
        let req = ChatRequest::new(vec![m]);
        let see = |still: &Still| {
            let first = still.bytes()?[0];
            Ok((Span::from(vec![9000 + u32::from(first)]), first))
        };
        let prompt = build_with(&req, &t, see).unwrap();
        assert_eq!(prompt.images, [7, 8]);
        let text = spelled(&prompt.tokens);
        assert!(
            text.contains("<|im_start|>user\na [7] b[8]<|im_end|>"),
            "{text}"
        );
        // Each run is kept where it was written, never searched for.
        let runs: Vec<u32> = prompt
            .at
            .iter()
            .map(|&at| prompt.tokens[at as usize])
            .collect();
        assert_eq!(runs, [9007, 9008]);
    }

    #[test]
    fn a_template_of_no_tools_refuses_tools_and_results() {
        let t = stated(serde_json::json!({"thinks": false, "tools": "none"}));
        let mut req = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        assert!(build(&req, &t).is_ok());
        req.tools = vec![r#"{"type":"function","function":{"name":"f"}}"#.into()];
        assert!(build(&req, &t).is_err());
        req.tools.clear();
        req.messages.push(Message::text(Role::Tool, "7"));
        assert!(build(&req, &t).is_err());
    }
}
