//! A request rendered to tokens: the opening system turn (the system
//! message and the tools), the conversation, then the generation cue. A
//! user turn's pictures stand where the client put them among its texts, each
//! as the span its handle spells.

use inferlet::media;
use inferlet_wire::{ChatRequest, Effort, Message, Part, Role, Thinking};

use crate::template::{THINK_CLOSE, THINK_OPEN, Template, ToolSyntax};

pub struct Prompt<P = media::Image> {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<P>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
    /// It ends inside a thinking block the cue opened.
    pub thinking: bool,
}

/// Whether `req` asks for a thinking answer. Whether its prompt ends inside
/// the block is [`Prompt::thinking`].
pub fn thinks(req: &ChatRequest) -> bool {
    req.thinking != Thinking::Disabled
}

/// The reasoning effort the system turn states, `xhigh` where the request
/// states none: none for a request the model answers without thinking.
fn effort(req: &ChatRequest) -> Option<Effort> {
    thinks(req).then(|| req.effort.unwrap_or(Effort::Xhigh))
}

pub fn build(req: &ChatRequest, t: &Template) -> Result<Prompt, String> {
    build_with(req, t, |bytes| {
        let image = media::Image::from_bytes(bytes).map_err(|e| format!("image: {e:?}"))?;
        Ok((image.tokens(), image))
    })
}

/// The prompt, each picture read by `see`: its span's tokens and its handle.
pub fn build_with<P>(
    req: &ChatRequest,
    t: &Template,
    see: impl Fn(&[u8]) -> Result<(Vec<u32>, P), String>,
) -> Result<Prompt<P>, String> {
    let mut tokens = Vec::new();
    let mut images = Vec::new();
    let mut ends = Vec::new();
    let mut thinking = false;
    if let Some(ids) = &req.prompt_tokens {
        tokens.extend_from_slice(ids);
        ends.push(tokens.len() as u32);
    } else if let Some(raw) = &req.raw_prompt {
        tokens.extend(t.raw(raw));
        ends.push(tokens.len() as u32);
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
        // The template opens on one system turn: the first system message
        // and the tools (described even under `tool_choice: none`, because
        // the conversation may replay calls to them).
        let lead = messages
            .iter()
            .take_while(|m| m.role == Role::System)
            .count();
        let system = messages
            .first()
            .filter(|_| lead > 0)
            .map(|m| m.content.clone());
        tokens.extend(t.open(system.as_deref(), &req.tools, effort(req)));
        if !tokens.is_empty() {
            ends.push(tokens.len() as u32);
        }
        let later = if t.variant.later_systems { lead } else { 1 };
        for m in messages.iter().take(later).skip(1) {
            tokens.extend(t.system(&m.content));
            ends.push(tokens.len() as u32);
        }

        // Turns after the last user query are the current tool loop, which
        // the template replays with their reasoning.
        let last_query = messages.iter().rposition(|m| m.role == Role::User);
        let mut at = lead;
        while at < messages.len() {
            let m = &messages[at];
            match m.role {
                Role::System if !t.variant.later_systems => {}
                Role::System => tokens.extend(t.system(&m.content)),
                Role::User => {
                    // The template's text and the client's up to a picture are
                    // encoded as one.
                    tokens.push(t.specials.im_start);
                    let mut text = String::from("user\n");
                    for run in runs(m, t.variant.trims) {
                        match run {
                            Run::Text(said) => text.push_str(&said),
                            Run::Picture(bytes) => {
                                let (span, image) = see(bytes)?;
                                tokens.extend(t.encode(&std::mem::take(&mut text)));
                                tokens.extend(span);
                                images.push(image);
                            }
                        }
                    }
                    tokens.extend(t.encode(&text));
                    tokens.extend(&t.turn_suffix);
                }
                Role::Assistant => {
                    let calls: Vec<(String, String)> = m
                        .tool_calls
                        .iter()
                        .map(|c| (c.name.clone(), c.arguments.clone()))
                        .collect();
                    let current = last_query.is_some_and(|q| at > q);
                    tokens.extend(t.assistant_calls(
                        &assistant_body(m, t),
                        &calls,
                        current,
                        req.preserve_thinking,
                    ));
                }
                Role::Tool => {
                    // The template writes consecutive results in one turn.
                    let run: Vec<String> = messages[at..]
                        .iter()
                        .take_while(|m| m.role == Role::Tool)
                        .map(|m| m.content.clone())
                        .collect();
                    at += run.len() - 1;
                    tokens.extend(t.answers(&run));
                }
            }
            ends.push(tokens.len() as u32);
            at += 1;
        }
        tokens.extend(t.cue(thinks(req)));
        thinking = t.cue_opens(thinks(req));
    }
    // The prefill needs at least one token.
    if tokens.is_empty() {
        tokens.push(0);
    }
    Ok(Prompt {
        tokens,
        images,
        ends,
        thinking,
    })
}

/// What a user turn holds, in order: a picture's bytes, or the text between
/// two of them, joined as the template joins it.
enum Run<'a> {
    Text(String),
    Picture(&'a [u8]),
}

/// The runs of `m`, without the outer spaces of the whole where the template
/// trims a message: those beside a picture stay.
fn runs(m: &Message, trims: bool) -> Vec<Run<'_>> {
    let mut runs: Vec<Run> = Vec::new();
    for part in &m.parts {
        match (part, runs.last_mut()) {
            (Part::Text(text), Some(Run::Text(run))) => run.push_str(text),
            (Part::Text(text), _) => runs.push(Run::Text(text.clone())),
            (Part::Image(i), _) => runs.push(Run::Picture(&m.images[*i])),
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

/// An assistant turn's text with the reasoning it carried in front, inside
/// the thinking block the template splits it back out of; the text alone
/// where the template knows no block.
fn assistant_body(m: &Message, t: &Template) -> String {
    if t.think.is_none() || m.reasoning.trim().is_empty() {
        m.content.clone()
    } else {
        format!(
            "{THINK_OPEN}\n{}\n{THINK_CLOSE}\n\n{}",
            m.reasoning.trim(),
            m.content
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::template::{Specials, Variant};

    #[test]
    fn a_raw_prompt_ends_inside_no_thinking_block() {
        let t = Template::new(
            |text| text.bytes().map(u32::from).collect(),
            Specials {
                im_start: 1000,
                im_end: 1001,
                endoftext: 1002,
                think: Some((1003, 1004)),
            },
            Variant::default(),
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

    #[test]
    fn a_raw_prompt_opens_on_a_stated_bos_once() {
        let specials = Specials {
            im_start: 1000,
            im_end: 1001,
            endoftext: 1002,
            think: Some((1003, 1004)),
        };
        let encode = |text: &str| text.bytes().map(u32::from).collect();
        let mut t = Template::new(encode, specials, Variant::default()).unwrap();
        let mut req = ChatRequest::new(Vec::new());
        req.raw_prompt = Some("ab".into());
        assert_eq!(build(&req, &t).unwrap().tokens, [97, 98]);
        t.bos = Some(7);
        assert_eq!(build(&req, &t).unwrap().tokens, [7, 97, 98]);
        t.bos = Some(97);
        assert_eq!(build(&req, &t).unwrap().tokens, [97, 98]);
        // A prompt of tokens is the client's own.
        req.prompt_tokens = Some(vec![5]);
        t.bos = Some(7);
        assert_eq!(build(&req, &t).unwrap().tokens, [5]);
    }
    /// A template over the bytes of a text, its knobs `args`.
    fn stated(args: serde_json::Value) -> Template {
        Template::new(
            |text| text.bytes().map(u32::from).collect(),
            Specials {
                im_start: 1000,
                im_end: 1001,
                endoftext: 1002,
                think: None,
            },
            Variant::of_args(&args).unwrap(),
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
        let see = |bytes: &[u8]| Ok((vec![9000 + u32::from(bytes[0])], bytes[0]));
        let prompt = build_with(&req, &t, see).unwrap();
        assert_eq!(prompt.images, [7, 8]);
        let text = spelled(&prompt.tokens);
        assert!(
            text.contains("<|im_start|>user\na [7] b[8]<|im_end|>"),
            "{text}"
        );
    }

    #[test]
    fn a_template_that_writes_one_system_message_drops_the_rest() {
        let req = ChatRequest::new(vec![
            Message::text(Role::System, "one"),
            Message::text(Role::System, "two"),
            Message::text(Role::User, "hi"),
            Message::text(Role::System, "three"),
            Message::text(Role::User, "you"),
        ]);
        let written = |later: bool| {
            let t = stated(serde_json::json!({"thinks": false, "later_systems": later}));
            spelled(&build(&req, &t).unwrap().tokens)
        };
        let all = written(true);
        assert!(all.contains("two") && all.contains("three"), "{all}");
        let first = written(false);
        assert!(first.contains("one") && first.contains("you"), "{first}");
        assert!(
            !first.contains("two") && !first.contains("three"),
            "{first}"
        );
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
