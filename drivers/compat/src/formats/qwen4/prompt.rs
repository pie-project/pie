//! A request rendered to tokens: the opening turn, the conversation, then
//! the generation cue. A user turn's pictures stand where the client
//! put them among its texts, each as the span Qwen's vision spells.

use crate::request::Still;
use crate::{ChatRequest, Effort, Message, Part, Role, Thinking};
use inferlet::media;
use inferlet::pieces::{Mark, Span};

use crate::formats::qwen4::{self as template, Encode, Piece};

pub struct Prompt<P = media::Picture> {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<P>,
    /// Where each picture's run starts in `tokens`.
    pub at: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
}

/// Whether `req` asks for a thinking answer: its cue leaves the block open,
/// and the demux starts inside it.
pub fn thinks(req: &ChatRequest) -> bool {
    req.thinking != Thinking::Disabled
}

/// The reasoning effort the opening turn states, as the encoder settles
/// what a request says of thinking and of effort: `high` where it says
/// nothing, and a refusal where the two conflict or Qwen 4 has no such
/// effort.
fn effort(req: &ChatRequest) -> Result<&'static str, String> {
    if thinks(req) && req.effort_none {
        return Err(
            "thinking is asked for, and the reasoning effort is `none`: Qwen 4 takes one or the \
             other"
                .into(),
        );
    }
    match (thinks(req), req.effort) {
        (false, None) => Ok("off"),
        (false, Some(_)) => Err(
            "thinking is off, and a reasoning effort is stated: Qwen 4 takes one or the other"
                .into(),
        ),
        (true, None | Some(Effort::High)) => Ok("high"),
        (true, Some(Effort::Xhigh)) => Ok("xhigh"),
        (true, Some(Effort::Low)) => Ok("low"),
        (true, Some(Effort::Medium)) => {
            Err("Qwen 4's reasoning efforts are `xhigh`, `high` and `low`, not `medium`".into())
        }
    }
}

pub fn build(req: &ChatRequest, encode: Encode) -> Result<Prompt, String> {
    let pictured = req.messages.iter().any(|m| !m.images.is_empty());
    let vision = match pictured {
        true => crate::vision::Vision::of_model()?,
        false => None,
    };
    build_with(req, encode, |bytes| {
        let vision = vision.as_ref().ok_or("this model reads no pictures")?;
        let (span, image) = vision.picture(bytes)?;
        Ok((span, image.into()))
    })
}

/// A message's texts, in order.
fn texts(m: &Message) -> impl Iterator<Item = &str> {
    m.parts.iter().filter_map(|part| match part {
        Part::Text(text) => Some(text.as_str()),
        _ => None,
    })
}

/// The prompt, each picture read by `see`: its span and its handle.
pub fn build_with<P>(
    req: &ChatRequest,
    encode: Encode,
    see: impl Fn(&Still) -> Result<(Span, P), String>,
) -> Result<Prompt<P>, String> {
    let mut out = Prompt {
        tokens: Vec::new(),
        images: Vec::new(),
        at: Vec::new(),
        ends: Vec::new(),
    };
    if let Some(ids) = &req.prompt_tokens {
        out.tokens.extend_from_slice(ids);
        out.end();
    } else if let Some(raw) = &req.raw_prompt {
        out.tokens.extend(encode(&[(Mark::Control, raw)])?);
        out.end();
    } else {
        out.push(&template::open(effort(req)?, &req.tools), encode)?;
        out.end();
        // Told not to preserve thinking, the encoder drops the reasoning of
        // every turn before the last user's.
        let forgets = match req.preserve_thinking {
            Some(false) => req.messages.iter().rposition(|m| m.role == Role::User),
            _ => None,
        }
        .map_or(&[][..], |user| &req.messages[..user]);
        for m in in_call_order(&req.messages) {
            match m.role {
                Role::System => out.push(&template::system(texts(m)), encode)?,
                Role::User => {
                    let [head, end] = template::user();
                    out.push(&[head], encode)?;
                    for part in &m.parts {
                        match part {
                            Part::Text(text) => out.push(&[template::text(text)], encode)?,
                            Part::Said(mark, text) => {
                                let said = match mark {
                                    Mark::Control => Piece::Control(text.clone()),
                                    Mark::Data => template::text(text),
                                };
                                out.push(&[said], encode)?;
                            }
                            Part::Image(i) => {
                                let (span, image) = see(&m.images[*i])?;
                                out.at.push(out.tokens.len() as u32 + span.run);
                                out.tokens.extend(span.tokens);
                                out.images.push(image);
                            }
                            Part::Audio(_) | Part::Video(_) => {}
                        }
                    }
                    out.push(&[end], encode)?;
                }
                Role::Assistant => {
                    let calls: Vec<(&str, &str)> = m
                        .tool_calls
                        .iter()
                        .map(|c| (c.name.as_str(), c.arguments.as_str()))
                        .collect();
                    let reasoning = if forgets.iter().any(|f| std::ptr::eq(f, m)) {
                        ""
                    } else {
                        &m.reasoning
                    };
                    let turn = template::assistant(reasoning, texts(m), &calls)?;
                    out.push(&turn, encode)?;
                }
                Role::Tool => out.push(&template::result(texts(m)), encode)?,
            }
            out.end();
        }
        out.push(&template::cue(thinks(req)), encode)?;
    }
    // The prefill needs at least one token: an empty prompt is the bos.
    if out.tokens.is_empty() {
        out.tokens
            .push(inferlet::model::role("bos").ok_or(crate::prompt::EMPTY)?);
    }
    Ok(out)
}

impl<P> Prompt<P> {
    fn push(&mut self, pieces: &[Piece], encode: Encode) -> Result<(), String> {
        for piece in pieces {
            self.tokens.extend(piece.encode(encode)?);
        }
        Ok(())
    }

    fn end(&mut self) {
        self.ends.push(self.tokens.len() as u32);
    }
}

/// The messages, each run of tool results put in the order the assistant
/// turn before it made the calls, matched by id. A run with a result that
/// names no call of that turn stays as it came, whole.
fn in_call_order(messages: &[Message]) -> Vec<&Message> {
    let mut out: Vec<&Message> = Vec::with_capacity(messages.len());
    let mut calls: Vec<&str> = Vec::new();
    for run in messages.chunk_by(|a, b| a.role == Role::Tool && b.role == Role::Tool) {
        if run[0].role != Role::Tool {
            if run[0].role == Role::Assistant {
                calls = run[0].tool_calls.iter().map(|c| c.id.as_str()).collect();
            }
            out.extend(run);
            continue;
        }
        let made = |m: &Message| {
            let id = m.tool_call_id.as_deref()?;
            calls.iter().position(|call| *call == id)
        };
        let mut placed: Vec<(Option<usize>, &Message)> = run.iter().map(|m| (made(m), m)).collect();
        if placed.iter().all(|(at, _)| at.is_some()) {
            placed.sort_by_key(|(at, _)| *at);
        }
        out.extend(placed.into_iter().map(|(_, m)| m));
    }
    out
}
