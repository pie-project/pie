//! A request rendered to tokens: the opening turn, the conversation, then
//! the generation cue. A user turn's pictures go just ahead of its text,
//! each as the span its handle spells.

use inferlet::media;
use inferlet_wire::{ChatRequest, Effort, Message, Role, Thinking};

use crate::template::{self, Piece};

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<media::Image>,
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

pub fn build(req: &ChatRequest, encode: fn(&str) -> Vec<u32>) -> Result<Prompt, String> {
    let mut out = Prompt {
        tokens: Vec::new(),
        images: Vec::new(),
        ends: Vec::new(),
    };
    if let Some(ids) = &req.prompt_tokens {
        out.tokens.extend_from_slice(ids);
        out.end();
    } else if let Some(raw) = &req.raw_prompt {
        out.tokens.extend(encode(raw));
        out.end();
    } else {
        out.push(&template::open(effort(req)?, &req.tools), encode);
        out.end();
        for m in in_call_order(&req.messages) {
            match m.role {
                Role::System => out.push(&template::system(&m.content), encode),
                Role::User => {
                    let [head, text, end] = template::user(&m.content);
                    out.push(&[head], encode);
                    for bytes in &m.images {
                        let image =
                            media::Image::from_bytes(bytes).map_err(|e| format!("image: {e:?}"))?;
                        out.tokens.extend(image.tokens());
                        out.images.push(image);
                    }
                    out.push(&[text, end], encode);
                }
                Role::Assistant => {
                    let calls: Vec<(&str, &str)> = m
                        .tool_calls
                        .iter()
                        .map(|c| (c.name.as_str(), c.arguments.as_str()))
                        .collect();
                    let turn = template::assistant(&m.reasoning, &m.content, &calls)?;
                    out.push(&turn, encode);
                }
                Role::Tool => out.push(&template::result(&m.content), encode),
            }
            out.end();
        }
        out.push(&template::cue(thinks(req)), encode);
    }
    // The prefill needs at least one token.
    if out.tokens.is_empty() {
        out.tokens.push(0);
    }
    Ok(out)
}

impl Prompt {
    fn push(&mut self, pieces: &[Piece], encode: fn(&str) -> Vec<u32>) {
        for piece in pieces {
            self.tokens.extend(piece.encode(encode));
        }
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
