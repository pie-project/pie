//! A request rendered to tokens: the conversation's opening (BOS, the
//! system message and the tools), the conversation, then the generation
//! cue. A user turn's pictures go just ahead of its text, each as the span
//! its handle spells.

use inferlet::media;
use inferlet_wire::{ChatRequest, Message, Role, Thinking};

use crate::template::{THINK_CLOSE, THINK_OPEN, Template, ThinkCue, ToolSyntax};

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<media::Image>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
    /// It ends inside a thinking block the cue opened.
    pub thinking: bool,
}

/// Whether `req` asks for a thinking answer or for none, where it says.
fn asked(req: &ChatRequest) -> Option<bool> {
    match req.thinking {
        Thinking::ModelDefault => None,
        Thinking::Enabled => Some(true),
        Thinking::Disabled => Some(false),
    }
}

/// Refuses tools, and a conversation holding calls or their results, for a
/// model whose release writes them in a syntax this driver does not.
pub fn tools_written(req: &ChatRequest, t: &Template) -> Result<(), String> {
    let holds = |m: &Message| m.role == Role::Tool || !m.tool_calls.is_empty();
    if t.variant.tools == ToolSyntax::None
        && (!req.tools.is_empty() || req.messages.iter().any(holds))
    {
        return Err(
            "this model's tools are not supported: its release writes tool calls in a syntax \
             the DeepSeek driver does not"
                .into(),
        );
    }
    Ok(())
}

pub fn build(req: &ChatRequest, t: &Template) -> Result<Prompt, String> {
    let mut tokens = Vec::new();
    let mut images = Vec::new();
    let mut ends = Vec::new();
    let mut thinking = false;
    if let Some(ids) = &req.prompt_tokens {
        tokens.extend_from_slice(ids);
        ends.push(tokens.len() as u32);
    } else if let Some(raw) = &req.raw_prompt {
        // A raw prompt opens on BOS unless it already does.
        let prefix = t.prefix();
        let body = t.encode(raw);
        if !body.starts_with(&prefix) {
            tokens.extend(prefix);
        }
        tokens.extend(body);
        ends.push(tokens.len() as u32);
    } else {
        let messages = &req.messages;
        // The conversation opens on the first system message and the tools
        // (described even under `tool_choice: none`, because the
        // conversation may replay calls to them).
        let lead = messages
            .iter()
            .take_while(|m| m.role == Role::System)
            .count();
        let system = messages
            .first()
            .filter(|_| lead > 0)
            .map(|m| m.content.clone());
        tokens.extend(t.open(system.as_deref(), &req.tools));
        if !tokens.is_empty() {
            ends.push(tokens.len() as u32);
        }
        for m in messages.iter().take(lead).skip(1) {
            tokens.extend(t.system(&m.content));
            ends.push(tokens.len() as u32);
        }

        // The opening already opened the conversation; `first_user` opens
        // it only where nothing has.
        let mut seen_user = !tokens.is_empty();
        let mut at = lead;
        while at < messages.len() {
            let m = &messages[at];
            match m.role {
                Role::System => tokens.extend(t.system(&m.content)),
                Role::User => {
                    let turn = if seen_user {
                        t.user(&m.content)
                    } else {
                        t.first_user(&m.content)
                    };
                    let text_at = text_at(t, &turn, &m.content);
                    tokens.extend(&turn[..text_at]);
                    for bytes in &m.images {
                        let image =
                            media::Image::from_bytes(bytes).map_err(|e| format!("image: {e:?}"))?;
                        tokens.extend(image.tokens());
                        images.push(image);
                    }
                    tokens.extend(&turn[text_at..]);
                    seen_user = true;
                }
                Role::Assistant => {
                    let calls: Vec<(String, String)> = m
                        .tool_calls
                        .iter()
                        .map(|c| (c.name.clone(), c.arguments.clone()))
                        .collect();
                    tokens.extend(t.assistant_calls(&assistant_body(m, t), &calls));
                }
                Role::Tool => {
                    // Consecutive results, one block each.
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
        let answered = messages.last().is_some_and(|m| m.role == Role::Tool);
        let (cue, opens) = t.cue(asked(req), answered);
        tokens.extend(cue);
        thinking = opens;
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

/// Where `text` begins in its rendered `turn`, so pictures sit inside the
/// turn ahead of it; the turn's start if it cannot be found.
fn text_at(t: &Template, turn: &[u32], text: &str) -> usize {
    let find = |turn: &[u32], body: &[u32]| {
        (!body.is_empty())
            .then(|| turn.windows(body.len()).position(|w| w == body))
            .flatten()
    };
    if let Some(at) = find(turn, &t.encode(text)) {
        return at;
    }
    // An empty text: the turn ends with the closing a probe turn has after its text.
    let probe = t.encode("x");
    let probed = t.user("x");
    find(&probed, &probe)
        .map(|at| turn.len().saturating_sub(probed.len() - at - probe.len()))
        .unwrap_or(0)
}

/// An assistant turn's text with the reasoning it carried in front, inside
/// the thinking block the template drops. A release that switches its cue
/// reads the text alone.
fn assistant_body(m: &Message, t: &Template) -> String {
    let switches = matches!(t.variant.think_cue, ThinkCue::Switch { .. });
    if switches || m.reasoning.trim().is_empty() {
        m.content.clone()
    } else {
        format!(
            "{THINK_OPEN}\n{}\n{THINK_CLOSE}\n\n{}",
            m.reasoning.trim(),
            m.content
        )
    }
}
