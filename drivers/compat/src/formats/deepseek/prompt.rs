//! A request rendered to tokens: the conversation's opening (BOS, the
//! system message and the tools), the conversation, then the generation
//! cue. The releases read no pictures.

use crate::{ChatRequest, Effort, Message, Role, Splits, Thinking};

use super::{THINK_CLOSE, THINK_OPEN, Template, ThinkCue, ToolSyntax, Unanswered};

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
    /// It ends inside a thinking block the cue opened.
    pub thinking: bool,
    /// How many tokens stand ahead of a completion's text.
    pub prefix: usize,
}

/// Whether `req` asks for a thinking answer or for none, where it says.
fn asked(req: &ChatRequest) -> Option<bool> {
    match req.thinking {
        Thinking::ModelDefault => None,
        Thinking::Enabled => Some(true),
        Thinking::Disabled => Some(false),
    }
}

/// The reasoning effort a thinking request's prompt states, `high` where the
/// request states none.
fn effort(req: &ChatRequest, t: &Template) -> Option<Effort> {
    let (_, thinks) = t.cue(asked(req), false);
    thinks.then(|| req.effort.unwrap_or(Effort::High))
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
    let mut ends = Vec::new();
    let mut thinking = false;
    let mut ahead = 0;
    if let Some(ids) = &req.prompt_tokens {
        tokens.extend_from_slice(ids);
        ends.push(tokens.len() as u32);
    } else if let Some(raw) = &req.raw_prompt {
        // A raw prompt opens on BOS unless it already does.
        let prefix = t.prefix();
        let body = t.encode(raw);
        if !body.starts_with(&prefix) {
            ahead = prefix.len();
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
        let systems: Vec<&str> = messages[..lead].iter().map(|m| &*m.content).collect();
        let further = systems.get(1..).unwrap_or_default();
        tokens.extend(if t.variant.system_turn {
            t.open_turns(&systems, effort(req, t))
        } else {
            let system = systems.first().copied();
            t.open(effort(req, t), system, &req.tools, further)
        });
        if !tokens.is_empty() {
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
                    let run = match t.variant.unanswered {
                        Unanswered::Joined => (messages[at..].iter())
                            .take_while(|m| m.role == Role::User)
                            .count(),
                        Unanswered::Turn | Unanswered::Cued => 1,
                    };
                    let run = &messages[at..at + run];
                    if run.iter().any(|m| !m.images.is_empty()) {
                        return Err("this model reads no pictures".into());
                    }
                    let texts: Vec<&str> = run.iter().map(|m| &*m.content).collect();
                    let text = texts.join("\n\n");
                    tokens.extend(if seen_user {
                        t.user(&text)
                    } else {
                        t.first_user(&text)
                    });
                    seen_user = true;
                    at += run.len() - 1;
                    let next = messages.get(at + 1);
                    if t.variant.unanswered == Unanswered::Cued
                        && next.is_some_and(|m| m.role == Role::User)
                    {
                        tokens.extend(t.cue(Some(false), false).0);
                    }
                }
                Role::Assistant => {
                    let calls: Vec<(String, String)> = m
                        .tool_calls
                        .iter()
                        .map(|c| (c.name.clone(), c.arguments.clone()))
                        .collect();
                    tokens.extend(t.assistant_calls(answer(m, t), &calls));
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
    // The prefill needs at least one token: an empty prompt is the bos.
    if tokens.is_empty() {
        tokens.push(t.specials.bos);
    }
    Ok(Prompt {
        tokens,
        ends,
        thinking,
        prefix: ahead,
    })
}

/// An assistant turn's text, its reasoning dropped. The templates of R1's
/// kind read that out of the text itself, whatever the request states; V3's,
/// whose model reasons in no block, and those that switch their cue write the
/// text whole.
fn answer<'a>(m: &'a Message, t: &Template) -> &'a str {
    let whole = t.think.is_none() || matches!(t.variant.think_cue, ThinkCue::Switch { .. });
    let splits = if whole { Splits::Never } else { Splits::Always };
    m.inline(splits, THINK_OPEN, THINK_CLOSE)
        .map_or(&m.content, |(_, answer)| answer)
}

#[cfg(test)]
mod tests {
    use super::super::{Specials, Variant};
    use super::*;

    const MARKS: [&str; 7] = [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜System｜>",
        "<think>",
        "</think>",
    ];

    /// The prompt `format` writes for `req`, spelled.
    fn spelled(format: &str, req: &ChatRequest) -> String {
        let id = |literal: &str| Some(1000 + MARKS.iter().position(|m| *m == literal)? as u32);
        let model = serde_json::json!({"format": format});
        let t = Template::new(
            |text| text.bytes().map(u32::from).collect(),
            Specials::find(id).unwrap(),
            Variant::stated(&model, &serde_json::json!({})).unwrap(),
        )
        .unwrap();
        (build(req, &t).unwrap().tokens.iter())
            .map(|&t| match t {
                1000.. => MARKS[t as usize - 1000].to_string(),
                t => char::from(t as u8).to_string(),
            })
            .collect()
    }

    /// R1-0528's prompt leaves the block to the model, and parts two system
    /// messages by a blank line.
    #[test]
    fn r1_0528_is_cued_no_block_and_its_system_messages_stand_apart() {
        let system = |text: &str| Message::text(Role::System, text);
        let req = ChatRequest::new(vec![
            system("a"),
            system("b"),
            Message::text(Role::User, "hi"),
        ]);
        assert_eq!(
            spelled("r1_0528", &req),
            "<｜begin▁of▁sentence｜>a\n\nb<｜User｜>hi<｜Assistant｜>"
        );
    }

    /// As `encoding_dsv32.py` and `encoding_dsv4.py` write them.
    #[test]
    fn a_user_message_with_no_answer_is_cued_by_v3_2_and_joined_to_the_next_by_v4() {
        let user = |text: &str| Message::text(Role::User, text);
        let req = ChatRequest::new(vec![user("hi"), user("there")]);
        assert_eq!(
            spelled("v32", &req),
            "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think><｜User｜>there<｜Assistant｜><think>"
        );
        assert_eq!(
            spelled("v4", &req),
            "<｜begin▁of▁sentence｜><｜User｜>hi\n\nthere<｜Assistant｜><think>"
        );
    }

    #[test]
    fn v4_opens_on_its_instruction_at_the_most_effort_alone() {
        let mut req = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        let plain = "<｜User｜>hi<｜Assistant｜><think>";
        for (effort, opens) in [
            (Effort::High, ""),
            (Effort::Xhigh, super::super::MOST_EFFORT),
        ] {
            req.effort = Some(effort);
            assert_eq!(
                spelled("v4", &req),
                format!("<｜begin▁of▁sentence｜>{opens}{plain}")
            );
        }
        req.thinking = Thinking::Disabled;
        assert!(!spelled("v4", &req).contains("Effort"));
    }

    #[test]
    fn a_system_turn_opens_marked_and_on_a_thinking_request_s_effort() {
        let spelled = |system: Option<&str>, thinking| {
            let mut messages = vec![Message::text(Role::User, "hi")];
            messages.splice(0..0, system.map(|text| Message::text(Role::System, text)));
            let mut req = ChatRequest::new(messages);
            req.thinking = thinking;
            spelled("v41", &req)
        };
        let effort = "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough \
                      the reasoning)\n\n";
        assert_eq!(
            spelled(None, Thinking::ModelDefault),
            format!(
                "<｜begin▁of▁sentence｜><｜System｜>{effort}<｜User｜>hi<｜Assistant｜><think>"
            )
        );
        assert_eq!(
            spelled(Some("Be brief."), Thinking::Enabled),
            format!(
                "<｜begin▁of▁sentence｜><｜System｜>{effort}Be brief.<｜User｜>hi<｜Assistant｜><think>"
            )
        );
        assert_eq!(
            spelled(Some("Be brief."), Thinking::Disabled),
            "<｜begin▁of▁sentence｜><｜System｜>Be brief.<｜User｜>hi<｜Assistant｜></think>"
        );
        assert_eq!(
            spelled(None, Thinking::Disabled),
            "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>"
        );
    }
}
