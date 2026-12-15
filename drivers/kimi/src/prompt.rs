//! A request rendered to tokens: a completion's prompt as it is, for the
//! releases put no token ahead of one, or a chat by the template.

use inferlet_wire::ChatRequest;

use crate::segments::Vocabulary;
use crate::template;

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
    /// The cue opened the model's `think` element, not its `response`.
    pub thinking: bool,
}

pub fn build(req: &ChatRequest, v: &Vocabulary) -> Result<Prompt, String> {
    let raw = match (&req.prompt_tokens, &req.raw_prompt) {
        (Some(ids), _) => Some(ids.clone()),
        (None, Some(raw)) => Some((v.encode)(raw)),
        (None, None) => None,
    };
    if let Some(mut tokens) = raw {
        // The prefill needs at least one token.
        if tokens.is_empty() {
            tokens.push(0);
        }
        return Ok(Prompt {
            ends: vec![tokens.len() as u32],
            tokens,
            thinking: false,
        });
    }
    let encoded = template::write(req)?.encode(v)?;
    Ok(Prompt {
        tokens: encoded.tokens,
        ends: encoded.ends,
        thinking: template::thinks(req),
    })
}
