//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template.

use inferlet::pieces::Pieces;
use inferlet_wire::ChatRequest;

use crate::template;

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
}

/// `time` is the day the template writes, in Unix seconds.
pub fn build(req: &ChatRequest, time: u64) -> Result<Prompt, String> {
    let encode = inferlet::model::encode;
    let pieces = if let Some(ids) = &req.prompt_tokens {
        let mut pieces = Pieces::new();
        pieces.tokens(ids.clone()).close();
        pieces
    } else if let Some(raw) = &req.raw_prompt {
        // The release's tokenizer puts nothing ahead of a text.
        let mut pieces = Pieces::new();
        pieces.data(raw).close();
        pieces
    } else {
        template::write(req, time)?
    };
    let mut encoded = pieces.encode(encode);
    // The prefill needs at least one token.
    if encoded.tokens.is_empty() {
        encoded.tokens.push(0);
    }
    Ok(Prompt {
        tokens: encoded.tokens,
        ends: encoded.ends,
    })
}
