//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template.

use inferlet::pieces::Pieces;
use inferlet_wire::ChatRequest;

use crate::template::Variant;

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
}

/// `bos` is the token the model's tokenizer opens a text on, where it opens
/// one on any: a completion's prompt opens on it unless it already does.
pub fn build(req: &ChatRequest, v: &Variant, bos: Option<u32>) -> Result<Prompt, String> {
    let encode = inferlet::model::encode;
    let pieces = if let Some(ids) = &req.prompt_tokens {
        let mut pieces = Pieces::new();
        pieces.tokens(ids.clone()).close();
        pieces
    } else if let Some(raw) = &req.raw_prompt {
        let body = encode(raw);
        let mut pieces = Pieces::new();
        if let Some(bos) = bos.filter(|bos| body.first() != Some(bos)) {
            pieces.tokens(vec![bos]);
        }
        pieces.tokens(body).close();
        pieces
    } else {
        v.write(req)?
    };
    let mut encoded = pieces.encode(inferlet::pieces::encode_marked);
    // The prefill needs at least one token.
    if encoded.tokens.is_empty() {
        encoded.tokens.push(0);
    }
    Ok(Prompt {
        tokens: encoded.tokens,
        ends: encoded.ends,
    })
}
