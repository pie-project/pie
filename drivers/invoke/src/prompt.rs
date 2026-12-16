//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template.

use inferlet::pieces::Pieces;
use inferlet::tokenizer::token_id;
use inferlet_wire::ChatRequest;

use crate::template::Format;

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
}

pub fn build(req: &ChatRequest, format: Format) -> Result<Prompt, String> {
    let encode = inferlet::model::encode;
    let pieces = if let Some(ids) = &req.prompt_tokens {
        let mut pieces = Pieces::new();
        pieces.tokens(ids.clone()).close();
        pieces
    } else if let Some(raw) = &req.raw_prompt {
        // As the release's tokenizer encodes a text: past its first token,
        // where it has one.
        let mut pieces = Pieces::new();
        let body = encode(raw);
        if let Some(bos) = format.bos().and_then(token_id)
            && body.first() != Some(&bos)
        {
            pieces.tokens(vec![bos]);
        }
        pieces.tokens(body).close();
        pieces
    } else {
        format.write(req)?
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
