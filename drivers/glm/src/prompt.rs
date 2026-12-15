//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template, each picture the span its handle spells.

use inferlet::media;
use inferlet::pieces::Pieces;
use inferlet_wire::ChatRequest;

use crate::template::Variant;

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<media::Image>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
}

pub fn build(req: &ChatRequest, v: &Variant) -> Result<Prompt, String> {
    let encode = inferlet::model::encode;
    let mut images = Vec::new();
    let pieces = if let Some(ids) = &req.prompt_tokens {
        let mut pieces = Pieces::new();
        pieces.tokens(ids.clone()).close();
        pieces
    } else if let Some(raw) = &req.raw_prompt {
        // The releases' tokenizers put nothing ahead of a text.
        let mut pieces = Pieces::new();
        pieces.data(raw).close();
        pieces
    } else {
        let mut spans = Vec::new();
        for m in &req.messages {
            let mut message = Vec::new();
            for bytes in m.images.iter().filter(|_| !v.reminds()) {
                let image = media::Image::from_bytes(bytes).map_err(|e| format!("image: {e:?}"))?;
                message.push(image.tokens());
                images.push(image);
            }
            spans.push(message);
        }
        v.write(req, &spans)?
    };
    let mut encoded = pieces.encode(encode);
    // The prefill needs at least one token.
    if encoded.tokens.is_empty() {
        encoded.tokens.push(0);
    }
    Ok(Prompt {
        tokens: encoded.tokens,
        images,
        ends: encoded.ends,
    })
}
