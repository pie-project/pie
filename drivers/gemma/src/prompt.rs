//! A request rendered to tokens: a completion's prompt after the model's
//! bos, or a chat by the template, each picture the span its handle spells.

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
    /// The cue left a thought open: the answer starts inside it.
    pub thinking: bool,
}

pub fn build(req: &ChatRequest, v: &Variant, bos: u32) -> Result<Prompt, String> {
    let encode = inferlet::model::encode;
    let mut images = Vec::new();
    let mut thinking = false;
    let pieces = if let Some(ids) = &req.prompt_tokens {
        let mut pieces = Pieces::new();
        pieces.tokens(ids.clone()).close();
        pieces
    } else if let Some(raw) = &req.raw_prompt {
        let mut pieces = Pieces::new();
        let body = encode(raw);
        if body.first() != Some(&bos) {
            pieces.tokens(vec![bos]);
        }
        pieces.tokens(body).close();
        pieces
    } else {
        let mut spans = Vec::new();
        for m in &req.messages {
            let mut message = Vec::new();
            for bytes in &m.images {
                let image = media::Image::from_bytes(bytes).map_err(|e| format!("image: {e:?}"))?;
                message.push(image.tokens());
                images.push(image);
            }
            spans.push(message);
        }
        let (pieces, opens) = v.write(req, &spans)?;
        thinking = opens;
        pieces
    };
    let mut encoded = pieces.encode(inferlet::pieces::encode_marked);
    // The prefill needs at least one token.
    if encoded.tokens.is_empty() {
        encoded.tokens.push(0);
    }
    Ok(Prompt {
        tokens: encoded.tokens,
        images,
        ends: encoded.ends,
        thinking,
    })
}
