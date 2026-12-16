//! What every driver's prompt is made of apart from its template: a
//! completion's prompt (the client's token ids, or its text), the pictures a
//! chat's messages carry, and the encoding of the whole that a prefill can
//! take. A family's template writes the rest ([`crate::formats`]).

use inferlet::media;
use inferlet::pieces::{Encoded, Mark, Pieces, Span};
use inferlet_wire::ChatRequest;

use crate::vision::Vision;

/// A request rendered to tokens.
pub struct Prompt<P = media::Image> {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<P>,
    /// Where each picture's run starts in `tokens`.
    pub at: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
}

/// `req` rendered: a completion's prompt, its text as `text` writes it, or
/// a chat as `chat` writes it, each picture `chat` reads kept in the
/// vector it is given. Encoded as the model's tokenizer encodes marked text.
pub fn build(
    req: &ChatRequest,
    text: impl FnOnce(&str) -> Pieces,
    chat: impl FnOnce(&mut Vec<media::Image>) -> Result<Pieces, String>,
) -> Result<Prompt, String> {
    let mut images = Vec::new();
    let pieces = match completion(req, text) {
        Some(pieces) => pieces,
        None => chat(&mut images)?,
    };
    let encoded = encoded(&pieces, inferlet::pieces::encode_marked);
    Ok(Prompt {
        tokens: encoded.tokens,
        images,
        at: encoded.media,
        ends: encoded.ends,
    })
}

/// A completion's prompt, where `req` is one: its token ids as they came,
/// or its text as `text` writes it. `None` for a chat.
pub fn completion(req: &ChatRequest, text: impl FnOnce(&str) -> Pieces) -> Option<Pieces> {
    if let Some(ids) = &req.prompt_tokens {
        let mut pieces = Pieces::new();
        pieces.tokens(ids.clone()).close();
        Some(pieces)
    } else {
        req.raw_prompt.as_deref().map(text)
    }
}

/// A completion's text for a tokenizer that puts nothing ahead of a text.
pub fn as_is(raw: &str) -> Pieces {
    let mut pieces = Pieces::new();
    pieces.control(raw).close();
    pieces
}

/// A completion's text through `encode`, opening on `bos` unless it already
/// does: as a tokenizer that opens a text on `bos` encodes it.
pub fn after_bos(raw: &str, bos: Option<u32>, encode: impl FnOnce(&str) -> Vec<u32>) -> Pieces {
    let mut pieces = Pieces::new();
    let body = encode(raw);
    if let Some(bos) = bos.filter(|bos| body.first() != Some(bos)) {
        pieces.tokens(vec![bos]);
    }
    pieces.tokens(body).close();
    pieces
}

/// The picture of `bytes` as `vision` reads it, kept in `images`: its span.
/// A model that reads no pictures refuses it.
pub fn picture(
    vision: Option<&Vision>,
    bytes: &[u8],
    images: &mut Vec<media::Image>,
) -> Result<Span, String> {
    let vision = vision.ok_or("this model reads no pictures")?;
    let (span, image) = vision.picture(bytes)?;
    images.push(image);
    Ok(span)
}

/// Each message's pictures as their spans, message by message, each kept
/// in `images` in that order.
pub fn pictures(
    vision: Option<&Vision>,
    req: &ChatRequest,
    images: &mut Vec<media::Image>,
) -> Result<Vec<Vec<Span>>, String> {
    req.messages
        .iter()
        .map(|m| {
            m.images
                .iter()
                .map(|bytes| picture(vision, bytes, images))
                .collect()
        })
        .collect()
}

/// `pieces` through `encode`, at least one token long: the prefill needs one.
pub fn encoded(pieces: &Pieces, encode: impl Fn(&[(Mark, &str)]) -> Vec<u32>) -> Encoded {
    let mut encoded = pieces.encode(encode);
    if encoded.tokens.is_empty() {
        encoded.tokens.push(0);
    }
    encoded
}

#[cfg(test)]
mod tests {
    use inferlet_wire::{Message, Role};

    use super::*;

    fn bytes(run: &[(Mark, &str)]) -> Vec<u32> {
        run.iter()
            .flat_map(|(_, text)| text.bytes().map(u32::from))
            .collect()
    }

    #[test]
    fn a_completion_is_its_ids_or_its_text_and_a_chat_none() {
        let mut req = ChatRequest::new(vec![Message::text(Role::User, "hi")]);
        assert!(completion(&req, as_is).is_none());
        req.raw_prompt = Some("ab".into());
        let text = completion(&req, as_is).unwrap();
        assert_eq!(text.encode(bytes).tokens, [97, 98]);
        req.prompt_tokens = Some(vec![5, 6]);
        let ids = completion(&req, |_| unreachable!("ids come first")).unwrap();
        assert_eq!(ids.encode(bytes).tokens, [5, 6]);
    }

    #[test]
    fn a_text_opens_on_the_bos_once() {
        let encode = |raw: &str| raw.bytes().map(u32::from).collect::<Vec<_>>();
        let tokens = |bos| after_bos("ab", bos, encode).encode(bytes).tokens;
        assert_eq!(tokens(Some(1)), [1, 97, 98]);
        assert_eq!(tokens(Some(97)), [97, 98]);
        assert_eq!(tokens(None), [97, 98]);
        assert_eq!(after_bos("", Some(1), encode).encode(bytes).tokens, [1]);
    }

    #[test]
    fn an_empty_prompt_is_one_token() {
        assert_eq!(encoded(&Pieces::new(), bytes).tokens, [0]);
        assert_eq!(encoded(&as_is("a"), bytes).tokens, [97]);
    }
}
