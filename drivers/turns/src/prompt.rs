//! A request rendered to tokens: a completion's prompt as it came, or a
//! chat by the template.

use inferlet::media;
use inferlet::pieces::{Mark, Pieces};
use inferlet_wire::ChatRequest;

use crate::template::Template;

pub struct Prompt<P = media::Image> {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<P>,
    /// The prefill's checkpoints.
    pub ends: Vec<u32>,
}

/// `bos` is the token the model's tokenizer opens a text on, where it opens
/// one on any: a completion's prompt opens on it unless it already does. A
/// chat does not, its patterns being all its template writes.
pub fn build(
    req: &ChatRequest,
    t: &Template,
    bos: Option<u32>,
    encode: impl Fn(&[(Mark, &str)]) -> Vec<u32>,
) -> Result<Prompt, String> {
    build_with(req, t, bos, encode, |bytes| {
        let image = media::Image::from_bytes(bytes).map_err(|e| format!("image: {e:?}"))?;
        Ok((image.tokens(), image))
    })
}

/// The prompt, each picture read by `see`: its span's tokens and its handle.
pub fn build_with<P>(
    req: &ChatRequest,
    t: &Template,
    bos: Option<u32>,
    encode: impl Fn(&[(Mark, &str)]) -> Vec<u32>,
    see: impl Fn(&[u8]) -> Result<(Vec<u32>, P), String>,
) -> Result<Prompt<P>, String> {
    let mut images = Vec::new();
    let mut prompt = if let Some(ids) = &req.prompt_tokens {
        let mut pieces = Pieces::new();
        pieces.tokens(ids.clone()).close();
        pieces.encode(encode)
    } else if let Some(raw) = &req.raw_prompt {
        let body = encode(&[(Mark::Control, raw)]);
        let mut pieces = Pieces::new();
        if let Some(bos) = bos.filter(|bos| body.first() != Some(bos)) {
            pieces.tokens(vec![bos]);
        }
        pieces.tokens(body).close();
        pieces.encode(encode)
    } else if let Some(chat) = &t.chat {
        let pieces = chat.write(req, |pieces, bytes| {
            let (span, image) = see(bytes)?;
            pieces.tokens(span);
            images.push(image);
            Ok(())
        })?;
        pieces.encode(encode)
    } else {
        Default::default()
    };
    // The prefill needs at least one token.
    if prompt.tokens.is_empty() {
        prompt.tokens.push(0);
    }
    Ok(Prompt {
        tokens: prompt.tokens,
        images,
        ends: prompt.ends,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn bytes(run: &[(Mark, &str)]) -> Vec<u32> {
        run.iter()
            .flat_map(|(_, text)| text.bytes().map(u32::from))
            .collect()
    }

    #[test]
    fn a_completion_opens_on_the_tokenizers_bos_once() {
        let t = Template::of_args(&json!({"stop": "</s>"})).unwrap();
        let mut req = ChatRequest::new(Vec::new());
        req.raw_prompt = Some("ab".into());
        let built =
            |req: &ChatRequest, bos| build_with(req, &t, bos, bytes, |_| Ok((vec![], ()))).unwrap();
        assert_eq!(built(&req, Some(1)).tokens, vec![1, 97, 98]);
        assert_eq!(built(&req, Some(1)).ends, vec![3]);
        assert_eq!(built(&req, Some(97)).tokens, vec![97, 98]);
        assert_eq!(built(&req, None).tokens, vec![97, 98]);
        req.raw_prompt = None;
        req.prompt_tokens = Some(vec![5]);
        assert_eq!(built(&req, Some(1)).tokens, vec![5]);
    }
}
