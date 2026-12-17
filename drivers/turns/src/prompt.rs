//! A request rendered to tokens: a completion's prompt as it came, or a
//! chat by the template.

use compat::ChatRequest;
use inferlet::pieces::{Mark, Pieces, Span};

use crate::template::Template;

pub use compat::prompt::Prompt;

/// `bos` is the token the model's tokenizer opens a text on, where it opens
/// one on any: a completion's prompt opens on it unless it already does. A
/// chat does not, its patterns being all its template writes.
pub fn build(
    req: &ChatRequest,
    t: &Template,
    bos: Option<u32>,
    encode: impl Fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
) -> Result<Prompt, String> {
    let vision = t.vision.as_ref();
    build_with(req, t, bos, encode, |bytes| {
        vision.ok_or("this model reads no pictures")?.picture(bytes)
    })
}

/// The prompt, each picture read by `see`: its span and its handle.
pub fn build_with<P>(
    req: &ChatRequest,
    t: &Template,
    bos: Option<u32>,
    encode: impl Fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
    see: impl Fn(&[u8]) -> Result<(Span, P), String>,
) -> Result<Prompt<P>, String> {
    let mut images = Vec::new();
    let opened = match (&req.prompt_tokens, &req.raw_prompt) {
        (None, Some(raw)) => {
            let body = encode(&[(Mark::Control, raw)])?;
            Some(compat::prompt::after_bos(raw, bos, |_| body))
        }
        _ => compat::prompt::completion(req, compat::prompt::as_is),
    };
    let (pieces, prefix) = match opened {
        Some(opened) => opened,
        None => match &t.chat {
            Some(chat) => (
                chat.write(req, |pieces, bytes| {
                    let (span, image) = see(bytes)?;
                    pieces.span(span);
                    images.push(image);
                    Ok(())
                })?,
                0,
            ),
            None => (Pieces::new(), 0),
        },
    };
    let prompt = compat::prompt::encoded(&pieces, encode, || bos)?;
    Ok(Prompt {
        tokens: prompt.tokens,
        images,
        at: prompt.media,
        ends: prompt.ends,
        prefix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn bytes(run: &[(Mark, &str)]) -> Result<Vec<u32>, String> {
        Ok(run
            .iter()
            .flat_map(|(_, text)| text.bytes().map(u32::from))
            .collect())
    }

    #[test]
    fn a_completion_opens_on_the_tokenizers_bos_once() {
        let t = Template::of_args(&json!({"stop": "</s>"})).unwrap();
        let mut req = ChatRequest::new(Vec::new());
        req.raw_prompt = Some("ab".into());
        let built = |req: &ChatRequest, bos| {
            build_with(req, &t, bos, bytes, |_| Ok((Span::default(), ()))).unwrap()
        };
        assert_eq!(built(&req, Some(1)).tokens, vec![1, 97, 98]);
        assert_eq!(built(&req, Some(1)).prefix, 1);
        assert_eq!(built(&req, Some(1)).ends, vec![3]);
        assert_eq!(built(&req, Some(97)).tokens, vec![97, 98]);
        assert_eq!(built(&req, None).tokens, vec![97, 98]);
        req.raw_prompt = None;
        req.prompt_tokens = Some(vec![5]);
        assert_eq!(built(&req, Some(1)).tokens, vec![5]);
    }
}
