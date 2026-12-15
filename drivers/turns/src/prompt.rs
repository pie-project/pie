//! A request rendered to tokens: a completion's prompt as it came, or a
//! chat by the template.

use inferlet::pieces::{Encoded, Mark, Pieces};
use inferlet_wire::ChatRequest;

use crate::template::Template;

/// `bos` is the token the model's tokenizer opens a text on, where it opens
/// one on any: a completion's prompt opens on it unless it already does. A
/// chat does not, its patterns being all its template writes.
pub fn build(
    req: &ChatRequest,
    t: &Template,
    bos: Option<u32>,
    encode: impl Fn(&[(Mark, &str)]) -> Vec<u32>,
) -> Encoded {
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
    } else {
        t.chat
            .as_ref()
            .map(|chat| chat.write(req).encode(encode))
            .unwrap_or_default()
    };
    // The prefill needs at least one token.
    if prompt.tokens.is_empty() {
        prompt.tokens.push(0);
    }
    prompt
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
        let built = |req: &ChatRequest, bos| build(req, &t, bos, bytes);
        assert_eq!(built(&req, Some(1)).tokens, vec![1, 97, 98]);
        assert_eq!(built(&req, Some(1)).ends, vec![3]);
        assert_eq!(built(&req, Some(97)).tokens, vec![97, 98]);
        assert_eq!(built(&req, None).tokens, vec![97, 98]);
        req.raw_prompt = None;
        req.prompt_tokens = Some(vec![5]);
        assert_eq!(built(&req, Some(1)).tokens, vec![5]);
    }
}
