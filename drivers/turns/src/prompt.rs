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
    build_with(req, t, bos, encode, |bytes, opening| {
        vision
            .ok_or("this model reads no pictures")?
            .stills(bytes, opening)
    })
}

/// The prompt, each picture read by `see`: its stills' spans and handles,
/// in the order they are written, the conversation's opening handed to the
/// first where nothing is written ahead of it.
pub fn build_with<P>(
    req: &ChatRequest,
    t: &Template,
    bos: Option<u32>,
    encode: impl Fn(&[(Mark, &str)]) -> Result<Vec<u32>, String>,
    see: impl Fn(&compat::Still, &mut Option<&str>) -> Result<Vec<(Span, P)>, String>,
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
                chat.write(req, |pieces, bytes, opening| {
                    for (span, image) in see(bytes, opening)? {
                        pieces.span(span);
                        images.push(image);
                    }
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
        clips: Vec::new(),
        prefix,
    })
}
