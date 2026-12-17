//! A request rendered to tokens: a completion's prompt after the model's
//! bos, or a chat by the template, each picture the span its handle spells.

use compat::ChatRequest;
use compat::vision::Vision;
use inferlet::media;

use crate::template::Variant;

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<media::Image>,
    /// Where each picture's run starts in `tokens`.
    pub at: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
    /// The cue left a thought open: the answer starts inside it.
    pub thinking: bool,
}

pub fn build(
    req: &ChatRequest,
    v: &Variant,
    vision: Option<&Vision>,
    bos: u32,
) -> Result<Prompt, String> {
    let mut thinking = false;
    let text = |raw: &str| compat::prompt::after_bos(raw, Some(bos), inferlet::model::encode);
    let prompt = compat::prompt::build(req, text, |images| {
        let (pieces, opens) = v.write(req, &compat::prompt::pictures(vision, req, images)?)?;
        thinking = opens;
        Ok(pieces)
    })?;
    Ok(Prompt {
        tokens: prompt.tokens,
        images: prompt.images,
        at: prompt.at,
        ends: prompt.ends,
        thinking,
    })
}
