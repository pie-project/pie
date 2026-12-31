//! A request rendered to tokens: a completion's prompt after the model's
//! bos, or a chat by the template, each picture and clip the span its handle spells.

use compat::ChatRequest;
use inferlet::media;

use crate::template::Variant;

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Each picture, in the order its span sits in `tokens`.
    pub images: Vec<media::Picture>,
    /// Where each picture's run starts in `tokens`.
    pub at: Vec<u32>,
    /// Where each message ends: the prefill's checkpoints.
    pub ends: Vec<u32>,
    /// Each clip, where the first of its rows sits in `tokens`.
    pub clips: Vec<(u32, compat::hear::Clip)>,
    /// The cue left a thought open: the answer starts inside it.
    pub thinking: bool,
    /// How many tokens stand ahead of a completion's text.
    pub prefix: usize,
}

pub fn build(req: &ChatRequest, v: &Variant, bos: u32) -> Result<Prompt, String> {
    let mut thinking = false;
    let text = |raw: &str| compat::prompt::after_bos(raw, Some(bos), inferlet::model::encode);
    let prompt = compat::prompt::build_heard(req, text, |images, clips| {
        let spans = compat::prompt::pictures(v.vision.as_ref(), req, images)?;
        let (pieces, opens) = v.write(req, &spans, &compat::prompt::clips(req, clips)?)?;
        thinking = opens;
        Ok(pieces)
    })?;
    Ok(Prompt {
        tokens: prompt.tokens,
        images: prompt.images,
        at: prompt.at,
        ends: prompt.ends,
        clips: prompt.clips,
        thinking,
        prefix: prompt.prefix,
    })
}
