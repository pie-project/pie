//! A request rendered to tokens: a completion's prompt after the model's
//! bos, or a chat by the template, each picture the span its handle spells.

use compat::ChatRequest;

pub use compat::prompt::Prompt;

use crate::template::Variant;

/// `time` is the request's, in unix seconds.
pub fn build(req: &ChatRequest, v: &Variant, time: u64, bos: u32) -> Result<Prompt, String> {
    let text = |raw: &str| compat::prompt::after_bos(raw, Some(bos), inferlet::model::encode);
    compat::prompt::build(req, text, |images| {
        v.write(req, time, &compat::prompt::pictures(req, images)?)
    })
}
