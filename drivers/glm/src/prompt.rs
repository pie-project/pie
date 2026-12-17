//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template, each picture the span its handle spells.

use compat::ChatRequest;
use compat::vision::Vision;

pub use compat::prompt::Prompt;

use crate::template::Variant;

pub fn build(req: &ChatRequest, v: &Variant, vision: Option<&Vision>) -> Result<Prompt, String> {
    // The releases' tokenizers put nothing ahead of a text.
    compat::prompt::build(req, compat::prompt::as_is, |images| {
        v.write(req, &mut |bytes| {
            compat::prompt::picture(vision, bytes, images)
        })
    })
}
