//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template, each picture the span its handle spells.

use chat::vision::Vision;
use inferlet_wire::ChatRequest;

pub use chat::prompt::Prompt;

use crate::template::Variant;

pub fn build(req: &ChatRequest, v: &Variant, vision: Option<&Vision>) -> Result<Prompt, String> {
    // The releases' tokenizers put nothing ahead of a text.
    chat::prompt::build(req, chat::prompt::as_is, |images| {
        v.write(req, &mut |bytes| {
            chat::prompt::picture(vision, bytes, images)
        })
    })
}
