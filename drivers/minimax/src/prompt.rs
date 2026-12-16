//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template.

use inferlet_wire::ChatRequest;

pub use chat::prompt::Prompt;

use crate::template::Variant;

pub fn build(req: &ChatRequest, v: &Variant) -> Result<Prompt, String> {
    // The releases' tokenizers put nothing ahead of a text.
    chat::prompt::build(req, chat::prompt::as_is, |_| v.write(req))
}
