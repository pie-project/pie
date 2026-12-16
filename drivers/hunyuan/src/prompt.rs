//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template.

use inferlet_wire::ChatRequest;

pub use chat::prompt::Prompt;

use crate::template;

pub fn build(req: &ChatRequest) -> Result<Prompt, String> {
    // The release's tokenizer puts nothing ahead of a text.
    chat::prompt::build(req, chat::prompt::as_is, |_| template::write(req))
}
