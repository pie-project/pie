//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template.

use compat::ChatRequest;

pub use compat::prompt::Prompt;

use crate::template;

/// `time` is the day the template writes, in Unix seconds.
pub fn build(req: &ChatRequest, time: u64) -> Result<Prompt, String> {
    // The release's tokenizer puts nothing ahead of a text.
    compat::prompt::build(req, compat::prompt::as_is, |_| template::write(req, time))
}
