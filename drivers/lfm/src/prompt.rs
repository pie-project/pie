//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template.

use compat::ChatRequest;

pub use compat::prompt::Prompt;

use crate::template::Variant;

/// `bos` is the token the model's tokenizer opens a text on, where it opens
/// one on any: a completion's prompt opens on it unless it already does.
pub fn build(req: &ChatRequest, v: &Variant, bos: Option<u32>) -> Result<Prompt, String> {
    let text = |raw: &str| compat::prompt::after_bos(raw, bos, inferlet::model::encode);
    compat::prompt::build(req, text, |_| v.write(req))
}
