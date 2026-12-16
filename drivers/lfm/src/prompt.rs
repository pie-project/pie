//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template.

use inferlet_wire::ChatRequest;

pub use chat::prompt::Prompt;

use crate::template::Variant;

/// `bos` is the token the model's tokenizer opens a text on, where it opens
/// one on any: a completion's prompt opens on it unless it already does.
pub fn build(req: &ChatRequest, v: &Variant, bos: Option<u32>) -> Result<Prompt, String> {
    let text = |raw: &str| chat::prompt::after_bos(raw, bos, inferlet::model::encode);
    chat::prompt::build(req, text, |_| v.write(req))
}
