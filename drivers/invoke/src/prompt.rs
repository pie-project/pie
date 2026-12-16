//! A request rendered to tokens: a completion's prompt as it is, or a chat by
//! the template.

use inferlet::tokenizer::token_id;
use inferlet_wire::ChatRequest;

pub use chat::prompt::Prompt;

use crate::template::Format;

pub fn build(req: &ChatRequest, format: Format) -> Result<Prompt, String> {
    // As the release's tokenizer encodes a text: past its first token,
    // where it has one.
    let bos = format.bos().and_then(token_id);
    let text = |raw: &str| chat::prompt::after_bos(raw, bos, inferlet::model::encode);
    chat::prompt::build(req, text, |_| format.write(req))
}
