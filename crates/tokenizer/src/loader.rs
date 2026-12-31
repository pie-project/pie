use std::path::Path;

use anyhow::Result;

use crate::Tokenizer;

pub mod char_map;
pub mod gguf;
pub mod huggingface;
pub(crate) mod oniguruma;
pub mod sentencepiece;
pub mod tekken;
pub mod tiktoken;
pub mod vocab_list;
pub mod vocab_merges;

pub fn from_file(path: &Path) -> Result<Tokenizer> {
    if is_tiktoken_path(path) {
        tiktoken::from_file(path)
    } else if tekken::is_tekken_path(path) {
        tekken::from_file(path)
    } else if sentencepiece::is_sentencepiece_path(path) {
        sentencepiece::from_file(path)
    } else if vocab_list::is_vocab_list_path(path) {
        vocab_list::from_file(path)
    } else {
        huggingface::from_file(path)
    }
}

pub(crate) fn is_tiktoken_path(path: &Path) -> bool {
    path.file_name().and_then(|name| name.to_str()) == Some("tiktoken.model")
        || path.extension().and_then(|extension| extension.to_str()) == Some("tiktoken")
}
