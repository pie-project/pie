use std::path::Path;

use anyhow::Result;

use crate::Tokenizer;

pub mod gguf;
pub mod huggingface;
pub mod tiktoken;

pub(crate) const QWEN2_SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
pub(crate) const QWEN_SPLIT_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub fn from_file(path: &Path) -> Result<Tokenizer> {
    if is_tiktoken_path(path) {
        tiktoken::from_file(path)
    } else {
        huggingface::from_file(path)
    }
}

fn is_tiktoken_path(path: &Path) -> bool {
    path.file_name().and_then(|name| name.to_str()) == Some("tiktoken.model")
        || path.extension().and_then(|extension| extension.to_str()) == Some("tiktoken")
}
