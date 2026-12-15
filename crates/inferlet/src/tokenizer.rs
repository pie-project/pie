//! Token text on the guest side: a special token found by its literal, and
//! sampled tokens decoded to text as they come.
//!
//! `tokenizer.wit` has no name lookup; [`token_id`] finds the token whose
//! bytes spell a literal: among the special tokens first, then the whole
//! vocabulary (a template's markers, `<think>` say, are often added tokens
//! not flagged special).

use std::sync::OnceLock;

/// The id of the one token that spells `literal` (`"<|im_start|>"`,
/// `"<think>"`), if the model's tokenizer has one: a special token first,
/// then the one token the tokenizer encodes it to, then any token of the
/// vocabulary (a scan of it: milliseconds on a large vocabulary, so last).
#[must_use]
pub fn token_id(literal: &str) -> Option<u32> {
    special_id(literal)
        .or_else(|| encoded_id(literal))
        .or_else(|| {
            let candidates = crate::model::tokens_with_prefix(literal.as_bytes());
            let bytes = crate::model::token_bytes(&candidates);
            candidates
                .into_iter()
                .zip(bytes)
                .find(|(_, b)| b.as_slice() == literal.as_bytes())
                .map(|(id, _)| id)
        })
}

/// The token `literal` encodes to, where it encodes to one that spells it.
fn encoded_id(literal: &str) -> Option<u32> {
    match crate::model::encode(literal).as_slice() {
        &[id] if crate::model::token_bytes(&[id]).first()?.as_slice() == literal.as_bytes() => {
            Some(id)
        }
        _ => None,
    }
}

/// The id of the token the model gives `role` (`"pad"`, `"bos"`...), refused
/// by role when the model gives that role none: the model states its roles,
/// and a guest never guesses one from a literal.
pub fn role(role: &str) -> Result<u32, String> {
    crate::model::role(role)
        .ok_or_else(|| format!("this model's tokenizer gives no token the role `{role}`"))
}

/// The id of the special token that spells `literal`, if the model's
/// tokenizer has one.
#[must_use]
pub fn special_id(literal: &str) -> Option<u32> {
    static SPECIALS: OnceLock<Vec<(Vec<u8>, u32)>> = OnceLock::new();
    let specials = SPECIALS.get_or_init(|| {
        crate::model::special_tokens()
            .into_iter()
            .map(|token| (token.bytes, token.id))
            .collect()
    });
    find_special(specials, literal)
}

fn find_special(specials: &[(Vec<u8>, u32)], literal: &str) -> Option<u32> {
    specials
        .iter()
        .find(|(bytes, _)| bytes.as_slice() == literal.as_bytes())
        .map(|&(_, id)| id)
}

/// Sampled tokens to text, a token at a time, for a tokenizer whose tokens
/// stand for raw bytes (byte-level BPE): each token's bytes are appended,
/// and what forms whole UTF-8 goes out. A sequence that can never be UTF-8
/// goes out as U+FFFD; one cut short waits for the bytes that finish it.
/// Special tokens go out as their literals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextDecoder {
    pending: Vec<u8>,
}

impl TextDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The text `tokens` complete, their bytes asked of the host.
    pub fn feed(&mut self, tokens: &[u32]) -> String {
        if tokens.is_empty() {
            return String::new();
        }
        let bytes: Vec<u8> = crate::model::token_bytes(tokens).concat();
        self.feed_bytes(&bytes)
    }

    /// The text `bytes` complete.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        drain(&mut self.pending, false)
    }

    /// Whatever is held, as text however it reads: the stream ended.
    pub fn finish(&mut self) -> String {
        drain(&mut self.pending, true)
    }

    pub fn reset(&mut self) {
        self.pending.clear();
    }
}

fn drain(pending: &mut Vec<u8>, finish: bool) -> String {
    let mut output = Vec::with_capacity(pending.len());
    let mut consumed = 0;
    while consumed < pending.len() {
        match std::str::from_utf8(&pending[consumed..]) {
            Ok(_) => {
                output.extend_from_slice(&pending[consumed..]);
                consumed = pending.len();
            }
            Err(error) => {
                let valid_end = consumed + error.valid_up_to();
                output.extend_from_slice(&pending[consumed..valid_end]);
                consumed = valid_end;
                match error.error_len() {
                    Some(len) => {
                        output.extend_from_slice("\u{FFFD}".as_bytes());
                        consumed += len;
                    }
                    None => break,
                }
            }
        }
    }
    pending.drain(..consumed);
    if finish && !pending.is_empty() {
        output.extend_from_slice(String::from_utf8_lossy(pending).as_bytes());
        pending.clear();
    }
    String::from_utf8(output).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_special_is_found_by_its_literal() {
        let specials = vec![(b"<|im_start|>".to_vec(), 7), (b"<think>".to_vec(), 9)];
        assert_eq!(find_special(&specials, "<think>"), Some(9));
        assert_eq!(find_special(&specials, "<|im_end|>"), None);
    }

    #[test]
    fn text_waits_for_the_bytes_that_finish_a_character() {
        let mut d = TextDecoder::new();
        let e = "é".as_bytes();
        assert_eq!(d.feed_bytes(b"caf"), "caf");
        assert_eq!(d.feed_bytes(&e[..1]), "");
        assert_eq!(d.feed_bytes(&e[1..]), "é");
        assert_eq!(d.feed_bytes(&[0xff, b'x']), "\u{FFFD}x");
        assert_eq!(d.feed_bytes(&e[..1]), "");
        assert_eq!(d.finish(), "\u{FFFD}");
        assert_eq!(d.finish(), "");
    }
}
