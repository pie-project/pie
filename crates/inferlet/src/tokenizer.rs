//! Token text on the guest side: a special token found by its literal, and
//! sampled tokens decoded to text as they come.
//!
//! [`token_id`] is of the model's only tokenizer. It finds the token whose
//! bytes spell a literal: among the special tokens first, then the whole
//! vocabulary (a template's markers, `<think>` say, are often added tokens
//! not flagged special).

use std::sync::OnceLock;

/// One of the model's tokenizers, [`get`] by the name the model gives it.
pub use crate::pie::inferlet::tokenizer::Handle as Tokenizer;
pub use crate::pie::inferlet::tokenizer::{Piece, get, list};

/// The model's only tokenizer. A model of none or of several is refused,
/// its tokenizers named.
pub fn only() -> Result<Tokenizer, String> {
    let names = list();
    let [name] = &names[..] else {
        return Err(if names.is_empty() {
            "this model has no tokenizer".into()
        } else {
            format!("this model has the tokenizers {names:?}: ask for one by name")
        });
    };
    get(name).ok_or_else(|| format!("this model lists the tokenizer `{name}` and gives none"))
}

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

/// A token on its own, as a logprob names it: its text, U+FFFD in it where
/// it holds only part of a character, and the exact bytes it stands for.
/// The tokens' bytes joined are the reply's: no first space is dropped, as
/// the host's `decode` of one token may.
#[must_use]
pub fn token_text(id: u32) -> (String, Vec<u8>) {
    named(crate::model::token_bytes(&[id]).concat())
}

fn named(bytes: Vec<u8>) -> (String, Vec<u8>) {
    (String::from_utf8_lossy(&bytes).into_owned(), bytes)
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

/// Sampled tokens to text, a token at a time: the bytes each token stands
/// for are appended, and what forms whole UTF-8 goes out. A sequence that
/// can never be UTF-8 goes out as U+FFFD; one cut short waits for the bytes
/// that finish it. Special tokens go out as their literals.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextDecoder {
    pending: Vec<u8>,
    /// A token's bytes have been fed: the text's start is past.
    started: bool,
}

impl TextDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The text `tokens` complete, their bytes asked of the host. Where the
    /// tokens spell UTF-8, the feeds and [`Self::finish`] give what the
    /// host's `decode` of them all gives: a tokenizer that drops a text's
    /// first space (Llama 2's) drops it here, and keeps every later one.
    pub fn feed(&mut self, tokens: &[u32]) -> String {
        self.feed_over(
            tokens,
            |tokens| crate::model::token_bytes(tokens).concat(),
            |tokens| crate::model::decode(tokens).unwrap_or_default(),
        )
    }

    /// [`Self::feed`] over a tokenizer's `token_bytes` and `decode`.
    fn feed_over(
        &mut self,
        tokens: &[u32],
        token_bytes: impl FnOnce(&[u32]) -> Vec<u8>,
        decode: impl FnOnce(&[u32]) -> String,
    ) -> String {
        if tokens.is_empty() {
            return String::new();
        }
        let bytes = token_bytes(tokens);
        let dropped = !self.started && bytes.starts_with(b" ") && {
            let whole = String::from_utf8_lossy(&bytes);
            let spaces = |text: &str| text.len() - text.trim_start_matches(' ').len();
            spaces(&decode(tokens)) < spaces(&whole)
        };
        self.started |= !bytes.is_empty();
        self.feed_bytes(&bytes[usize::from(dropped)..])
    }

    /// The text `bytes` complete, each kept.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> String {
        self.started |= !bytes.is_empty();
        self.pending.extend_from_slice(bytes);
        drain(&mut self.pending, false)
    }

    /// Whatever is held, as text however it reads: the stream ended.
    pub fn finish(&mut self) -> String {
        drain(&mut self.pending, true)
    }

    pub fn reset(&mut self) {
        self.pending.clear();
        self.started = false;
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
    use serde_json::json;
    use tokenizer::{Specials, Tokenizer};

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

    /// The pieces of these tests' SentencePiece-style vocabularies, after
    /// three special tokens and the 256 bytes.
    const PIECES: [&str; 5] = ["Hello", " world", " ", " Hi", "!"];

    /// Llama 2's style of vocabulary, which `drops` a text's first space
    /// when it decodes one, or Gemma's.
    fn sentencepiece(drops: bool) -> Tokenizer {
        let names = ["<unk>", "<s>", "</s>"].map(String::from).into_iter();
        let bytes = (0..=255u8).map(|b| format!("<0x{b:02X}>"));
        let pieces = PIECES.iter().map(|p| p.replace(' ', "\u{2581}"));
        let vocab: serde_json::Map<_, _> = (names.chain(bytes).chain(pieces).enumerate())
            .map(|(id, piece)| (piece, json!(id)))
            .collect();
        let replace = |from: &str, to: &str| json!({"type": "Replace", "pattern": {"String": from}, "content": to});
        let mut normalizer = replace(" ", "\u{2581}");
        let mut decoders = vec![
            replace("\u{2581}", " "),
            json!({"type": "ByteFallback"}),
            json!({"type": "Fuse"}),
        ];
        let mut pre_tokenizer = json!({"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false});
        if drops {
            let prepend = json!({"type": "Prepend", "prepend": "\u{2581}"});
            normalizer = json!({"type": "Sequence", "normalizers": [prepend, normalizer]});
            decoders.push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
            pre_tokenizer = serde_json::Value::Null;
        }
        read(&json!({
            "added_tokens": [special(0, "<unk>"), special(1, "<s>"), special(2, "</s>")],
            "normalizer": normalizer,
            "pre_tokenizer": pre_tokenizer,
            "decoder": {"type": "Sequence", "decoders": decoders},
            "model": {"type": "BPE", "unk_token": "<unk>", "fuse_unk": true,
                "byte_fallback": true, "vocab": vocab, "merges": []}
        }))
    }

    fn special(id: u32, content: &str) -> serde_json::Value {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": true})
    }

    fn read(json: &serde_json::Value) -> Tokenizer {
        json.to_string().parse().unwrap()
    }

    /// `ids` fed one at a time, over `t` as the host answers for it.
    fn streamed(t: &Tokenizer, d: &mut TextDecoder, ids: &[u32]) -> String {
        let bytes = |ids: &[u32]| {
            let each = ids.iter().filter_map(|&id| t.id_to_text(id));
            each.flat_map(std::borrow::Cow::into_owned).collect()
        };
        let mut text = String::new();
        for &id in ids {
            text += &d.feed_over(&[id], bytes, |ids| t.decode(ids, Specials::Keep));
        }
        text + &d.finish()
    }

    #[test]
    fn a_stream_reads_as_the_whole_decoded() {
        let byte = |b: u8| 3 + u32::from(b);
        let [hello, world, space, hi, bang] = [259, 260, 261, 262, 263];
        let split: Vec<u32> = "\u{5317}\u{1f321}".bytes().map(byte).collect();
        let replies = [
            vec![hello, world, bang],
            vec![hi, world, space, hello, hi],
            vec![space, space, hi],
            vec![byte(b' '), hi],
            vec![byte(b'\n'), hi, world],
            [vec![hi], split.clone(), vec![world]].concat(),
            [split, vec![hi]].concat(),
            vec![2, hi, world],
        ];
        for drops in [true, false] {
            let t = sentencepiece(drops);
            for ids in &replies {
                let mut d = TextDecoder::new();
                let whole = t.decode(ids, Specials::Keep);
                assert_eq!(streamed(&t, &mut d, ids), whole, "{drops} {ids:?}");
                // Another text of the same decoder starts over.
                d.reset();
                assert_eq!(streamed(&t, &mut d, ids), whole, "{drops} {ids:?}");
            }
        }
        let t = sentencepiece(true);
        let text = |ids: &[u32]| streamed(&t, &mut TextDecoder::new(), ids);
        assert_eq!(text(&replies[0]), "Hello world!");
        assert_eq!(text(&replies[1]), "Hi world Hello Hi");
        assert_eq!(text(&replies[5]), "Hi\u{5317}\u{1f321} world");
        assert_eq!(text(&replies[7]), "</s> Hi world");
    }

    #[test]
    fn the_tokens_logprobs_name_join_to_the_reply() {
        let byte = |b: u8| 3 + u32::from(b);
        let mut ids = vec![262, 260, 261, 259, 263];
        ids.extend("\u{5317}".bytes().map(byte));
        for drops in [true, false] {
            let t = sentencepiece(drops);
            let names = ids
                .iter()
                .map(|&id| named(t.id_to_text(id).unwrap().into_owned()));
            let (texts, bytes): (Vec<String>, Vec<Vec<u8>>) = names.unzip();
            assert_eq!(texts[..5], [" Hi", " world", " ", "Hello", "!"]);
            assert_eq!(texts[5..], ["\u{fffd}"; 3]);
            let joined = String::from_utf8(bytes.concat()).unwrap();
            let reply = t.decode(&ids, Specials::Keep);
            assert_eq!(joined, " Hi world Hello!\u{5317}");
            assert_eq!(
                joined.strip_prefix(if drops { " " } else { "" }),
                Some(&*reply)
            );
        }
    }

    #[test]
    fn a_byte_level_stream_keeps_its_first_space() {
        // The byte-level alphabet: a byte that prints is itself, any other
        // the next character from U+0100 on.
        let mut next = 0x100;
        let mut letter = |b: u32| match b {
            0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => char::from_u32(b).unwrap(),
            _ => {
                next += 1;
                char::from_u32(next - 1).unwrap()
            }
        };
        let mut vocab: serde_json::Map<_, _> = (0..256)
            .map(|b| (letter(b).to_string(), json!(b)))
            .collect();
        for (piece, id) in [("\u{120}Hi", 256), ("\u{120}world", 257), ("<|end|>", 258)] {
            vocab.insert(piece.into(), json!(id));
        }
        let level = |prefix: bool| json!({"type": "ByteLevel", "add_prefix_space": prefix, "trim_offsets": true, "use_regex": true});
        let t = read(&json!({
            "added_tokens": [special(258, "<|end|>")],
            "pre_tokenizer": level(false),
            "decoder": level(true),
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        }));
        let ids = [256, 257, 0xc3, 0xa9, 258];
        let text = streamed(&t, &mut TextDecoder::new(), &ids);
        assert_eq!(text, " Hi world\u{e9}<|end|>");
        assert_eq!(text, t.decode(&ids, Specials::Keep));
    }
}
