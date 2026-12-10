use std::sync::OnceLock;

use unicode_normalization::UnicodeNormalization;

use crate::bpe::BpeTable;

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

fn is_bert_control(c: char) -> bool {
    if matches!(c, '\t' | '\n' | '\r') {
        return false;
    }
    c.is_control()
}

fn is_bert_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r') || c.is_whitespace()
}

fn is_bert_punctuation(c: char) -> bool {
    static PUNCT: OnceLock<fancy_regex::Regex> = OnceLock::new();
    if c.is_ascii() {
        return c.is_ascii_punctuation();
    }
    let re = PUNCT.get_or_init(|| fancy_regex::Regex::new(r"^\p{P}$").expect("valid regex"));
    let mut buf = [0u8; 4];
    re.is_match(c.encode_utf8(&mut buf)).unwrap_or(false)
}

fn is_combining_mark(c: char) -> bool {
    static MN: OnceLock<fancy_regex::Regex> = OnceLock::new();
    if c.is_ascii() {
        return false;
    }
    let re = MN.get_or_init(|| fancy_regex::Regex::new(r"^\p{Mn}$").expect("valid regex"));
    let mut buf = [0u8; 4];
    re.is_match(c.encode_utf8(&mut buf)).unwrap_or(false)
}

pub(crate) fn bert_normalize(
    text: &str,
    clean_text: bool,
    handle_chinese_chars: bool,
    strip_accents: bool,
    lowercase: bool,
) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let mut ch = c;
        if clean_text {
            if ch == '\0' || ch == '\u{FFFD}' || is_bert_control(ch) {
                continue;
            }
            if is_bert_whitespace(ch) {
                ch = ' ';
            }
        }
        if handle_chinese_chars && is_cjk(ch) {
            out.push(' ');
            out.push(ch);
            out.push(' ');
            continue;
        }
        if lowercase {
            for lc in ch.to_lowercase() {
                if strip_accents {
                    for d in lc.nfd() {
                        if !is_combining_mark(d) {
                            out.push(d);
                        }
                    }
                } else {
                    out.push(lc);
                }
            }
        } else if strip_accents {
            for d in ch.nfd() {
                if !is_combining_mark(d) {
                    out.push(d);
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub(crate) fn bert_pre_tokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for chunk in text.split_whitespace() {
        let mut start = None;
        for (i, ch) in chunk.char_indices() {
            if is_bert_punctuation(ch) {
                if let Some(s) = start.take() {
                    out.push(&chunk[s..i]);
                }
                out.push(&chunk[i..i + ch.len_utf8()]);
            } else if start.is_none() {
                start = Some(i);
            }
        }
        if let Some(s) = start {
            out.push(&chunk[s..]);
        }
    }
    out
}

pub(crate) fn wordpiece_encode_word(
    word: &str,
    bpe: &BpeTable,
    prefix: &str,
    unk_id: u32,
    max_input_chars: usize,
    out: &mut Vec<u32>,
) {
    if word.is_empty() {
        return;
    }
    if word.chars().count() > max_input_chars {
        out.push(unk_id);
        return;
    }
    let start_len = out.len();
    let mut start = 0;
    let mut buf = String::new();
    while start < word.len() {
        let mut end = word.len();
        let mut matched = None;
        while end > start {
            let candidate = if start == 0 {
                &word[start..end]
            } else {
                buf.clear();
                buf.push_str(prefix);
                buf.push_str(&word[start..end]);
                buf.as_str()
            };
            if let Some(id) = bpe.bytes_to_id(candidate.as_bytes()) {
                matched = Some((id, end));
                break;
            }
            // Step back one Unicode scalar value.
            end = word[..end]
                .char_indices()
                .next_back()
                .map_or(start, |(idx, _)| idx);
        }
        if let Some((id, next_start)) = matched {
            out.push(id);
            start = next_start;
        } else {
            out.truncate(start_len);
            out.push(unk_id);
            return;
        }
    }
}

pub(crate) fn wordpiece_decode_cleanup(text: String) -> String {
    text.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
}
