//! A text as F5-TTS reads one (`convert_char_to_pinyin`): Chinese in pinyin, a
//! space before each character of it; all else a character each, a space
//! before a word of Latin letters that follows another script's.

use inferlet::Result;
use pinyin::Reader;
use unicode_normalization::char::is_combining_mark;

/// Whether `text` holds what is read otherwise than it is written.
#[must_use]
pub fn holds(text: &str) -> bool {
    text.chars().any(|c| !latin(c) && c.is_alphabetic())
}

fn chinese(c: char) -> bool {
    ('\u{3100}'..='\u{9fff}').contains(&c)
}

fn latin(c: char) -> bool {
    matches!(c, 'A'..='Z' | 'a'..='z' | '\u{c0}'..='\u{2af}' | '\u{1d00}'..='\u{1d25}'
        | '\u{1d6b}'..='\u{1d77}' | '\u{1d79}'..='\u{1d9a}' | '\u{1e00}'..='\u{1eff}'
        | '\u{2c60}'..='\u{2c7b}' | '\u{2c7e}'..='\u{2c7f}' | '\u{a722}'..='\u{a76f}'
        | '\u{a771}'..='\u{a7ff}' | '\u{ab30}'..='\u{ab5a}' | '\u{ab60}'..='\u{ab68}'
        | '\u{fb00}'..='\u{fb06}')
}

/// The file the driver ships of Chinese words and how they are read.
pub const DICTIONARY: &str = "pinyin.bin";

/// The model's tokens of `text`: of each of [`spelled`], its space's where it has
/// none.
///
/// # Errors
///
/// The dictionary is not there, or does not read.
pub async fn encoded(text: &str) -> Result<Vec<u32>> {
    let packed = crate::shipped(DICTIONARY).await?;
    let by = Reader::unpacked(&packed).map_err(|why| why.to_string())?;
    let token = inferlet::tokenizer::token_id;
    let space = token(" ").ok_or("the model has no token of a space")?;
    let spelled = spelled(text, &by);
    Ok(spelled
        .iter()
        .map(|said| token(said).unwrap_or(space))
        .collect())
}

/// The model's characters of `text`, each its own, a Chinese one its syllable
/// (`zhong1`).
#[must_use]
pub fn spelled(text: &str, by: &Reader) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut before = None;
    for word in by.words(text) {
        let count = word.chars().count();
        if word.is_ascii() {
            let apart = before.is_some_and(|c: char| c.is_alphabetic() && !latin(c));
            if count > 1 && apart && word.starts_with(|c: char| c.is_ascii_alphanumeric()) {
                out.push(" ".into());
            }
            out.extend(word.chars().map(String::from));
        } else {
            // (a word of three-byte characters alone is read whole)
            let whole = (word.len() == 3 * count).then(|| by.read(word));
            for (i, c) in word.chars().enumerate() {
                if !chinese(c) {
                    out.push(
                        whole
                            .as_ref()
                            .map_or_else(|| c.into(), |read| read[i].clone()),
                    );
                    continue;
                }
                out.push(" ".into());
                match &whole {
                    Some(read) => out.push(read[i].clone()),
                    None => out.extend(by.read(&c.to_string())),
                }
            }
        }
        before = word
            .chars()
            .rev()
            .find(|&c| !is_combining_mark(c))
            .or(before);
    }
    out
}
