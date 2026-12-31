//! A long text in the pieces a small model speaks well, as its release cuts
//! one: whole sentences while they stay within so many tokens, a sentence
//! past them at its clauses, and a clause past them where a word ends.

use serde::Deserialize;

/// The most tokens of a piece, and the seconds of silence after one: after
/// one of no more than `few` words, `after_few`. Where `own`, a text in no
/// clip's voice is cut so too, the later pieces in the first one's voice.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Chunk {
    pub tokens: usize,
    pub pause: f32,
    pub few: usize,
    pub after_few: f32,
    #[serde(default)]
    pub own: bool,
}

const ENDS: &str = ".!?。！？；;";
const CLAUSES: &str = ",，、；;：:";
const CLOSES: &str = "\"'”’)]}）】》」』";

/// Whether `text` is written without spaces between its words.
fn unspaced(text: &str) -> bool {
    text.chars().any(|c| {
        matches!(c, '\u{4e00}'..='\u{9fff}' | '\u{3400}'..='\u{4dbf}' | '\u{3040}'..='\u{30ff}' | '\u{ac00}'..='\u{d7af}')
    })
}

/// `text` cut after each of `marks` and what closes behind it.
fn cut_at<'t>(text: &'t str, marks: &str) -> Vec<&'t str> {
    let mut out = Vec::new();
    let mut from = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        if !marks.contains(c) {
            continue;
        }
        let mut end = at + c.len_utf8();
        while let Some((at, c)) = chars.next_if(|(_, c)| CLOSES.contains(*c)) {
            end = at + c.len_utf8();
        }
        out.push(text[from..end].trim());
        from = end;
    }
    out.push(text[from..].trim());
    out.retain(|piece| !piece.is_empty());
    out
}

impl Chunk {
    /// The pieces `text` is spoken in, `count` the tokens a text is; one
    /// that is one piece as it was written.
    pub fn cut(&self, text: &str, count: &dyn Fn(&str) -> usize) -> Vec<String> {
        let mut whole = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let last = whole.chars().last();
        if unspaced(&whole) {
            if last.is_some_and(|c| !ENDS.contains(c)) {
                whole.push('。');
            }
        } else {
            if let Some(first) = whole.chars().next() {
                let upper: String = first.to_uppercase().collect();
                whole.replace_range(..first.len_utf8(), &upper);
            }
            if last.is_some_and(char::is_alphanumeric) {
                whole.push('.');
            }
        }
        let mut parts: Vec<&str> = Vec::new();
        for sentence in cut_at(&whole, ENDS) {
            if count(sentence) <= self.tokens {
                parts.push(sentence);
                continue;
            }
            for clause in cut_at(sentence, CLAUSES) {
                self.within(clause, count, &mut parts);
            }
        }
        let mut chunks: Vec<String> = Vec::new();
        let mut held = 0;
        for part in parts {
            let more = count(part);
            match chunks.last_mut() {
                Some(chunk) if held + more <= self.tokens => {
                    if !unspaced(chunk) && !unspaced(part) {
                        chunk.push(' ');
                    }
                    chunk.push_str(part);
                    held = count(chunk);
                }
                _ => {
                    chunks.push(part.to_string());
                    held = more;
                }
            }
        }
        if chunks.len() > 1 {
            chunks
        } else {
            vec![text.to_string()]
        }
    }

    /// `text` in pieces of no more tokens than one holds, each cut at a mark
    /// or a space among its last characters where one is.
    fn within<'t>(&self, text: &'t str, count: &dyn Fn(&str) -> usize, out: &mut Vec<&'t str>) {
        let mut rest = text.trim();
        while !rest.is_empty() {
            if count(rest) <= self.tokens {
                out.push(rest);
                return;
            }
            let ends: Vec<usize> = rest
                .char_indices()
                .map(|(at, c)| at + c.len_utf8())
                .collect();
            let fits = ends.partition_point(|&end| count(rest[..end].trim()) <= self.tokens);
            let fits = fits.max(1);
            let parts = |c: char| c == ' ' || ENDS.contains(c) || CLAUSES.contains(c);
            let near = rest[..ends[fits - 1]].char_indices().rev().take(24);
            let end = near
                .filter(|(_, c)| parts(*c))
                .map(|(at, c)| at + c.len_utf8())
                .find(|&end| !rest[..end].trim().is_empty())
                .unwrap_or(ends[fits - 1]);
            out.push(rest[..end].trim());
            rest = rest[end..].trim();
        }
    }

    /// The seconds of silence after `chunk`.
    #[must_use]
    pub fn pause_after(&self, chunk: &str) -> f32 {
        if chunk.split_whitespace().count() <= self.few {
            self.after_few
        } else {
            self.pause
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_text_is_cut_at_its_sentences_then_its_clauses_then_its_words() {
        let by = Chunk {
            tokens: 5,
            pause: 0.24,
            few: 4,
            after_few: 0.4,
            own: false,
        };
        let words = |text: &str| text.split_whitespace().count();
        let cut = |text: &str| by.cut(text, &words);
        assert_eq!(cut("one two  three"), ["one two  three"]);
        assert_eq!(
            cut("one two. three \"four.\" five six seven"),
            ["One two. three \"four.\"", "five six seven."]
        );
        assert_eq!(
            cut("a b c, d e f g h i j k"),
            ["A b c,", "d e f g h", "i j k."]
        );
        let each = |text: &str| text.chars().count();
        assert_eq!(
            by.cut("你好。再见吧。好的", &each),
            ["你好。", "再见吧。", "好的。"]
        );
        assert_eq!(by.pause_after("One two."), 0.4);
    }
}
