//! Text as it is spoken: cut into sentences as it is written, each said on
//! its own, and what of it a listener has heard by a moment.

/// Words a sentence has at least, so a lone "Sure!" goes with the next; and
/// those past which one is cut at a comma.
const FEW: usize = 2;
const MANY: usize = 30;

/// A sentence's seconds a character, while it is still being synthesized.
const CHARACTER: f64 = 0.088;

/// Cuts text into sentences as it comes.
#[derive(Default)]
pub struct Sentences {
    rest: String,
}

/// Whether `c` is of a script written without spaces.
fn dense(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}')
}

/// The words of `text`: two letters of a script without spaces are one.
fn count(text: &str) -> usize {
    let of = |word: &str| match word.chars().filter(|&c| dense(c)).count() {
        0 => 1,
        n => n.div_ceil(2),
    };
    text.split_whitespace().map(of).sum()
}

impl Sentences {
    /// The sentences `text` completes.
    pub fn push(&mut self, text: &str) -> Vec<String> {
        self.rest.push_str(text);
        let mut out = Vec::new();
        while let Some(cut) = self.cut() {
            let after = self.rest.split_off(cut);
            let sentence = std::mem::replace(&mut self.rest, after);
            out.extend(spoken(&sentence));
        }
        out
    }

    /// What is left, the text having ended.
    pub fn finish(&mut self) -> Option<String> {
        spoken(&std::mem::take(&mut self.rest))
    }

    /// Where the first sentence ends: past a mark and the space behind it (a
    /// script without spaces needs none), so no number or name is split.
    fn cut(&self) -> Option<usize> {
        let mut at = self.rest.char_indices().peekable();
        while let Some((_, c)) = at.next() {
            let (ends, wide) = match c {
                '\n' => (true, true),
                '。' | '！' | '？' => (true, true),
                '；' | '，' | '：' | '、' => (false, true),
                '.' | '!' | '?' => (true, false),
                ',' | ';' | ':' => (false, false),
                _ => continue,
            };
            let mut ends = ends;
            let closes = |c: char| "\"')]”’」』）.!?,;:。！？，；：、".contains(c);
            while let Some(&(_, c)) = at.peek().filter(|(_, c)| closes(*c)) {
                ends |= ".!?。！？".contains(c);
                at.next();
            }
            let mut spaced = false;
            while at.peek().is_some_and(|(_, c)| c.is_whitespace()) {
                spaced = true;
                at.next();
            }
            let end = at.peek().map_or(self.rest.len(), |&(i, _)| i);
            if !spaced && !wide {
                continue;
            }
            let words = count(&self.rest[..end]);
            if words >= MANY || (ends && words >= FEW) {
                return Some(end);
            }
        }
        None
    }
}

/// `text` where there is something in it to say.
fn spoken(text: &str) -> Option<String> {
    let text = text.trim();
    text.chars().any(char::is_alphanumeric).then(|| text.into())
}

/// Sentences as one text: a space between two, none beside a script written
/// without.
pub fn join<'a>(parts: impl IntoIterator<Item = &'a str>) -> String {
    let mut out = String::new();
    for part in parts {
        let close = |c: char| dense(c) || "。！？，".contains(c);
        let tight =
            out.chars().next_back().is_none_or(close) || part.chars().next().is_none_or(dense);
        if !tight {
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

/// A sentence as it is played.
#[derive(Clone, Debug, PartialEq)]
pub struct Spoken {
    pub text: String,
    /// When it starts, and how long it is, in seconds.
    pub start: f64,
    pub seconds: f64,
}

impl Spoken {
    /// `text` from `start`, its length not yet known.
    #[must_use]
    pub fn new(text: String, start: f64) -> Spoken {
        let seconds = text.chars().count() as f64 * CHARACTER;
        Spoken {
            text,
            start,
            seconds,
        }
    }
}

/// The words heard by `until`: whole sentences, and of the one cut off the
/// share of its words that was.
#[must_use]
pub fn heard(words: &[Spoken], until: f64) -> String {
    let mut out: Vec<String> = Vec::new();
    for s in words {
        let share = ((until - s.start) / s.seconds.max(1e-6)).min(1.0);
        if share <= 0.0 {
            break;
        }
        if share >= 1.0 {
            out.push(s.text.clone());
            continue;
        }
        let some = |n: usize| (n as f64 * share) as usize;
        let part: String = if s.text.chars().any(dense) {
            s.text.chars().take(some(s.text.chars().count())).collect()
        } else {
            let words: Vec<&str> = s.text.split_whitespace().collect();
            words[..some(words.len())].join(" ")
        };
        if !part.is_empty() {
            out.push(part);
        }
    }
    join(out.iter().map(String::as_str))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_cut_where_a_sentence_ends_and_not_within_a_number() {
        let mut s = Sentences::default();
        assert_eq!(s.push("Sure! That is 12.50 dol"), Vec::<String>::new());
        assert_eq!(s.push("lars. And "), ["Sure! That is 12.50 dollars."]);
        assert_eq!(s.finish().as_deref(), Some("And"));
        assert_eq!(s.push("你好吗？我很好。"), ["你好吗？", "我很好。"]);
        assert_eq!(s.push("... \n"), Vec::<String>::new());
        assert_eq!(s.finish(), None);
        let long = "a word and ".repeat(11) + "then, more";
        assert_eq!(s.push(&long).len(), 1, "a long one is cut at a comma");
    }

    #[test]
    fn what_was_heard_is_whole_sentences_and_a_share_of_the_last() {
        let words = [("one two three four", 0.0, 4.0), ("five six", 4.0, 2.0)];
        let words = words.map(|(text, start, seconds)| Spoken {
            text: text.into(),
            start,
            seconds,
        });
        assert_eq!(heard(&words, 5.0), "one two three four five");
        assert_eq!(heard(&words, 0.5), "");
        assert_eq!(heard(&words, 9.0), "one two three four five six");
        assert_eq!(join(["你好。", "我很好", "ok"]), "你好。我很好ok");
    }
}
