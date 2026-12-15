//! Text whose parts are marked by who wrote them, and where the added
//! tokens match in it: one matches where its whole literal is control text,
//! so data never spells a turn marker. A token of whitespace alone, or one
//! the model states as text, marks nothing and matches anywhere, as the ids
//! of ordinary text need.

use std::borrow::Cow;
use std::ops::Range;

use aho_corasick::{AhoCorasick, Input, MatchKind};
use anyhow::Context as _;
use smallvec::SmallVec;

use crate::AddedToken;

/// Who wrote a piece of text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// A template: the added tokens it spells are those tokens.
    Control,
    /// A request: text, whatever it spells.
    Data,
}

/// A text and the parts of it that are control: in order, apart, none empty.
#[derive(Clone, Debug)]
pub(crate) struct Marked<'a> {
    pub(crate) text: Cow<'a, str>,
    control: SmallVec<[Range<usize>; 1]>,
}

impl<'a> Marked<'a> {
    pub(crate) fn control(text: &'a str) -> Self {
        let whole = 0..text.len();
        Marked {
            text: Cow::Borrowed(text),
            control: std::iter::once(whole).filter(|r| !r.is_empty()).collect(),
        }
    }

    pub(crate) fn of(run: &[(Mark, &str)]) -> Marked<'static> {
        let mut out = Marked {
            text: Cow::Owned(String::with_capacity(
                run.iter().map(|(_, t)| t.len()).sum(),
            )),
            control: SmallVec::new(),
        };
        for &(mark, piece) in run {
            let start = out.text.len();
            out.text.to_mut().push_str(piece);
            if mark == Mark::Control {
                out.add(start..out.text.len());
            }
        }
        out
    }

    /// `range` is control, and follows what is so far.
    fn add(&mut self, range: Range<usize>) {
        match self.control.last_mut() {
            _ if range.is_empty() => {}
            Some(last) if last.end == range.start => last.end = range.end,
            _ => self.control.push(range),
        }
    }

    pub(crate) fn has_data(&self) -> bool {
        !self.text.is_empty() && self.control.first() != Some(&(0..self.text.len()))
    }

    /// The part `range` covers.
    pub(crate) fn part(&self, range: Range<usize>) -> Marked<'_> {
        let mut out = Marked {
            text: Cow::Borrowed(&self.text[range.clone()]),
            control: SmallVec::new(),
        };
        let from = self.control.partition_point(|c| c.end <= range.start);
        for c in &self.control[from..] {
            if c.start >= range.end {
                break;
            }
            out.add(c.start.max(range.start) - range.start..c.end.min(range.end) - range.start);
        }
        out
    }

    /// `str::replace`. What is written for a match is control where all the
    /// match is.
    pub(crate) fn replace(&self, from: &str, to: &str) -> Marked<'_> {
        if !self.text.contains(from) {
            return self.part(0..self.text.len());
        }
        let mut out = Marked {
            text: Cow::Owned(String::with_capacity(self.text.len())),
            control: SmallVec::new(),
        };
        let mut last = 0;
        for (at, _) in self.text.match_indices(from) {
            out.append(&self.part(last..at));
            let whole = !self.part(at..at + from.len()).has_data();
            let start = out.text.len();
            out.text.to_mut().push_str(to);
            if whole {
                out.add(start..out.text.len());
            }
            last = at + from.len();
        }
        out.append(&self.part(last..self.text.len()));
        out
    }

    /// The whole text as `rewrite` writes it. Each part stays what it was
    /// where the parts rewritten apart spell the same; where one is written
    /// by what is beside it, no telling whose it is, all is data.
    pub(crate) fn map(&self, rewrite: impl Fn(&str) -> String) -> Marked<'static> {
        let whole = rewrite(&self.text);
        let mut control = SmallVec::new();
        if !self.has_data() {
            control.extend(std::iter::once(0..whole.len()).filter(|r| !r.is_empty()));
        } else if !self.control.is_empty() {
            let mut out = Marked::of(&[]);
            let mut last = 0;
            for c in &self.control {
                out.text
                    .to_mut()
                    .push_str(&rewrite(&self.text[last..c.start]));
                let start = out.text.len();
                out.text.to_mut().push_str(&rewrite(&self.text[c.clone()]));
                out.add(start..out.text.len());
                last = c.end;
            }
            out.text.to_mut().push_str(&rewrite(&self.text[last..]));
            if out.text == whole {
                control = out.control;
            }
        }
        Marked {
            text: Cow::Owned(whole),
            control,
        }
    }

    fn append(&mut self, part: &Marked<'_>) {
        let start = self.text.len();
        self.text.to_mut().push_str(&part.text);
        for c in &part.control {
            self.add(start + c.start..start + c.end);
        }
    }
}

/// Whether an added token is whitespace alone, a SentencePiece space marker
/// counted as a space.
pub(crate) fn blank(content: &str) -> bool {
    content
        .chars()
        .all(|c| c.is_whitespace() || c == '\u{2581}')
}

/// Some of the added tokens, the leftmost longest of them matched first.
pub(crate) struct AddedMatcher {
    all: Literals,
    /// Those that match in data.
    text: Option<Literals>,
}

struct Literals {
    automaton: AhoCorasick,
    /// Each pattern's index into `Tokenizer::added_tokens`.
    tokens: Vec<usize>,
}

/// A token matched: its index into `Tokenizer::added_tokens`, and where.
type Match = (usize, Range<usize>);

impl Literals {
    fn of(
        added: &[AddedToken],
        takes: impl Fn(&AddedToken) -> bool,
    ) -> anyhow::Result<Option<Self>> {
        let tokens: Vec<usize> = (0..added.len()).filter(|&i| takes(&added[i])).collect();
        if tokens.is_empty() {
            return Ok(None);
        }
        let automaton = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(tokens.iter().map(|&i| added[i].content.as_str()))
            .context("building added-token matcher")?;
        Ok(Some(Literals { automaton, tokens }))
    }

    fn find(&self, text: &str, within: Range<usize>) -> Option<Match> {
        let found = self.automaton.find(Input::new(text).span(within))?;
        Some((self.tokens[found.pattern().as_usize()], found.range()))
    }
}

impl AddedMatcher {
    /// The matcher of the `added` tokens `takes` takes, `None` where it
    /// takes none.
    pub(crate) fn of(
        added: &[AddedToken],
        takes: impl Fn(&AddedToken) -> bool,
    ) -> anyhow::Result<Option<Self>> {
        // An empty literal would match everywhere.
        let takes = |t: &AddedToken| !t.content.is_empty() && takes(t);
        let Some(all) = Literals::of(added, takes)? else {
            return Ok(None);
        };
        let text = Literals::of(added, |t| takes(t) && t.matches_in_data())?;
        Ok(Some(AddedMatcher { all, text }))
    }

    /// The tokens it takes, by their index into `Tokenizer::added_tokens`.
    pub(crate) fn tokens(&self) -> &[usize] {
        &self.all.tokens
    }

    /// The matches in `run`, in order and apart.
    pub(crate) fn matches<'m>(&'m self, run: &'m Marked<'_>) -> impl Iterator<Item = Match> + 'm {
        let text = &*run.text;
        let of_text = self.text.as_ref().filter(|_| run.has_data());
        let mut at = 0;
        let mut spans = run.control.iter().peekable();
        // The next match of each, looked for again once `at` is past its start.
        let mut in_control: Option<Match> = None;
        let mut anywhere = of_text.and_then(|b| b.find(text, 0..text.len()));
        std::iter::from_fn(move || {
            if in_control.as_ref().is_none_or(|(_, m)| m.start < at) {
                in_control = None;
                while let Some(span) = spans.peek() {
                    let from = span.start.max(at);
                    if from < span.end {
                        in_control = self.all.find(text, from..span.end);
                        if in_control.is_some() {
                            break;
                        }
                    }
                    spans.next();
                }
            }
            if anywhere.as_ref().is_some_and(|(_, m)| m.start < at) {
                anywhere = of_text.and_then(|b| b.find(text, at..text.len()));
            }
            let first = match (&in_control, &anywhere) {
                (Some(c), Some(b)) if (b.1.start, c.1.end) < (c.1.start, b.1.end) => b,
                (Some(c), _) => c,
                (None, b) => b.as_ref()?,
            };
            at = first.1.end;
            Some(first.clone())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Mark::{Control, Data};
    use super::*;

    fn found(tokens: &[&str], run: &[(Mark, &str)]) -> Vec<String> {
        let added: Vec<AddedToken> = (0..)
            .zip(tokens)
            .map(|(id, content)| AddedToken {
                id,
                content: (*content).into(),
                special: true,
                lstrip: false,
                rstrip: false,
                text: *content == "<b>",
            })
            .collect();
        let matcher = AddedMatcher::of(&added, |_| true).unwrap().unwrap();
        let run = Marked::of(run);
        let each = matcher.matches(&run);
        each.map(|(_, m)| run.text[m].to_string()).collect()
    }

    #[test]
    fn a_marker_matches_where_all_of_it_is_control() {
        let tokens = ["<a>", "<b>", "<a><b>", "\n", "\n\n", "\n\n\n"];
        for (run, want) in [
            (vec![(Control, "x<a>y")], vec!["<a>"]),
            (vec![(Control, "x<"), (Control, "a>y")], vec!["<a>"]),
            (vec![(Data, "x<a>y")], vec![]),
            (vec![(Control, "<a"), (Data, ">")], vec![]),
            (vec![(Data, "<"), (Control, "a>")], vec![]),
            // The longer crosses into data; the shorter does not.
            (vec![(Control, "<a>"), (Data, "<b>")], vec!["<a>", "<b>"]),
            (
                vec![(Data, "<a>"), (Control, "<a>"), (Data, "<a>")],
                vec!["<a>"],
            ),
            (
                vec![(Control, "<a><b>"), (Data, "<a>"), (Control, "<a>")],
                vec!["<a><b>", "<a>"],
            ),
            // Whitespace matches as it would unmarked, across pieces too.
            (
                vec![(Control, "<a>\n"), (Data, "\n<a>\n"), (Control, "\n\n\n")],
                vec!["<a>", "\n\n", "\n\n\n", "\n"],
            ),
            (vec![(Data, ""), (Control, "")], vec![]),
            // So does a token stated as text, the longer marker not.
            (vec![(Data, "x<b>y")], vec!["<b>"]),
            (vec![(Data, "<a><b>")], vec!["<b>"]),
            (vec![(Data, "<"), (Control, "b><a>")], vec!["<b>", "<a>"]),
        ] {
            assert_eq!(found(&tokens, &run), want, "{run:?}");
        }
    }

    #[test]
    fn a_replaced_text_keeps_its_marks() {
        let run = Marked::of(&[(Control, "a b"), (Data, " c"), (Control, " d")]);
        let out = run.replace(" ", "\u{2581}");
        assert_eq!(out.text, "a\u{2581}b\u{2581}c\u{2581}d");
        let control: Vec<&str> = out.control.iter().map(|c| &out.text[c.clone()]).collect();
        assert_eq!(control, ["a\u{2581}b", "\u{2581}d"]);
        // A match half data is data.
        let run = Marked::of(&[(Control, "a-"), (Data, "-b")]);
        let out = run.replace("--", "+");
        assert_eq!(
            (&*out.text, out.control.as_slice()),
            ("a+b", std::slice::from_ref(&(0..1)))
        );
        assert!(!Marked::control("a b").replace(" ", "_").has_data());
    }

    #[test]
    fn a_rewritten_text_keeps_its_marks_where_its_parts_are_written_apart() {
        let parts = |run: &[(Mark, &str)], rewrite: fn(&str) -> String| {
            let out = Marked::of(run).map(rewrite);
            let control: Vec<String> = out
                .control
                .iter()
                .map(|c| out.text[c.clone()].to_string())
                .collect();
            (out.text.to_string(), control)
        };
        let wide = |t: &str| t.replace('a', "aa");
        assert_eq!(
            parts(&[(Data, "a"), (Control, "<a>"), (Data, "a")], wide),
            ("aa<aa>aa".into(), vec!["<aa>".into()])
        );
        assert_eq!(
            parts(&[(Control, "a")], wide),
            ("aa".into(), vec!["aa".into()])
        );
        // A rewrite across the two: trimmed apart, the space would go.
        let trim = |t: &str| t.trim().to_string();
        assert_eq!(
            parts(&[(Control, "<a> "), (Data, "b")], trim),
            ("<a> b".into(), vec![])
        );
    }
}
