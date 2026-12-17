//! A prompt as the pieces a driver's template writes it from: what the
//! template writes itself ([`Mark::Control`]: turn markers, role names, the
//! words around a tool list) and what it was given ([`Mark::Data`]: message
//! text, tool definitions, results).
//!
//! The text of a run is encoded whole, never a piece at a time: a token may
//! straddle two pieces (the space a template writes joins the word after
//! it), and some tokenizers mark the first word of whatever they are handed.
//! A run ends where media stands, or where the template says a message
//! closes ([`Pieces::close`]). Where media stands is kept as it is written
//! ([`Encoded::media`]), so no token is searched for it.

/// Who wrote a piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// The template: its special tokens' literals are those tokens.
    Control,
    /// The request: text, whatever it spells. Only a token of whitespace
    /// alone is matched in it.
    Data,
}

/// A run's tokens by the model's only tokenizer: what
/// [`Pieces::try_encode`] takes in a driver.
///
/// # Errors
///
/// A model of no tokenizer or of several.
pub fn encode_marked(run: &[(Mark, &str)]) -> Result<Vec<u32>, String> {
    use crate::pie::inferlet::tokenizer as wit;
    let run: Vec<wit::Piece> = run
        .iter()
        .map(|&(mark, text)| wit::Piece {
            mark: match mark {
                Mark::Control => wit::Mark::Control,
                Mark::Data => wit::Mark::Data,
            },
            text: text.to_string(),
        })
        .collect();
    Ok(crate::tokenizer::only()?.encode_marked(&run))
}

/// An assistant's `text` as the pieces it was written by: a thinking block
/// that opens it and is closed has the template's markers around it, which a
/// client sends back inline. Any other `open` or `close` is text.
#[must_use]
pub fn answer<'a>(text: &'a str, open: &str, close: &str) -> Vec<(Mark, &'a str)> {
    let ahead = text.len() - text.trim_start().len();
    let start = ahead + open.len();
    let Some(length) = text[ahead..]
        .strip_prefix(open)
        .and_then(|block| block.find(close))
    else {
        return vec![(Mark::Data, text)];
    };
    let end = start + length;
    vec![
        (Mark::Data, &text[..ahead]),
        (Mark::Control, &text[ahead..start]),
        (Mark::Data, &text[start..end]),
        (Mark::Control, &text[end..end + close.len()]),
        (Mark::Data, &text[end + close.len()..]),
    ]
}

/// A media span as the template spells it: its tokens, of which the
/// `count` from `run` on are the run its pixels fill.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub tokens: Vec<u32>,
    pub run: u32,
}

impl From<Vec<u32>> for Span {
    /// `tokens`, every one of them the run.
    fn from(tokens: Vec<u32>) -> Span {
        Span { tokens, run: 0 }
    }
}

impl Span {
    /// `count` of `pad` between `prefix` and `suffix`.
    #[must_use]
    pub fn new(prefix: &[u32], pad: u32, count: u32, suffix: &[u32]) -> Span {
        let mut tokens = prefix.to_vec();
        tokens.extend(std::iter::repeat_n(pad, count as usize));
        tokens.extend_from_slice(suffix);
        Span {
            tokens,
            run: prefix.len() as u32,
        }
    }
}

#[derive(Clone, Debug)]
enum Run {
    Text(Vec<(Mark, String)>),
    /// Tokens no text spells.
    Tokens(Vec<u32>),
    /// A picture's span.
    Span(Span),
    /// A message ended here.
    Close,
}

/// The pieces so far, in order. Plain state.
#[derive(Clone, Debug, Default)]
pub struct Pieces {
    runs: Vec<Run>,
}

/// A prompt's tokens, where its messages end, and where its media's runs
/// start.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Encoded {
    pub tokens: Vec<u32>,
    /// The prefill's checkpoints.
    pub ends: Vec<u32>,
    /// Each span's run's first token, in the order the spans were written.
    pub media: Vec<u32>,
}

impl Pieces {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Text the template writes.
    pub fn control(&mut self, text: &str) -> &mut Self {
        self.push(Mark::Control, text)
    }

    /// A user's `text`, in which each of `switches` is the token it names
    /// (GLM's `/nothink`): a release documents them as a user's to write.
    pub fn user(&mut self, text: &str, switches: &[&str]) -> &mut Self {
        let mut rest = text;
        while let Some((at, switch)) = switches
            .iter()
            .filter_map(|switch| Some((rest.find(switch)?, *switch)))
            .min_by_key(|(at, _)| *at)
        {
            self.data(&rest[..at]).control(switch);
            rest = &rest[at + switch.len()..];
        }
        self.data(rest)
    }

    /// An assistant's `text`, its opening thinking block marked ([`answer`]).
    pub fn answer(&mut self, text: &str, open: &str, close: &str) -> &mut Self {
        for (mark, text) in answer(text, open, close) {
            self.push(mark, text);
        }
        self
    }

    /// Text the request gave.
    pub fn data(&mut self, text: &str) -> &mut Self {
        self.push(Mark::Data, text)
    }

    pub fn push(&mut self, mark: Mark, text: &str) -> &mut Self {
        if text.is_empty() {
            return self;
        }
        if let Some(Run::Text(run)) = self.runs.last_mut() {
            run.push((mark, text.to_string()));
        } else {
            self.runs.push(Run::Text(vec![(mark, text.to_string())]));
        }
        self
    }

    /// Tokens as they are.
    pub fn tokens(&mut self, tokens: Vec<u32>) -> &mut Self {
        self.runs.push(Run::Tokens(tokens));
        self
    }

    /// A media span, its run kept where it lands ([`Encoded::media`]).
    pub fn span(&mut self, span: Span) -> &mut Self {
        self.runs.push(Run::Span(span));
        self
    }

    /// A message ends here, and what follows opens on a special token, so
    /// the two encode apart as they would together. A template whose next
    /// message opens on plain text does not say this: its prompt then has
    /// one run and no checkpoint there.
    pub fn close(&mut self) -> &mut Self {
        self.runs.push(Run::Close);
        self
    }

    /// The text of the pieces, tokens left out.
    #[must_use]
    pub fn text(&self) -> String {
        self.runs
            .iter()
            .flat_map(|run| match run {
                Run::Text(run) => run.as_slice(),
                Run::Tokens(_) | Run::Span(_) | Run::Close => &[],
            })
            .map(|(_, text)| text.as_str())
            .collect()
    }

    /// The prompt, each run of its text through `encode`.
    #[must_use]
    pub fn encode(&self, encode: impl Fn(&[(Mark, &str)]) -> Vec<u32>) -> Encoded {
        match self.try_encode(|run| Ok::<_, std::convert::Infallible>(encode(run))) {
            Ok(encoded) => encoded,
            Err(never) => match never {},
        }
    }

    /// The prompt, each run of its text through `encode`
    /// ([`encode_marked`]), the first refusal of which it fails with.
    ///
    /// # Errors
    ///
    /// What `encode` fails with.
    pub fn try_encode<E>(
        &self,
        mut encode: impl FnMut(&[(Mark, &str)]) -> Result<Vec<u32>, E>,
    ) -> Result<Encoded, E> {
        let mut out = Encoded::default();
        for run in &self.runs {
            match run {
                Run::Text(run) => {
                    let run: Vec<_> = run.iter().map(|(mark, text)| (*mark, &**text)).collect();
                    out.tokens.extend(encode(&run)?);
                }
                Run::Tokens(tokens) => out.tokens.extend(tokens),
                Run::Span(span) => {
                    out.media.push(out.tokens.len() as u32 + span.run);
                    out.tokens.extend(&span.tokens);
                }
                Run::Close => {
                    let at = out.tokens.len() as u32;
                    if at > 0 && out.ends.last() != Some(&at) {
                        out.ends.push(at);
                    }
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A token a word, spaces on the word after, as a tokenizer splits.
    fn words(run: &[(Mark, &str)]) -> Vec<u32> {
        let text: String = run.iter().map(|(_, text)| *text).collect();
        text.split_inclusive(' ').map(|w| w.len() as u32).collect()
    }

    #[test]
    fn a_run_is_encoded_whole() {
        let mut p = Pieces::new();
        p.control("User:").data("hi").control(" ").data("you");
        assert_eq!(
            p.encode(words).tokens,
            words(&[(Mark::Control, "User:hi you")])
        );
        assert_eq!(p.text(), "User:hi you");
    }

    #[test]
    fn a_user_s_switch_is_control_and_the_text_around_it_data() {
        let runs = |text: &str| {
            let mut p = Pieces::new();
            p.user(text, &["/no_think", "/think"]);
            let seen = std::cell::RefCell::new(String::new());
            let _ = p.encode(|run| {
                let mut seen = seen.borrow_mut();
                for (mark, text) in run {
                    let open = if *mark == Mark::Control { '<' } else { '(' };
                    seen.push(open);
                    seen.push_str(text);
                }
                Vec::new()
            });
            seen.into_inner()
        };
        assert_eq!(runs("a <|x|>"), "(a <|x|>");
        assert_eq!(runs("a/think b/no_think"), "(a</think( b</no_think");
    }

    #[test]
    fn an_answer_s_block_is_marked_where_it_opens_the_text_and_is_closed() {
        use Mark::{Control, Data};
        let parts = |text| {
            let mut parts = answer(text, "<t>", "</t>");
            parts.retain(|(_, text)| !text.is_empty());
            parts
        };
        assert_eq!(
            parts("\n<t>a <t> b</t> c</t>"),
            [
                (Data, "\n"),
                (Control, "<t>"),
                (Data, "a <t> b"),
                (Control, "</t>"),
                (Data, " c</t>")
            ]
        );
        for text in ["a <t>b</t>", "<t>a", "a</t>", "", "é"] {
            assert_eq!(answer(text, "<t>", "</t>"), [(Data, text)]);
        }
    }

    #[test]
    fn a_run_s_marks_reach_the_encoder() {
        let mut p = Pieces::new();
        p.control("<").data("a").close().data("b");
        let runs = std::cell::RefCell::new(Vec::new());
        let _ = p.encode(|run| {
            runs.borrow_mut().push(format!("{run:?}"));
            Vec::new()
        });
        assert_eq!(
            runs.into_inner(),
            [r#"[(Control, "<"), (Data, "a")]"#, r#"[(Data, "b")]"#]
        );
    }

    #[test]
    fn messages_end_where_the_template_closes_them() {
        let mut p = Pieces::new();
        p.close();
        p.control("abc").close().close();
        p.tokens(vec![7, 7]).data("de").close();
        p.control("f");
        assert_eq!(
            p.encode(words),
            Encoded {
                tokens: vec![3, 7, 7, 2, 1],
                ends: vec![1, 4],
                media: Vec::new(),
            }
        );
    }

    #[test]
    fn a_span_s_run_is_kept_where_it_lands() {
        let mut p = Pieces::new();
        p.control("ab ")
            .span(Span::new(&[8], 9, 3, &[10]))
            .control("c");
        p.span(Span::new(&[], 9, 2, &[]));
        let encoded = p.encode(words);
        assert_eq!(encoded.tokens, vec![3, 8, 9, 9, 9, 10, 1, 9, 9]);
        assert_eq!(encoded.media, vec![2, 7]);
        assert_eq!(p.text(), "ab c");
    }
}
