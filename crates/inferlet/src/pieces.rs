//! A prompt as the pieces a driver's template writes it from: what the
//! template writes itself ([`Mark::Control`]: turn markers, role names, the
//! words around a tool list) and what it was given ([`Mark::Data`]: message
//! text, tool definitions, results).
//!
//! The text of a run is encoded whole, never a piece at a time: a token may
//! straddle two pieces (the space a template writes joins the word after
//! it), and some tokenizers mark the first word of whatever they are handed.
//! A run ends where media stands, or where the template says a message
//! closes ([`Pieces::close`]).

/// Who wrote a piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// The template: its special tokens' literals are those tokens.
    Control,
    /// The request: text, whatever it spells.
    Data,
}

#[derive(Clone, Debug)]
enum Run {
    Text(Vec<(Mark, String)>),
    /// Tokens no text spells: a picture's span.
    Tokens(Vec<u32>),
    /// A message ended here.
    Close,
}

/// The pieces so far, in order. Plain state.
#[derive(Clone, Debug, Default)]
pub struct Pieces {
    runs: Vec<Run>,
}

/// A prompt's tokens, and where its messages end.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Encoded {
    pub tokens: Vec<u32>,
    /// The prefill's checkpoints.
    pub ends: Vec<u32>,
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
                Run::Tokens(_) | Run::Close => &[],
            })
            .map(|(_, text)| text.as_str())
            .collect()
    }

    /// The prompt, its text through `encode` (the model's).
    #[must_use]
    pub fn encode(&self, encode: fn(&str) -> Vec<u32>) -> Encoded {
        let mut out = Encoded::default();
        for run in &self.runs {
            match run {
                Run::Text(run) => out.tokens.extend(encode_run(run, encode)),
                Run::Tokens(tokens) => out.tokens.extend(tokens),
                Run::Close => {
                    let at = out.tokens.len() as u32;
                    if at > 0 && out.ends.last() != Some(&at) {
                        out.ends.push(at);
                    }
                }
            }
        }
        out
    }
}

/// One run's tokens. Control and data go the same way today, so data that
/// spells a special token becomes it; an encoder that reads the marks takes
/// this line's place.
fn encode_run(run: &[(Mark, String)], encode: fn(&str) -> Vec<u32>) -> Vec<u32> {
    encode(
        &run.iter()
            .map(|(_, text)| text.as_str())
            .collect::<String>(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A token a word, spaces on the word after, as a tokenizer splits.
    fn words(text: &str) -> Vec<u32> {
        text.split_inclusive(' ').map(|w| w.len() as u32).collect()
    }

    #[test]
    fn a_run_is_encoded_whole() {
        let mut p = Pieces::new();
        p.control("User:").data("hi").control(" ").data("you");
        assert_eq!(p.encode(words).tokens, words("User:hi you"));
        assert_eq!(p.text(), "User:hi you");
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
            }
        );
    }
}
