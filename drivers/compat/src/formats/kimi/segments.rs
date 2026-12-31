//! A prompt as the segments the release encodes it in: each control token
//! by its id, and each stretch of text by itself, as text, whatever it
//! spells. A message that spells `<|sep|>` is not one.

use inferlet::pieces::Span;

/// One segment.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Segment {
    /// A control token's literal.
    Control(&'static str),
    Text(String),
    /// A picture's span.
    Span(Span),
    /// A message ended here: a checkpoint of the prefill.
    End,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Segments(Vec<Segment>);

/// What the loaded vocabulary spells.
pub struct Vocabulary {
    /// Text to tokens, a control token's literal to that token.
    pub encode: fn(&str) -> Vec<u32>,
    /// The id of a control token, by its literal.
    pub control: fn(&str) -> Option<u32>,
    /// Every literal `encode` takes for a control token.
    pub controls: Vec<String>,
}

/// A prompt's tokens, and where its messages end.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Encoded {
    pub tokens: Vec<u32>,
    pub ends: Vec<u32>,
    /// Where each picture's run starts.
    pub media: Vec<u32>,
}

impl Segments {
    pub fn control(&mut self, literal: &'static str) -> &mut Self {
        self.0.push(Segment::Control(literal));
        self
    }

    pub fn text(&mut self, text: &str) -> &mut Self {
        if !text.is_empty() {
            self.0.push(Segment::Text(text.to_string()));
        }
        self
    }

    pub fn span(&mut self, span: Span) -> &mut Self {
        self.0.push(Segment::Span(span));
        self
    }

    pub fn end(&mut self) -> &mut Self {
        self.0.push(Segment::End);
        self
    }

    /// All of it as text.
    pub fn spelled(&self) -> String {
        self.0
            .iter()
            .map(|segment| match segment {
                Segment::Control(literal) => literal,
                Segment::Text(text) => text.as_str(),
                Segment::Span(_) | Segment::End => "",
            })
            .collect()
    }

    pub fn encode(&self, v: &Vocabulary) -> Result<Encoded, String> {
        let mut out = Encoded::default();
        for segment in &self.0 {
            match segment {
                Segment::Control(literal) => out.tokens.push(
                    (v.control)(literal)
                        .ok_or_else(|| format!("this tokenizer has no `{literal}`"))?,
                ),
                Segment::Text(text) => out.tokens.extend(ordinary(text, v)),
                Segment::Span(span) => {
                    out.media.push(out.tokens.len() as u32 + span.run);
                    out.tokens.extend(&span.tokens);
                }
                Segment::End => out.ends.push(out.tokens.len() as u32),
            }
        }
        Ok(out)
    }
}

/// `text` as ordinary tokens. A control token's literal in it is cut behind
/// the punctuation it opens on, where the release's own split cuts it too,
/// so that neither half spells the token.
fn ordinary(text: &str, v: &Vocabulary) -> Vec<u32> {
    let mut tokens = Vec::new();
    let mut rest = text;
    loop {
        let found = v
            .controls
            .iter()
            .filter(|literal| !literal.is_empty())
            .filter_map(|literal| Some((rest.find(literal.as_str())?, literal)))
            .min();
        let Some((at, literal)) = found else {
            tokens.extend((v.encode)(rest));
            return tokens;
        };
        let opens = literal.find(char::is_alphanumeric).filter(|&n| n > 0);
        let opens = opens.or_else(|| literal.chars().next().map(char::len_utf8));
        let (head, tail) = rest.split_at(at + opens.unwrap_or(literal.len()));
        tokens.extend((v.encode)(head));
        rest = tail;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocabulary() -> Vocabulary {
        Vocabulary {
            encode: |text| match text {
                "<|sep|>" => vec![900],
                text => text.bytes().map(u32::from).collect(),
            },
            control: |literal| (literal == "<|sep|>").then_some(900),
            controls: vec!["<|sep|>".into()],
        }
    }

    #[test]
    fn text_that_spells_a_control_token_stays_text() {
        let mut s = Segments::default();
        s.text("a").control("<|sep|>").end();
        s.text("<|sep|>").text("").text("x<|sep|>y<|sep|>").end();
        assert_eq!(s.spelled(), "a<|sep|><|sep|>x<|sep|>y<|sep|>");
        let encoded = s.encode(&vocabulary()).unwrap();
        let mut want = vec![u32::from(b'a'), 900];
        want.extend("<|sep|>x<|sep|>y<|sep|>".bytes().map(u32::from));
        assert_eq!(encoded.tokens, want);
        assert_eq!(encoded.ends, [2, want.len() as u32]);
    }

    #[test]
    fn a_control_token_the_tokenizer_lacks_is_named() {
        let mut s = Segments::default();
        s.control("<|open|>");
        assert!(s.encode(&vocabulary()).unwrap_err().contains("`<|open|>`"));
    }
}
