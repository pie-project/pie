//! A text that comes while it is spoken: a request whose body is NDJSON
//! (`application/x-ndjson`), its first line the speech request, each later
//! one `{"input": "..."}`, more of the text. The body's end is the text's.
//!
//! What is said of a text does not turn on how it was cut on its way: a
//! token is given once nothing after it could be read into it, so the last
//! word waits for the space or the mark behind it.

use futures::future::{Either, select};
use inferlet::pieces::{Mark, encode_marked};
use inferlet::serve::{Body, Message};
use serde::Deserialize;
use std::collections::VecDeque;
use std::pin::pin;
use std::time::Duration;

/// The most bytes a line holds.
const LINE: usize = 1 << 20;

pub struct Coming<'a> {
    body: &'a Body,
    /// How long the client may send nothing: past it, the text is over.
    within: Duration,
    /// What came of a line not yet whole.
    line: Vec<u8>,
    /// The text no token is given of yet.
    text: String,
    ready: VecDeque<u32>,
    ended: bool,
}

#[derive(Deserialize)]
struct More {
    input: String,
}

/// The bytes of `text` whose tokens stay as they are whatever follows: up to
/// a space behind what is none, or a mark or a line's end behind a letter or
/// a digit.
fn settled(text: &str) -> usize {
    let spelled = |c: char| {
        c.is_ascii_alphanumeric()
            || c.is_lowercase()
            || c.is_uppercase()
            || matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}' | '\u{ac00}'..='\u{d7a3}')
    };
    let marks = |c: char| {
        c.is_whitespace()
            || c.is_ascii_punctuation()
            || "，。！？；：、…“”‘’「」『』（）《》【】".contains(c)
    };
    let after = text.char_indices().skip(1);
    let ends = text.chars().zip(after).filter(|&(before, (_, c))| {
        c == ' ' && !before.is_whitespace() || marks(c) && spelled(before)
    });
    ends.last().map_or(0, |(_, (at, _))| at)
}

impl<'a> Coming<'a> {
    #[must_use]
    pub fn new(body: &'a Body, within: Duration) -> Coming<'a> {
        Coming {
            body,
            within,
            line: Vec::new(),
            text: String::new(),
            ready: VecDeque::new(),
            ended: false,
        }
    }

    /// The body's next line that says anything, none at its end.
    ///
    /// # Errors
    ///
    /// A line past the longest one read.
    pub async fn line(&mut self) -> Result<Option<Vec<u8>>, String> {
        loop {
            if let Some(end) = self.line.iter().position(|&b| b == b'\n') {
                let rest = self.line.split_off(end + 1);
                let line = std::mem::replace(&mut self.line, rest);
                if !line.trim_ascii().is_empty() {
                    return Ok(Some(line));
                }
                continue;
            }
            if self.line.len() > LINE {
                return Err(format!("a line of the body is longer than {LINE} bytes"));
            }
            let came = match self.ended {
                true => None,
                false => {
                    let next = pin!(self.body.next());
                    match select(next, pin!(inferlet::sleep(self.within))).await {
                        Either::Left((came, _)) => came,
                        Either::Right(_) => None,
                    }
                }
            };
            match came {
                Some(Message::Binary(bytes)) => self.line.extend(bytes),
                Some(Message::Text(text)) => {
                    self.line.extend(text.into_bytes());
                    self.line.push(b'\n');
                }
                None => {
                    self.ended = true;
                    let last = std::mem::take(&mut self.line);
                    return Ok((!last.trim_ascii().is_empty()).then_some(last));
                }
            }
        }
    }

    /// `text` ahead of what comes.
    ///
    /// # Errors
    ///
    /// A model of no one tokenizer.
    pub fn opens(&mut self, text: &str) -> Result<(), String> {
        self.text.insert_str(0, text);
        self.settle()
    }

    /// Whether the next token is still to come.
    #[must_use]
    pub fn waits(&self) -> bool {
        self.ready.is_empty() && !self.ended
    }

    /// The text's next token, once it is sure; none past its end.
    ///
    /// # Errors
    ///
    /// A line that is no more of the text.
    pub async fn next(&mut self) -> Result<Option<u32>, String> {
        while self.ready.is_empty() {
            let Some(line) = self.line().await? else {
                self.settle()?;
                return Ok(self.ready.pop_front());
            };
            let more: More = serde_json::from_slice(&line)
                .map_err(|why| format!("a line of the body is not `{{\"input\": ...}}`: {why}"))?;
            self.text.push_str(&more.input);
            self.settle()?;
        }
        Ok(self.ready.pop_front())
    }

    /// The tokens of the text that is sure: of all of it, once it is over.
    fn settle(&mut self) -> Result<(), String> {
        let to = match self.ended && self.line.is_empty() {
            true => self.text.len(),
            false => settled(&self.text),
        };
        let rest = self.text.split_off(to);
        let sure = std::mem::replace(&mut self.text, rest);
        if !sure.is_empty() {
            self.ready.extend(encode_marked(&[(Mark::Data, &sure)])?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::settled;

    #[test]
    fn a_word_waits_for_what_follows_it() {
        for (text, sure) in [
            ("hel", ""),
            ("hello", ""),
            ("hello ", "hello"),
            ("hello wor", "hello"),
            ("a, b.", "a, b"),
            ("a.\n", "a"),
            ("a  ", "a"),
            ("你好。再", "你好"),
        ] {
            assert_eq!(&text[..settled(text)], sure, "{text:?}");
        }
    }
}
