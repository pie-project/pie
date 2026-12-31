//! When each word of a transcript is spoken, as a model that scores it
//! says (its `meta.align`): the words' labels, spelled by a tokenizer of
//! their own, are aligned with the encoder's rows by the CTC scores its
//! `audio.encode` writes beside them (`words`), and each word's start and
//! end are then placed near where its labels lie, on the log-mel's own
//! frames, by the scores of a reading that hears each frame's log-mel and the
//! encoder's row of it (`near`): `edges`, a word's start and its end.

use crate::format::Segment;
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::media::Audio;
use inferlet::tokenizer::{self, Tokenizer};
use serde::Deserialize;
use std::ops::Range;
use unicode_normalization::UnicodeNormalization;

/// A word and the seconds it is spoken from and to.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// A token a CTC head or a transducer wrote, the bytes it spells (the space
/// before a word among them) and the encoder's rows it was written over.
#[derive(Clone, Debug, PartialEq)]
pub struct Said {
    pub token: u32,
    pub text: Vec<u8>,
    pub rows: Range<usize>,
}

/// The words `said` spells and the segments they stand in, each from its
/// first token's first row to past its last's, a row `second` seconds. A
/// word starts at a space, and a segment ends at a word that closes a
/// sentence, as NeMo's `timestamp_utils.py` ends one.
pub fn spelled(said: &[Said], second: f64) -> (Vec<Word>, Vec<Segment>) {
    let mut words: Vec<(Vec<u8>, Range<usize>)> = Vec::new();
    let mut open = false;
    for (at, token) in said.iter().enumerate() {
        for piece in token.text.split_inclusive(u8::is_ascii_whitespace) {
            let letters = piece.trim_ascii();
            if !letters.is_empty() {
                match words.last_mut().filter(|_| open) {
                    Some((text, run)) => {
                        text.extend(letters);
                        run.end = at + 1;
                    }
                    None => words.push((letters.to_vec(), at..at + 1)),
                }
                open = true;
            }
            if piece.last().is_some_and(u8::is_ascii_whitespace) {
                open = false;
            }
        }
    }
    let times = |run: &Range<usize>| {
        let time = |row: usize| row as f64 * second;
        (
            time(said[run.start].rows.start),
            time(said[run.end - 1].rows.end),
        )
    };
    let mut segments = Vec::new();
    let mut run = 0..0;
    let mut text = String::new();
    let count = words.len();
    let words = (words.into_iter().enumerate())
        .map(|(i, (word, tokens))| {
            let word = String::from_utf8_lossy(&word).into_owned();
            let (start, end) = times(&tokens);
            if text.is_empty() {
                run.start = tokens.start;
            } else {
                text.push(' ');
            }
            text.push_str(&word);
            run.end = tokens.end;
            if word.ends_with(['.', '?', '!']) || i + 1 == count {
                let (start, end) = times(&run);
                segments.push(Segment {
                    start,
                    end,
                    text: std::mem::take(&mut text),
                    tokens: said[run.clone()].iter().map(|s| s.token).collect(),
                    ..Segment::default()
                });
            }
            Word { word, start, end }
        })
        .collect();
    (words, segments)
}

/// How the model times words: its `meta.align`.
#[derive(Clone, Debug, Deserialize)]
pub struct Rules {
    /// The reading that hears the log-mel, to which each frame's encoder
    /// row adds.
    pub mel: String,
    /// The reading that scores a word's start and end at each frame of that.
    pub reading: String,
    /// The tokenizer whose ids are the CTC scores' classes.
    pub tokenizer: String,
    /// The log-mel frames a row of the encoder spans.
    pub span: u32,
    /// The class no label stands for, which an encoded word also opens with.
    pub blank: u32,
    /// The languages timed a token at a time, by code.
    pub unspaced: Vec<String>,
    /// The frames a word's start or end is placed within of its labels',
    /// what each frame away costs, and the fewest frames a word lasts.
    pub window: f64,
    pub penalty: f64,
    pub shortest: usize,
}

/// The bound model's word timing.
pub struct Aligner {
    rules: Rules,
    mel: Lane,
    lane: Lane,
    labels: Tokenizer,
}

impl Aligner {
    pub fn bind(rules: serde_json::Value) -> Result<Aligner> {
        let rules: Rules = serde_json::from_value(rules)
            .map_err(|why| format!("the model's `meta.align` times no words: {why}"))?;
        let labels = tokenizer::get(&rules.tokenizer).ok_or_else(|| {
            format!(
                "the model's `meta.align` names no tokenizer of it: `{}`",
                rules.tokenizer
            )
        })?;
        Ok(Aligner {
            mel: Lane::of(&rules.mel)?,
            lane: Lane::of(&rules.reading)?,
            labels,
            rules,
        })
    }

    /// The words of `text`, of the language of code `language` where one is
    /// said, over `len` frames of `clip` from `start`: `scores` and `near`
    /// what the encoder wrote of them, a frame `second` seconds. A word of
    /// no label (a dash, say) is left out, as is a transcript of more
    /// labels than its frames could hold.
    #[allow(clippy::too_many_arguments)]
    pub async fn time(
        &self,
        text: &str,
        tokens: &Tokenizer,
        language: Option<&str>,
        clip: &Audio,
        (start, len): (u32, u32),
        (scores, near): (&[f32], &[f32]),
        second: f64,
        pipe: &Pipeline,
    ) -> Result<Vec<Word>> {
        let unspaced = match language {
            Some(code) => self.rules.unspaced.iter().any(|u| u == code),
            None => mostly_unspaced(text),
        };
        let words: Vec<(String, Vec<u32>)> = if unspaced {
            characters(&tokens.token_bytes(&tokens.encode(text)))
        } else {
            text.split_whitespace().map(str::to_string).collect()
        }
        .into_iter()
        .map(|word| {
            let mut labels = self.labels.encode(&folded(&word));
            labels.retain(|&label| label != self.rules.blank);
            (word, labels)
        })
        .filter(|(_, labels)| !labels.is_empty())
        .collect();
        let labels: Vec<u32> = words.iter().flat_map(|(_, l)| l.iter().copied()).collect();
        let rows = len.div_ceil(self.rules.span) as usize;
        let classes = scores.len() / rows;
        // Speech of more labels than rows has each row split in two.
        let Some((spans, split)) = [1, 2].into_iter().find_map(|split| {
            forced(scores, classes, split, &labels, self.rules.blank).map(|s| (s, split))
        }) else {
            return Ok(Vec::new());
        };
        let step = self.rules.span as usize / split;
        let mut spans = spans.into_iter();
        let anchors: Vec<(usize, usize)> = words
            .iter()
            .filter_map(|(_, labels)| {
                let own: Vec<_> = spans.by_ref().take(labels.len()).collect();
                Some((own.first()?.0 * step, own.last()?.1 * step))
            })
            .collect();
        let edges = self.edges(clip, start, len, near, pipe).await?;
        let placed = placed(&edges, &anchors, &self.rules).unwrap_or_else(|| {
            // No placement keeps every word near its labels: theirs, then.
            let within = |&(s, e): &(usize, usize)| (s, e.min(len as usize));
            anchors.iter().map(within).collect()
        });
        Ok(words
            .into_iter()
            .zip(placed)
            .map(|((word, _), (from, to))| Word {
                word,
                start: from as f64 * second,
                end: to as f64 * second,
            })
            .collect())
    }

    /// The log-sigmoid scores of a word's start and end at each frame, and
    /// the last's again, where the last word may end.
    async fn edges(
        &self,
        clip: &Audio,
        start: u32,
        len: u32,
        near: &[f32],
        pipe: &Pipeline,
    ) -> Result<Vec<[f64; 2]>> {
        let mel = Channel::seeded([len, 1, 1, clip.mels()], dtype::f32);
        mel.set_audio(clip, start, len, 1, true)?;
        let heard = (self.mel)
            .fire(&[("mel", &mel)], &[("heard", len)], pipe)
            .await?;
        let mut sum = heard.concat();
        // The last row's frames past the clip are dropped.
        for (x, near) in sum.iter_mut().zip(near) {
            *x += near;
        }
        let summed = &self.lane.input_on(model::InputAxis::Voxel)?.name;
        let out = self
            .lane
            .clip(len, &[(summed, &sum[..])], &[("edges", len)], pipe)
            .await?;
        if !out[0].iter().all(|x| x.is_finite()) {
            return Err(format!(
                "the `{}` reading scored a word's edges with no number",
                self.rules.reading
            ));
        }
        let log_sigmoid = |x: f32| -f64::from(-x).exp().ln_1p();
        let mut edges: Vec<[f64; 2]> = out[0]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|e| e.map(log_sigmoid))
            .collect();
        edges.extend(edges.last().copied());
        Ok(edges)
    }
}

/// `word` as its labels are spelled: compatibility forms as their plain
/// ones, and case folded (a character's uppercase's lowercase).
fn folded(word: &str) -> String {
    (word.nfkc())
        .flat_map(char::to_uppercase)
        .flat_map(char::to_lowercase)
        .collect()
}

/// The text of each token of `bytes`, tokens of part of a character joined
/// until they make it whole.
fn characters(bytes: &[Vec<u8>]) -> Vec<String> {
    let mut words = Vec::new();
    let mut held: Vec<u8> = Vec::new();
    for token in bytes {
        held.extend(token);
        if let Ok(whole) = std::str::from_utf8(&held) {
            words.push(whole.trim().to_string());
            held.clear();
        }
    }
    words
}

/// Whether `c` is of a script written without spaces between its words:
/// Chinese characters and kana.
pub fn unspaced(c: char) -> bool {
    matches!(c,
        '\u{3040}'..='\u{30ff}' | '\u{31f0}'..='\u{31ff}' | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{ff66}'..='\u{ff9f}'
        | '\u{20000}'..='\u{2ceaf}' | '\u{2f800}'..='\u{2fa1f}')
}

/// Whether most letters of `text` are of such a script.
fn mostly_unspaced(text: &str) -> bool {
    let letters = text.chars().filter(|c| c.is_alphabetic()).count();
    2 * text.chars().filter(|&c| unspaced(c)).count() > letters
}

/// The rows each of `labels` is spoken in, `(first, past the last)`, of the
/// likeliest path that writes them all in order over `scores` (`classes` a
/// row, each row read `split` times over): the CTC forced alignment, whose
/// repeated labels a `blank` parts. None where the rows are too few. A
/// row's scores need no normalizing: every path adds one of each row's.
fn forced(
    scores: &[f32],
    classes: usize,
    split: usize,
    labels: &[u32],
    blank: u32,
) -> Option<Vec<(usize, usize)>> {
    let rows = scores.len() / classes.max(1) * split;
    let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
    if labels.is_empty() || rows < labels.len() + repeats {
        return None;
    }
    // The labels with a blank around each: state `2 i + 1` is label `i`.
    let states = 2 * labels.len() + 1;
    let class = |state: usize| match state % 2 {
        1 => labels[state / 2] as usize,
        _ => blank as usize,
    };
    let at = |row: usize, state: usize| scores[row / split * classes + class(state)];
    let mut best = vec![f32::NEG_INFINITY; states];
    best[0] = at(0, 0);
    best[1] = at(0, 1);
    // How many states back each row's best came from.
    let mut back = vec![0u8; rows * states];
    for row in 1..rows {
        for state in (0..states).rev() {
            let stay = best[state];
            let step = if state > 0 {
                best[state - 1]
            } else {
                f32::NEG_INFINITY
            };
            // Past a blank, between two labels that differ.
            let skip = if state > 1 && state % 2 == 1 && class(state) != class(state - 2) {
                best[state - 2]
            } else {
                f32::NEG_INFINITY
            };
            let (from, value) = if skip > step && skip > stay {
                (2, skip)
            } else if step > stay && step > skip {
                (1, step)
            } else {
                (0, stay)
            };
            back[row * states + state] = from;
            best[state] = value + at(row, state);
        }
    }
    let mut state = if best[states - 1] > best[states - 2] {
        states - 1
    } else {
        states - 2
    };
    let mut spans = vec![(usize::MAX, 0); labels.len()];
    for row in (0..rows).rev() {
        if state % 2 == 1 {
            let span = &mut spans[state / 2];
            *span = (row, span.1.max(row + 1));
        }
        state -= back[row * states + state] as usize;
    }
    Some(spans)
}

/// Each word's start and end frame: the placement of the greatest sum of
/// `edges` scores, less the penalty of each frame between a start or end
/// and its word's `anchors`, where each word ends the shortest it lasts or
/// more past its start, and starts no sooner than the last one's end; none
/// where the window holds no such placement.
fn placed(
    edges: &[[f64; 2]],
    anchors: &[(usize, usize)],
    rules: &Rules,
) -> Option<Vec<(usize, usize)>> {
    // Of each edge in turn: the first frame of its window, and to each
    // frame the greatest sum up to it and where (the latest of a tie).
    let mut windows: Vec<(usize, Vec<(f64, usize)>)> = Vec::new();
    // Where each frame's own best left the edge before.
    let mut left: Vec<Vec<usize>> = Vec::new();
    for edge in 0..2 * anchors.len() {
        let (word, side) = (edge / 2, edge % 2);
        let anchor = [anchors[word].0, anchors[word].1][side] as f64;
        let low = (anchor - rules.window).floor().max(0.0) as usize;
        let high = ((anchor + rules.window).ceil() as usize).min(edges.len().checked_sub(1)?);
        let gap = side * rules.shortest;
        let mut upto: Vec<(f64, usize)> = Vec::new();
        let mut from = Vec::new();
        for (frame, scores) in edges.iter().enumerate().take(high + 1).skip(low) {
            let own = scores[side] - rules.penalty * (frame as f64 - anchor).abs();
            let before = match windows.last() {
                None => Some((0.0, 0)),
                Some((start, sums)) => frame
                    .checked_sub(gap + start)
                    .map(|i| sums[i.min(sums.len() - 1)]),
            };
            let (sum, back) = before.map_or((f64::NEG_INFINITY, 0), |(s, b)| (s + own, b));
            from.push(back);
            upto.push(match upto.last() {
                Some(&(best, at)) if best > sum => (best, at),
                _ => (sum, frame),
            });
        }
        if upto.last()?.0 == f64::NEG_INFINITY {
            return None;
        }
        windows.push((low, upto));
        left.push(from);
    }
    let (_, last) = windows.last()?;
    // The first frame of the last end's greatest sum.
    let greatest = last.last()?.0;
    let mut frame = last.iter().find(|s| s.0 == greatest)?.1;
    let mut path = vec![frame];
    for edge in (1..2 * anchors.len()).rev() {
        frame = left[edge][frame - windows[edge].0];
        path.push(frame);
    }
    path.reverse();
    Some(
        path.as_chunks()
            .0
            .iter()
            .map(|&[from, to]| (from, to))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_starts_at_a_space_and_a_segment_ends_with_its_sentence() {
        let said: Vec<Said> = [
            (" Hel", 2..4),
            ("lo", 4..5),
            (".", 5..5),
            (" ", 8..9),
            ("Bye", 9..12),
        ]
        .into_iter()
        .enumerate()
        .map(|(token, (text, rows))| Said {
            token: token as u32,
            text: text.into(),
            rows,
        })
        .collect();
        let (words, segments) = spelled(&said, 0.5);
        let word = |word: &str, start, end| Word {
            word: word.into(),
            start,
            end,
        };
        assert_eq!(words, [word("Hello.", 1.0, 2.5), word("Bye", 4.5, 6.0)]);
        let cues: Vec<_> = (segments.iter())
            .map(|s| (s.text.as_str(), s.start, s.end, s.tokens.clone()))
            .collect();
        assert_eq!(
            cues,
            [
                ("Hello.", 1.0, 2.5, vec![0, 1, 2]),
                ("Bye", 4.5, 6.0, vec![4])
            ]
        );
        assert_eq!(spelled(&[], 0.5), (Vec::new(), Vec::new()));
    }

    /// Labels 1, 1, 2 over seven rows of three classes (0 the blank): the
    /// repeat is parted by its blank row, and a path of more labels than
    /// rows is none until each row is split.
    #[test]
    fn labels_lie_in_the_rows_of_their_likeliest_path() {
        let row = |best: usize| (0..3).map(move |c| if c == best { 5.0 } else { 0.0 });
        let scores: Vec<f32> = [0, 1, 1, 0, 1, 2, 0].into_iter().flat_map(row).collect();
        let spans = forced(&scores, 3, 1, &[1, 1, 2], 0);
        assert_eq!(spans, Some(vec![(1, 3), (4, 5), (5, 6)]));
        assert_eq!(forced(&scores[..9], 3, 1, &[1, 1, 2], 0), None);
        assert!(forced(&scores[..9], 3, 2, &[1, 1, 2], 0).is_some());
    }

    /// Two words whose edges are sure a little off their labels are placed
    /// on them; where every word is to last longer than its window leaves,
    /// none is placed.
    #[test]
    fn words_are_placed_on_the_edges_near_their_labels() {
        let mut rules = Rules {
            mel: String::new(),
            reading: String::new(),
            tokenizer: String::new(),
            span: 8,
            blank: 0,
            unspaced: vec![],
            window: 8.0,
            penalty: 0.05,
            shortest: 6,
        };
        let mut edges = vec![[-9.0, -9.0]; 41];
        for (frame, side) in [(5, 0), (18, 1), (18, 0), (33, 1)] {
            edges[frame][side] = -0.1;
        }
        let anchors = [(8, 16), (16, 32)];
        assert_eq!(
            placed(&edges, &anchors, &rules),
            Some(vec![(5, 18), (18, 33)])
        );
        rules.shortest = 60;
        assert_eq!(placed(&edges, &anchors, &rules), None);
    }

    #[test]
    fn a_word_is_folded_as_its_labels_are_spelled() {
        assert_eq!(folded("Straße"), "strasse");
        assert_eq!(folded("ΣΑΣ"), "σασ");
        assert_eq!(folded("ﬁve"), "five");
    }
}
