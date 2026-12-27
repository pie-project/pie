//! A transducer (RNN-T, or TDT where it scores durations too), as its
//! program states it: the clip whole through `audio.conv` ([`Ear`]) and
//! `audio.encode` into encoder frames, then `decode` a step at a time: the
//! prediction network over the last token written, its recurrent state
//! carried in (each input `decode` writes back by its name), and the joint
//! over one frame, scoring the tokens (the blank among them) and, past
//! them, the durations the model's `meta.transducer` states.
//!
//! Greedy: a step writes its best token unless it is the blank, and moves
//! on by its best duration's frames (a TDT), or (an RNN-T) a frame on the
//! blank and none on a token. A blank moves on at least a frame, and the
//! `max_symbols`-th token on one frame, where it would stay, moves on a
//! frame; where its duration moves on already, it moves on by that alone.
//! This is the batched greedy search a NeMo release decodes by
//! (`greedy_batch`, its label-looping computer), not the per-utterance
//! `greedy` one, which moves a frame past any duration once a frame has
//! taken `max_symbols` steps. The transcript is
//! the tokens written but those the tokenizer marks special (a language
//! tag, say), which the prediction network still reads.

use crate::align::{Said, spelled};
use crate::ear::Ear;
use crate::transcriber::Heard;
use crate::{ctc::argmax, format::unsent};
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::media::Audio;
use inferlet::model;
use inferlet::tokenizer::{self, Tokenizer};
use serde::Deserialize;

/// How the joint's scores are read: the model's `meta.transducer`.
#[derive(Clone, Debug, Deserialize)]
pub struct Rules {
    /// The token that writes nothing; the prediction network starts on it.
    pub blank: u32,
    /// The frames each duration class moves on, in the order the joint
    /// scores them past the tokens; none for an RNN-T.
    #[serde(default)]
    pub durations: Vec<u32>,
    /// The most tokens written on one frame.
    pub max_symbols: usize,
}

/// What a step's scores say: the token, if any, and the frames to move on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub token: Option<u32>,
    pub frames: usize,
}

impl Rules {
    /// The move of one step's scores `logits`, `symbols` tokens already
    /// written on its frame.
    pub fn read(&self, logits: &[f32], symbols: usize) -> Move {
        let tokens = logits.len() - self.durations.len();
        let best = argmax(&logits[..tokens]) as u32;
        let token = (best != self.blank).then_some(best);
        let frames = if self.durations.is_empty() {
            usize::from(token.is_none())
        } else {
            self.durations[argmax(&logits[tokens..])] as usize
        };
        let frames = match token {
            None => frames.max(1),
            Some(_) if frames == 0 && symbols + 1 >= self.max_symbols => 1,
            Some(_) => frames,
        };
        Move { token, frames }
    }
}

/// The bound model's transducer program.
pub struct Transducer {
    ear: Ear,
    rules: Rules,
    conv: Lane,
    encode: Lane,
    decode: Lane,
    /// The `decode` input a frame of the encoder binds.
    frame: String,
    /// The recurrent state `decode` reads and writes back, by name and width.
    carries: Vec<(String, u32)>,
    /// The tokens the tokenizer marks special: no part of the transcript.
    specials: Vec<u32>,
    tokens: Tokenizer,
}

impl Transducer {
    pub fn bind(rules: serde_json::Value) -> Result<Transducer> {
        let rules: Rules = serde_json::from_value(rules).map_err(|why| {
            format!("the model's `meta.transducer` is no rules (`blank`, `durations`, `max_symbols`): {why}")
        })?;
        let decode = Lane::of("decode")?;
        let rows = decode
            .decl
            .inputs
            .iter()
            .filter(|i| i.axis == model::InputAxis::Row);
        let (carries, frames): (Vec<_>, Vec<_>) =
            rows.partition(|i| decode.decl.outputs.iter().any(|o| o.name == i.name));
        let frame = match frames.as_slice() {
            [one] => one.name.clone(),
            more => {
                return Err(format!(
                    "`decode` binds {} inputs it does not write back, not the one frame",
                    more.len()
                ));
            }
        };
        let classes = decode.width("logits")? as usize;
        if rules.blank as usize >= classes - rules.durations.len().min(classes) {
            return Err(format!(
                "the blank {} is none of the {classes} classes `decode` scores, less {} durations",
                rules.blank,
                rules.durations.len()
            ));
        }
        Ok(Transducer {
            ear: Ear::bound()?,
            carries: carries.iter().map(|i| (i.name.clone(), i.width)).collect(),
            rules,
            conv: Lane::of("audio.conv")?,
            encode: Lane::of("audio.encode")?,
            decode,
            frame,
            tokens: tokenizer::only()?,
            specials: model::special_tokens().iter().map(|t| t.id).collect(),
        })
    }

    /// The encoder's frames of `clip`, `[frames][width]`.
    async fn hear(&self, clip: &Audio, pipe: &Pipeline) -> Result<(Vec<f32>, usize)> {
        let (heard, rows) = (self.ear)
            .hear(&self.conv, &self.encode, clip, 0, clip.frames(), pipe)
            .await?;
        Ok((heard, rows as usize))
    }

    /// One step: the prediction network over `token` from `state`, the
    /// joint over `frame`. Its scores and the state past `token`.
    async fn step(
        &self,
        token: u32,
        frame: &[f32],
        state: &[Vec<f32>],
        pipe: &Pipeline,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let pass = self.decode.pass()?;
        pass.release_on_drop();
        pass.embed(&Channel::from([token as i32]), &Channel::from([0u32, 1]))?;
        let width = frame.len() as u32;
        pass.input(
            0,
            &self.frame,
            &Channel::from_shaped([1, width], frame.to_vec()),
        )?;
        for ((name, width), carried) in self.carries.iter().zip(state) {
            pass.input(0, name, &Channel::from_shaped([1, *width], carried.clone()))?;
        }
        pass.readout(&Channel::from([0u32]))?;
        let logits = Channel::new([1, self.decode.width("logits")?], dtype::f32);
        let outs: Vec<(String, Channel)> = self
            .carries
            .iter()
            .map(|(name, width)| (name.clone(), Channel::new([1, *width], dtype::f32)))
            .collect();
        let puts = outs.clone();
        pass.epilogue(move || {
            logits.put(intrinsics::output_rows(0, "logits", 1));
            for (name, out) in &puts {
                out.put(intrinsics::output_rows(0, name, 1));
            }
        });
        pass.submit(pipe).context("a `decode` step")?;
        let scores = logits.take_host::<Vec<f32>>().await?;
        let mut next = Vec::with_capacity(outs.len());
        for (_, out) in &outs {
            next.push(out.take_host::<Vec<f32>>().await?);
        }
        Ok((scores, next))
    }

    /// The transcript of `clip`; each piece goes to `on_text` as it is written.
    pub async fn transcribe(&self, clip: &Audio, on_text: &mut dyn FnMut(&str)) -> Result<Heard> {
        let pipe = Pipeline::new();
        let (heard, frames) = self.hear(clip, &pipe).await?;
        let width = heard.len() / frames;

        let mut state: Vec<Vec<f32>> = self
            .carries
            .iter()
            .map(|(_, w)| vec![0f32; *w as usize])
            .collect();
        let mut last = self.rules.blank;
        let mut written: Vec<u32> = Vec::new();
        let mut rows = Vec::new();
        let mut sent = String::new();
        let (mut at, mut symbols) = (0usize, 0usize);
        while at < frames {
            let frame = &heard[at * width..(at + 1) * width];
            let (scores, next) = self.step(last, frame, &state, &pipe).await?;
            let step = self.rules.read(&scores, symbols);
            if let Some(token) = step.token {
                written.push(token);
                // Spoken for its duration, or one frame of an RNN-T's.
                let spoken = match self.rules.durations[..] {
                    [] => 1,
                    _ => step.frames,
                };
                rows.push(at..at + spoken);
                last = token;
                state = next;
                symbols += 1;
                if let Ok(raw) = spell(&written, &self.specials, model::decode)
                    && let Some(piece) = unsent(raw.trim_start(), &sent)
                {
                    on_text(piece);
                    sent.push_str(piece);
                }
            }
            if step.frames > 0 {
                at += step.frames;
                symbols = 0;
            }
        }
        pipe.close();

        let text = spell(&written, &self.specials, model::decode)?;
        let mut said: Vec<Said> = (written.iter().zip(self.tokens.token_bytes(&written)))
            .zip(rows)
            .map(|((&token, text), rows)| Said { token, text, rows })
            .collect();
        said.retain(|s| !self.specials.contains(&s.token));
        if !self.rules.durations.is_empty() {
            follow(&mut said);
        }
        let (words, segments) = spelled(&said, self.ear.row_seconds());
        written.retain(|t| !self.specials.contains(t));
        Ok(Heard {
            text: text.trim().to_string(),
            tokens: written,
            words,
            segments,
            ..Heard::default()
        })
    }
}

/// Ends each mark of punctuation where the token before it ends: a TDT may
/// score it only after the silence past its word (NeMo's
/// `_refine_timestamps_tdt`).
fn follow(said: &mut [Said]) {
    for i in 1..said.len() {
        let marks = |s: &Said| {
            let text = String::from_utf8_lossy(&s.text);
            !text.is_empty()
                && text
                    .chars()
                    .all(|c| !c.is_alphanumeric() && !c.is_whitespace())
        };
        if marks(&said[i]) {
            let end = said[i - 1].rows.end;
            said[i].rows = end..end;
        }
    }
}

/// The text of the tokens `written`, those in `specials` left out: each
/// run between them spelled by `decode`, and where a special stood between
/// two spaces, one kept.
pub fn spell<E: std::fmt::Debug>(
    written: &[u32],
    specials: &[u32],
    decode: impl Fn(&[u32]) -> std::result::Result<String, E>,
) -> Result<String> {
    let mut text = String::new();
    for run in written.split(|t| specials.contains(t)) {
        if run.is_empty() {
            continue;
        }
        let piece = decode(run).map_err(|e| format!("decode: {e:?}"))?;
        let piece = if text.is_empty() || text.ends_with(char::is_whitespace) {
            piece.trim_start()
        } else {
            piece.as_str()
        };
        text.push_str(piece);
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tdt() -> Rules {
        // Parakeet TDT's, as `models/parakeet.poem` states them, over 4 tokens.
        serde_json::from_value(serde_json::json!({
            "blank": 3, "durations": [0, 1, 2, 3, 4], "max_symbols": 2,
        }))
        .unwrap()
    }

    fn rnnt() -> Rules {
        serde_json::from_value(serde_json::json!({"blank": 3, "max_symbols": 2})).unwrap()
    }

    #[test]
    fn a_tdt_step_moves_by_its_best_duration() {
        let r = tdt();
        // Token 1, duration 2.
        let m = r.read(&[0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 9.0, 0.0, 0.0], 0);
        assert_eq!(
            m,
            Move {
                token: Some(1),
                frames: 2
            }
        );
        // A token at duration 0 stays on its frame, until `max_symbols`.
        let stay = [0.0, 5.0, 0.0, 1.0, 9.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            r.read(&stay, 0),
            Move {
                token: Some(1),
                frames: 0
            }
        );
        assert_eq!(
            r.read(&stay, 1),
            Move {
                token: Some(1),
                frames: 1
            }
        );
        // The `max_symbols`-th token that moves on already moves by its
        // duration alone: NeMo's `greedy_batch` forces a frame only where
        // the last token's frame is still the one it stands on.
        let onward = [0.0, 5.0, 0.0, 1.0, 0.0, 0.0, 9.0, 0.0, 0.0];
        assert_eq!(
            r.read(&onward, 1),
            Move {
                token: Some(1),
                frames: 2
            }
        );
        // A blank at duration 0 moves on a frame; at 3, three.
        let blank = [0.0, 0.0, 0.0, 7.0, 9.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            r.read(&blank, 0),
            Move {
                token: None,
                frames: 1
            }
        );
        let far = [0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 9.0, 0.0];
        assert_eq!(
            r.read(&far, 0),
            Move {
                token: None,
                frames: 3
            }
        );
    }

    #[test]
    fn a_special_token_leaves_one_space_where_it_stood() {
        // 1 writes "Mr. ", 2 " Quilter is", 9 a language tag.
        let decode = |run: &[u32]| -> std::result::Result<String, ()> {
            Ok(run
                .iter()
                .map(|t| match t {
                    1 => "Mr. ",
                    2 => " Quilter is",
                    _ => " x",
                })
                .collect())
        };
        assert_eq!(spell(&[1, 9, 2], &[9], decode).unwrap(), "Mr. Quilter is");
        assert_eq!(spell(&[9, 2, 9], &[9], decode).unwrap(), "Quilter is");
        assert_eq!(spell(&[1, 2], &[9], decode).unwrap(), "Mr.  Quilter is");
    }

    #[test]
    fn an_rnnt_step_moves_on_the_blank() {
        let r = rnnt();
        assert_eq!(
            r.read(&[0.0, 0.0, 4.0, 1.0], 0),
            Move {
                token: Some(2),
                frames: 0
            }
        );
        assert_eq!(
            r.read(&[0.0, 0.0, 4.0, 1.0], 1),
            Move {
                token: Some(2),
                frames: 1
            }
        );
        assert_eq!(
            r.read(&[0.0, 0.0, 0.0, 1.0], 0),
            Move {
                token: None,
                frames: 1
            }
        );
    }
}
