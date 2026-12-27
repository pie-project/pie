//! A CTC model, as its program states it: the clip through `audio.conv`
//! whole ([`Ear`]), its rows through `encode`, which scores each row's class
//! (`logits`); the transcript is each row's best class, repeats collapsed
//! and the blank dropped, each spelled as the model's `meta.ctc` spells it.

use crate::align::{Said, spelled};
use crate::ear::{Ear, rows_for};
use crate::transcriber::Heard;
use inferlet::eta::prelude::*;
use inferlet::lane::Lane;
use inferlet::media::Audio;
use serde::Deserialize;

/// How the model's classes are spelled: its `meta.ctc`.
#[derive(Clone, Debug, Deserialize)]
pub struct Spelling {
    /// The class no character stands for.
    pub blank: u32,
    /// The text each class writes, by its id (a word break a space).
    pub spell: Vec<String>,
}

impl Spelling {
    /// The classes `best`, one a row, stand for, each with the rows it is
    /// the best of: repeats collapsed and the blank dropped.
    pub fn collapse(&self, best: &[u32]) -> Vec<Said> {
        let mut at = 0;
        best.chunk_by(|a, b| a == b)
            .filter_map(|run| {
                let rows = at..at + run.len();
                at = rows.end;
                let text =
                    (self.spell.get(run[0] as usize)).map_or(Vec::new(), |s| s.clone().into());
                (run[0] != self.blank).then_some(Said {
                    token: run[0],
                    text,
                    rows,
                })
            })
            .collect()
    }

    /// The text of the classes `ids`, its spaces single.
    pub fn text(&self, ids: &[u32]) -> String {
        let raw: String = ids
            .iter()
            .filter_map(|&id| self.spell.get(id as usize))
            .map(String::as_str)
            .collect();
        raw.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}

/// The bound model's CTC program.
pub struct Ctc {
    ear: Ear,
    spelling: Spelling,
    conv: Lane,
    encode: Lane,
}

impl Ctc {
    pub fn bind(spelling: serde_json::Value) -> Result<Ctc> {
        let spelling: Spelling = serde_json::from_value(spelling).map_err(|why| {
            format!("the model's `meta.ctc` is no spelling (`blank`, `spell`): {why}")
        })?;
        let encode = Lane::of("encode")?;
        let classes = encode.width("logits")? as usize;
        if spelling.spell.len() != classes {
            return Err(format!(
                "the model's `meta.ctc` spells {} classes, and `encode` scores {classes}",
                spelling.spell.len()
            ));
        }
        Ok(Ctc {
            ear: Ear::bound()?,
            spelling,
            conv: Lane::of("audio.conv")?,
            encode,
        })
    }

    /// The transcript of `clip`, sent whole to `on_text`.
    pub async fn transcribe(&self, clip: &Audio, on_text: &mut dyn FnMut(&str)) -> Result<Heard> {
        let pipe = Pipeline::new();
        let (features, rows) = (self.ear)
            .stem(&self.conv, clip, 0, clip.frames(), &pipe)
            .await?;
        let (axis, x) = rows_for(&self.encode, features, rows)?;
        let classes = self.encode.width("logits")?;
        let pass = self.encode.pass()?;
        pass.input(0, &self.encode.input_on(axis)?.name, &x)?;
        pass.readout(&Channel::from_iter(0..rows))?;
        let out = Channel::new([rows, classes], dtype::f32);
        let n = rows;
        pass.epilogue(move || out.put(intrinsics::output_rows(0, "logits", n)));
        pass.submit(&pipe).context("the `encode` pass")?;
        let logits = out.take_host::<Vec<f32>>().await?;
        pipe.close();

        let best: Vec<u32> = logits
            .chunks_exact(classes as usize)
            .map(|row| argmax(row) as u32)
            .collect();
        let said = self.spelling.collapse(&best);
        let (words, segments) = spelled(&said, self.ear.row_seconds());
        let tokens: Vec<u32> = said.iter().map(|s| s.token).collect();
        let text = self.spelling.text(&tokens);
        if !text.is_empty() {
            on_text(&text);
        }
        Ok(Heard {
            text,
            tokens,
            words,
            segments,
            ..Heard::default()
        })
    }
}

/// The index of `row`'s greatest value (the first of a tie).
pub fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
            if v > best.1 { (i, v) } else { best }
        })
        .0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wav2Vec2's (`facebook/wav2vec2-base-960h`), as `models/wav2vec2.poem` states it, cut short.
    fn spelling() -> Spelling {
        serde_json::from_value(serde_json::json!({
            "blank": 0,
            "spell": ["", "", "", "", " ", "E", "T", "A", "O", "N", "I", "H", "S", "R", "D", "L"],
        }))
        .unwrap()
    }

    #[test]
    fn repeats_collapse_and_the_blank_parts_them() {
        let s = spelling();
        // T T _ H E E | | L L _ L O  ->  "THE LLO"
        let best = [6, 6, 0, 11, 5, 5, 4, 4, 15, 15, 0, 15, 8];
        let ids = |best: &[u32]| -> Vec<u32> { s.collapse(best).iter().map(|s| s.token).collect() };
        let said = s.collapse(&best);
        assert_eq!((said[1].rows.clone(), said[2].rows.clone()), (3..4, 4..6));
        let (words, _) = spelled(&said, 0.02);
        assert_eq!(
            (words[0].word.as_str(), words[1].word.as_str()),
            ("THE", "LLO")
        );
        let ids_of = ids;
        let ids = ids_of(&best);
        assert_eq!(ids, [6, 11, 5, 4, 15, 15, 8]);
        assert_eq!(s.text(&ids), "THE LLO");
        assert_eq!(s.text(&ids_of(&[4, 0, 4, 6, 4])), "T");
        assert_eq!(ids_of(&[0, 0, 0]), Vec::<u32>::new());
    }

    #[test]
    fn the_first_greatest_wins() {
        assert_eq!(argmax(&[0.1, 0.7, 0.7, -1.0]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY, -3.0]), 1);
    }
}
