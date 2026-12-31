//! A trunk that speaks a frame's first code as its next token, and a tower
//! over the trunk's rows that draws the frame's later codes one after
//! another, as Fish Audio's Drama-3 does. The tower reads a row a trunk
//! row, its hidden: a prompt's many at once (the reading `audio.rows`), and
//! a frame's a fire a code (`audio.1`, `audio.2`, ..), each reading the
//! hidden the last left and the code just drawn, and each writing its own
//! layers of the one row, frozen with the last. The frames are decoded a
//! piece at a time as they are said ([`crate::hear`]).

use crate::depth::Turn;
use crate::hear::Hearing;
use crate::kv::{Kv, Rows};
use crate::sample::{Rng, Within};
use crate::speech::{Pacing, stated};
use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, most_read};
use inferlet::pieces::{Pieces, encode_marked};
use serde::Deserialize;
use serde_json::Value;

/// The code that ends speech, drawn in a frame's first book's place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub struct End {
    pub code: u32,
}

/// The speakers a text names: so many, each by its `tag` with its number for
/// `{}`, which leads what it says.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Speakers {
    pub tag: String,
    pub count: u32,
}

impl Speakers {
    fn tag(&self, speaker: u32) -> String {
        self.tag.replace("{}", &speaker.to_string())
    }
}

/// A first code drawn again, by `sampling`, where it is one of the last
/// `window` frames'.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Again {
    pub window: usize,
    pub sampling: Within,
}

/// What the tower draws: a frame's `books` codes, a book's rows of the code
/// table `stride` past the last one's; and what a frame's row of the trunk
/// counts its token and its second code for (`weight` each).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Tower {
    pub books: usize,
    pub stride: u32,
    pub weight: f32,
}

/// The codec's readings: a frame's codes to its row, and a run of rows to
/// audio.
pub const CODEC: [&str; 2] = ["codec.frames", "codec.decode"];

/// The release whose checkpoint holds the codec.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Codec {
    pub release: String,
}

/// What the model's meta states of its speech: the audio's `rate` and a
/// frame's samples, the pieces a stream is cut into, the turn around the
/// text, its speakers and the one an unnamed voice speaks as, the token of
/// the row of a frame whose first code is 0 (`frame_token`: a frame's is so
/// many past it), the most frames a request speaks, what ends speech, how a
/// code is drawn and a first code drawn `again`, the `tower`, and where the
/// `codec` is held.
#[derive(Clone, Debug, PartialEq)]
pub struct Meta {
    pub rate: u32,
    pub frame_samples: u32,
    pub pacing: Pacing,
    pub turn: Turn,
    pub speakers: Speakers,
    pub default_speaker: u32,
    pub frame_token: u32,
    pub max_frames: usize,
    pub end: End,
    pub sampling: Within,
    pub again: Again,
    pub tower: Tower,
    pub codec: Codec,
}

impl Meta {
    /// The speech `meta` states, where it states a `tower`.
    ///
    /// # Errors
    ///
    /// A key it lacks or states unreadably, or facts that do not agree.
    pub fn of(meta: &Value) -> Option<Result<Meta>> {
        meta.get("tower")?;
        Some(Meta::read(meta))
    }

    fn read(meta: &Value) -> Result<Meta> {
        let meta = Meta {
            rate: stated(meta, "rate")?,
            frame_samples: stated(meta, "frame_samples")?,
            pacing: stated(meta, "pacing")?,
            turn: stated(meta, "turn")?,
            speakers: stated(meta, "speakers")?,
            default_speaker: stated(meta, "default_speaker")?,
            frame_token: stated(meta, "frame_token")?,
            max_frames: stated(meta, "max_frames")?,
            end: stated(meta, "end")?,
            sampling: stated(meta, "sampling")?,
            again: stated(meta, "again")?,
            tower: stated(meta, "tower")?,
            codec: stated(meta, "codec")?,
        };
        if meta.end.code >= meta.frame_token {
            return Err(format!(
                "this model's meta ends speech at token {}, among its frames' from {}",
                meta.end.code, meta.frame_token
            ));
        }
        if meta.tower.books < 3 || meta.max_frames == 0 {
            return Err(format!(
                "this model's meta states {} books a frame and {} frames",
                meta.tower.books, meta.max_frames
            ));
        }
        Ok(meta)
    }
}

/// The model's readings.
pub struct Talker<'a> {
    meta: &'a Meta,
    trunk: Lane,
    rows: Lane,
    steps: Vec<Lane>,
}

/// The most rows of a prompt the trunk hands the tower a fire: each is a row
/// it reads out, and a load may read out fewer.
const HANDED: usize = 64;

impl<'a> Talker<'a> {
    /// # Errors
    ///
    /// A reading the model lacks, or one of another geometry.
    pub fn bind(meta: &'a Meta) -> Result<Talker<'a>> {
        let trunk = Lane::of("lm")?;
        let books = meta.tower.books;
        let tokens = meta.frame_token + meta.tower.stride;
        if tokens > trunk.width("logits")? {
            return Err(format!(
                "this model's meta states frames up to token {tokens}, past its trunk's"
            ));
        }
        let steps = (1..books)
            .map(|k| Lane::of(&format!("audio.{k}")))
            .collect::<Result<Vec<_>>>()?;
        Ok(Talker {
            meta,
            trunk,
            rows: Lane::of("audio.rows")?,
            steps,
        })
    }

    /// The turn that asks for `text`, which a speaker's tag leads: its own
    /// where it opens with one, else `speaker`'s. The tags a text spells are
    /// those tokens, and every other character of it is text.
    ///
    /// # Errors
    ///
    /// A model of no one tokenizer, or nothing to say.
    pub fn turn(&self, speaker: u32, text: &str) -> Result<Vec<u32>> {
        let speakers = &self.meta.speakers;
        let tags: Vec<String> = (0..speakers.count).map(|n| speakers.tag(n)).collect();
        let tags: Vec<&str> = tags.iter().map(String::as_str).collect();
        let mut bare = text.to_string();
        for tag in &tags {
            bare = bare.replace(tag, "");
        }
        if bare.trim().is_empty() {
            return Err("nothing to say".into());
        }
        let mut turn = Pieces::new();
        turn.control(&self.meta.turn.open);
        if !tags.iter().any(|tag| text.trim_start().starts_with(tag)) {
            turn.control(&speakers.tag(speaker)).data(" ");
        }
        turn.user(text, &tags).control(&self.meta.turn.close);
        Ok(turn.try_encode(encode_marked)?.tokens)
    }

    /// `turn` spoken, at most `most` frames, its audio handed to `sink` a
    /// piece at a time. Speech that reaches `most` short of its end is cut
    /// there: `cut` is told the frames spoken, ahead of the last piece.
    ///
    /// # Errors
    ///
    /// A fire the runtime refuses.
    pub async fn speak(
        &self,
        turn: &[u32],
        most: usize,
        by: Within,
        seed: u64,
        cut: &mut dyn FnMut(usize),
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let meta = self.meta;
        let pipe = Pipeline::new();
        let mut rng = Rng::new(seed);
        let mut kv = Kv::new(self.trunk.clone(), 0)?;
        let mut tower = Kv::new(self.rows.clone(), 0)?;
        let mut frames = Kv::new(Lane::of(CODEC[0])?, 0)?;
        let mut hearing = Hearing::new()?;
        let (last, ahead) = turn.split_last().ok_or("nothing to say")?;
        let handed = match most_read(&self.trunk.decl) {
            0 => HANDED,
            most => HANDED.min(most as usize),
        };
        for (i, part) in ahead.chunks(handed).enumerate() {
            self.hand(&mut kv, &mut tower, part, (i * handed) as u32, &pipe)?;
        }
        let mut row = Rows::new(1);
        row.words(&[*last]);
        let mut at = ahead.len() as u32;
        // The row's own frame, which the tower embeds: none in the prompt.
        let mut own: Option<Vec<u32>> = None;
        let mut firsts = Vec::new();
        let (mut said, mut taken) = (0, 0);
        loop {
            let (logits, hidden, _pass) = self.read(&mut kv, &row, at, &pipe).await?;
            let first = self.first(&logits, &firsts, by, &mut rng);
            let ended = first.is_none();
            if let Some(first) = first {
                let frame = self
                    .later(
                        &mut tower,
                        at,
                        first,
                        own.as_deref(),
                        hidden,
                        by,
                        &mut rng,
                        &pipe,
                    )
                    .await?;
                let codes: Vec<i32> = frame.iter().map(|&c| c as i32).collect();
                let codes = Channel::from_shaped([1, frame.len() as u32], codes.as_slice());
                frames.grow(said as u32 + 1)?;
                let rows = frames.fire(&[0], said as u32, &[("codes", &codes)], &pipe)?;
                hearing.take(rows.all().await?);
                firsts.push(first);
                row = Rows::new(1);
                row.frames(&[meta.tower.stride + frame[1]], 0, meta.frame_token + first);
                row.weigh(meta.tower.weight);
                own = Some(frame);
                at += 1;
                said += 1;
            }
            let done = ended || said == most;
            if done && !ended {
                cut(said);
            }
            if let Some(end) = meta.pacing.cut(said, taken) {
                taken = end;
                sink(&hearing.hear(&pipe).await?)?;
            } else if done {
                sink(&hearing.hear(&pipe).await?)?;
            }
            if done {
                break;
            }
        }
        pipe.close();
        Ok(())
    }

    /// The prompt's `tokens` from row `at` on through the trunk, then the
    /// tower over its hidden of them.
    fn hand(
        &self,
        kv: &mut Kv,
        tower: &mut Kv,
        tokens: &[u32],
        at: u32,
        pipe: &Pipeline,
    ) -> Result<()> {
        let n = tokens.len() as u32;
        let width = self.trunk.width("hidden")?;
        let mut rows = Rows::new(1);
        rows.words(tokens);
        let hidden = Channel::new([n, width], dtype::f32).queued();
        let trunk = kv.read(&self.trunk, &rows, at, &[], &Channel::from_iter(0..n))?;
        trunk.epilogue(move || {
            hidden.put(reshape(intrinsics::output(0, "hidden"), [n, width]));
        });
        trunk.submit(pipe).context("the prompt")?;
        let given = [("tower", &hidden)];
        let last = Channel::from([n - 1]);
        let pass = tower.read(&self.rows, &rows, at, &given, &last)?;
        pass.submit(pipe).context("the prompt's tower")?;
        trunk.release_on_drop();
        pass.release_on_drop();
        Ok(())
    }

    /// The trunk over `rows` from row `at` on: the last one's logits, from
    /// the token that ends speech to the last frame's, and its hidden, a
    /// channel that goes with the pass.
    async fn read(
        &self,
        kv: &mut Kv,
        rows: &Rows,
        at: u32,
        pipe: &Pipeline,
    ) -> Result<(Vec<f32>, Channel, ForwardPass)> {
        let last = Channel::from([rows.len() as u32 - 1]);
        let pass = kv.read(&self.trunk, rows, at, &[], &last)?;
        let vocab = self.trunk.width("logits")?;
        let width = self.trunk.width("hidden")?;
        let end = self.meta.end.code;
        let band = self.meta.frame_token + self.meta.tower.stride - end;
        let out = Channel::new([band], dtype::f32);
        let hidden = Channel::new([1, width], dtype::f32).queued();
        pass.epilogue(move || {
            let logits = reshape(intrinsics::output(0, "logits"), [vocab]);
            out.put(gather(&logits, iota(band) + end));
            hidden.put(reshape(intrinsics::output(0, "hidden"), [1, width]));
        });
        pass.submit(pipe).context("the trunk")?;
        pass.release_on_drop();
        Ok((out.take_host::<Vec<f32>>().await?, hidden, pass))
    }

    /// A frame's first code off the trunk's logits (`end`'s first, then the
    /// tokens on to the frames'), none where speech ends.
    fn first(&self, logits: &[f32], said: &[u32], by: Within, rng: &mut Rng) -> Option<u32> {
        let meta = self.meta;
        let from = (meta.frame_token - meta.end.code) as usize;
        let mut among = vec![logits[0]];
        among.extend(&logits[from..]);
        let window = &said[said.len().saturating_sub(meta.again.window)..];
        let drawn = by.draw(&among, rng.unit());
        let again = meta.again.sampling.draw(&among, rng.unit());
        let code = match drawn.checked_sub(1) {
            Some(code) if window.contains(&code) => again,
            _ => drawn,
        };
        code.checked_sub(1)
    }

    /// The frame whose first code is `first`, its later ones drawn over the
    /// trunk's row `at` (`own` that row's frame, `hidden` its hidden).
    #[allow(clippy::too_many_arguments)]
    async fn later(
        &self,
        tower: &mut Kv,
        at: u32,
        first: u32,
        own: Option<&[u32]>,
        mut hidden: Channel,
        by: Within,
        rng: &mut Rng,
        pipe: &Pipeline,
    ) -> Result<Vec<u32>> {
        let Tower { books, stride, .. } = self.meta.tower;
        // The row's own codes past the one its trunk row holds.
        let held = books as u32 - 2;
        let (own, weight) = own.map_or_else(
            || (vec![0; books - 2], 0.0f32),
            |frame| {
                let rows = (2u32..).zip(&frame[2..]);
                (rows.map(|(b, &c)| (b * stride + c) as i32).collect(), 1.0)
            },
        );
        tower.grow(at + 1)?;
        let mut frame = vec![first];
        // (held until the frame is drawn: each reads what the one before made)
        let mut passes = Vec::new();
        for lane in &self.steps {
            let said = frame[frame.len() - 1];
            let code = Channel::from_shaped([1, 1], &[said as i32][..]);
            let one = Channel::from_shaped([1, 1], &[1f32][..]);
            let frame_codes = Channel::from_shaped([1, held], own.as_slice());
            let frame_weights = Channel::from_shaped([1, held], vec![weight; books - 2].as_slice());
            let mut inputs = vec![("tower", &hidden), ("code", &code), ("code_weight", &one)];
            if frame.len() == 1 {
                inputs.push(("frame_codes", &frame_codes));
                inputs.push(("frame_weights", &frame_weights));
            }
            let readout = Channel::from([0u32]);
            let last = frame.len() + 1 == books;
            let fold = if last { Fold::All } else { Fold::None };
            let pass =
                tower.pass_folding(lane, &Channel::from([0i32]), 1, at, &inputs, &readout, fold)?;
            let (codes, width) = (lane.width("code_logits")?, lane.width("hidden")?);
            let out = Channel::new([codes], dtype::f32);
            let next = Channel::new([1, width], dtype::f32).queued();
            pass.epilogue(move || {
                out.put(reshape(intrinsics::output(0, "code_logits"), [codes]));
                if !last {
                    next.put(reshape(intrinsics::output(0, "hidden"), [1, width]));
                }
            });
            pass.submit(pipe).context("the tower")?;
            pass.release_on_drop();
            passes.push(pass);
            frame.push(by.draw(&out.take_host::<Vec<f32>>().await?, rng.unit()));
            hidden = next;
        }
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `models/fish_drama3.poem`'s meta.
    const DRAMA3: &str = r#"{
        "rate": 44100, "frame_samples": 2048,
        "pacing": {"first": 12, "every": 24},
        "turn": {"open": "<|im_start|>system\n", "close": "<|voice|>"},
        "speakers": {"tag": "<|speaker:{}|>", "count": 16}, "default_speaker": 0,
        "frame_token": 248099, "max_frames": 2048, "end": {"code": 248046},
        "sampling": {"temperature": 0.7, "top_k": 30, "top_p": 0.7},
        "again": {"window": 16, "sampling": {"temperature": 1.0, "top_k": 30, "top_p": 0.95}},
        "tower": {"books": 10, "stride": 4096, "weight": 0.70710677},
        "codec": {"release": "fishaudio/drama-3"}
    }"#;

    #[test]
    fn a_meta_stating_a_tower_reads_as_one() {
        let meta: Value = serde_json::from_str(DRAMA3).unwrap();
        let read = Meta::of(&meta).unwrap().unwrap();
        assert_eq!(read.speakers.tag(3), "<|speaker:3|>");
        assert_eq!(read.again.window, 16);
        let mut other = meta.clone();
        other.as_object_mut().unwrap().remove("tower");
        assert!(Meta::of(&other).is_none());
        let mut within = meta;
        within["end"]["code"] = 248100.into();
        assert!(Meta::of(&within).unwrap().is_err());
    }
}
