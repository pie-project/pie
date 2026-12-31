//! How a chat model hears a clip its request carries, as its program's
//! `meta.audio` states it: the clip's log-mel (the host's, by
//! `audio.decode`) in chunks through `audio.conv`, those rows through the
//! `audio.encode`, and the encoder's rows read by the `text` reading
//! (its stream `audio`, [`inferlet::step::Heard`]) where the prompt spells
//! the clip's pads. A model whose meta states no `audio.span` hears no clip
//! in a chat. An encoder of rows is causal, each fire going on from the last;
//! one of voxels hears `window` rows at a time, each window alone
//! ([`windows`]). `marks` has the seconds said between a clip's rows
//! ([`Marks`]). A clip of `alone` is heard a chunk of its samples at a time,
//! each as a clip of its own ([`Clip::alone`]). A model of no `audio.conv` makes its finished rows of the
//! clip's frames in `audio.encode` alone ([`passes`]).

use std::rc::Rc;

use inferlet::eta::prelude::*;
use inferlet::lane::{Lane, prefill_cuts};
use inferlet::media::Audio;
use inferlet::model::{self, InputAxis, RowCount};
use inferlet::pieces::Span;
use inferlet::serve::Blob;
use serde::{Deserialize, Deserializer};

/// One of a stem's convolutions over the frames: its kernel and stride,
/// and the frames it pads before and after. A model states it `[kernel,
/// stride, padding]` (the padding each side's) or `[kernel, stride, before,
/// after]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv {
    pub kernel: usize,
    pub stride: usize,
    pub before: usize,
    pub after: usize,
}

impl<'de> Deserialize<'de> for Conv {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Conv, D::Error> {
        match Vec::<usize>::deserialize(d)?[..] {
            [kernel, stride, pad] => Ok(Conv {
                kernel,
                stride,
                before: pad,
                after: pad,
            }),
            [kernel, stride, before, after] => Ok(Conv {
                kernel,
                stride,
                before,
                after,
            }),
            ref other => Err(serde::de::Error::custom(format!(
                "a convolution is `[kernel, stride, padding]` or `[kernel, stride, before, after]`, not {other:?}"
            ))),
        }
    }
}

/// The rows left of `len` frames after `convs`.
pub fn after_convs(convs: &[Conv], len: usize) -> usize {
    convs.iter().fold(len, |l, c| {
        (l + c.before + c.after)
            .checked_sub(c.kernel)
            .map_or(0, |span| span / c.stride.max(1) + 1)
    })
}

/// How a run of `len` frames of `mels` bands lies in the stem's grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Grid {
    /// A picture of bands by frames, one channel: `[mels, len, 1]`.
    #[default]
    Bands,
    /// A row of frames, the bands its channels: `[1, len, mels]`.
    Channels,
    /// The frames along the grid's depth, the bands its channels:
    /// `[len, 1, 1, mels]`.
    Depth,
}

impl Grid {
    /// Whether a run lies frame by frame, each frame's bands together.
    pub fn by_frame(self) -> bool {
        self != Grid::Bands
    }

    pub fn shape(self, mels: u32, len: u32) -> Vec<u32> {
        match self {
            Grid::Bands => vec![mels, len, 1],
            Grid::Channels => vec![1, len, mels],
            Grid::Depth => vec![len, 1, 1, mels],
        }
    }
}

/// A pass of an encoder that hears a clip's frames themselves: the `frames`
/// frames it reads from `start`, and of its `rows` rows the first `heard`,
/// which the pass before it made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pass {
    start: usize,
    frames: usize,
    rows: usize,
    heard: usize,
}

/// The passes, of `seat` frames at most, a clip of `frames` frames is made
/// `rows` rows in: one, or where a cut is heard past (`lead` rows ahead of
/// it, each `step` frames), each later one from its lead on. None where one
/// does not seat it and nothing says how it is cut.
fn passes(frames: usize, rows: usize, step: usize, lead: usize, seat: usize) -> Option<Vec<Pass>> {
    if frames <= seat {
        return Some(vec![Pass {
            start: 0,
            frames,
            rows,
            heard: 0,
        }]);
    }
    let most = seat / step.max(1);
    if lead == 0 || most <= lead {
        return None;
    }
    let (mut passes, mut made) = (Vec::new(), 0);
    while made < rows {
        let heard = lead.min(made);
        let from = made - heard;
        let n = most.min(rows - from);
        let start = from * step;
        passes.push(Pass {
            start,
            frames: (n * step).min(frames - start),
            rows: n,
            heard,
        });
        made = from + n;
    }
    Some(passes)
}

/// The whole seconds of a clip of `seconds`, `rows` rows, that a sequence of
/// `most` tokens fits beside nothing else (0: none bounds one), where it does
/// not fit the clip.
fn fitting(seconds: f64, rows: usize, most: u32) -> Option<f64> {
    (most > 0 && rows > most as usize).then(|| (seconds * f64::from(most) / rows as f64).floor())
}

/// A run of a prompt: its text, or a token no text spells, or several.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Said {
    Text(String),
    Token(u32),
    All(Vec<Said>),
}

impl Said {
    /// Its tokens, `context` where its text says `{context}`.
    #[must_use]
    pub fn tokens(&self, context: &str) -> Vec<u32> {
        match self {
            Said::Text(text) => model::encode(&text.replace("{context}", context)),
            Said::Token(id) => vec![*id],
            Said::All(runs) => runs.iter().flat_map(|run| run.tokens(context)).collect(),
        }
    }
}

/// The seconds a model has said between a clip's rows, in its text's digits:
/// every `every`-th, past the rows heard by then.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Marks {
    pub every: usize,
    pub rows_a_second: f64,
}

impl Marks {
    /// `rows` rows as the runs the marks part them into, each with the
    /// second said after it; the last may have none.
    pub fn runs(marks: Option<Marks>, rows: usize) -> Vec<(usize, Option<usize>)> {
        let mut runs = Vec::new();
        let mut from = 0;
        if let Some(Marks {
            every,
            rows_a_second,
        }) = marks.filter(|m| m.every > 0)
        {
            let a_mark = (rows_a_second * every as f64) as usize;
            for mark in 1..=(rows as f64 / rows_a_second) as usize / every {
                runs.push((a_mark, Some(mark * every)));
                from += a_mark;
            }
        }
        if from < rows {
            runs.push((rows - from, None));
        }
        runs
    }
}

/// The sinusoid added to a chunk's `at`-th row.
fn position(at: usize, width: usize) -> Vec<f32> {
    let half = width / 2;
    let step = 10_000f64.ln() / (half - 1) as f64;
    let mut row = vec![0f32; width];
    for i in 0..half {
        let angle = at as f64 * (-step * i as f64).exp();
        row[i] = angle.sin() as f32;
        row[half + i] = angle.cos() as f32;
    }
    row
}

/// `rows`, each `width` wide and its place in its chunk of `steps` added.
pub fn placed(rows: &[f32], width: usize, steps: usize) -> impl Iterator<Item = f32> + '_ {
    rows.chunks_exact(width)
        .enumerate()
        .flat_map(move |(i, row)| {
            row.iter()
                .zip(position(i % steps, width))
                .map(|(x, p)| x + p)
        })
}

/// The stem's (`conv`'s) rows of `audio`'s frames, their count `rows`: its
/// chunks of `chunk` frames convolved each alone, as many a pass as
/// `chunks_a_pass` and the stem's seat let, a short last one padded with
/// zeros to the others, as a release batches them; its rows past its own
/// frames are dropped.
pub async fn stem(
    conv: &Lane,
    audio: &Audio,
    convs: &[Conv],
    (chunk, chunks_a_pass): (usize, usize),
    rows: usize,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let (mels, frames) = (audio.mels(), audio.frames() as usize);
    let (count, len) = match frames {
        n if n <= chunk => (1, n),
        n => (n.div_ceil(chunk), chunk),
    };
    let steps = after_convs(convs, len) as u32;
    let mel = conv.input_on(InputAxis::Voxel)?;
    let seated = mel.rows.and_then(RowCount::most).map_or(usize::MAX, |n| {
        (n as usize * mel.width as usize) / (mels as usize * len)
    });
    let a_pass = chunks_a_pass.min(seated).max(1);
    let mut stem: Vec<f32> = Vec::new();
    for from in (0..count).step_by(a_pass) {
        let n = (count - from).min(a_pass) as u32;
        let x = Channel::seeded([n, mels, len as u32, 1], dtype::f32);
        x.set_audio(audio, (from * len) as u32, len as u32, n, false)?;
        let mut out = conv
            .fire(&[(&mel.name, &x)], &[("features", n * steps)], pipe)
            .await?;
        stem.append(&mut out[0]);
    }
    stem.truncate(rows * conv.width("features")? as usize);
    Ok(stem)
}

/// The encoder's (`encode`'s) rows over `rows`, the stem's each `width` wide
/// and placed: every `window` of them alone, as many whole windows a pass as
/// the encoder's input seats, a frame each, and a short last one in its own.
pub async fn windows(
    encode: &Lane,
    rows: &[f32],
    width: usize,
    window: usize,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let input = encode.input_on(InputAxis::Voxel)?;
    let written = encode.output()?;
    let total = rows.len() / width;
    let whole = total / window;
    let mut heard = Vec::with_capacity(total * written.width as usize);
    let mut fire = async |x: Channel, n: usize| -> Result<()> {
        let mut out = encode
            .fire(&[(&input.name, &x)], &[(&written.name, n as u32)], pipe)
            .await?;
        heard.append(&mut out[0]);
        Ok(())
    };
    let (full, rest) = rows.split_at(whole * window * width);
    let seated = input
        .rows
        .and_then(RowCount::most)
        .map_or(whole, |n| n as usize / window);
    for some in full.chunks(seated.max(1) * window * width) {
        let n = some.len() / width;
        let grid = [(n / window) as u32, window as u32, 1, width as u32];
        fire(Channel::from_shaped(grid, some), n).await?;
    }
    if !rest.is_empty() {
        let n = total % window;
        fire(Channel::from_shaped([n as u32, 1, width as u32], rest), n).await?;
    }
    Ok(heard)
}

/// What a model's `meta.audio` states of a clip in a chat.
#[derive(Clone, Debug, Deserialize)]
pub struct Ear {
    /// The frames `audio.conv` convolves together, each chunk alone, and the
    /// most chunks a pass of it takes; none where `audio.encode` hears the
    /// whole clip.
    #[serde(default)]
    pub chunk: Option<usize>,
    #[serde(default)]
    pub chunks_a_pass: Option<usize>,
    pub convs: Vec<Conv>,
    /// What the template writes around a clip and for each of its rows:
    /// `[open, pad, close]`.
    pub span: [Said; 3],
    /// The longest clip, in seconds, where the release names one; any is
    /// held to what a sequence's context fits.
    #[serde(default)]
    pub largest: Option<f64>,
    /// The rows an encoder of voxels hears at a time.
    #[serde(default)]
    pub window: Option<usize>,
    #[serde(default)]
    pub marks: Option<Marks>,
    /// How the frames lie in the grid of an `audio.encode` that hears them.
    #[serde(default)]
    pub grid: Grid,
    /// The rows ahead of a cut its next row hears yet, where such a clip is
    /// cut into passes ([`passes`]).
    #[serde(default)]
    pub lead: usize,
    /// Whether each chunk is a clip of its own: its log-mel, padded with
    /// silence as `pad_to` says and heard as far as its samples go, and rows
    /// that read one another.
    #[serde(default)]
    pub alone: bool,
    /// The samples a frame is.
    #[serde(default)]
    pub hop: usize,
}

/// A clip as its model hears it, and the rows it is heard as.
pub struct Clip {
    ear: Rc<Ear>,
    pub audio: Audio,
    pub rows: usize,
    /// Its runs in the prompt: each one's first token past the clip's first
    /// row's, and how many rows it is.
    pub runs: Vec<(u32, usize)>,
}

/// What shapes a clip's rows but the clip and the lane they are read on: how
/// [`Clip::hear`] makes them.
const HOW: &str = "audio.conv, audio.encode";

impl Ear {
    /// The bound model's; none where it hears no clip in a chat.
    ///
    /// # Errors
    ///
    /// Its meta states a span and no geometry that reads.
    pub fn of_model() -> std::result::Result<Option<Rc<Ear>>, String> {
        let meta = inferlet::meta::meta_value()?;
        let Some(audio) = meta.get("audio").filter(|a| a.get("span").is_some()) else {
            return Ok(None);
        };
        // (a deployment may leave the part that hears out)
        if Lane::of("audio.encode").is_err() {
            return Ok(None);
        }
        serde_json::from_value(audio.clone())
            .map(|ear| Some(Rc::new(ear)))
            .map_err(|why| format!("the model's `meta.audio` does not read: {why}"))
    }

    /// The rows a clip of `frames` frames is heard as: each chunk's, the
    /// short last one's its own.
    pub fn rows(&self, frames: usize) -> usize {
        let chunk = self.chunk.unwrap_or(usize::MAX);
        let whole = match frames / chunk {
            0 => 0,
            chunks => chunks * after_convs(&self.convs, chunk),
        };
        whole + after_convs(&self.convs, frames % chunk)
    }

    /// The rows `samples` samples are heard as in chunks each a clip of its
    /// own ([`Ear::alone`]), whole rows a chunk.
    fn rows_alone(&self, samples: usize) -> usize {
        let step: usize = self.convs.iter().map(|c| c.stride).product();
        samples.div_ceil((self.hop * step).max(1))
    }

    /// The passes of an `audio.encode` alone over `audio`, `rows` rows.
    fn passes(&self, encode: &Lane, audio: &Audio, rows: usize) -> Result<Vec<Pass>> {
        let input = encode.input_on(InputAxis::Voxel)?;
        let seat = input.rows.and_then(RowCount::most).map_or(usize::MAX, |n| {
            n as usize * input.width as usize / audio.mels() as usize
        });
        let frames = audio.frames() as usize;
        let step = self.convs.iter().map(|c| c.stride).product();
        passes(frames, rows, step, self.lead, seat).ok_or_else(|| {
            let seconds = audio.seconds();
            format!(
                "audio: a clip of {seconds:.1} s is past the {:.1} s one pass of this model hears here",
                seconds * seat as f64 / frames as f64
            )
        })
    }

    /// The clip of `bytes`, a sound file, and its span.
    ///
    /// # Errors
    ///
    /// Bytes that are no sound, or a clip shorter than a frame or longer than
    /// the model hears.
    pub fn listen(self: &Rc<Self>, bytes: &[u8]) -> std::result::Result<(Span, Clip), String> {
        let audio = Audio::decode(&Blob::from_bytes(bytes, "audio/wav"))
            .map_err(|why| format!("audio: {why}"))?;
        let seconds = audio.seconds();
        if let Some(largest) = self.largest.filter(|&largest| seconds > largest) {
            return Err(format!(
                "audio: a clip of {seconds:.0} s is past the {largest:.0} s this model hears"
            ));
        }
        let rows = if self.alone {
            self.rows_alone(audio.length() as usize)
        } else {
            self.rows(audio.frames() as usize)
        };
        if let Some(fits) = fitting(seconds, rows, model::max_sequence_tokens()) {
            return Err(format!(
                "[context_length_exceeded] audio: a clip of {seconds:.0} s is {rows} tokens, and \
                 the context here fits {fits:.0} s of it at most; send a shorter clip, or raise \
                 `[engine] max_context` where the model has positions past it"
            ));
        }
        if Lane::of("audio.conv").is_err() {
            self.passes(&Lane::of("audio.encode")?, &audio, rows)?;
        }
        let [open, pad, close] = &self.span;
        let [pad] = pad.tokens("")[..] else {
            return Err("the model's `meta.audio.span` states no one token a row".into());
        };
        let (mut tokens, mut runs) = (open.tokens(""), Vec::new());
        let run = tokens.len() as u32;
        for (count, second) in Marks::runs(self.marks, rows) {
            runs.push((tokens.len() as u32 - run, count));
            tokens.extend(std::iter::repeat_n(pad, count));
            if let Some(second) = second {
                tokens.extend(model::encode(&second.to_string()));
            }
        }
        tokens.extend(close.tokens(""));
        let clip = Clip {
            ear: self.clone(),
            audio,
            rows,
            runs,
        };
        Ok((Span { tokens, run }, clip))
    }
}

impl Clip {
    /// How each of its runs' rows are made ([`HOW`]), a later one's named by
    /// the row it goes on from.
    pub fn how(&self) -> Vec<Vec<u8>> {
        let mut from = 0;
        (self.runs.iter())
            .map(|(_, rows)| {
                let how = match from {
                    0 => HOW.to_string(),
                    from => format!("{HOW}, from row {from}"),
                };
                from += rows;
                how.into_bytes()
            })
            .collect()
    }

    /// The rows `encode` makes of the clip's frames themselves.
    async fn encoded(&self, encode: &Lane, pipe: &Pipeline) -> Result<Vec<f32>> {
        let (input, written) = (encode.input_on(InputAxis::Voxel)?, encode.output()?);
        let mut heard = Vec::with_capacity(self.rows * written.width as usize);
        for pass in self.ear.passes(encode, &self.audio, self.rows)? {
            let (start, len) = (pass.start as u32, pass.frames as u32);
            let grid = self.ear.grid;
            let shape = match grid.shape(self.audio.mels(), len)[..] {
                [height, width, channels] => [1, height, width, channels],
                [depth, height, width, channels] => [depth, height, width, channels],
                _ => return Err("a grid is three or four axes".into()),
            };
            let x = Channel::seeded(shape, dtype::f32);
            x.set_audio(&self.audio, start, len, 1, grid.by_frame())?;
            let out = encode
                .fire(
                    &[(&input.name, &x)],
                    &[(&written.name, pass.rows as u32)],
                    pipe,
                )
                .await?;
            heard.extend_from_slice(&out[0][pass.heard * written.width as usize..]);
        }
        Ok(heard)
    }

    /// The clip's rows, each `chunk` frames of it heard as a clip of its own.
    async fn alone(
        &self,
        conv: &Lane,
        encode: &Lane,
        chunk: usize,
        pipe: &Pipeline,
    ) -> Result<Vec<f32>> {
        let ear = &self.ear;
        let (mel, wide) = (
            conv.input_on(InputAxis::Voxel)?,
            conv.width("features")? as usize,
        );
        let (total, len) = (self.audio.length(), (chunk * ear.hop) as u32);
        let mut heard = Vec::new();
        for start in (0..total).step_by(len.max(1) as usize) {
            let samples = len.min(total - start);
            let piece = self.audio.piece(start, samples)?;
            // Its whole frames; a row past them hears none.
            let frames = samples as usize / ear.hop;
            let rows = ear.rows_alone(samples as usize);
            let mut stem = Vec::with_capacity(rows * wide);
            if frames > 0 {
                let x = Channel::seeded([1, piece.mels(), frames as u32, 1], dtype::f32);
                x.set_audio(&piece, 0, frames as u32, 1, false)?;
                let made = after_convs(&ear.convs, frames) as u32;
                let mut out = conv
                    .fire(&[(&mel.name, &x)], &[("features", made)], pipe)
                    .await?;
                stem.append(&mut out[0]);
            }
            stem.resize(rows * wide, 0.0);
            let most = model::max_pass_rows();
            if rows > most as usize {
                return Err(format!(
                    "audio: this model hears {rows} rows of a clip together, and a pass here \
                     holds {most}; raise the rows a pass holds"
                ));
            }
            heard.append(&mut encoded_rows(encode, &stem, rows, pipe).await?);
        }
        Ok(heard)
    }

    /// The encoder's rows for the clip, `[rows][width]`.
    ///
    /// # Errors
    ///
    /// The model has no such readings, or a fire fails.
    pub async fn hear(&self, pipe: &Pipeline) -> Result<Vec<f32>> {
        let (ear, encode) = (&self.ear, Lane::of("audio.encode")?);
        let Ok(conv) = Lane::of("audio.conv") else {
            return self.encoded(&encode, pipe).await;
        };
        let chunk = ear
            .chunk
            .ok_or("the model's `meta.audio` states no `chunk`")?;
        if ear.alone {
            return self.alone(&conv, &encode, chunk, pipe).await;
        }
        let chunks = (chunk, ear.chunks_a_pass.unwrap_or(1));
        let stem = stem(&conv, &self.audio, &ear.convs, chunks, self.rows, pipe).await?;
        if let Some(window) = ear
            .window
            .filter(|_| encode.input_on(InputAxis::Voxel).is_ok())
        {
            let wide = conv.width("features")? as usize;
            let steps = after_convs(&ear.convs, chunk);
            let rows: Vec<f32> = placed(&stem, wide, steps).collect();
            return windows(&encode, &rows, wide, window, pipe).await;
        }
        encoded_rows(&encode, &stem, self.rows, pipe).await
    }
}

/// The rows an `encode` of rows makes of `count` rows `stem`, on a working set
/// of their own, each pass going on from the last.
async fn encoded_rows(
    encode: &Lane,
    stem: &[f32],
    count: usize,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let rows = encode.input_on(InputAxis::Row)?;
    let written = encode.output()?;
    let (wide, width) = (rows.width as usize, written.width);
    let ws = WorkingSet::new();
    let mut heard = Vec::with_capacity(count * width as usize);
    for cut in prefill_cuts(count as u32, model::max_pass_rows()) {
        let n = cut.len() as u32;
        let values = &stem[cut.start as usize * wide..cut.end as usize * wide];
        let x = Channel::from_shaped([n, rows.width], values);
        let hidden = Channel::new([n, width], dtype::f32);
        let name = written.name.clone();
        let pass = encode.pass()?;
        pass.release_on_drop();
        encode.stand_in(&pass, n)?;
        pass.input(0, &rows.name, &x)?;
        // (one that reads every row of a pass keeps none)
        if encode.decl.state {
            pass.state(&[&ws], StateGeometry::folding())?;
        }
        pass.epilogue(move || hidden.put(intrinsics::output_rows(0, &name, n)));
        pass.submit(pipe).context("the `audio.encode` fire")?;
        heard.append(&mut hidden.take_host::<Vec<f32>>().await?);
    }
    Ok(heard)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A second of 100 frames is 13 rows, a short last chunk its own.
    #[test]
    fn a_clip_is_heard_a_chunk_at_a_time() {
        let ear: Ear = serde_json::from_value(serde_json::json!({
            "chunk": 100, "chunks_a_pass": 30, "largest": 60,
            "convs": [[3, 2, 1], [3, 2, 1], [3, 2, 1]], "span": ["<", "p", ">"],
        }))
        .unwrap();
        assert_eq!([97, 100, 101, 300].map(|n| ear.rows(n)), [13, 13, 14, 39]);
        // Of its samples, where each chunk is a clip of its own.
        let ear = Ear {
            hop: 160,
            alone: true,
            ..ear
        };
        assert_eq!([1, 1280, 1281].map(|n| ear.rows_alone(n)), [1, 1, 2]);
    }

    /// A clip one reading hears is as many rows as its convolutions leave of
    /// it, and where a pass does not seat it is cut only where a lead is
    /// stated: each later pass goes on where the last ended, its lead before.
    #[test]
    fn a_clip_of_one_reading_is_cut_past_its_lead() {
        let ear = |convs: serde_json::Value| -> Ear {
            serde_json::from_value(serde_json::json!({
                "convs": convs, "largest": 60, "span": ["", "p", ""],
            }))
            .unwrap()
        };
        assert_eq!(ear(serde_json::json!([[1920, 1920, 0]])).rows(19_200), 10);
        assert_eq!(ear(serde_json::json!([])).rows(37), 37);
        let pass = |start, frames, rows, heard| Pass {
            start,
            frames,
            rows,
            heard,
        };
        assert_eq!(passes(100, 10, 10, 2, 100), Some(vec![pass(0, 100, 10, 0)]));
        assert_eq!(passes(100, 10, 10, 0, 50), None);
        assert_eq!(
            passes(100, 10, 10, 2, 50),
            Some(vec![
                pass(0, 50, 5, 0),
                pass(30, 50, 5, 2),
                pass(60, 40, 4, 2)
            ])
        );
    }

    #[test]
    fn a_clip_past_the_context_is_told_what_fits() {
        assert_eq!(fitting(100.0, 1250, 0), None);
        assert_eq!(fitting(100.0, 1250, 1250), None);
        assert_eq!(fitting(100.0, 1250, 1024), Some(81.0));
    }

    /// 62 rows every 5 s of 12.5 a second, 25 every 2 s: the second is said
    /// past them, at the clip's very end too.
    #[test]
    fn marks_part_a_clips_rows() {
        let marks = |every| {
            Some(Marks {
                every,
                rows_a_second: 12.5,
            })
        };
        assert_eq!(
            Marks::runs(marks(5), 130),
            [(62, Some(5)), (62, Some(10)), (6, None)]
        );
        assert_eq!(Marks::runs(marks(2), 50), [(25, Some(2)), (25, Some(4))]);
        assert_eq!(Marks::runs(marks(5), 40), [(40, None)]);
        assert_eq!(Marks::runs(None, 130), [(130, None)]);
    }
}
