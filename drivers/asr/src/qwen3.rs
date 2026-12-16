//! Qwen3-ASR's readings, as `examples/qwen3-asr` drives them: a clip's
//! log-mel through `audio.conv`, its frame rows through `audio.encode`, and
//! those rows spoken into the `text` reading in place of the audio tokens'
//! embeddings, which then writes `language <Name><asr_text><transcript>`.
//! A request's language is said for the model (`language <Name><asr_text>`
//! ahead of its answer) and its prompt is the system turn, the context
//! Qwen3-ASR spells its transcript after.
//!
//! The encoder's convolutions read the log-mel in chunks of 100 frames and
//! its attention in windows of 104 rows (8 chunks after the convolutions).
//! A voxel port takes one clip a pass, so whole chunks go a few to a clip, a
//! chunk a frame, and a short last chunk as a clip of its own; the windows
//! likewise.

use crate::format::unsent;
use inferlet::eta::prelude::*;
use inferlet::model;

const MELS: usize = 128;
const CHUNK: usize = 100;
const WINDOW_CHUNKS: usize = 8;
/// Chunks a convolution pass takes: its clip is `MELS * CHUNK` rows a chunk,
/// and the engine's voxel rung must hold them.
const CHUNKS_PER_PASS: usize = 2;
/// The marker between the stated language and the transcript.
const MARK: &str = "<asr_text>";

/// The languages Qwen3-ASR names, by ISO-639-1 code (Cantonese `yue`,
/// Filipino `fil`, both as the model card has them).
const LANGUAGES: &[(&str, &str)] = &[
    ("zh", "Chinese"),
    ("en", "English"),
    ("yue", "Cantonese"),
    ("ar", "Arabic"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("pt", "Portuguese"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("th", "Thai"),
    ("vi", "Vietnamese"),
    ("ja", "Japanese"),
    ("tr", "Turkish"),
    ("hi", "Hindi"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("sv", "Swedish"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("pl", "Polish"),
    ("cs", "Czech"),
    ("fil", "Filipino"),
    ("fa", "Persian"),
    ("el", "Greek"),
    ("ro", "Romanian"),
    ("hu", "Hungarian"),
    ("mk", "Macedonian"),
];

/// The name Qwen3-ASR gives the language `code` (or name), if it knows it.
pub fn language(code: &str) -> Option<&'static str> {
    let code = code.trim();
    let code = if code.eq_ignore_ascii_case("tl") {
        "fil"
    } else {
        code
    };
    LANGUAGES
        .iter()
        .find(|(c, n)| c.eq_ignore_ascii_case(code) || n.eq_ignore_ascii_case(code))
        .map(|(_, n)| *n)
}

/// The language and transcript of what the model wrote, `raw`; `forced`
/// where the prompt said the language, so `raw` is the transcript alone.
pub fn split(raw: &str, forced: Option<&str>) -> (Option<String>, String) {
    if let Some(name) = forced {
        return (Some(name.to_string()), raw.trim().to_string());
    }
    match raw.split_once(MARK) {
        Some((head, body)) => {
            let name = head.trim().trim_start_matches("language").trim();
            let name = (!name.is_empty() && name != "None").then(|| name.to_string());
            (name, body.trim().to_string())
        }
        None => (None, raw.trim().to_string()),
    }
}

/// The transcript so far of what the model wrote, `raw`: none until the
/// marker where the language was not said.
fn visible(raw: &str, forced: bool) -> Option<&str> {
    if forced {
        return Some(raw.trim_start());
    }
    raw.split_once(MARK).map(|(_, body)| body.trim_start())
}

/// The frames left of `len` after the three stride-2 convolutions.
fn after_convs(len: usize) -> usize {
    (0..3).fold(len, |l, _| (l - 1) / 2 + 1)
}

/// Audio tokens a clip of `frames` log-mel frames is heard as.
pub fn audio_tokens(frames: usize) -> usize {
    let full = frames / CHUNK;
    let tail = frames % CHUNK;
    full * after_convs(CHUNK) + if tail > 0 { after_convs(tail) } else { 0 }
}

/// The sinusoid the encoder adds to a chunk's `at`-th row.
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

/// A lane of reading `reading`, on `stream` if it has one.
struct Lane {
    reading: &'static str,
    stream: Option<&'static str>,
    decl: model::LaneDecl,
}

impl Lane {
    fn of(reading: &'static str, stream: Option<&'static str>) -> Result<Lane> {
        let mut switches = vec![("reading", reading)];
        switches.extend(stream.map(|s| ("stream", s)));
        let decl = model::lane_of(&switches)
            .map_err(|why| format!("this model has no `{reading}` lane: {why}"))?;
        Ok(Lane {
            reading,
            stream,
            decl,
        })
    }

    fn input(&self, axis: model::InputAxis) -> Result<&model::InputDecl> {
        self.decl
            .inputs
            .iter()
            .find(|i| i.axis == axis)
            .ok_or_else(|| format!("the `{}` lane takes no {axis:?} input", self.reading))
    }

    fn width(&self, name: &str) -> Result<u32> {
        self.decl
            .outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
            .ok_or_else(|| format!("the `{}` lane writes no `{name}`", self.reading))
    }

    fn pass(&self) -> Result<ForwardPass> {
        let pass = ForwardPass::new();
        pass.switch(0, "reading", self.reading)?;
        if let Some(stream) = self.stream {
            pass.switch(0, "stream", stream)?;
        }
        Ok(pass)
    }
}

/// One pass of a voxel reading over the clip `x`, `rows` rows read out.
async fn voxels(
    lane: &Lane,
    output: &'static str,
    x: Channel,
    rows: u32,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let width = lane.width(output)?;
    let pass = lane.pass()?;
    pass.input(0, &lane.input(model::InputAxis::Voxel)?.name, &x)?;
    let out = Channel::new([rows, width], dtype::f32);
    pass.epilogue(move || out.put(intrinsics::output_rows(0, output, rows)));
    pass.submit(pipe)
        .with_context(|| format!("the `{}` pass", lane.reading))?;
    out.take_host::<Vec<f32>>().await
}

fn one(text: &str) -> Result<u32> {
    match model::encode(text).as_slice() {
        [id] => Ok(*id),
        ids => Err(format!("`{text}` encodes to {ids:?}, not one marker")),
    }
}

/// Qwen3-ASR, as the model bound states it.
pub struct Qwen3Asr {
    conv: Lane,
    encode: Lane,
    text: Lane,
    spoken: Lane,
    pad: u32,
    stops: [u32; 2],
    /// `<asr_text>`, where it is one token.
    mark: Option<u32>,
}

/// What the model heard: its language and transcript, and their tokens.
pub struct Heard {
    pub language: Option<String>,
    pub text: String,
    pub tokens: Vec<u32>,
}

impl Qwen3Asr {
    /// The model's Qwen3-ASR program: its readings and its markers.
    pub fn bind() -> Result<Qwen3Asr> {
        Ok(Qwen3Asr {
            conv: Lane::of("audio.conv", None)?,
            encode: Lane::of("audio.encode", None)?,
            text: Lane::of("text", Some("text"))?,
            spoken: Lane::of("text", Some("audio"))?,
            pad: one("<|audio_pad|>")?,
            stops: [one("<|im_end|>")?, one("<|endoftext|>")?],
            mark: one(MARK).ok(),
        })
    }

    /// The encoder's rows for the clip's log-mel, `[rows][out]`.
    async fn hear(&self, mel: &[f32], frames: usize, pipe: &Pipeline) -> Result<(Vec<f32>, usize)> {
        let width = self.conv.width("features")? as usize;
        let full = frames / CHUNK;
        let tail = frames % CHUNK;
        let mut pieces: Vec<(usize, usize)> = (0..full)
            .step_by(CHUNKS_PER_PASS)
            .map(|c| ((full - c).min(CHUNKS_PER_PASS), CHUNK))
            .collect();
        if tail > 0 {
            pieces.push((1, tail));
        }
        let mut rows: Vec<f32> = Vec::new();
        let mut start = 0;
        for &(count, len) in &pieces {
            let mut clip = Vec::with_capacity(count * MELS * len);
            for c in 0..count {
                for m in 0..MELS {
                    clip.extend_from_slice(&mel[m * frames + start + c * len..][..len]);
                }
            }
            let x = if count > 1 {
                Channel::from_shaped([count as u32, MELS as u32, len as u32, 1], clip.as_slice())
            } else {
                Channel::from_shaped([MELS as u32, len as u32, 1], clip.as_slice())
            };
            let steps = after_convs(len);
            let out = voxels(&self.conv, "features", x, (count * steps) as u32, pipe).await?;
            for (i, step) in out.chunks_exact(width).enumerate() {
                rows.extend(
                    step.iter()
                        .zip(position(i % steps, width))
                        .map(|(x, p)| x + p),
                );
            }
            start += count * len;
        }
        let total = rows.len() / width;

        let window = after_convs(CHUNK) * WINDOW_CHUNKS;
        let whole = total / window;
        let rest = total % window;
        let out_width = self.encode.width("hidden")? as usize;
        let mut heard = Vec::with_capacity(total * out_width);
        if whole > 0 {
            let n = whole * window;
            let x = Channel::from_shaped(
                [whole as u32, window as u32, 1, width as u32],
                &rows[..n * width],
            );
            heard.extend(voxels(&self.encode, "hidden", x, n as u32, pipe).await?);
        }
        if rest > 0 {
            let x = Channel::from_shaped(
                [rest as u32, 1, width as u32],
                &rows[whole * window * width..],
            );
            heard.extend(voxels(&self.encode, "hidden", x, rest as u32, pipe).await?);
        }
        Ok((heard, total))
    }

    /// The transcript of 16 kHz `samples`. `language` is the name the
    /// model gives it, where the request says it; `context` the request's
    /// prompt. Each piece of the transcript goes to `on_text` as it is
    /// written.
    pub async fn transcribe(
        &self,
        samples: &[f32],
        language: Option<&str>,
        context: &str,
        sampling: Sampling,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Heard> {
        let (mel, frames) = crate::mel::log_mel(samples, MELS);
        if frames == 0 {
            return Err("the clip is shorter than one frame".into());
        }
        let pipe = Pipeline::new();
        let (heard, audio_tokens) = self.hear(&mel, frames, &pipe).await?;

        let head = model::encode(&format!(
            "<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        ));
        let mut tail = String::from("<|audio_end|><|im_end|>\n<|im_start|>assistant\n");
        if let Some(name) = language {
            tail.push_str(&format!("language {name}{MARK}"));
        }
        let tail = model::encode(&tail);
        let n = (head.len() + audio_tokens + tail.len()) as u32;

        let ws = WorkingSet::new();
        ws.reserve(n + sampling.max_tokens as u32 + 1)
            .context("reserve KV slots")?;
        let kv = Kv {
            text: &self.text,
            spoken: &self.spoken,
            ws,
            sampling,
        };

        let mut at = 0u32;
        kv.fire(&head, at, None, &pipe, 0)?;
        at += head.len() as u32;
        kv.fire(&vec![self.pad; audio_tokens], at, Some(&heard), &pipe, 0)?;
        at += audio_tokens as u32;
        let mut next = kv.fire(&tail, at, None, &pipe, 1)?.ok_or("no readout")?;
        at += tail.len() as u32;

        let mut out: Vec<u32> = Vec::new();
        let mut sent = String::new();
        for step in 0..sampling.max_tokens {
            let token = next.take_host::<i32>().await? as u32;
            if self.stops.contains(&token) {
                break;
            }
            out.push(token);
            if let Ok(raw) = model::decode(&out)
                && let Some(text) = visible(&raw, language.is_some())
                && let Some(piece) = unsent(text, &sent)
            {
                on_text(piece);
                sent.push_str(piece);
            }
            if step + 1 == sampling.max_tokens {
                break;
            }
            next = kv
                .fire(&[token], at, None, &pipe, step as u32 + 2)?
                .ok_or("no readout")?;
            at += 1;
        }
        pipe.close();

        let raw = model::decode(&out).map_err(|e| format!("decode: {e:?}"))?;
        let (language, text) = split(&raw, language);
        // The transcript's tokens: those past the marker the model wrote.
        let tokens = match self.mark.and_then(|m| out.iter().position(|&t| t == m)) {
            Some(i) => out[i + 1..].to_vec(),
            None => out,
        };
        Ok(Heard {
            language,
            text,
            tokens,
        })
    }
}

/// How the transcript's tokens are drawn.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0 for the argmax.
    pub temperature: f32,
    pub max_tokens: usize,
    pub seed: u32,
}

struct Kv<'a> {
    text: &'a Lane,
    spoken: &'a Lane,
    ws: WorkingSet,
    sampling: Sampling,
}

impl Kv<'_> {
    /// One fire of the text reading over `tokens` at rows `from..`; with
    /// `audio`, the rows are the encoder's. A `draw` past 0 answers the
    /// last row's next token, that draw's.
    fn fire(
        &self,
        tokens: &[u32],
        from: u32,
        audio: Option<&[f32]>,
        pipe: &Pipeline,
        draw: u32,
    ) -> Result<Option<Channel>> {
        let to = from + tokens.len() as u32;
        let kv_len = Channel::from([to]);
        let slots = Channel::from_iter(from..to);
        let lane = if audio.is_some() {
            self.spoken
        } else {
            self.text
        };
        let pass = lane.pass()?;
        if lane.decl.embeds {
            let toks = Channel::from_iter(tokens.iter().map(|&t| t as i32));
            let indptr = Channel::from([0u32, tokens.len() as u32]);
            pass.embed(&toks, &indptr)?;
        }
        if let Some(rows) = audio {
            let input = lane.input(model::InputAxis::Row)?;
            let x = Channel::from_shaped([tokens.len() as u32, input.width], rows);
            pass.input(0, &input.name, &x)?;
        }
        pass.state(
            &[&self.ws],
            StateGeometry {
                positions: Some(&slots),
                slots: Some(&slots),
                kv_len: Some(&kv_len),
                fold: Fold::All,
                ..StateGeometry::default()
            },
        )?;
        if draw == 0 {
            // A fire with nothing to draw still runs a stage.
            let done = Channel::new([1], dtype::u32);
            pass.epilogue(move || done.put(iota(1)));
        }
        let next = (draw > 0).then(|| Channel::new([1], dtype::i32));
        if let Some(out) = next {
            let temperature = self.sampling.temperature;
            if temperature > 0.0 {
                let rng = Channel::from([self.sampling.seed, draw]);
                pass.epilogue(move || {
                    let logits = intrinsics::output(0, "logits");
                    out.put(reshape(gumbel_max(&logits / temperature, rng.take()), [1]))
                });
            } else {
                pass.epilogue(move || {
                    out.put(reshape(reduce_argmax(intrinsics::output(0, "logits")), [1]))
                });
            }
        }
        pass.submit(pipe).context("a fire of the text reading")?;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_language_is_found_by_code_or_name() {
        assert_eq!(language("en"), Some("English"));
        assert_eq!(language("ZH"), Some("Chinese"));
        assert_eq!(language("tl"), Some("Filipino"));
        assert_eq!(language("french"), Some("French"));
        assert_eq!(language("xx"), None);
    }

    #[test]
    fn the_answer_splits_into_language_and_transcript() {
        assert_eq!(
            split("language English<asr_text> Hello.", None),
            (Some("English".into()), "Hello.".into())
        );
        assert_eq!(
            split("language None<asr_text>", None),
            (None, String::new())
        );
        assert_eq!(
            split(" Bonjour.", Some("French")),
            (Some("French".into()), "Bonjour.".into())
        );
        assert_eq!(split("no marker", None), (None, "no marker".into()));
    }

    #[test]
    fn a_stream_shows_the_transcript_past_the_marker() {
        assert_eq!(visible("language Eng", false), None);
        assert_eq!(visible("language English<asr_text> Hi", false), Some("Hi"));
        assert_eq!(visible(" Hi", true), Some("Hi"));
    }

    #[test]
    fn a_clip_is_heard_as_thirteen_tokens_a_second() {
        assert_eq!(audio_tokens(100), 13);
        assert_eq!(audio_tokens(250), 13 * 2 + after_convs(50));
        assert_eq!(audio_tokens(0), 0);
    }
}
