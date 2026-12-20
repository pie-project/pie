//! A neural audio codec's round trip: a WAV clip encoded to its codes and
//! decoded back, sent as `roundtrip.wav`, through the codec's readings, each
//! a stage fired in turn:
//!
//! - `audio.encode`: the clip (a voxel run of samples) to encoder frames;
//! - `encode.transformer`: those frames through its transformer;
//! - `audio.downsample`: to the code frames;
//! - `quantize.encode`: each code frame's projection into each quantizer
//!   group's space, which the residual search here quantizes against the
//!   codebooks (`quantize.decode`'s `codebook` rows);
//! - `quantize.decode`: each code's row projected out, a frame's summed;
//! - `audio.upsample`, `decode.transformer`, `audio.decode`: back to samples.
//!
//! The rate, a code frame's samples and the codebooks' geometry are the
//! model's meta's (`rate`, `frame_samples`, `codebooks`).

use inferlet::eta::prelude::*;
use inferlet::frames::{AudioFormat, Pcm};
use inferlet::{model, session};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Input {
    /// A WAV file (PCM 16-bit or float 32), base64; else the file attached
    /// as `audio` (`pie run --file audio=clip.wav`).
    #[serde(default)]
    audio_b64: Option<String>,
    /// The books a frame keeps (by default, all).
    #[serde(default)]
    books: Option<usize>,
    /// Answer the codes as well, `[frame][book]`.
    #[serde(default)]
    codes: bool,
}

#[derive(Serialize)]
struct Output {
    frames: usize,
    books: usize,
    seconds: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    codes: Option<Vec<Vec<u32>>>,
}

#[derive(Deserialize)]
struct Codebooks {
    size: usize,
    groups: Vec<usize>,
}

#[derive(Deserialize)]
struct Meta {
    rate: u32,
    frame_samples: usize,
    codebooks: Codebooks,
}

fn base64_decode(text: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return Err("audio_b64 is not base64".into()),
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

/// A WAV file's samples, mono, at `want` Hz (linearly resampled).
fn wav(bytes: &[u8], want: u32) -> Result<Vec<f32>> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("the audio is not a WAV file".into());
    }
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let (mut format, mut channels, mut rate, mut depth) = (0u16, 0usize, 0u32, 0u16);
    let mut at = 12;
    let mut data: Option<&[u8]> = None;
    while at + 8 <= bytes.len() {
        let size = u32_at(at + 4) as usize;
        let body = &bytes[at + 8..(at + 8 + size).min(bytes.len())];
        match &bytes[at..at + 4] {
            b"fmt " if body.len() >= 16 => {
                format = u16_at(at + 8);
                channels = usize::from(u16_at(at + 10));
                rate = u32_at(at + 12);
                depth = u16_at(at + 22);
            }
            b"data" => data = Some(body),
            _ => {}
        }
        at += 8 + size + (size & 1);
    }
    let data = data.ok_or("the WAV file has no data chunk")?;
    if channels == 0 || rate == 0 {
        return Err("the WAV file has no format chunk".into());
    }
    let mono = |f: &[u8], width: usize, read: fn(&[u8]) -> f32| {
        f.chunks_exact(width).map(read).sum::<f32>() / channels as f32
    };
    let frames: Vec<f32> = match (format, depth) {
        (1, 16) => data
            .chunks_exact(2 * channels)
            .map(|f| {
                mono(f, 2, |s| {
                    f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0
                })
            })
            .collect(),
        (3, 32) => data
            .chunks_exact(4 * channels)
            .map(|f| mono(f, 4, |s| f32::from_le_bytes([s[0], s[1], s[2], s[3]])))
            .collect(),
        _ => {
            return Err(format!(
                "a WAV of format {format} at {depth} bits is not read here"
            ));
        }
    };
    if rate == want || frames.is_empty() {
        return Ok(frames);
    }
    let out = (frames.len() as u64 * u64::from(want) / u64::from(rate)) as usize;
    Ok((0..out)
        .map(|i| {
            let x = i as f64 * f64::from(rate) / f64::from(want);
            let j = x as usize;
            let t = (x - j as f64) as f32;
            let a = frames[j.min(frames.len() - 1)];
            let b = frames[(j + 1).min(frames.len() - 1)];
            a + (b - a) * t
        })
        .collect())
}

/// A lane of reading `reading`.
struct Lane {
    reading: &'static str,
    decl: model::LaneDecl,
}

impl Lane {
    fn of(reading: &'static str) -> Result<Lane> {
        let decl = model::lane_of(&[("reading", reading)])
            .map_err(|why| format!("this model has no `{reading}` lane: {why}"))?;
        Ok(Lane { reading, decl })
    }

    /// Its one input.
    fn input(&self) -> Result<&model::InputDecl> {
        match self.decl.inputs.as_slice() {
            [one] => Ok(one),
            ins => Err(format!(
                "the `{}` lane takes {} inputs, not one",
                self.reading,
                ins.len()
            )),
        }
    }

    fn width(&self, name: &str) -> Result<u32> {
        self.decl
            .outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
            .ok_or_else(|| format!("the `{}` lane writes no `{name}`", self.reading))
    }

    /// Its one output's name and width.
    fn output(&self) -> Result<(String, u32)> {
        match self.decl.outputs.as_slice() {
            [one] => Ok((one.name.clone(), one.width)),
            outs => Err(format!(
                "the `{}` lane writes {} outputs, not one",
                self.reading,
                outs.len()
            )),
        }
    }

    fn pass(&self) -> Result<ForwardPass> {
        let pass = ForwardPass::new();
        pass.switch(0, "reading", self.reading)?;
        Ok(pass)
    }

    /// Its one output for `rows` rows, `x` its one input; a lane holding
    /// state reads `x` over a fresh one.
    async fn run(&self, x: &Channel, rows: u32, pipe: &Pipeline) -> Result<Vec<f32>> {
        let (name, width) = self.output()?;
        let pass = self.pass()?;
        pass.input(0, &self.input()?.name, x)?;
        let ws = WorkingSet::new();
        if self.decl.state {
            ws.reserve(rows).context("reserve KV slots")?;
            let slots = Channel::from_iter(0..rows);
            pass.embed(
                &Channel::from(vec![0i32; rows as usize]),
                &Channel::from([0u32, rows]),
            )?;
            pass.state(
                &[&ws],
                StateGeometry {
                    positions: Some(&slots),
                    slots: Some(&slots),
                    kv_len: Some(&Channel::from([rows])),
                    fold: Fold::All,
                    ..StateGeometry::default()
                },
            )?;
            pass.readout(&Channel::from_iter(0..rows))?;
        }
        let out = Channel::new([rows, width], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, &name, rows)));
        pass.submit(pipe)
            .with_context(|| format!("the `{}` pass", self.reading))?;
        out.take_host::<Vec<f32>>().await
    }
}

/// `rows` rows of `width` as a voxel run along time.
fn run_of(rows: &[f32], width: u32) -> Channel {
    let t = rows.len() as u32 / width;
    Channel::from_shaped([t, 1, 1, width], rows)
}

/// The `quantize.decode` lane's `output` for `tokens`, `[token][width]`.
async fn lookup(
    lane: &Lane,
    tokens: &[u32],
    output: &'static str,
    pipe: &Pipeline,
) -> Result<Vec<f32>> {
    let width = lane.width(output)?;
    let mut all = Vec::with_capacity(tokens.len() * width as usize);
    // A fire reads out a few hundred rows at most.
    for part in tokens.chunks(512) {
        let n = part.len() as u32;
        let pass = lane.pass()?;
        pass.embed(
            &Channel::from_iter(part.iter().map(|&t| t as i32)),
            &Channel::from([0u32, n]),
        )?;
        pass.readout(&Channel::from_iter(0..n))?;
        let out = Channel::new([n, width], dtype::f32);
        pass.epilogue(move || out.put(intrinsics::output_rows(0, output, n)));
        pass.submit(pipe).context("the `quantize.decode` pass")?;
        all.extend(out.take_host::<Vec<f32>>().await?);
    }
    Ok(all)
}

/// Each row of `x` (`[rows][dim]`) quantized by the residual search over
/// `books` codebooks (`[book][code][dim]` from `book0`): `[row][book]`.
fn search(x: &[f32], dim: usize, table: &[f32], size: usize, books: usize) -> Vec<Vec<u32>> {
    let norms: Vec<f32> = table
        .chunks_exact(dim)
        .map(|c| c.iter().map(|v| v * v).sum())
        .collect();
    x.chunks_exact(dim)
        .map(|row| {
            let mut residual = row.to_vec();
            (0..books)
                .map(|b| {
                    let mut best = (0usize, f32::INFINITY);
                    for code in 0..size {
                        let at = b * size + code;
                        let c = &table[at * dim..(at + 1) * dim];
                        let dot: f32 = residual.iter().zip(c).map(|(r, v)| r * v).sum();
                        let d = norms[at] - 2.0 * dot;
                        if d < best.1 {
                            best = (code, d);
                        }
                    }
                    let at = b * size + best.0;
                    for (r, v) in residual.iter_mut().zip(&table[at * dim..(at + 1) * dim]) {
                        *r -= v;
                    }
                    best.0 as u32
                })
                .collect()
        })
        .collect()
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let meta: Meta = serde_json::from_value(inferlet::meta::meta_value())
        .map_err(|why| format!("this model's meta states no codec: {why}"))?;
    let cb = &meta.codebooks;
    let total: usize = cb.groups.iter().sum();
    let keep = input.books.unwrap_or(total).clamp(1, total);
    let bytes = match &input.audio_b64 {
        Some(text) => base64_decode(text)?,
        None => session::file("audio")
            .ok_or("no clip: give `audio_b64`, or attach the file `audio`")?
            .bytes(),
    };
    let mut clip = wav(&bytes, meta.rate)?;
    let hop = meta.frame_samples;
    let frames = clip.len().div_ceil(hop);
    if frames == 0 {
        return Err("the clip is empty".into());
    }
    clip.resize(frames * hop, 0.0);

    let encode = Lane::of("audio.encode")?;
    let enc_tf = Lane::of("encode.transformer")?;
    let down = Lane::of("audio.downsample")?;
    let q_enc = Lane::of("quantize.encode")?;
    let q_dec = Lane::of("quantize.decode")?;
    let up = Lane::of("audio.upsample")?;
    let dec_tf = Lane::of("decode.transformer")?;
    let decode = Lane::of("audio.decode")?;

    let pipe = Pipeline::new();
    // The encoder's frames, before the downsampler halves them.
    let (_, hidden) = encode.output()?;
    let samples = clip.len() as u32;
    let fine = (samples as usize / hop * 2) as u32;
    let x = Channel::from_shaped([samples, 1, 1, 1], clip.as_slice());
    let h = encode.run(&x, fine, &pipe).await?;
    let h = enc_tf
        .run(
            &Channel::from_shaped([fine, hidden], h.as_slice()),
            fine,
            &pipe,
        )
        .await?;
    let t = frames as u32;
    let h = down.run(&run_of(&h, hidden), t, &pipe).await?;
    let proj = q_enc
        .run(&Channel::from_shaped([t, hidden], h.as_slice()), t, &pipe)
        .await?;

    // Each group's codebooks, and each frame's codes, group after group.
    let dim = q_dec.width("codebook")? as usize;
    let groups = cb.groups.len();
    if proj.len() != frames * groups * dim {
        return Err(format!(
            "`quantize.encode` projects {} values a frame, not {groups} groups of {dim}",
            proj.len() / frames
        ));
    }
    let mut codes: Vec<Vec<u32>> = vec![Vec::new(); frames];
    let mut first = 0;
    for (g, &books) in cb.groups.iter().enumerate() {
        let books = books.min(keep.saturating_sub(first));
        if books == 0 {
            break;
        }
        let tokens: Vec<u32> = (first * cb.size..(first + books) * cb.size)
            .map(|t| t as u32)
            .collect();
        let table = lookup(&q_dec, &tokens, "codebook", &pipe).await?;
        let x: Vec<f32> = proj
            .chunks_exact(groups * dim)
            .flat_map(|row| row[g * dim..(g + 1) * dim].to_vec())
            .collect();
        for (frame, found) in codes
            .iter_mut()
            .zip(search(&x, dim, &table, cb.size, books))
        {
            frame.extend(
                found
                    .into_iter()
                    .enumerate()
                    .map(|(b, c)| c + ((first + b) * cb.size) as u32),
            );
        }
        first += cb.groups[g];
    }

    // Each frame's codes projected out, each summed into its group's block.
    let flat: Vec<u32> = codes.iter().flatten().copied().collect();
    let rows = lookup(&q_dec, &flat, "hidden", &pipe).await?;
    let width = q_dec.width("hidden")? as usize;
    let block = width / groups;
    if block != hidden as usize {
        return Err(format!(
            "`quantize.decode` writes {width} columns, not {groups} blocks of {hidden}"
        ));
    }
    let mut latent = vec![0f32; frames * block];
    for (f, frame) in codes.iter().enumerate() {
        for (k, &code) in frame.iter().enumerate() {
            let book = code as usize / cb.size;
            let g = cb
                .groups
                .iter()
                .scan(0, |end, &n| {
                    *end += n;
                    Some(*end)
                })
                .position(|end| book < end)
                .unwrap_or(0);
            let row = &rows[(f * keep + k) * width + g * block..][..block];
            for (l, v) in latent[f * block..(f + 1) * block].iter_mut().zip(row) {
                *l += v;
            }
        }
    }
    let h = up.run(&run_of(&latent, hidden), fine, &pipe).await?;
    let h = dec_tf
        .run(
            &Channel::from_shaped([fine, hidden], h.as_slice()),
            fine,
            &pipe,
        )
        .await?;
    let (name, channels) = decode.output()?;
    let pass = decode.pass()?;
    pass.input(0, &decode.input()?.name, &run_of(&h, hidden))?;
    let out = Channel::new([samples, 1], dtype::f32);
    pass.epilogue(move || {
        let all = reshape(
            intrinsics::output_rows(0, &name, samples),
            [samples * channels],
        );
        // The audio is the decoder's first channel.
        out.put(reshape(
            gather(&all, iota(samples) * channels),
            [samples, 1],
        ));
    });
    pass.submit(&pipe).context("the `audio.decode` pass")?;
    let audio: Vec<f32> = out.take_host::<Vec<f32>>().await?;
    pipe.close();
    let audio: Vec<f32> = audio.into_iter().map(|x| x.clamp(-1.0, 1.0)).collect();
    let pcm = Pcm::from_f32(&audio, meta.rate, 1)?;
    session::send_pcm(&pcm, AudioFormat::Wav, "roundtrip.wav")?;
    Ok(Output {
        frames,
        books: keep,
        seconds: audio.len() as f32 / meta.rate as f32,
        codes: input.codes.then(|| {
            let size = cb.size as u32;
            codes
                .iter()
                .map(|f| f.iter().map(|c| c % size).collect())
                .collect()
        }),
    })
}
