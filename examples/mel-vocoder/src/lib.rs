//! A mel vocoder alone: a clip's log-mel frames in, its sound out.
//!
//! The model (`models/vocos.poem`) writes each frame's STFT bins, a
//! magnitude and a phase; the guest inverts them, by the transform and at
//! the rate the model's meta states (`istft`, `rate`).

use inferlet::eta::prelude::*;
use inferlet::frames::{AudioFormat, Pcm};
use inferlet::model::{lane_of, meta_value};
use inferlet::vocoder::Stft;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(default)]
struct Input {
    /// The attached features' name: little-endian f32, a frame after
    /// another, each its bands (natural log, as the model was trained on).
    mel: String,
}

impl Default for Input {
    fn default() -> Self {
        Input { mel: "mel".into() }
    }
}

#[derive(Deserialize)]
struct Meta {
    rate: u32,
    istft: Stft,
}

#[derive(Serialize)]
struct Output {
    frames: u32,
    seconds: f32,
}

#[inferlet::main]
async fn main(input: Input) -> Result<Output> {
    let meta: Meta = serde_json::from_value(meta_value()?)
        .map_err(|why| format!("this model is no vocoder of STFT bins: {why}"))?;
    let reading = [("reading", "vocoder")];
    let mels = (lane_of(&reading)?.inputs.iter())
        .find(|i| i.name == "mel")
        .map(|i| i.width)
        .ok_or("the model's `vocoder` reads no `mel`")?;
    let name = &input.mel;
    let bytes = inferlet::session::file(name)
        .ok_or_else(|| format!("no file `{name}` attached (`--file {name}=<path>`)"))?
        .bytes();
    let frame = mels as usize * 4;
    if bytes.is_empty() || bytes.len() % frame != 0 {
        return Err(format!(
            "`{name}` holds {} bytes, no whole frames of {mels} f32 bands",
            bytes.len()
        ));
    }
    let frames = (bytes.len() / frame) as u32;
    let bands: Vec<f32> = (bytes.as_chunks().0.iter())
        .map(|&b| f32::from_le_bytes(b))
        .collect();

    let pipe = Pipeline::new();
    let pass = ForwardPass::new();
    pass.switch(0, "reading", "vocoder")?;
    // Its frames along a clip's time.
    let clip = Channel::from_shaped([frames, 1, 1, mels], bands);
    pass.input(0, "mel", &clip)?;
    let bins = meta.istft.bins() as u32;
    let [magnitude, phase] = [(); 2].map(|()| Channel::new([frames, bins], dtype::f32));
    pass.epilogue(move || {
        magnitude.put(intrinsics::output_rows(0, "magnitude", frames));
        phase.put(intrinsics::output_rows(0, "phase", frames));
    });
    pass.submit(&pipe).map_err(|e| format!("vocoder: {e}"))?;
    let magnitude: Vec<f32> = magnitude.take_host().await?;
    let phase: Vec<f32> = phase.take_host().await?;
    pipe.close();

    let sound = (meta.istft).inverse(frames as usize, &magnitude, &phase);
    let pcm = Pcm::from_f32(&sound, meta.rate, 1)?;
    inferlet::session::send_pcm(&pcm, AudioFormat::Wav, "sound.wav")?;
    Ok(Output {
        frames,
        seconds: sound.len() as f32 / meta.rate as f32,
    })
}
