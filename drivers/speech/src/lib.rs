//! The speech driver: OpenAI's `/v1/audio/speech` over a model that says a
//! text.
//!
//! `main` reads the request ([`inferlet_wire::speech`]) and hands it to the
//! loop of the release's format ([`args::Format`]), whose prompt, codes and
//! voices are constants beside that loop ([`qwen3_tts`]). The samples go out
//! as they are decoded (`pcm`) or as one file at the end (`wav`).

mod args;
mod codec;
mod lane;
mod qwen3_tts;

use inferlet::eta::prelude::*;
use inferlet::frames::{AudioFormat, Pcm};
use inferlet::session;
use inferlet_wire::speech::{self, Format};
use inferlet_wire::{ApiError, Envelope, emit_error, is_emitted};

#[inferlet::main]
async fn main(input: String) -> Result<String> {
    let envelope = Envelope::parse(&input).map_err(|e| emit_error(ApiError::openai(e, None)))?;
    envelope.asks_for(speech::SPEECH).map_err(emit_error)?;
    let args =
        args::read(envelope.driver_args).map_err(|e| emit_error(ApiError::openai_server(e)))?;
    let req = speech::parse(&envelope.body).map_err(emit_error)?;
    let mut sound = Sound::new(req.format);
    let said = match args.format {
        args::Format::Qwen3Tts => qwen3_tts::say(&req, &args, &mut sound).await,
    };
    said.and_then(|()| sound.end()).map_err(|e| {
        if is_emitted(&e) {
            return e;
        }
        emit_error(ApiError::openai_server(e))
    })?;
    Ok(String::new())
}

/// The reply's samples on their way out.
pub struct Sound {
    format: Format,
    rate: u32,
    /// What a `wav` holds back until its length is known.
    held: Vec<f32>,
}

impl Sound {
    fn new(format: Format) -> Sound {
        Sound {
            format,
            rate: 0,
            held: Vec::new(),
        }
    }

    /// Whether what is heard goes out at once.
    pub fn streams(&self) -> bool {
        self.format == Format::Pcm
    }

    /// The next samples, one channel at `rate`.
    pub fn hear(&mut self, samples: Vec<f32>, rate: u32) {
        self.rate = rate;
        if !self.streams() {
            self.held.extend(samples);
        } else if !samples.is_empty() {
            session::send_file(&speech::pcm(&samples), Some("speech.pcm"));
        }
    }

    fn end(self) -> Result<()> {
        if !self.streams() {
            let pcm = Pcm::from_f32(&self.held, self.rate, 1)?;
            session::send_pcm(&pcm, AudioFormat::Wav, "speech.wav")?;
        }
        Ok(())
    }
}
