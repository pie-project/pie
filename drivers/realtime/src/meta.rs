//! What a full-duplex model states of its conversation ([`Duplex`]): its
//! frame, its silent and turn tokens, how its prompt is laid, how its
//! audio and text are drawn.

use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

/// The card's turn around its text (a system turn).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Card {
    pub open: String,
    pub close: String,
}

/// How a voice reference is trimmed and cut: its leading and trailing
/// windows quieter than `floor_dbfs` dropped, `margin` samples kept around
/// what is heard, at most its last `max_seconds`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub max_seconds: f32,
    pub floor_dbfs: f32,
    pub window: usize,
    pub margin: usize,
}

/// The repetition penalty on the text stream (DRY): a token that would
/// extend a run said before is penalized `multiplier · base^(len −
/// allowed_length)`, at most `max_penalty`, over the last `lookback` tokens,
/// matching at most `max_match` back.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dry {
    pub multiplier: f32,
    pub base: f32,
    pub allowed_length: usize,
    pub lookback: usize,
    pub max_match: usize,
    pub max_penalty: f32,
}

/// How a frame is drawn: its text token at `temperature` among the
/// `top_k` likeliest within `top_p` (temperature 0 takes the argmax), the
/// logits held at `logits` precision but the silent tokens' exact, `dry`
/// on the text said, `eop_bias` on the turn token; its audio at `guidance`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub guidance: f32,
    pub eop_bias: f32,
    pub logits: Precision,
    pub dry: Dry,
}

/// The precision a model's text logits are drawn at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    F32,
    Bf16,
}

/// What the model states of a duplex conversation (`meta.duplex`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Duplex {
    /// Samples a frame, at `meta.audio.rate`.
    pub frame_samples: usize,
    /// The text of a frame that says nothing, and of the one that ends the
    /// silence before the model speaks; `eos`, the text that ends a text.
    pub pad: String,
    pub eop: String,
    pub eos: String,
    pub card: Card,
    pub reference: Reference,
    /// The spread of a heard latent's draw around the codec's mean.
    pub latent_noise: f32,
    /// The frames of silence whose last latent is a stream's silence.
    pub silence_frames: usize,
    /// The prompt's rows a fire, at most.
    pub prefill: usize,
    pub max_frames: usize,
    pub sampling: Sampling,
}

fn stated<T: DeserializeOwned>(meta: &Value, key: &str) -> Result<T, String> {
    let v = meta
        .get(key)
        .ok_or_else(|| format!("this model's meta states no `{key}`"))?;
    T::deserialize(v).map_err(|why| format!("this model's meta `{key}`: {why}"))
}

impl Duplex {
    /// `meta.duplex` and `meta.audio.rate`, refused by what it lacks.
    ///
    /// # Errors
    ///
    /// A key `meta` does not state, or states unreadably.
    pub fn of(meta: &Value) -> Result<(Duplex, u32), String> {
        let duplex: Duplex = stated(meta, "duplex")?;
        let audio: Value = stated(meta, "audio")?;
        let rate: u32 = stated(&audio, "rate")?;
        if duplex.frame_samples == 0 || duplex.prefill == 0 {
            return Err("this model's meta `duplex` states an empty frame or prefill".into());
        }
        Ok((duplex, rate))
    }
}
