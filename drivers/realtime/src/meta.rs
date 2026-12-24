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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `models/haru.poem`'s.
    pub(crate) const HARU: &str = r#"{
        "audio": {"rate": 24000, "features": "samples"},
        "duplex": {
            "frame_samples": 3200, "pad": "<|audio_pad|>", "eop": "<|audio_end|>",
            "eos": "<|endoftext|>",
            "card": {"open": "<|im_start|>system\n", "close": "<|im_end|>\n"},
            "reference": {"max_seconds": 180.0, "floor_dbfs": -45.0, "window": 480, "margin": 4800},
            "latent_noise": 0.625, "silence_frames": 16, "prefill": 512, "max_frames": 27000,
            "sampling": {"temperature": 0.7, "top_k": 25, "top_p": 1.0, "guidance": 1.5,
                "eop_bias": 0.0, "logits": "bf16",
                "dry": {"multiplier": 0.8, "base": 1.75, "allowed_length": 1, "lookback": 1024,
                    "max_match": 32, "max_penalty": 32.0}}
        }
    }"#;

    #[test]
    fn a_meta_states_the_conversation_or_is_refused_by_what_it_lacks() {
        let (d, rate) = Duplex::of(&serde_json::from_str(HARU).unwrap()).unwrap();
        assert_eq!(
            (rate, d.frame_samples, d.sampling.top_k),
            (24_000, 3200, 25)
        );
        let mut lacking: Value = serde_json::from_str(HARU).unwrap();
        lacking["duplex"].as_object_mut().unwrap().remove("eop");
        assert!(Duplex::of(&lacking).unwrap_err().contains("eop"));
    }
}
