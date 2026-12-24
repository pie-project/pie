//! What [`inferlet::step`] answers in the wire formats' terms
//! ([`crate::formats`]), and what a request asks in the step's.

use crate::{Logprob, LogprobsMode, Sampling, Token};

use inferlet::step;

/// The model's text for one token, as a logprob names it.
#[must_use]
pub fn token(id: u32) -> Token {
    let (text, bytes) = inferlet::tokenizer::token_text(id);
    Token::new(id, text, bytes)
}

/// A step's logprob, its tokens with their texts.
#[must_use]
pub fn logprob(lp: step::Logprob) -> Logprob {
    Logprob {
        logprob: lp.logprob,
        top: lp.top.into_iter().map(|(id, p)| (token(id), p)).collect(),
        rank: lp.rank,
    }
}

/// What a step samples by, as the request asks: temperature 1 and nothing
/// cut off where neither it nor the release says, a seed drawn here where it
/// names none.
#[must_use]
pub fn sampling(s: &Sampling) -> step::Sampling {
    step::Sampling {
        temperature: s.temperature.unwrap_or(1.0),
        top_p: s.top_p.unwrap_or(1.0),
        top_k: s.top_k.unwrap_or(0),
        seed: s.seed.unwrap_or_else(step::fresh_seed),
        presence_penalty: s.presence_penalty,
        frequency_penalty: s.frequency_penalty,
        repetition_penalty: s.repetition_penalty,
        min_p: s.min_p,
        logprobs: s.logprobs,
        logprobs_mode: match s.logprobs_mode {
            LogprobsMode::RawLogprobs => step::LogprobsMode::RawLogprobs,
            LogprobsMode::RawLogits => step::LogprobsMode::RawLogits,
            LogprobsMode::ProcessedLogprobs => step::LogprobsMode::ProcessedLogprobs,
            LogprobsMode::ProcessedLogits => step::LogprobsMode::ProcessedLogits,
        },
        prompt_logprobs: s.prompt_logprobs,
    }
}
