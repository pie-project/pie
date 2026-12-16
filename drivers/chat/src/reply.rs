//! What [`inferlet::step`] answers in the wire formats' terms
//! ([`inferlet_wire`]), and what a request asks in the step's.

use inferlet_wire::{Logprob, LogprobsMode, Sampling, Token};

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

/// What a step samples by, as the request asks: a seed drawn here where it
/// names none.
#[must_use]
pub fn sampling(s: &Sampling) -> step::Sampling {
    step::Sampling {
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: s.top_k,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_samples_by_what_the_request_asks() {
        let asked = Sampling {
            temperature: 0.5,
            top_p: 0.9,
            top_k: 7,
            min_p: 0.1,
            seed: Some(3),
            presence_penalty: 0.2,
            frequency_penalty: 0.3,
            repetition_penalty: 1.1,
            logprobs: Some(4),
            prompt_logprobs: Some(2),
            ..Sampling::default()
        };
        let s = sampling(&asked);
        assert_eq!(
            (s.temperature, s.top_p, s.top_k, s.min_p),
            (0.5, 0.9, 7, 0.1)
        );
        assert_eq!(s.seed, 3);
        assert_eq!(
            (
                s.presence_penalty,
                s.frequency_penalty,
                s.repetition_penalty
            ),
            (0.2, 0.3, 1.1)
        );
        assert_eq!((s.logprobs, s.prompt_logprobs), (Some(4), Some(2)));
    }

    #[test]
    fn a_logprobs_mode_keeps_its_meaning() {
        for (asked, stepped) in [
            (LogprobsMode::RawLogprobs, step::LogprobsMode::RawLogprobs),
            (LogprobsMode::RawLogits, step::LogprobsMode::RawLogits),
            (
                LogprobsMode::ProcessedLogprobs,
                step::LogprobsMode::ProcessedLogprobs,
            ),
            (
                LogprobsMode::ProcessedLogits,
                step::LogprobsMode::ProcessedLogits,
            ),
        ] {
            let asked = Sampling {
                seed: Some(0),
                logprobs_mode: asked,
                ..Sampling::default()
            };
            assert!(sampling(&asked).logprobs_mode == stepped);
        }
    }
}
