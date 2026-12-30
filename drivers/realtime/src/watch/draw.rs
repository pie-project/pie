//! A token drawn off a row's scores, as the release's loop draws it: the
//! penalty on what the text holds, the temperature, the `top_k` likeliest,
//! and of those the fewest that hold `top_p`.

use super::set::Video;
use crate::draw::Rng;
use std::collections::BTreeSet;

/// The most scores a fire brings back where it need not bring them all.
pub const SOME: u32 = 64;

/// Whether `video` draws from the likeliest [`SOME`] alone.
#[must_use]
pub fn from_some(video: &Video) -> bool {
    video.repetition_penalty == 1.0
        && (video.temperature == 0.0 || (1..=SOME).contains(&video.top_k))
}

/// The token drawn from `scored`, each token with its score, after `text`.
pub fn token(mut scored: Vec<(u32, f32)>, text: &[u32], video: &Video, rng: &mut Rng) -> u32 {
    if video.repetition_penalty != 1.0 {
        let held: BTreeSet<u32> = text.iter().copied().collect();
        for (_, x) in scored.iter_mut().filter(|(token, _)| held.contains(token)) {
            *x = match *x < 0.0 {
                true => *x * video.repetition_penalty,
                false => *x / video.repetition_penalty,
            };
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let Some(&(best, top)) = scored.first() else {
        return 0;
    };
    if video.temperature == 0.0 {
        return best;
    }
    if video.top_k > 0 {
        scored.truncate(video.top_k as usize);
    }
    let weigh = |x: f32| f64::from((x - top) / video.temperature).exp();
    let whole: f64 = scored.iter().map(|&(_, x)| weigh(x)).sum();
    let mut before = 0.0;
    // (one is kept while those before it hold less than `top_p`)
    let kept: Vec<(u32, f64)> = (scored.iter())
        .map(|&(token, x)| (token, weigh(x) / whole))
        .take_while(|(_, p)| {
            let keeps = before < f64::from(video.top_p);
            before += p;
            keeps
        })
        .collect();
    let mut left = rng.uniform() * kept.iter().map(|(_, p)| p).sum::<f64>();
    for &(token, p) in &kept {
        left -= p;
        if left < 0.0 {
            return token;
        }
    }
    kept.last().map_or(best, |&(token, _)| token)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_is_drawn_among_the_likeliest_and_what_was_said_weighs_less() {
        let scored = || vec![(1, 1.0), (2, 3.0), (3, 2.9), (4, -9.0)];
        let mut rng = Rng::new(7);
        let mut video = Video::default();
        assert_eq!(token(scored(), &[], &video, &mut rng), 2);
        video.repetition_penalty = 1.5;
        assert_eq!(token(scored(), &[2], &video, &mut rng), 3);
        assert!(!from_some(&video));
        video = Video {
            temperature: 1.0,
            top_k: 2,
            ..Video::default()
        };
        let drawn: BTreeSet<u32> = (0..64)
            .map(|_| token(scored(), &[], &video, &mut rng))
            .collect();
        assert_eq!(drawn, BTreeSet::from([2, 3]));
        video.top_p = 0.3;
        assert!((0..32).all(|_| token(scored(), &[], &video, &mut rng) == 2));
    }
}
