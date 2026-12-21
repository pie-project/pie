//! A clip longer than one encoder pass hears is heard a piece at a time.
//! A model states that longest clip, in seconds, as `meta.audio.largest`;
//! a deployment may seat less of it (what its card's room leaves one pass),
//! and a model that splices its audio into its text's sequence hears no
//! more than the engine's context holds beside its prompt and transcript.
//! A longer clip is cut into pieces of at most the least of these, each
//! heard as a clip of its own, their transcripts joined.
//!
//! Each cut is where the releases that state a long-form procedure cut
//! theirs: at the quietest point of the [`SEARCH`] seconds before the
//! limit. That is the window of [`WINDOW`] seconds whose samples sum least
//! in magnitude, and its quietest sample within. There is no overlap. The
//! search looks back only, since a piece past either bound is refused by
//! the program.

use inferlet::eta::prelude::*;
use inferlet::model;
use serde::Deserialize;
use std::ops::Range;

/// The seconds before each limit a cut is looked for in.
pub const SEARCH: f64 = 5.0;
/// The seconds of the window whose loudness places a cut.
pub const WINDOW: f64 = 0.1;

/// What a model's `meta.audio` states of the longest clip it hears.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Span {
    /// The rate it hears, in Hz.
    pub rate: u32,
    /// The longest clip one pass hears, in seconds; any where unstated.
    #[serde(default)]
    pub largest: Option<f64>,
    /// The longest clip one pass of this deployment seats, in seconds,
    /// where it seats less than every clip.
    #[serde(skip)]
    pub seated: Option<f64>,
    /// The longest clip one pass hears within the engine's context, in
    /// seconds, where that bounds it.
    #[serde(skip)]
    pub context: Option<f64>,
}

#[derive(Deserialize)]
struct Hearing {
    audio: Span,
}

impl Span {
    /// The bound model's, where its meta states its hearing, one pass of
    /// its deployment seating `seated` seconds and its context holding
    /// `context`, where each says.
    pub fn bound(seated: Option<usize>, context: Option<usize>) -> Result<Option<Span>> {
        let meta = model::meta_value()?;
        Ok(serde_json::from_value::<Hearing>(meta).ok().map(|h| Span {
            seated: seated.map(|s| s as f64),
            context: context.map(|s| s as f64),
            ..h.audio
        }))
    }

    /// The longest piece, in seconds: the least of `largest`, `seated` and
    /// `context`, any where none is stated.
    pub fn limit(&self) -> Option<f64> {
        [self.largest, self.seated, self.context]
            .into_iter()
            .flatten()
            .reduce(f64::min)
    }

    /// The pieces of a clip of `total` samples, each at most [`limit`]
    /// seconds: the whole clip where it is no longer. `samples(start,
    /// len)` reads the clip's samples a cut is looked for among.
    ///
    /// [`limit`]: Span::limit
    pub fn pieces(
        &self,
        total: usize,
        mut samples: impl FnMut(usize, usize) -> Result<Vec<f32>>,
    ) -> Result<Vec<Range<usize>>> {
        let rate = f64::from(self.rate);
        let Some(largest) = self.limit().map(|s| (s * rate) as usize) else {
            return Ok(std::iter::once(0..total).collect());
        };
        if largest == 0 {
            return Err(
                "one pass of this model hears no samples: `meta.audio.largest` or the \
                 deployment's seat is 0 s"
                    .to_string(),
            );
        }
        let search = (SEARCH * rate) as usize;
        let window = ((WINDOW * rate) as usize).max(4);
        let mut pieces = Vec::new();
        let mut start = 0;
        while total - start > largest {
            let limit = start + largest;
            let from = limit.saturating_sub(search).max(start);
            let cut = if limit - from <= window {
                limit
            } else {
                from + quietest(&samples(from, limit - from)?, window)
            };
            let cut = cut.clamp(start + 1, limit);
            pieces.push(start..cut);
            start = cut;
        }
        pieces.push(start..total);
        Ok(pieces)
    }
}

/// The quietest point of `samples`: the window of `window` samples whose
/// magnitudes sum least (the first of a tie), and its quietest sample.
pub fn quietest(samples: &[f32], window: usize) -> usize {
    let loud: Vec<f32> = samples.iter().map(|s| s.abs()).collect();
    if loud.len() <= window {
        return least(&loud);
    }
    let mut sum: f64 = loud[..window].iter().map(|&s| f64::from(s)).sum();
    let (mut best, mut at) = (sum, 0);
    for i in window..loud.len() {
        sum += f64::from(loud[i]) - f64::from(loud[i - window]);
        if sum < best {
            (best, at) = (sum, i + 1 - window);
        }
    }
    at + least(&loud[at..at + window])
}

/// The index of the least of `values` (the first of a tie).
fn least(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .fold(
            (0, f32::INFINITY),
            |best, (i, &v)| {
                if v < best.1 { (i, v) } else { best }
            },
        )
        .0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_no_longer_than_the_largest_is_one_piece() {
        let span = Span {
            rate: 10,
            largest: Some(3.0),
            seated: None,
            context: None,
        };
        let none = |_: usize, _: usize| -> Result<Vec<f32>> { panic!("no cut is looked for") };
        assert_eq!(
            span.pieces(30, none).unwrap(),
            std::iter::once(0..30).collect::<Vec<_>>()
        );
        let any = Span {
            rate: 10,
            largest: None,
            seated: None,
            context: None,
        };
        assert_eq!(
            any.pieces(1000, none).unwrap(),
            std::iter::once(0..1000).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_long_clip_is_cut_at_its_quietest_point_before_each_limit() {
        // 20 samples a second, at most 4 s a piece: a cut is looked for in
        // the last 5 s (all of the piece), windows of 4 samples.
        let span = Span {
            rate: 20,
            largest: Some(4.0),
            seated: None,
            context: None,
        };
        let mut clip = vec![1.0f32; 200];
        // Quiet at 50..56 (its quietest sample 53) and at 120..126.
        for (i, s) in clip.iter_mut().enumerate() {
            if (50..56).contains(&i) || (120..126).contains(&i) {
                *s = 0.25;
            }
        }
        clip[53] = 0.0;
        clip[122] = -0.0;
        let read = |start: usize, len: usize| Ok(clip[start..start + len].to_vec());
        let pieces = span.pieces(clip.len(), read).unwrap();
        assert_eq!(pieces, [0..53, 53..122, 122..200]);
        assert!(pieces.iter().all(|p| p.len() <= 80));
    }

    #[test]
    fn a_cut_never_passes_the_limit() {
        // Loud throughout: the first window, at the search's start.
        let span = Span {
            rate: 20,
            largest: Some(10.0),
            seated: None,
            context: None,
        };
        let clip = vec![0.5f32; 450];
        let read = |start: usize, len: usize| Ok(clip[start..start + len].to_vec());
        let pieces = span.pieces(clip.len(), read).unwrap();
        assert_eq!(pieces, [0..100, 100..200, 200..300, 300..450]);
    }

    #[test]
    fn a_deployment_seating_less_than_the_largest_cuts_at_its_seat() {
        // The release hears 1200 s a pass; this card seats 1168 s of it.
        let span = Span {
            rate: 10,
            largest: Some(1200.0),
            seated: Some(1168.0),
            context: None,
        };
        assert_eq!(span.limit(), Some(1168.0));
        let clip = vec![0.5f32; 12_000];
        let read = |start: usize, len: usize| Ok(clip[start..start + len].to_vec());
        let pieces = span.pieces(clip.len(), read).unwrap();
        assert_eq!(pieces.len(), 2);
        assert!(pieces.iter().all(|p| p.len() <= 11_680), "{pieces:?}");
        // A seat past the largest leaves the release's bound.
        let roomy = Span {
            seated: Some(1500.0),
            ..span
        };
        assert_eq!(roomy.limit(), Some(1200.0));
        let unstated = Span {
            largest: None,
            ..span
        };
        assert_eq!(unstated.limit(), Some(1168.0));
    }

    #[test]
    fn a_piece_is_the_least_of_the_release_the_seat_and_the_context() {
        let span = |largest, seated, context| Span {
            rate: 16_000,
            largest,
            seated,
            context,
        };
        // qwen3_asr on an L40S: 1200 s released, 1168 seated, 272 within
        // a 4096-token context.
        assert_eq!(
            span(Some(1200.0), Some(1168.0), Some(272.0)).limit(),
            Some(272.0)
        );
        assert_eq!(
            span(Some(30.0), Some(1168.0), Some(272.0)).limit(),
            Some(30.0)
        );
        assert_eq!(span(None, Some(1168.0), Some(1500.0)).limit(), Some(1168.0));
        assert_eq!(span(None, None, Some(272.0)).limit(), Some(272.0));
        assert_eq!(span(None, None, None).limit(), None);
    }

    #[test]
    fn the_quietest_window_places_the_cut() {
        assert_eq!(quietest(&[3.0, 2.0, 0.5, 0.1, 0.4, 2.0, 3.0], 3), 3);
        assert_eq!(quietest(&[1.0, -0.2, 1.0], 4), 1);
    }
}
