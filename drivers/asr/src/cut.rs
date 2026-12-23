//! A clip longer than one encoder pass hears is heard a piece at a time.
//! A model states that longest clip, in seconds, as `meta.audio.largest`;
//! a deployment may seat less of it (what its card's room leaves one pass),
//! and a model that splices its audio into its text's sequence hears no
//! more than the engine's context holds beside its prompt and transcript.
//! A longer clip is cut into pieces of at most the least of these, each
//! heard as a clip of its own, their transcripts joined.
//!
//! The bound says how long a piece may be, not how long it should be: a
//! clip past it is cut into as few pieces as it holds, about even, so none
//! is a short tail of near silence (Whisper made text up of one) and none
//! is at the bound, where a model's own release hears worst (Moonshine's
//! loops near its 64 s). Each cut is at the quietest point within
//! [`SEARCH`] seconds of its even share, and within half the share's own
//! length, never past the bound: so no piece is shorter than a quarter of
//! the bound, nor a half of a halved piece shorter than a quarter of it
//! (quiet at a clip's edge would otherwise take a cut of a few samples,
//! which a model refuses or hears as a window of silence). The window
//! of [`WINDOW`] seconds whose samples sum least in magnitude, the nearest
//! the share of a tie, and its quietest sample within. There is no
//! overlap.

use inferlet::eta::prelude::*;
use inferlet::model;
use serde::Deserialize;
use std::ops::Range;

/// The most seconds either side of each even share a cut is looked for
/// in; never more than half the share's own length.
pub const SEARCH: f64 = 5.0;
/// The seconds of the window whose loudness places a cut.
pub const WINDOW: f64 = 0.1;
/// The fewest seconds of a piece heard again in two halves where its pass
/// stopped for want of room: a shorter one that fills its room writes past
/// its speech, and is finished as it is.
pub const SHORTEST: f64 = 10.0;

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
        let mut pieces = Vec::new();
        let mut start = 0;
        while total - start > largest {
            // The rest in as few pieces as hold it, this one its share.
            let rest = total - start;
            let share = start + rest / rest.div_ceil(largest);
            let cut = self.cut_near(start, share, start + largest, &mut samples)?;
            pieces.push(start..cut);
            start = cut;
        }
        pieces.push(start..total);
        Ok(pieces)
    }

    /// A piece whose pass stopped for want of room is not finished: the
    /// two halves of `piece` to hear in its place, cut at the quietest
    /// point near its middle, where it is [`SHORTEST`] seconds or longer;
    /// none where it is finished as it is (heard to its end, or too short
    /// to halve).
    pub fn halves(
        &self,
        piece: Range<usize>,
        capped: bool,
        mut samples: impl FnMut(usize, usize) -> Result<Vec<f32>>,
    ) -> Result<Option<(Range<usize>, Range<usize>)>> {
        if !capped || piece.len() < (SHORTEST * f64::from(self.rate)) as usize {
            return Ok(None);
        }
        let middle = piece.start + piece.len() / 2;
        let cut = self.cut_near(piece.start, middle, piece.end - 1, &mut samples)?;
        Ok(Some((piece.start..cut, cut..piece.end)))
    }

    /// A cut past `start` at the quietest point within [`SEARCH`] seconds
    /// of `share` and half of `start..share`, never past `limit`.
    fn cut_near(
        &self,
        start: usize,
        share: usize,
        limit: usize,
        samples: &mut impl FnMut(usize, usize) -> Result<Vec<f32>>,
    ) -> Result<usize> {
        let rate = f64::from(self.rate);
        let search = ((SEARCH * rate) as usize).min((share - start) / 2);
        let window = ((WINDOW * rate) as usize).max(4);
        let from = share.saturating_sub(search).max(start + 1);
        let to = (share + search).min(limit);
        let cut = if to <= from + window {
            share.min(limit)
        } else {
            from + quietest(&samples(from, to - from)?, window, share - from)
        };
        Ok(cut.clamp(start + 1, limit))
    }
}

/// The quietest point of `samples`: the window of `window` samples whose
/// magnitudes sum least (of a tie, the one starting nearest `near`), and
/// its quietest sample.
pub fn quietest(samples: &[f32], window: usize, near: usize) -> usize {
    let loud: Vec<f32> = samples.iter().map(|s| s.abs()).collect();
    if loud.len() <= window {
        return least(&loud);
    }
    let mut sum: f64 = loud[..window].iter().map(|&s| f64::from(s)).sum();
    let (mut best, mut at) = (sum, 0usize);
    for i in window..loud.len() {
        sum += f64::from(loud[i]) - f64::from(loud[i - window]);
        let start = i + 1 - window;
        if sum < best || (sum == best && start.abs_diff(near) < at.abs_diff(near)) {
            (best, at) = (sum, start);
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

    /// The pieces of a loud `clip` but for quiet samples at `quiet`.
    fn heard(span: &Span, len: usize, quiet: &[usize]) -> Vec<Range<usize>> {
        let mut clip = vec![1.0f32; len];
        for &q in quiet {
            clip[q] = 0.0;
        }
        let read = |start: usize, len: usize| Ok(clip[start..start + len].to_vec());
        let pieces = span.pieces(len, read).unwrap();
        // Every sample is heard once, in order, and no piece is past the
        // bound.
        assert_eq!(pieces.first().map(|p| p.start), Some(0), "{pieces:?}");
        assert_eq!(pieces.last().map(|p| p.end), Some(len), "{pieces:?}");
        assert!(
            pieces.windows(2).all(|w| w[0].end == w[1].start),
            "{pieces:?}"
        );
        let bound = (span.limit().unwrap() * f64::from(span.rate)) as usize;
        assert!(
            pieces.iter().all(|p| !p.is_empty() && p.len() <= bound),
            "{pieces:?}"
        );
        pieces
    }

    /// 10 samples a second, at most 30 s a piece: a cut is looked for
    /// within 5 s (50 samples) of its share.
    fn thirty() -> Span {
        Span {
            rate: 10,
            largest: Some(30.0),
            seated: None,
            context: None,
        }
    }

    #[test]
    fn a_clip_just_over_the_bound_is_cut_in_two_even_pieces() {
        // 30.5 s: two pieces about 15 s, not 30 s and a 0.5 s tail.
        assert_eq!(heard(&thirty(), 305, &[]), [0..152, 152..305]);
        // Its quietest point near the share places the cut.
        assert_eq!(heard(&thirty(), 305, &[130, 290]), [0..130, 130..305]);
    }

    #[test]
    fn a_clip_just_over_twice_the_bound_is_cut_in_three() {
        // 60.5 s: three pieces about 20 s.
        assert_eq!(heard(&thirty(), 605, &[]), [0..201, 201..403, 403..605]);
        // Moonshine's 69.5 s at its 64 s: two of about 35 s, not 64 and 5.
        let moonshine = Span {
            largest: Some(64.0),
            ..thirty()
        };
        assert_eq!(heard(&moonshine, 695, &[]), [0..347, 347..695]);
    }

    #[test]
    fn a_cut_with_no_quiet_point_near_its_share_is_at_the_share() {
        // A quiet point past the search is not reached for.
        assert_eq!(heard(&thirty(), 305, &[10, 295]), [0..152, 152..305]);
    }

    #[test]
    fn a_cut_never_passes_the_bound() {
        // A share within the search of the bound: the quiet point past the
        // bound is not reached for, and the cut is at the share.
        let span = Span {
            largest: Some(10.0),
            ..thirty()
        };
        assert_eq!(heard(&span, 101, &[100]), [0..50, 50..101]);
        // Loud throughout, long: each piece its share.
        let pieces = heard(&span, 450, &[]);
        assert_eq!(pieces.len(), 5);
        assert!(pieces.iter().all(|p| p.len() == 90), "{pieces:?}");
        // Quiet only early: the cut takes it, and the rest is cut again.
        let pieces = heard(&span, 199, &[50]);
        assert_eq!(pieces[0], 0..50);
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
    fn a_piece_stopped_for_want_of_room_is_never_finished() {
        let span = thirty();
        let clip = vec![1.0f32; 3000];
        let read = |start: usize, len: usize| Ok(clip[start..start + len].to_vec());
        // Heard to its end: finished.
        assert_eq!(span.halves(0..300, false, read).unwrap(), None);
        // Stopped at its room: heard again as two halves, every sample once.
        let (a, b) = span.halves(0..300, true, read).unwrap().unwrap();
        assert_eq!((a.clone(), b.clone()), (0..150, 150..300));
        assert_eq!(
            span.halves(1000..1251, true, read).unwrap(),
            Some((1000..1125, 1125..1251))
        );
        // A half that stops at its room again is halved again.
        assert_eq!(span.halves(a, true, read).unwrap(), Some((0..75, 75..150)));
        // Too short to halve: a pass that fills its room past its speech.
        assert_eq!(span.halves(0..99, true, read).unwrap(), None);
        assert_eq!(
            span.halves(0..100, true, read).unwrap(),
            Some((0..50, 50..100))
        );
    }

    /// A fixed-seed xorshift: the same curves every run.
    struct Draws(u64);

    impl Draws {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n.max(1) as u64) as usize
        }

        fn loud(&mut self) -> f32 {
            0.05 + (self.next() % 1000) as f32 / 1000.0
        }
    }

    #[test]
    fn no_piece_is_shorter_than_a_quarter_of_the_bound() {
        // 100 samples a second: limits from 3 s to 64 s, clips up to four
        // limits long, each loud by a random curve but for 0.3 s of quiet
        // at a random place.
        let rate = 100usize;
        let mut draws = Draws(0x5eed_cafe_f00d_d00d);
        for limit in [3.0, 5.0, 8.0, 10.0, 12.0, 20.0, 30.0, 35.0, 64.0] {
            let span = Span {
                rate: rate as u32,
                largest: Some(limit),
                seated: None,
                context: None,
            };
            let bound = (limit * rate as f64) as usize;
            for _ in 0..150 {
                let len = 1 + draws.below(4 * bound);
                let mut clip: Vec<f32> = Vec::with_capacity(len);
                while clip.len() < len {
                    let (level, run) = (draws.loud(), 1 + draws.below(rate));
                    clip.extend(std::iter::repeat_n(level, run.min(len - clip.len())));
                }
                let quiet = draws.below(len);
                for s in &mut clip[quiet..(quiet + 3 * rate / 10).min(len)] {
                    *s = 0.0;
                }
                let read = |start: usize, n: usize| Ok(clip[start..start + n].to_vec());
                let pieces = span.pieces(len, read).unwrap();
                let at = format!("limit {limit} s, {len} samples, quiet at {quiet}: {pieces:?}");
                assert_eq!(pieces.first().map(|p| p.start), Some(0), "{at}");
                assert_eq!(pieces.last().map(|p| p.end), Some(len), "{at}");
                assert!(pieces.windows(2).all(|w| w[0].end == w[1].start), "{at}");
                assert!(
                    pieces.iter().all(|p| !p.is_empty() && p.len() <= bound),
                    "{at}"
                );
                if len > bound {
                    assert!(pieces.iter().all(|p| p.len() >= bound / 4), "{at}");
                }
            }
        }
    }

    #[test]
    fn halving_with_quiet_at_an_edge_leaves_no_sliver() {
        // Pieces from 10 s to 30 s, loud but for 0.6 s of silence at the
        // start, the end or the middle, each stopping at its room every
        // pass: every piece of 10 s or more is halved again.
        let rate = 100usize;
        let span = Span {
            rate: rate as u32,
            largest: None,
            seated: None,
            context: None,
        };
        let shortest = (SHORTEST * rate as f64) as usize;
        for seconds in [10.0, 10.05, 10.5, 11.0, 12.0, 14.0, 20.0, 30.0] {
            let len = (seconds * rate as f64) as usize;
            let quiet = 6 * rate / 10;
            for place in [0, len - quiet, (len - quiet) / 2] {
                let mut clip = vec![1.0f32; len];
                for s in &mut clip[place..place + quiet] {
                    *s = 0.0;
                }
                let read = |start: usize, n: usize| Ok(clip[start..start + n].to_vec());
                let mut pending = std::iter::once(0..len).collect::<Vec<_>>();
                let mut finished = Vec::new();
                let mut passes = 0;
                while let Some(piece) = pending.pop() {
                    passes += 1;
                    assert!(
                        passes <= 16,
                        "{seconds} s, quiet at {place}: {passes} passes"
                    );
                    match span.halves(piece.clone(), true, read).unwrap() {
                        Some((a, b)) => {
                            let at =
                                format!("{seconds} s, quiet at {place}: {piece:?} -> {a:?} {b:?}");
                            assert_eq!(
                                (a.start, a.end, b.end),
                                (piece.start, b.start, piece.end),
                                "{at}"
                            );
                            assert!(
                                a.len() >= piece.len() / 4 && b.len() >= piece.len() / 4,
                                "{at}"
                            );
                            assert!(a.len() >= shortest / 4 && b.len() >= shortest / 4, "{at}");
                            pending.push(b);
                            pending.push(a);
                        }
                        None => {
                            assert!(piece.len() < shortest, "{piece:?}");
                            finished.push(piece);
                        }
                    }
                }
                finished.sort_by_key(|p| p.start);
                assert!(finished.windows(2).all(|w| w[0].end == w[1].start));
                assert_eq!((finished[0].start, finished.last().unwrap().end), (0, len));
            }
        }
    }

    #[test]
    fn the_quietest_window_places_the_cut() {
        assert_eq!(quietest(&[3.0, 2.0, 0.5, 0.1, 0.4, 2.0, 3.0], 3, 0), 3);
        assert_eq!(quietest(&[1.0, -0.2, 1.0], 4, 0), 1);
        // Of a tie, the window nearest `near`.
        assert_eq!(quietest(&[1.0; 9], 3, 5), 5);
    }
}
