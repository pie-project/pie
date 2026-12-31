//! A transcript that says who speaks when: `[0.48][S01]Welcome.[1.66]`, each
//! segment's start in seconds, its speaker, its text and its end.

use crate::format::Segment;

/// The segments `text` says, read as the format's authors read it: a bracket
/// that holds no time is the segment's text, as is a time before its start or
/// one that more text follows; a segment without an end is none.
pub fn segments(text: &str) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut rest = text;
    while let Some((start, speaker, after)) = opening(rest) {
        let Some((said, end, next)) = closing(after, start) else {
            break;
        };
        if !said.trim().is_empty() {
            segments.push(Segment {
                start,
                end,
                text: said.trim().to_string(),
                speaker: Some(speaker.to_string()),
                ..Segment::default()
            });
        }
        rest = next;
    }
    segments
}

/// The first `[start][speaker]` of `text`, and what follows it.
fn opening(text: &str) -> Option<(f64, &str, &str)> {
    text.match_indices('[').find_map(|(at, _)| {
        let (start, after) = bracketed(&text[at..])?;
        let (speaker, after) = bracketed(after.trim_start())?;
        let number = speaker.strip_prefix('S')?;
        let numbered = !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit());
        Some((seconds(start)?, numbered.then_some(speaker)?, after))
    })
}

/// A segment's text and its end, the first time from `start` on that the
/// text's end or another bracket follows, and what follows it.
fn closing(text: &str, start: f64) -> Option<(&str, f64, &str)> {
    text.match_indices('[').find_map(|(at, _)| {
        let (end, after) = bracketed(&text[at..])?;
        let end = seconds(end).filter(|end| *end >= start)?;
        let next = after.trim_start();
        (next.is_empty() || next.starts_with('[')).then_some((&text[..at], end, next))
    })
}

/// What the bracket `text` opens on holds, and what follows it.
fn bracketed(text: &str) -> Option<(&str, &str)> {
    text.strip_prefix('[')?.split_once(']')
}

fn seconds(text: &str) -> Option<f64> {
    let number = text.bytes().all(|b| b.is_ascii_digit() || b == b'.');
    text.parse().ok().filter(|_| number)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transcript_says_who_speaks_when() {
        let said = |text| -> Vec<(f64, String, String, f64)> {
            (segments(text).into_iter())
                .map(|s| (s.start, s.speaker.unwrap(), s.text, s.end))
                .collect()
        };
        assert_eq!(
            said("[0.48][S01]Welcome.[1.66][12.26][S02]Ready [laughs] at [3] or [13] so.[13.81]"),
            [
                (0.48, "S01".into(), "Welcome.".into(), 1.66),
                (
                    12.26,
                    "S02".into(),
                    "Ready [laughs] at [3] or [13] so.".into(),
                    13.81
                ),
            ]
        );
        // Kept short of its end, and no segments at all.
        assert_eq!(said("[0.48][S01]Welcome.[1.66][2.0][S02]and").len(), 1);
        assert!(said("[S01] plain words").is_empty());
    }
}
