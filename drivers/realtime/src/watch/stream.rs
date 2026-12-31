//! The text a watched stream is, and where its rows lie: each frame one token
//! of the text, its own rows ahead of all text in a room held for them.

use std::ops::Range;

/// A frame that came: its second, its rows (its separator's among them) and
/// its longer side in rows, the positions it takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub at: f64,
    pub rows: u32,
    pub side: u32,
}

#[derive(Clone, Debug, PartialEq)]
enum Piece {
    /// Words of the conversation: a turn's, or the model's.
    Said(Vec<u32>),
    /// The model kept silent; `opens` where that begins its turn.
    Silent { token: u32, opens: bool },
    /// A frame, the tokens that stand for it (its time, its one token) and
    /// which of them is the frame's.
    Frame {
        seen: Seen,
        tokens: Vec<u32>,
        pad: usize,
    },
}

impl Piece {
    fn tokens(&self) -> &[u32] {
        match self {
            Piece::Said(tokens) | Piece::Frame { tokens, .. } => tokens,
            Piece::Silent { token, .. } => std::slice::from_ref(token),
        }
    }
}

/// The rows of a run of the text: each token, its position and the last of
/// the frames' rows it reads (0: none).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rows {
    pub tokens: Vec<u32>,
    pub positions: Vec<u32>,
    pub last: Vec<i32>,
}

/// A frame's place: its rows in the room, and the position its grid starts at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub seen: Seen,
    pub first: u32,
    pub position: u32,
}

/// The stream so far.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stream {
    pieces: Vec<Piece>,
    rows: Rows,
    frames: Vec<Place>,
    seen: u32,
    position: u32,
}

impl Stream {
    /// Appends words. The text rows they are.
    pub fn say(&mut self, tokens: &[u32]) -> Range<usize> {
        self.push(Piece::Said(tokens.to_vec()))
    }

    /// Appends the model's silence.
    pub fn silent(&mut self, token: u32, opens: bool) -> Range<usize> {
        self.push(Piece::Silent { token, opens })
    }

    /// Appends a frame, `tokens[pad]` the one that is its own.
    pub fn see(&mut self, seen: Seen, tokens: &[u32], pad: usize) -> Range<usize> {
        let tokens = tokens.to_vec();
        self.push(Piece::Frame { seen, tokens, pad })
    }

    fn push(&mut self, piece: Piece) -> Range<usize> {
        let from = self.rows.tokens.len();
        let frame = match &piece {
            Piece::Frame { seen, pad, .. } => Some((*seen, *pad)),
            _ => None,
        };
        for (at, &token) in piece.tokens().iter().enumerate() {
            if let Some((seen, _)) = frame.filter(|(_, pad)| *pad == at) {
                self.frames.push(Place {
                    seen,
                    first: self.seen,
                    position: self.position,
                });
                self.seen += seen.rows;
                self.position += seen.side;
            }
            self.rows.tokens.push(token);
            self.rows.positions.push(self.position);
            self.rows.last.push(self.seen.saturating_sub(1) as i32);
            self.position += 1;
        }
        self.pieces.push(piece);
        from..self.rows.tokens.len()
    }

    /// The text's rows.
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.rows
    }

    /// Its frames, in the order they came.
    #[must_use]
    pub fn frames(&self) -> &[Place] {
        &self.frames
    }

    /// The rows its frames take of the room.
    #[must_use]
    pub fn seen(&self) -> u32 {
        self.seen
    }

    /// The stream of its words and its frames from second `from` on: a frame
    /// before is left out with the silence it was met with. A model's turn
    /// opens in silence as it did.
    #[must_use]
    pub fn since(&self, from: f64) -> Stream {
        let (mut kept, mut left) = (Stream::default(), false);
        for piece in &self.pieces {
            match piece {
                Piece::Frame { seen, .. } if seen.at < from => left = true,
                Piece::Silent { opens: false, .. } if left => {}
                piece => {
                    left = false;
                    kept.push(piece.clone());
                }
            }
        }
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SILENCE: u32 = 9;

    fn frame(stream: &mut Stream, at: f64) {
        let seen = Seen {
            at,
            rows: 5,
            side: 3,
        };
        stream.see(seen, &[20, 21, 22], 1);
    }

    #[test]
    fn a_word_reads_the_frames_before_it_and_stands_past_their_longer_side() {
        let mut stream = Stream::default();
        assert_eq!(stream.say(&[1, 2]), 0..2);
        frame(&mut stream, 0.0);
        assert_eq!(stream.silent(SILENCE, false), 5..6);
        frame(&mut stream, 1.0);
        let rows = stream.rows();
        assert_eq!(rows.tokens, [1, 2, 20, 21, 22, SILENCE, 20, 21, 22]);
        assert_eq!(rows.positions, [0, 1, 2, 6, 7, 8, 9, 13, 14]);
        assert_eq!(rows.last, [0, 0, 0, 4, 4, 4, 4, 9, 9]);
        let places: Vec<_> = (stream.frames().iter())
            .map(|place| (place.first, place.position))
            .collect();
        assert_eq!((places, stream.seen()), (vec![(0, 3), (5, 10)], 10));
    }

    #[test]
    fn a_cut_keeps_the_words_and_the_last_frames_as_if_no_other_had_come() {
        let mut whole = Stream::default();
        whole.say(&[1, 2]);
        whole.silent(SILENCE, true);
        frame(&mut whole, 0.0);
        whole.silent(SILENCE, false);
        frame(&mut whole, 1.0);
        whole.say(&[3]);
        whole.silent(SILENCE, false);
        frame(&mut whole, 2.0);
        whole.silent(SILENCE, false);

        let mut fresh = Stream::default();
        fresh.say(&[1, 2]);
        fresh.silent(SILENCE, true);
        fresh.say(&[3]);
        fresh.silent(SILENCE, false);
        frame(&mut fresh, 2.0);
        fresh.silent(SILENCE, false);
        assert_eq!(whole.since(2.0), fresh);
        assert_eq!(whole.since(0.0), whole);
    }
}
