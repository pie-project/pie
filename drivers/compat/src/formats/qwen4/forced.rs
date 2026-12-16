//! What a forced call holds the answer to. `<tool_call>` and `</tool_call>`
//! are special tokens, which no grammar's mask allows (it would have the
//! model spell them in ordinary ones), so the two are held by their ids and
//! a grammar holds only what goes between them.

use inferlet::grammar::{Grammar, Matcher};
use inferlet::guide::Hold;

/// Where a held answer stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// Before the first call.
    Start,
    /// Between a call's two tokens.
    Inside,
    /// Past a call.
    Closed,
    /// Past a stop token: nothing may follow.
    Ended,
}

/// The tokens the answer is held by.
#[derive(Clone, Copy, Debug)]
pub struct Tokens {
    pub open: u32,
    pub close: u32,
    pub stops: [u32; 2],
    /// One call, not as many as the model makes.
    pub one: bool,
}

impl Tokens {
    /// The tokens allowed at `place`; inside a call the grammar says.
    fn allowed(&self, place: Place) -> Vec<u32> {
        match place {
            Place::Start => vec![self.open],
            Place::Closed if self.one => self.stops.to_vec(),
            Place::Closed => [&[self.open], &self.stops[..]].concat(),
            Place::Inside | Place::Ended => Vec::new(),
        }
    }

    /// Where `token` leads from `place`, which allows it.
    fn after(&self, place: Place, token: u32) -> Result<Place, String> {
        if place == Place::Inside {
            return Ok(if token == self.close {
                Place::Closed
            } else {
                Place::Inside
            });
        }
        if !self.allowed(place).contains(&token) {
            return Err(format!(
                "token {token} is not one a forced call may go on with"
            ));
        }
        Ok(if token == self.open {
            Place::Inside
        } else {
            Place::Ended
        })
    }
}

pub struct Forced {
    tokens: Tokens,
    place: Place,
    /// A call between its tokens, from its start for each call; `</tool_call>`
    /// ends it.
    call: Matcher,
    /// A mask's width, in words.
    words: usize,
}

impl Forced {
    pub fn new(call: &Grammar, tokens: Tokens) -> Self {
        let call = Matcher::new(call, &[tokens.close]);
        Self {
            tokens,
            place: Place::Start,
            words: call.mask().len(),
            call,
        }
    }
}

impl Hold for Forced {
    fn mask(&self) -> Vec<u32> {
        match self.place {
            Place::Inside => self.call.mask(),
            place => packed(&self.tokens.allowed(place), self.words),
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        let next = self.tokens.after(self.place, token)?;
        match self.place {
            Place::Inside => self
                .call
                .accept_tokens(&[token])
                .map_err(|e| format!("token {token} rejected: {e:?}"))?,
            _ if next == Place::Inside => self.call.reset(),
            _ => {}
        }
        self.place = next;
        Ok(())
    }

    /// A stop token ended the answer.
    fn ended(&self) -> bool {
        self.place == Place::Ended
    }
}

/// `ids` as a bitmask of `words` words.
fn packed(ids: &[u32], words: usize) -> Vec<u32> {
    let mut mask = vec![0u32; words];
    for &id in ids {
        mask[id as usize / 32] |= 1 << (id % 32);
    }
    mask
}

#[cfg(test)]
mod tests {
    use inferlet::guide::{Guide, check_cuts};

    use super::*;

    fn end(one: bool, tokens: &[u32]) -> Result<Place, String> {
        let held = Tokens {
            open: 40,
            close: 41,
            stops: [1, 2],
            one,
        };
        tokens
            .iter()
            .try_fold(Place::Start, |place, &t| held.after(place, t))
    }

    #[test]
    fn a_forced_answer_is_calls_and_then_a_stop() {
        assert_eq!(end(true, &[40, 7, 41, 1]), Ok(Place::Ended));
        assert_eq!(end(false, &[40, 7, 41, 40, 8, 41, 2]), Ok(Place::Ended));
        assert_eq!(end(false, &[40, 7]), Ok(Place::Inside));
        // No call, no stop before one, one call where one is named, nothing between.
        assert!(end(false, &[7]).is_err());
        assert!(end(false, &[1]).is_err());
        assert!(end(true, &[40, 7, 41, 40]).is_err());
        assert!(end(false, &[40, 7, 41, 7]).is_err());
        assert!(end(false, &[40, 41, 1, 40]).is_err());
    }

    /// The answer's frame by itself: inside a call, whatever it spells.
    struct Frame(Tokens, Place);

    impl Hold for Frame {
        fn mask(&self) -> Vec<u32> {
            match self.1 {
                Place::Inside => vec![u32::MAX; 2],
                place => packed(&self.0.allowed(place), 2),
            }
        }

        fn accept(&mut self, token: u32) -> Result<(), String> {
            self.1 = self.0.after(self.1, token)?;
            Ok(())
        }

        fn ended(&self) -> bool {
            self.1 == Place::Ended
        }
    }

    #[test]
    fn a_turn_cut_at_a_calls_token_or_within_it_goes_on_where_it_stood() {
        const CLOSE: u32 = 50;
        for (one, turn) in [
            (true, &[7, 40, CLOSE, 40, 8, 9, 41, 1][..]),
            (false, &[7, CLOSE, 40, 8, 41, 40, 9, 41, 2]),
        ] {
            let held = Tokens {
                open: 40,
                close: 41,
                stops: [1, 2],
                one,
            };
            check_cuts(|| Guide::by(Frame(held, Place::Start)).past(CLOSE), turn);
        }
    }

    #[test]
    fn a_mask_is_its_tokens_bits() {
        assert_eq!(packed(&[1, 40], 3), [2, 1 << 8, 0]);
        assert_eq!(packed(&[], 2), [0, 0]);
    }
}
