//! What holds a generation's output, token by token ([`Guide`]): a grammar,
//! a structural tag's ([`crate::trigger`]), or a driver's own ([`Hold`]),
//! after what may come first, a thinking block that closes and tokens no
//! grammar's mask allows.
//!
//! A driver asks [`Guide::mask`] before each fire and hands each sampled
//! token to [`Guide::accept`]. A turn it continues (one the gateway launched
//! again after its worker was lost) began elsewhere: its tokens so far go
//! through [`Guide::replay`], or the grammar would begin again in the middle
//! of the answer.

use std::collections::VecDeque;

use crate::grammar::{Grammar, Matcher};
use crate::stand_in::StandIns;
use crate::trigger::{self, Trigger};

/// What a [`Guide`] holds an answer by. Plain state: the same tokens
/// accepted from the start leave it the same.
pub trait Hold {
    /// The tokens allowed next as a packed bitmask, empty for any.
    fn mask(&self) -> Vec<u32>;

    /// Advance past a sampled `token`.
    fn accept(&mut self, token: u32) -> Result<(), String>;

    /// The answer ended: nothing may follow it, whatever the request does
    /// with stops.
    fn ended(&self) -> bool;
}

/// A grammar over the whole answer. It ends at a stop token, which its mask
/// allows once the grammar could end: a grammar that could end may also go
/// on (`1`, of an integer, to `12`), and which is the model's choice.
struct Whole {
    matcher: Matcher,
    /// The special tokens the grammar writes by stand-ins, or may not write.
    stand_ins: StandIns,
    stops: Vec<u32>,
    ended: bool,
}

impl Hold for Whole {
    fn mask(&self) -> Vec<u32> {
        self.stand_ins.mask(self.matcher.mask())
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        let fed = self
            .stand_ins
            .token(token)
            .ok_or_else(|| format!("token {token} only stands in for another"))?;
        self.matcher
            .accept_tokens(&[fed])
            .map_err(|e| format!("token {token} rejected: {e:?}"))?;
        self.ended = self.stops.contains(&fed);
        Ok(())
    }

    fn ended(&self) -> bool {
        self.ended
    }
}

/// Free between its structures, so it never ends the answer itself.
impl Hold for Trigger {
    fn mask(&self) -> Vec<u32> {
        trigger::mask(self)
    }

    fn accept(&mut self, token: u32) -> Result<(), String> {
        trigger::accept(self, token)
    }

    fn ended(&self) -> bool {
        false
    }
}

/// The newlines a model writes between its reasoning and its answer.
#[derive(Default)]
struct Gap {
    /// Each token that spells newlines alone, with how many.
    lines: Vec<(u32, u8)>,
    /// How many more may come.
    left: u8,
}

impl Gap {
    fn fits(&self) -> impl Iterator<Item = (u32, u8)> + '_ {
        self.lines.iter().copied().filter(|&(_, n)| n <= self.left)
    }
}

/// What holds the output, fire by fire.
pub struct Guide {
    /// The token that closes the thinking block the cue opened, till it
    /// comes: what is asked for is the answer after the reasoning, not the
    /// reasoning itself.
    past: Option<u32>,
    /// What may still come between that block and the answer.
    gap: Gap,
    /// The tokens the answer opens on, till they are taken: special ones,
    /// which no grammar's mask allows (the model would spell them in ordinary
    /// ones), so they are held by id and the rest holds what follows.
    opens: VecDeque<u32>,
    hold: Box<dyn Hold>,
}

impl Guide {
    /// The whole answer under `grammar`, ended by one of `stops`.
    #[must_use]
    pub fn whole(grammar: &Grammar, stops: &[u32]) -> Self {
        Self::standing_in(grammar, stops, StandIns::default())
    }

    /// [`Guide::whole`], `grammar` writing special tokens by `stand_ins`.
    #[must_use]
    pub fn standing_in(grammar: &Grammar, stops: &[u32], stand_ins: StandIns) -> Self {
        Self::by(Whole {
            matcher: Matcher::new(grammar, stops),
            stand_ins,
            stops: stops.to_vec(),
            ended: false,
        })
    }

    /// The answer by `hold`: a [`Trigger`], or a driver's own.
    #[must_use]
    pub fn by(hold: impl Hold + 'static) -> Self {
        Self {
            past: None,
            gap: Gap::default(),
            opens: VecDeque::new(),
            hold: Box::new(hold),
        }
    }

    /// The answer opens on the tokens `ids`, in order, and is held from past
    /// them.
    #[must_use]
    pub fn opening(mut self, ids: impl IntoIterator<Item = u32>) -> Self {
        self.opens = ids.into_iter().collect();
        self
    }

    /// The answer is held once `close` ends the thinking block the cue
    /// opened.
    #[must_use]
    pub fn past(mut self, close: u32) -> Self {
        self.past = Some(close);
        self
    }

    /// Past the reasoning, up to `left` newlines may come before the answer,
    /// each of `lines` a token that spells so many of them: a model trained
    /// to write them there writes a worse answer without. They are the
    /// turn's, not the answer's: what reads it drops them.
    #[must_use]
    pub fn after_lines(mut self, lines: Vec<(u32, u8)>, left: u8) -> Self {
        self.gap = Gap { lines, left };
        self
    }

    /// The tokens allowed next as a packed bitmask, empty for any.
    #[must_use]
    pub fn mask(&self) -> Vec<u32> {
        if self.past.is_some() {
            return Vec::new();
        }
        let mut mask = self.hold.mask();
        if let Some(&id) = self.opens.front() {
            mask.fill(0);
            if let Some(word) = mask.get_mut(id as usize / 32) {
                *word = 1 << (id % 32);
            }
        }
        for (id, _) in self.gap.fits() {
            if let Some(word) = mask.get_mut(id as usize / 32) {
                *word |= 1 << (id % 32);
            }
        }
        mask
    }

    /// Advance past a sampled `token`.
    pub fn accept(&mut self, token: u32) -> Result<(), String> {
        if let Some(close) = self.past {
            if token == close {
                self.past = None;
            }
            return Ok(());
        }
        let line = self.gap.fits().find(|&(id, _)| id == token);
        if let Some((_, n)) = line {
            self.gap.left -= n;
            return Ok(());
        }
        self.gap.left = 0;
        if let Some(&id) = self.opens.front() {
            if token != id {
                return Err(format!(
                    "advance grammar: token {token} does not open the answer"
                ));
            }
            self.opens.pop_front();
            return Ok(());
        }
        self.hold
            .accept(token)
            .map_err(|e| format!("advance grammar: {e}"))
    }

    /// Advance past the tokens of a turn continued here, generated under
    /// this guide elsewhere. One may have ended the answer
    /// ([`Guide::is_terminated`]): then there is nothing left to generate.
    pub fn replay(&mut self, continued: &[u32]) -> Result<(), String> {
        continued.iter().try_for_each(|&token| self.accept(token))
    }

    /// The answer ended, a stop token accepted: nothing may follow it,
    /// whatever the request does with stops (a trigger's never does).
    #[must_use]
    pub fn is_terminated(&self) -> bool {
        self.past.is_none() && self.hold.ended()
    }
}

/// For tests: `turn` through a guide cut after every one of its tokens. The
/// one that takes it up allows the same tokens, at every token after, as the
/// one never cut, and ends where it does, at the turn's end and not before.
#[cfg(any(test, feature = "testing"))]
pub fn check_cuts(guide: impl Fn() -> Guide, turn: &[u32]) {
    for cut in 0..=turn.len() {
        let (mut whole, mut taken_up) = (guide(), guide());
        for &token in &turn[..cut] {
            whole.accept(token).unwrap();
        }
        taken_up.replay(&turn[..cut]).unwrap();
        for at in cut..=turn.len() {
            assert_eq!(
                (taken_up.mask(), taken_up.is_terminated()),
                (whole.mask(), at == turn.len()),
                "cut after {cut} of {turn:?}, at {at}"
            );
            if let Some(&token) = turn.get(at) {
                whole.accept(token).unwrap();
                taken_up.accept(token).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::Arc;

    use grammar::grammar::Grammar;
    use grammar::matcher::GrammarMatcher;
    use tokenizer::Tokenizer;

    use super::*;

    const CLOSE: u32 = 14;
    const OPEN: u32 = 15;
    const STOP: u32 = 16;

    /// The host's matcher, as the WIT one calls it.
    struct Native(RefCell<GrammarMatcher>, bool);

    impl Hold for Native {
        fn mask(&self) -> Vec<u32> {
            self.0.borrow_mut().fill_next_token_mask()
        }

        fn accept(&mut self, token: u32) -> Result<(), String> {
            if !self.0.borrow_mut().accept_token(token) {
                return Err(format!("token {token} rejected"));
            }
            self.1 = token == STOP;
            Ok(())
        }

        fn ended(&self) -> bool {
            self.1
        }
    }

    /// `[1]`, `[12,3]`... over a vocabulary of one character a token.
    fn list() -> Guide {
        let vocab: Vec<String> = "0123456789[],<>.x".chars().map(|c| c.to_string()).collect();
        let grammar = Grammar::from_ebnf(
            r#"root ::= "[" num ("," num)* "]"
num ::= [0-9]+"#,
            "root",
        )
        .unwrap();
        Guide::by(Native(
            RefCell::new(GrammarMatcher::new(
                Arc::new(grammar),
                Arc::new(Tokenizer::from_vocab(&vocab)),
                vec![STOP],
                0,
            )),
            false,
        ))
    }

    // `[12,3]` and the stop.
    const ANSWER: [u32; 7] = [10, 1, 2, 12, 3, 11, STOP];

    #[test]
    fn a_turn_cut_anywhere_goes_on_under_the_grammar_where_it_stood() {
        check_cuts(list, &ANSWER);
    }

    #[test]
    fn a_turn_cut_in_its_reasoning_or_past_it_is_held_past_it_alone() {
        // The reasoning spells what the grammar would refuse, and the
        // grammar's own first token.
        let turn = [&[7, 13, 10, 7, CLOSE][..], &ANSWER].concat();
        check_cuts(|| list().past(CLOSE), &turn);
        let mut held = list().past(CLOSE);
        held.replay(&turn[..4]).unwrap();
        assert!(held.mask().is_empty(), "still reasoning: anything goes");
        held.accept(CLOSE).unwrap();
        assert_eq!(held.mask()[0], 1 << 10, "the answer begins");
    }

    #[test]
    fn a_turn_cut_around_the_token_it_opens_on_takes_it_once() {
        let turn = [&[7, CLOSE, OPEN][..], &ANSWER].concat();
        check_cuts(|| list().opening([OPEN]).past(CLOSE), &turn);
        // A frame of several, the close of the reasoning among them.
        let turn = [&[7, CLOSE, OPEN, CLOSE, OPEN][..], &ANSWER].concat();
        check_cuts(|| list().opening([OPEN, CLOSE, OPEN]).past(CLOSE), &turn);
        let mut held = list().opening([OPEN]);
        assert_eq!(held.mask()[0], 1 << OPEN);
        assert!(held.accept(10).is_err(), "only that token opens it");
        assert_eq!(
            list().opening([40]).mask()[..2],
            [0, 1 << 8],
            "an id past the first word"
        );
        held.replay(&[OPEN, 10]).unwrap();
        assert_eq!(held.mask()[0], (1 << 10) - 1, "a digit");
    }

    #[test]
    fn newlines_before_the_answer_are_allowed_up_to_their_count_and_not_in_it() {
        const LINE: u32 = 40;
        const TWO: u32 = 41;
        let gapped = || list().past(CLOSE).after_lines(vec![(LINE, 1), (TWO, 2)], 2);
        for lines in [&[][..], &[LINE], &[LINE, LINE], &[TWO]] {
            let turn = [&[7, CLOSE][..], lines, &ANSWER].concat();
            check_cuts(gapped, &turn);
        }
        let mut guide = gapped();
        assert!(guide.mask().is_empty(), "still reasoning");
        guide.accept(CLOSE).unwrap();
        let lines = |guide: &Guide| (guide.mask()[1] >> 8) & 3;
        assert_eq!(lines(&guide), 0b11);
        guide.accept(LINE).unwrap();
        assert_eq!(lines(&guide), 0b01, "two more would be three");
        assert_eq!(guide.mask()[0], 1 << 10, "or the answer");
        guide.accept(10).unwrap();
        assert_eq!(lines(&guide), 0, "none once it began");
        assert!(guide.accept(LINE).is_err());
    }

    #[test]
    fn a_turn_whose_stop_was_sent_has_nothing_left() {
        let mut held = list();
        held.replay(&ANSWER).unwrap();
        assert!(held.is_terminated());
    }
}
