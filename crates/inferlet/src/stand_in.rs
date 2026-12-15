//! A grammar over text that special tokens run through.
//!
//! Some releases mark the inside of a tool call with special tokens: Gemma 4
//! quotes each string argument with `<|"|>`, Kimi K3 opens and closes each
//! argument with `<|open|>`, `<|close|>` and `<|sep|>`. No grammar can ask
//! for one: a mask never allows a special token, and a token that is not
//! marked special is as well spelled in ordinary ones, which the model
//! reads as other text.
//!
//! So the grammar writes a control character ([`CHARS`]) where the special
//! token stands, and its text excludes those characters. [`StandIns`] then
//! swaps the two: a mask that allows the character's token allows the
//! special one instead, and the matcher is fed the character's token when
//! the special one is sampled. Plain state; the vocabulary's ids are the
//! caller's.
//!
//! The character itself never passes for the marker. Only a matcher reads
//! stand-ins: in a prompt, in free text and in what a client is sent, the
//! character is text like any other. Under a grammar that writes them, its
//! token is masked out and refused when sampled, a name with one in it is
//! refused ([`literal`]), and the grammar's own text must exclude it. A
//! grammar the client wrote (a schema's `pattern` may allow any character)
//! takes no stand-ins: [`StandIns::barring`] keeps the markers out of it.
//!
//! The invoke driver's `marked` solves the same for MiniCPM5 otherwise: it
//! holds each tag by its id and has a grammar only for the text between two.

/// The characters that stand in for special tokens: each is its own token
/// in byte-level and byte-fallback vocabularies, and no longer one holds it.
pub const CHARS: [char; 4] = ['\u{e}', '\u{f}', '\u{10}', '\u{11}'];

/// Which token stands in for which.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StandIns {
    /// The special token and the character's.
    pairs: Vec<(u32, u32)>,
    /// Tokens never allowed.
    barred: Vec<u32>,
}

/// `text` as a grammar's literal, refused where it holds one of [`CHARS`]:
/// the grammar would ask for a special token there.
pub fn literal(text: &str) -> Result<String, String> {
    match text.chars().find(|c| CHARS.contains(c)) {
        Some(c) => Err(format!("{text:?} holds the control character {c:?}")),
        None => Ok(crate::trigger::ebnf_literal(text)),
    }
}

impl StandIns {
    /// `pairs` of a special token and the token that stands in for it.
    #[must_use]
    pub fn new(pairs: Vec<(u32, u32)>) -> Self {
        Self {
            pairs,
            barred: Vec::new(),
        }
    }

    /// For a grammar that writes no stand-ins: `tokens`, which its text
    /// could spell where they are not marked special, are never allowed.
    #[must_use]
    pub fn barring(tokens: Vec<u32>) -> Self {
        Self {
            pairs: Vec::new(),
            barred: tokens,
        }
    }

    /// [`CHARS`], in order, for the `special` tokens of the loaded model,
    /// refused where a character has no token or begins several. (That none
    /// holds it further in, a driver's test checks on its releases' files.)
    pub fn of_model(special: &[u32]) -> Result<Self, String> {
        assert!(special.len() <= CHARS.len(), "more tokens than stand-ins");
        let pairs =
            special.iter().zip(CHARS).map(|(&id, c)| {
                match crate::model::tokens_with_prefix(c.to_string().as_bytes())[..] {
                    [stand] => Ok((id, stand)),
                    ref several => Err(format!(
                        "this tokenizer begins {} tokens with {c:?}, and a stand-in needs one",
                        several.len()
                    )),
                }
            });
        Ok(Self::new(pairs.collect::<Result<_, _>>()?))
    }

    /// The matcher's packed `mask` as the model's: each special token
    /// allowed where its stand-in was, and only there.
    #[must_use]
    pub fn mask(&self, mut mask: Vec<u32>) -> Vec<u32> {
        for &(special, stand) in &self.pairs {
            let allowed = bit(&mask, stand);
            set(&mut mask, stand, false);
            set(&mut mask, special, allowed);
        }
        for &token in &self.barred {
            set(&mut mask, token, false);
        }
        mask
    }

    /// What the matcher is fed for the sampled `token`: the stand-in of a
    /// special one, and any other as it is. `None` for a stand-in itself
    /// and a barred token, which no mask allowed.
    #[must_use]
    pub fn token(&self, token: u32) -> Option<u32> {
        let stands = self.pairs.iter().any(|&(_, stand)| stand == token);
        if stands || self.barred.contains(&token) {
            return None;
        }
        let stand = self.pairs.iter().find(|&&(special, _)| special == token);
        Some(stand.map_or(token, |&(_, stand)| stand))
    }
}

fn bit(mask: &[u32], id: u32) -> bool {
    mask.get(id as usize / 32)
        .is_some_and(|word| (word >> (id % 32)) & 1 == 1)
}

fn set(mask: &mut [u32], id: u32, on: bool) {
    if let Some(word) = mask.get_mut(id as usize / 32) {
        *word = (*word & !(1 << (id % 32))) | (u32::from(on) << (id % 32));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_special_token_is_allowed_where_its_stand_in_was() {
        let stand_ins = StandIns::new(vec![(40, 3), (41, 4)]);
        assert_eq!(
            stand_ins.mask(vec![1 << 3 | 1 << 5, 1 << 9]),
            [1 << 5, 1 << 8]
        );
    }

    #[test]
    fn a_token_the_text_would_spell_is_allowed_by_its_stand_in_alone() {
        // 40 and 41 are not marked special: a free stretch allowed them.
        let stand_ins = StandIns::new(vec![(40, 3), (41, 4)]);
        assert_eq!(stand_ins.mask(vec![1 << 5, 1 << 8 | 1 << 9]), [1 << 5, 0]);
    }

    #[test]
    fn the_matcher_is_fed_the_stand_in() {
        let stand_ins = StandIns::new(vec![(40, 3)]);
        assert_eq!(stand_ins.token(40), Some(3));
        assert_eq!(stand_ins.token(7), Some(7));
        assert_eq!(stand_ins.token(3), None);
        assert_eq!(StandIns::default().token(3), Some(3));
    }

    #[test]
    fn a_barred_token_is_never_allowed_and_nothing_stands_for_it() {
        let barring = StandIns::barring(vec![40]);
        assert_eq!(barring.mask(vec![1 << 3, 1 << 8 | 1]), [1 << 3, 1]);
        assert_eq!(barring.token(40), None);
        assert_eq!(barring.token(3), Some(3));
    }

    #[test]
    fn a_literal_with_a_stand_in_is_refused() {
        assert_eq!(literal("get x"), Ok("\"get x\"".into()));
        for c in CHARS {
            assert!(literal(&format!("a{c}b")).is_err());
        }
    }
}
