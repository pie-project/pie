//! A word as misaki's lists say it: by the word itself, by its role where it
//! is said by that, or by the stem an ending is put to.

use crate::number;
use std::borrow::Cow;

const PARTS: [&str; 9] = [
    "NOUN", "VERB", "ADJ", "ADV", "None", "VBD", "VBN", "VBP", "DT",
];
const FIRST: char = 'ˈ';
const SECOND: char = 'ˌ';
const LONG: &str = "AIOQWYʤʧ";
const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";
const CONSONANTS: &str = "bdfhjklmnpstvwzðŋɡɹɾʃʒʤʧθ";
/// What a `t` between it and a vowel is tapped after.
const TAPPED: &str = "AIOWYiuæɑəɛɪɹʊʌ";
/// The marks a pause is made of.
pub const PAUSES: &str = ";:,.!?—…";

pub fn vowel(c: char) -> bool {
    VOWELS.contains(c)
}

/// How much a word's stress weighs beside another's.
pub fn weight(said: &str) -> usize {
    said.chars()
        .map(|c| 1 + usize::from(LONG.contains(c)))
        .sum()
}

pub fn stressed(said: &str) -> bool {
    said.contains(FIRST)
}

/// What follows a word: whether it begins with a vowel, none where a pause is
/// there or nothing; and whether it is `to`.
#[derive(Clone, Copy, Default)]
pub struct After {
    pub vowel: Option<bool>,
    pub to: bool,
}

impl After {
    /// What stands before `said` is followed by, itself followed by this.
    pub fn before(self, said: &str, word: &str) -> After {
        let heard = said.chars().find_map(|c| match c {
            c if PAUSES.contains(c) => Some(None),
            c if vowel(c) => Some(Some(true)),
            c if CONSONANTS.contains(c) => Some(Some(false)),
            _ => None,
        });
        After {
            vowel: heard.unwrap_or(self.vowel),
            to: matches!(word, "to" | "To" | "TO"),
        }
    }
}

/// `said` with its stress raised or lowered: below -1 none, to the second at
/// -1, one given it where it has none from 0 on, the first above 1.
pub fn stress(said: String, by: Option<f32>) -> String {
    let Some(by) = by else { return said };
    let has = |mark: char| said.contains(mark);
    let bare = !has(FIRST) && !has(SECOND);
    let mark = |mark: char| match said.find(vowel) {
        Some(at) => format!("{}{mark}{}", &said[..at], &said[at..]),
        None => said.clone(),
    };
    if by < -1.0 {
        said.replace([FIRST, SECOND], "")
    } else if by == -1.0 || (by <= 0.0 && has(FIRST)) {
        said.replace(SECOND, "").replace(FIRST, "ˌ")
    } else if (0.0..=1.0).contains(&by) && bare {
        mark(SECOND)
    } else if by >= 1.0 && !has(FIRST) && has(SECOND) {
        said.replace(SECOND, "ˈ")
    } else if by > 1.0 && bare {
        mark(FIRST)
    } else {
        said
    }
}

pub struct Lexicon<'d> {
    pub british: bool,
    alphabet: Vec<char>,
    blocks: &'d [[u8; 4]],
    text: &'d [u8],
}

/// What a list says of a word: whether its gold one does, and the readings.
struct Held<'d> {
    gold: bool,
    said: &'d [u8],
}

fn lower(word: &str) -> bool {
    !word.chars().any(char::is_uppercase)
}

fn upper(word: &str) -> bool {
    !word.chars().any(char::is_lowercase)
}

fn capital(word: &str) -> String {
    let mut chars = word.chars();
    let first = chars.next().into_iter().flat_map(char::to_uppercase);
    first.chain(chars.flat_map(char::to_lowercase)).collect()
}

fn letters(word: &str) -> bool {
    !word.is_empty() && word.chars().all(|c| c.is_ascii_alphabetic() || c == '\'')
}

/// The kind of part a tag is one of.
fn part(tag: &str) -> &str {
    match tag.as_bytes() {
        [b'V', b'B', ..] => "VERB",
        [b'N', b'N', ..] => "NOUN",
        [b'R', b'B', ..] => "ADV",
        [b'J', b'J', ..] => "ADJ",
        _ => tag,
    }
}

impl<'d> Lexicon<'d> {
    pub fn of(british: bool, alphabet: &str, blocks: &'d [u8], text: &'d [u8]) -> Lexicon<'d> {
        Lexicon {
            british,
            alphabet: alphabet.chars().collect(),
            blocks: blocks.as_chunks().0,
            text,
        }
    }

    fn block(&self, at: usize) -> &'d [u8] {
        &self.text[u32::from_le_bytes(self.blocks[at]) as usize..]
    }

    fn exactly(&self, word: &str) -> Option<Held<'d>> {
        let word = word.as_bytes();
        let first = |at: usize| {
            let block = self.block(at);
            &block[2..2 + usize::from(block[1])]
        };
        let (mut low, mut high) = (0, self.blocks.len());
        while low < high {
            let middle = low.midpoint(high);
            match first(middle) <= word {
                true => low = middle + 1,
                false => high = middle,
            }
        }
        let mut rest = self.block(low.checked_sub(1)?);
        let mut held = Vec::new();
        for _ in 0..16 {
            let [shared, own, after @ ..] = rest else {
                break;
            };
            let (own, after) = after.split_at(usize::from(*own));
            held.truncate(usize::from(*shared));
            held.extend_from_slice(own);
            let (count, after) = after.split_first()?;
            let (said, after) = after.split_at(usize::from(count & 127));
            if held == word {
                let gold = count >> 7 == 1;
                return Some(Held { gold, said });
            }
            rest = after;
        }
        None
    }

    /// What the lists say of `word`, or of it begun with the other case of
    /// letter: the gold list first.
    fn held(&self, word: &str) -> Option<Held<'d>> {
        let turned = match word.len() < 2 {
            true => None,
            false if lower(word) => Some(capital(word)),
            false => Some(word.to_lowercase()).filter(|low| capital(low) == word),
        };
        let itself = self.exactly(word);
        if itself.as_ref().is_some_and(|held| held.gold) {
            return itself;
        }
        let turned = turned.filter(|turned| turned != word);
        let turned = turned.and_then(|turned| self.exactly(&turned));
        match turned {
            Some(turned) if turned.gold || itself.is_none() => Some(turned),
            _ => itself,
        }
    }

    fn gold(&self, word: &str) -> Option<Held<'d>> {
        self.held(word).filter(|held| held.gold)
    }

    /// The reading of `held` for `tag`, or for a pause where `paused`; none
    /// where it is spelled.
    fn reading(&self, held: &Held, tag: &str, paused: bool) -> Option<String> {
        let mut parts = held.said.split_inclusive(|&b| b >= 128);
        let mut readings: Vec<(&str, &[u8])> = Vec::new();
        let mut name = "";
        for piece in parts.by_ref() {
            match piece.split_last() {
                Some((&mark, said)) if mark >= 128 => {
                    readings.push((name, said));
                    name = PARTS[usize::from(mark - 128)];
                }
                _ => {
                    readings.push((name, piece));
                    name = "";
                }
            }
        }
        if !name.is_empty() {
            readings.push((name, &[]));
        }
        let find = |name: &str| readings.iter().find(|(n, _)| *n == name);
        let said = (find("None").filter(|_| paused))
            .or_else(|| find(tag).filter(|_| !tag.is_empty()))
            .or_else(|| find(part(tag)))
            .or_else(|| find(""))?
            .1;
        (!said.is_empty()).then(|| {
            said.iter()
                .map(|&b| self.alphabet[usize::from(b)])
                .collect()
        })
    }

    /// The letters of `word`, the last stressed.
    fn spelled(&self, word: &str) -> Option<String> {
        let mut said = String::new();
        for c in word.chars().filter(|c| c.is_alphabetic()) {
            let letter = self.gold(&c.to_uppercase().to_string())?;
            said += &self.reading(&letter, "", false)?;
        }
        let said = stress(said, Some(0.0));
        Some(match said.rsplit_once(SECOND) {
            Some((before, last)) => format!("{before}{FIRST}{last}"),
            None => said,
        })
    }

    fn known(&self, word: &str) -> bool {
        if self.held(word).is_some() || symbol(word).is_some() {
            return true;
        }
        if !word.bytes().all(|b| b.is_ascii_alphabetic()) || word.is_empty() {
            return false;
        }
        word.len() == 1
            || (upper(word) && self.gold(&word.to_lowercase()).is_some())
            || upper(&word[1..])
    }

    pub fn lookup(
        &self,
        word: &str,
        tag: &str,
        by: Option<f32>,
        after: Option<After>,
    ) -> Option<String> {
        let mut word = Cow::from(word);
        let mut name = false;
        if upper(&word) && self.gold(&word).is_none() {
            word = word.to_lowercase().into();
            name = tag == "NNP";
        }
        let held = self.held(&word).filter(|held| held.gold || !name);
        let paused = after.is_some_and(|after| after.vowel.is_none());
        let said = held.and_then(|held| self.reading(&held, tag, paused));
        match said {
            Some(said) if !name || stressed(&said) => Some(stress(said, by)),
            said => self
                .spelled(&word)
                .or_else(|| said.map(|said| stress(said, by))),
        }
    }

    pub fn with_s(&self, stem: &str) -> String {
        let end = match stem.chars().last() {
            Some(c) if "ptkfθ".contains(c) => "s",
            Some(c) if "szʃʒʧʤ".contains(c) => ["ᵻz", "ɪz"][usize::from(self.british)],
            _ => "z",
        };
        format!("{stem}{end}")
    }

    fn with_ed(&self, stem: &str) -> String {
        let mut last = stem.chars().rev();
        let end = match (last.next(), last.next()) {
            (Some(c), _) if "pkfθʃsʧ".contains(c) => "t",
            (Some('d'), _) => ["ᵻd", "ɪd"][usize::from(self.british)],
            (Some('t'), Some(c)) if !self.british && TAPPED.contains(c) => {
                return format!("{}ɾᵻd", &stem[..stem.len() - 1]);
            }
            (Some('t'), c) => ["ᵻd", "ɪd"][usize::from(self.british || c.is_none())],
            _ => "d",
        };
        format!("{stem}{end}")
    }

    fn with_ing(&self, stem: &str) -> Option<String> {
        let mut last = stem.chars().rev();
        match (last.next()?, last.next()) {
            ('ə' | 'ː', _) if self.british => None,
            ('t', Some(c)) if !self.british && TAPPED.contains(c) => {
                Some(format!("{}ɾɪŋ", &stem[..stem.len() - 1]))
            }
            _ => Some(format!("{stem}ɪŋ")),
        }
    }

    /// `word` by the stem its ending is put to.
    fn stemmed(
        &self,
        word: &str,
        tag: &str,
        by: Option<f32>,
        after: Option<After>,
    ) -> Option<String> {
        if !word.is_ascii() {
            return None;
        }
        let n = word.len();
        let known = |stem: String| self.known(&stem).then_some(stem);
        let less = |k: usize| known(word[..n - k].to_string());
        let said = |stem: String, by| self.lookup(&stem, tag, by, after);
        if n > 2 && word.ends_with('s') {
            let stem = (!word.ends_with("ss")).then(|| less(1)).flatten();
            let es =
                word.ends_with("'s") || (n > 4 && word.ends_with("es") && !word.ends_with("ies"));
            let stem = stem.or_else(|| es.then(|| less(2)).flatten());
            let y = || known(format!("{}y", &word[..n - 3]));
            let stem = stem.or_else(|| (n > 4 && word.ends_with("ies")).then(y).flatten());
            if let Some(said) = stem.and_then(|stem| said(stem, by)) {
                return Some(self.with_s(&said));
            }
        }
        if n > 3 && word.ends_with('d') {
            let stem = (!word.ends_with("dd")).then(|| less(1)).flatten();
            let ed = n > 4 && word.ends_with("ed") && !word.ends_with("eed");
            let stem = stem.or_else(|| ed.then(|| less(2)).flatten());
            if let Some(said) = stem.and_then(|stem| said(stem, by)) {
                return Some(self.with_ed(&said));
            }
        }
        if n > 4 && word.ends_with("ing") {
            let twice = |end: &[u8]| end[0] == end[1] && b"bcdgklmnprstvxz".contains(&end[0]);
            let doubled = n > 5 && (twice(&word.as_bytes()[n - 5..]) || word.ends_with("cking"));
            let stem = (n > 5).then(|| less(3)).flatten();
            let stem = stem.or_else(|| known(format!("{}e", &word[..n - 3])));
            let stem = stem.or_else(|| doubled.then(|| less(4)).flatten());
            return self.with_ing(&said(stem?, by.or(Some(0.5)))?);
        }
        None
    }

    /// The words said otherwise by what stands beside them.
    fn special(&self, word: &str, tag: &str, by: Option<f32>, after: After) -> Option<String> {
        let gold = |word: &str, tag: &str| self.reading(&self.gold(word)?, tag, false);
        let dotted = word.trim_matches('.').contains('.')
            && word.chars().all(|c| c.is_alphabetic() || c == '.')
            && word.split('.').all(|part| part.chars().count() < 3);
        let own = |said: &str| Some(said.to_string());
        if let Some(name) = symbol(word) {
            return self.lookup(name, "", None, Some(after));
        }
        if dotted {
            return self.spelled(word);
        }
        match word {
            "a" | "A" => own(if tag == "DT" { "ɐ" } else { "ˈA" }),
            "am" | "Am" | "AM" if tag.starts_with("NN") => self.spelled(word),
            "am" if after.vowel.is_some() && by.is_none_or(|by| by <= 0.0) => own("ɐm"),
            "am" | "Am" | "AM" => gold("am", ""),
            "AN" if tag.starts_with("NN") => self.spelled(word),
            "an" | "An" | "AN" => own("ɐn"),
            "I" if tag == "PRP" => own("ˌI"),
            "by" | "By" | "BY" if part(tag) == "ADV" => own("bˈI"),
            "to" | "To" | "TO" if word != "TO" || matches!(tag, "TO" | "IN") => match after.vowel {
                None => gold("to", ""),
                Some(true) => own("tʊ"),
                Some(false) => own("tə"),
            },
            "in" | "In" | "IN" if word != "IN" || tag != "NNP" => {
                own(match after.vowel.is_none() || tag != "IN" {
                    true => "ˈɪn",
                    false => "ɪn",
                })
            }
            "the" | "The" | "THE" if word != "THE" || tag == "DT" => {
                own(if after.vowel == Some(true) {
                    "ði"
                } else {
                    "ðə"
                })
            }
            "vs" | "vs." | "Vs" | "Vs." | "VS" | "VS." if tag == "IN" => {
                self.lookup("versus", "", None, Some(after))
            }
            "used" | "Used" | "USED" => gold(
                "used",
                if after.to && matches!(tag, "VBD" | "JJ") {
                    "VBD"
                } else {
                    ""
                },
            ),
            _ => None,
        }
    }

    fn word(&self, word: &str, tag: &str, by: Option<f32>, after: After) -> Option<String> {
        if let Some(said) = self.special(word, tag, by, after) {
            return Some(said);
        }
        let low = word.to_lowercase();
        let after = Some(after);
        let count = word.chars().count();
        let cased = count > 1
            && letters(word)
            && word != low
            && (tag != "NNP" || count > 7)
            && self.held(word).is_none()
            && (upper(word) || lower(&word[1..]))
            && (self.held(&low).is_some() || self.stemmed(&low, tag, by, after).is_some());
        let word = if cased { &low } else { word };
        if self.known(word) {
            return self.lookup(word, tag, by, after);
        }
        if let Some(stem) = word.strip_suffix('\'') {
            let stem = match stem.strip_suffix('s') {
                Some(one) if self.known(&format!("{one}'s")) => Some(format!("{one}'s")),
                _ => self.known(stem).then(|| stem.to_string()),
            };
            if let Some(stem) = stem {
                return self.lookup(&stem, tag, by, after);
            }
        }
        self.stemmed(word, tag, by, after)
    }

    /// `word` (its quotes straight) as the lists or its digits say it, none
    /// where neither does. `leads` where nothing is written against it before.
    pub fn say(
        &self,
        word: &str,
        tag: &str,
        after: After,
        leads: bool,
        currency: Option<&str>,
    ) -> Option<String> {
        let by = match () {
            () if lower(word) => None,
            () if upper(word) => Some(2.0),
            () => Some(0.5),
        };
        if let Some(said) = self.word(word, tag, by, after) {
            return Some(match currency {
                Some(sign) => format!("{said} {}", self.units(number::money(sign)?.0)?),
                None => said,
            });
        }
        self.number(word, leads, currency)
    }

    fn units(&self, unit: &str) -> Option<String> {
        if unit == "yen" {
            return self.lookup(unit, "", None, None);
        }
        self.stemmed(&format!("{unit}s"), "", None, None)
            .or_else(|| self.lookup(unit, "", None, None))
    }

    fn number(&self, word: &str, leads: bool, currency: Option<&str>) -> Option<String> {
        let digits = word.trim_end_matches(|c: char| c.is_ascii_lowercase() || c == '\'');
        let ending = &word[digits.len()..];
        let form = digits.strip_prefix('-').filter(|_| leads);
        let bare = form.unwrap_or(digits);
        let numeric = bare.bytes().any(|b| b.is_ascii_digit())
            && bare
                .bytes()
                .all(|b| b.is_ascii_digit() || b",.".contains(&b));
        if !numeric || !["", "ing", "'d", "ed", "'s", "s", "st", "nd", "rd", "th"].contains(&ending)
        {
            return None;
        }
        let words = number::said(bare, ending, leads, currency);
        let mut out: Vec<String> = Vec::new();
        if form.is_some() {
            out.push(self.lookup("minus", "", None, None)?);
        }
        for word in &words {
            let by = (word == "point" || word == "O").then_some(-2.0);
            out.push(match word.ends_with('s') && currency.is_some() {
                true => self.units(&word[..word.len() - 1])?,
                false => self.lookup(word, "", by, None)?,
            });
        }
        let said = out.join(" ");
        Some(match ending {
            "s" | "'s" => self.with_s(&said),
            "ed" | "'d" => self.with_ed(&said),
            "ing" => self.with_ing(&said)?,
            _ => said,
        })
    }
}

fn symbol(word: &str) -> Option<&'static str> {
    Some(match word {
        "%" => "percent",
        "&" => "and",
        "+" => "plus",
        "@" => "at",
        _ => return None,
    })
}
