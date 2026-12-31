//! English text as it is said, in the phonemes misaki writes: its lists say
//! the words, by its rules of what an ending and a neighbour change; the part
//! a word plays is told by the words beside it (`tags`); a word no list holds
//! is read by a small network (`net`). `[Kokoro](/kˈOkəɹO/)` is said as it
//! says.

mod lexicon;
mod net;
mod number;
mod split;
mod tags;
mod written;

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;

use lexicon::{After, Lexicon, PAUSES, stress, stressed, weight};

/// The words and the network of one accent, packed by
/// `scripts/pack-english.py`.
pub struct Reader<'d> {
    lexicon: Lexicon<'d>,
    letters: &'d str,
    phonemes: &'d str,
    weights: &'d [u8],
    net: OnceCell<Option<net::Net>>,
    /// What the network read already.
    known: RefCell<HashMap<String, String>>,
}

/// The most parts of a word looked for as one.
const LONGEST: usize = 16;

struct Token {
    text: String,
    tag: &'static str,
    spaced: bool,
    said: Option<String>,
    /// Whether nothing is written against it before.
    leads: bool,
    /// Whether it is said apart from the one before it.
    apart: bool,
    currency: Option<String>,
}

fn quiet(text: &str) -> bool {
    text.chars().all(|c| "',-._‘’/".contains(c))
}

/// `text` in what is written plainly and each `[word](/phonemes/)` of it; any
/// other link is its word.
fn marked(text: &str) -> Vec<(String, Option<&str>)> {
    let mut out = vec![(String::new(), None)];
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let link = rest[open + 1..].split_once("](").and_then(|(word, after)| {
            let (to, after) = after.split_once(')')?;
            (!word.is_empty() && !word.contains(']')).then_some((word, to, after))
        });
        let Some((word, to, after)) = link else {
            out.last_mut().expect("a part").0 += &rest[..=open];
            rest = &rest[open + 1..];
            continue;
        };
        out.last_mut().expect("a part").0 += &rest[..open];
        match to.strip_prefix('/').and_then(|to| to.strip_suffix('/')) {
            Some(said) => out.extend([(word.to_string(), Some(said)), (String::new(), None)]),
            None => out.last_mut().expect("a part").0 += word,
        }
        rest = after;
    }
    out.last_mut().expect("a part").0 += rest;
    out
}

impl<'d> Reader<'d> {
    /// The reader `packed` holds, of the `british` accent or the American.
    #[must_use]
    pub fn of(packed: &'d [u8], british: bool) -> Option<Reader<'d>> {
        let mut rest = packed;
        let mut take = |n: usize| {
            let (part, after) = rest.split_at_checked(n)?;
            rest = after;
            Some(part)
        };
        let counts = take(20)?.as_chunks().0.iter();
        let counts: Vec<usize> = counts.map(|&b| u32::from_le_bytes(b) as usize).collect();
        let text = |bytes| std::str::from_utf8(bytes).ok();
        let alphabet = text(take(counts[0])?)?;
        let blocks = take(counts[1].div_ceil(16) * 4)?;
        let words = take(counts[2])?;
        Some(Reader {
            lexicon: Lexicon::of(british, alphabet, blocks, words),
            letters: text(take(counts[3])?)?,
            phonemes: text(take(counts[4])?)?,
            weights: rest,
            net: OnceCell::new(),
            known: RefCell::default(),
        })
    }

    /// A word no list holds, read by its letters; nothing where it has none.
    fn guessed(&self, word: &str) -> String {
        let word = word.replace('’', "'");
        if let Some(owner) = word.strip_suffix("'s").filter(|owner| !owner.is_empty()) {
            return self.lexicon.with_s(&self.guessed(owner));
        }
        let letters = |c: &char| c.is_ascii_alphabetic() || matches!(c, '\'' | '-');
        let word: String = word.chars().filter(letters).collect();
        if !word.contains(|c: char| c.is_ascii_alphabetic()) {
            return String::new();
        }
        let of = || net::Net::of(self.letters, self.phonemes, self.weights);
        let net = self.net.get_or_init(of).as_ref();
        let read = |word: &String| net.map_or(String::new(), |net| net.read(word));
        let mut known = self.known.borrow_mut();
        known.entry(word).or_insert_with_key(read).clone()
    }

    /// `text` as it is said, a word or a mark at a time, and whether a space
    /// follows each.
    #[must_use]
    pub fn read(&self, text: &str) -> Vec<(String, bool)> {
        let mut words = grouped(tokens(text, self.lexicon.british));
        let mut after = After::default();
        for word in words.iter_mut().rev() {
            after = self.word(word, after);
        }
        (words.into_iter())
            .map(|word| {
                let spaced = word.last().is_some_and(|token| token.spaced);
                (whole(&word).replace('ɾ', "T").replace('ʔ', "t"), spaced)
            })
            .collect()
    }

    fn say(&self, tokens: &[Token], after: After) -> Option<String> {
        let text: String = tokens.iter().map(|token| token.text.as_str()).collect();
        let text = written::plain(&text).replace(['‘', '’'], "'");
        let count = |token: &&Token| {
            let cased = |c: char| 1 + usize::from(!c.is_lowercase());
            token.text.chars().map(cased).sum::<usize>()
        };
        // (the first of those as long)
        let widest = tokens.iter().rev().max_by_key(count)?;
        let currency = tokens.iter().find_map(|token| token.currency.as_deref());
        let leads = tokens[0].leads;
        self.lexicon.say(&text, widest.tag, after, leads, currency)
    }

    /// Says the parts of one word, the longest ends of it that are held first,
    /// and answers what the word before it is followed by.
    fn word(&self, word: &mut [Token], mut after: After) -> After {
        if let [one] = word {
            let said = one
                .said
                .take()
                .or_else(|| self.say(std::slice::from_ref(one), after));
            let said = said.unwrap_or_else(|| self.guessed(&written::plain(&one.text)));
            after = after.before(&said, &one.text);
            one.said = Some(said);
            return after;
        }
        let from = |right: usize| right.saturating_sub(LONGEST);
        let (mut left, mut right) = (from(word.len()), word.len());
        while left < right {
            let open = word[left..right].iter().all(|token| token.said.is_none());
            let said = open.then(|| self.say(&word[left..right], after)).flatten();
            if let Some(said) = said {
                let text: String = word[left..right].iter().map(|t| t.text.as_str()).collect();
                after = after.before(&said, &text);
                word[left].said = Some(said);
                word[left + 1..right]
                    .iter_mut()
                    .for_each(|t| t.said = Some(String::new()));
                (left, right) = (from(left), left);
            } else if left + 1 < right {
                left += 1;
            } else {
                right -= 1;
                left = from(right);
                let ends = right + 1 == word.len();
                let token = &mut word[right];
                if token.said.is_none() {
                    let last = ends && PAUSES.contains(token.text.as_str());
                    let said = match () {
                        () if quiet(&token.text) => String::new(),
                        () if last => token.text.clone(),
                        () => self.guessed(&written::plain(&token.text)),
                    };
                    after = after.before(&said, &token.text);
                    token.said = Some(said);
                }
            }
        }
        balanced(word);
        after
    }
}

/// The words of `text`, tagged, those said already with what they are said as.
fn tokens(text: &str, british: bool) -> Vec<Token> {
    let parts: Vec<_> = (marked(text).into_iter())
        .map(|(text, said)| match said {
            Some(_) => (text, said),
            None => {
                let ends = |at: Option<char>| at.is_some_and(char::is_whitespace);
                let (first, last) = (ends(text.chars().next()), ends(text.chars().last()));
                let space = |is| if is { " " } else { "" };
                (
                    format!(
                        "{}{}{}",
                        space(first),
                        written::out(&text, british),
                        space(last)
                    ),
                    None,
                )
            }
        })
        .collect();
    let mut words: Vec<(split::Word, Option<&str>)> = Vec::new();
    for (text, said) in &parts {
        if text.starts_with(' ')
            && let Some((last, _)) = words.last_mut()
        {
            last.spaced = true;
        }
        match said {
            Some(said) => words.push((
                split::Word {
                    text,
                    spaced: false,
                },
                Some(said),
            )),
            None => {
                words.extend(split::words(text).into_iter().map(|word| (word, None)));
                if !text.ends_with(' ')
                    && let Some((last, _)) = words.last_mut()
                {
                    last.spaced = false;
                }
            }
        }
    }
    let texts: Vec<&str> = words.iter().map(|(word, _)| word.text).collect();
    let mut against = vec![false];
    against.extend(words.iter().map(|(word, _)| !word.spaced));
    let tags = tags::of_words(&texts, &against);
    (words.iter().zip(tags).enumerate())
        .map(|(at, ((word, said), tag))| Token {
            text: word.text.to_string(),
            // (a hyphen within a word is no pause)
            tag: if word.text == "-" && !word.spaced && against[at] {
                "HYPH"
            } else {
                tag
            },
            spaced: word.spaced,
            said: said.map(str::to_string),
            leads: true,
            apart: false,
            currency: None,
        })
        .collect()
}

/// `tokens` in their parts, those written against one another as one word; the
/// marks said as they are, and a sign of money put to the number after it.
fn grouped(tokens: Vec<Token>) -> Vec<Vec<Token>> {
    let mut words: Vec<Vec<Token>> = Vec::new();
    let mut open = false;
    let mut currency: Option<String> = None;
    let numbers: Vec<bool> = tokens.iter().map(|token| token.tag == "CD").collect();
    for (i, token) in tokens.into_iter().enumerate() {
        if token.said.is_some() {
            words.push(vec![token]);
            open = false;
            continue;
        }
        let parts = split::parts(&token.text);
        let count = parts.len();
        let ends = |part: Option<&String>, last: bool| {
            let mut chars = part.map(|part| part.chars()).into_iter().flatten();
            let end = if last {
                chars.next_back()
            } else {
                chars.next()
            };
            end.is_some_and(char::is_alphabetic)
        };
        for (at, text) in parts.iter().enumerate() {
            let between = at > 0 && at + 1 < count;
            let to = text == "2"
                && between
                && ends(parts.get(at - 1), true)
                && ends(parts.get(at + 1), false);
            let mut part = Token {
                text: if to { "to".into() } else { text.clone() },
                tag: token.tag,
                spaced: at + 1 == count && token.spaced,
                said: None,
                leads: true,
                apart: false,
                currency: None,
            };
            let letters = |c: char| c.is_ascii_alphabetic();
            let punctuation = matches!(
                part.tag,
                "." | "," | "-LRB-" | "-RRB-" | "``" | "''" | ":" | "$" | "#"
            );
            if part.tag == "$" && number::money(text).is_some() {
                currency = Some(text.clone());
                part.said = Some(String::new());
            } else if punctuation && !text.chars().all(letters) {
                part.said = Some(match part.tag {
                    "-LRB-" => "(".into(),
                    "-RRB-" => ")".into(),
                    "``" => "“".into(),
                    "''" => "”".into(),
                    ":" if matches!(text.as_str(), "-" | "–" | "--") => "—".into(),
                    _ => text.chars().filter(|&c| PAUSES.contains(c)).collect(),
                });
            } else if currency.is_some() {
                if part.tag != "CD" {
                    currency = None;
                } else if at + 1 == count && !numbers.get(i + 1).copied().unwrap_or(false) {
                    part.currency.clone_from(&currency);
                }
            }
            let spaced = part.spaced;
            if part.said.is_some() {
                words.push(vec![part]);
                open = false;
            } else if open {
                part.leads = false;
                words.last_mut().expect("an open word").push(part);
                open = !spaced;
            } else {
                words.push(vec![part]);
                open = !spaced;
            }
        }
        if count == 0
            && token.spaced
            && let Some(last) = words.last_mut().and_then(|word| word.last_mut())
        {
            last.spaced = true;
            open = false;
        }
    }
    words
}

/// Sets the parts of `word` that are of other kinds apart, or lowers the
/// stress of the lighter half of them.
fn balanced(word: &mut [Token]) {
    let text: String = word.iter().map(|token| token.text.as_str()).collect();
    let kind = |c: char| match c {
        c if c.is_alphabetic() => 0,
        c if c.is_ascii_digit() => 1,
        _ => 2,
    };
    let mut kinds = text.chars().filter(|&c| !quiet(&c.to_string())).map(kind);
    let first = kinds.next();
    let numbers = first == Some(1) && text.contains('-');
    if text.contains('/') || numbers || kinds.any(|kind| Some(kind) != first) {
        word.iter_mut().skip(1).for_each(|token| token.apart = true);
        return;
    }
    let said = |token: &Token| token.said.clone().unwrap_or_default();
    let mut heard: Vec<(bool, usize, usize)> = (word.iter().enumerate())
        .filter(|(_, token)| !said(token).is_empty())
        .map(|(at, token)| (stressed(&said(token)), weight(&said(token)), at))
        .collect();
    let lowered: Vec<usize> = match heard.as_slice() {
        [(.., first), (.., second)] if word[*first].text.chars().count() == 1 => vec![*second],
        all if all.len() < 2
            || all.iter().filter(|(on, ..)| *on).count() <= all.len().div_ceil(2) =>
        {
            return;
        }
        _ => {
            heard.sort_unstable();
            heard[..heard.len() / 2]
                .iter()
                .map(|&(.., at)| at)
                .collect()
        }
    };
    for at in lowered {
        let said = said(&word[at]);
        word[at].said = Some(stress(said, Some(-0.5)));
    }
}

fn whole(word: &[Token]) -> String {
    let mut out = String::new();
    for token in word {
        let said = token.said.as_deref().unwrap_or_default();
        if token.apart && !out.is_empty() && !said.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
        out += said;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(text: &str) -> String {
        let packed = include_bytes!("../../tts/share/english-us.bin");
        let words = Reader::of(packed, false).expect("it unpacks").read(text);
        let words = words
            .into_iter()
            .map(|(said, spaced)| said + if spaced { " " } else { "" });
        words.collect::<String>().trim().into()
    }

    /// As misaki says each, but for the time, the measure, the date and the
    /// Cyrillic, which it reads no word of.
    #[test]
    fn a_text_is_said_as_its_words_stand() {
        for (text, want) in [
            (
                "He wound the bandage around the wound.",
                "hˌi wˈWnd ðə bˈændɪʤ əɹˈWnd ðə wˈund.",
            ),
            ("an apple, the apple", "ɐn ˈæpᵊl, ði ˈæpᵊl"),
            (
                "It cost $12.50 in 1984.",
                "ˌɪt kˈɔst twˈɛlv dˈɑləɹz ænd fˈɪfti sˈɛnts ɪn nˌIntˈin ˈATi fˈɔɹ.",
            ),
            ("GPT-4o", "ʤˌipˌitˈi fˈɔɹ ˈO"),
            ("Lestrade", "lˈɛstɹˌAd"),
            ("[Kokoro](/kˈOkəɹO/) speaks", "kˈOkəɹO spˈiks"),
            (
                "at 4:30, 3.5kg",
                "æt fˈɔɹ θˈɜɹTi, θɹˈi pYnt fˈIv kˈɪləɡɹˌæmz",
            ),
            (
                "12/29/2026",
                "disˈɛmbəɹ twˈɛnti nˈInθ, twˈɛnti twˈɛnti sˈɪks",
            ),
            ("Привет, John 🎉", "pɹˈɪvət, ʤˈɑn"),
            ("H₂O", "ˈAʧ tˈu ˈO"),
        ] {
            assert_eq!(said(text), want, "{text}");
        }
    }
}
