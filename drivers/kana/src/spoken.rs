//! Japanese text in the phonemes Kokoro reads, by misaki's table of kana, its
//! words' said kana the dictionary's.

use crate::{Dictionary, count, loan};
use unicode_normalization::UnicodeNormalization;

/// What each kana is said as.
#[rustfmt::skip]
const ONE: [(&str, &str); 84] = [
    ("ぁ", "a"), ("あ", "a"), ("ぃ", "i"), ("い", "i"), ("ぅ", "ɯ"), ("う", "ɯ"), ("ぇ", "e"),
    ("え", "e"), ("ぉ", "o"), ("お", "o"), ("か", "ka"), ("が", "ɡa"), ("き", "kʲi"), ("ぎ", "ɡʲi"),
    ("く", "kɯ"), ("ぐ", "ɡɯ"), ("け", "ke"), ("げ", "ɡe"), ("こ", "ko"), ("ご", "ɡo"), ("さ", "sa"),
    ("ざ", "ʣa"), ("し", "ɕi"), ("じ", "ʥi"), ("す", "sɨ"), ("ず", "zɨ"), ("せ", "se"), ("ぜ", "ʣe"),
    ("そ", "so"), ("ぞ", "ʣo"), ("た", "ta"), ("だ", "da"), ("ち", "ʨi"), ("ぢ", "ʥi"), ("つ", "ʦɨ"),
    ("づ", "zɨ"), ("て", "te"), ("で", "de"), ("と", "to"), ("ど", "do"), ("な", "na"), ("に", "ɲi"),
    ("ぬ", "nɯ"), ("ね", "ne"), ("の", "no"), ("は", "ha"), ("ば", "ba"), ("ぱ", "pa"), ("ひ", "çi"),
    ("び", "bʲi"), ("ぴ", "pʲi"), ("ふ", "ɸɯ"), ("ぶ", "bɯ"), ("ぷ", "pɯ"), ("へ", "he"),
    ("べ", "be"), ("ぺ", "pe"), ("ほ", "ho"), ("ぼ", "bo"), ("ぽ", "po"), ("ま", "ma"), ("み", "mʲi"),
    ("む", "mɯ"), ("め", "me"), ("も", "mo"), ("ゃ", "ja"), ("や", "ja"), ("ゅ", "jɯ"), ("ゆ", "jɯ"),
    ("ょ", "jo"), ("よ", "jo"), ("ら", "ɾa"), ("り", "ɾʲi"), ("る", "ɾɯ"), ("れ", "ɾe"), ("ろ", "ɾo"),
    ("ゎ", "βa"), ("わ", "βa"), ("ゐ", "i"), ("ゑ", "e"), ("を", "o"), ("ゔ", "vɯ"), ("ゕ", "ka"),
    ("ゖ", "ke"),
];

/// What two kana are said as together, the second a small one.
#[rustfmt::skip]
const TWO: [(&str, &str); 76] = [
    ("いぇ", "je"), ("うぃ", "βi"), ("うぇ", "βe"), ("うぉ", "βo"), ("きぇ", "kʲe"), ("きゃ", "kʲa"),
    ("きゅ", "kʲɨ"), ("きょ", "kʲo"), ("ぎゃ", "ɡʲa"), ("ぎゅ", "ɡʲɨ"), ("ぎょ", "ɡʲo"), ("くぁ", "kᵝa"),
    ("くぃ", "kᵝi"), ("くぇ", "kᵝe"), ("くぉ", "kᵝo"), ("ぐぁ", "ɡᵝa"), ("ぐぃ", "ɡᵝi"), ("ぐぇ", "ɡᵝe"),
    ("ぐぉ", "ɡᵝo"), ("しぇ", "ɕe"), ("しゃ", "ɕa"), ("しゅ", "ɕɨ"), ("しょ", "ɕo"), ("じぇ", "ʥe"),
    ("じゃ", "ʥa"), ("じゅ", "ʥɨ"), ("じょ", "ʥo"), ("ちぇ", "ʨe"), ("ちゃ", "ʨa"), ("ちゅ", "ʨɨ"),
    ("ちょ", "ʨo"), ("ぢゃ", "ʥa"), ("ぢゅ", "ʥɨ"), ("ぢょ", "ʥo"), ("つぁ", "ʦa"), ("つぃ", "ʦʲi"),
    ("つぇ", "ʦe"), ("つぉ", "ʦo"), ("てぃ", "tʲi"), ("てゅ", "tʲɨ"), ("でぃ", "dʲi"), ("でゅ", "dʲɨ"),
    ("とぅ", "tɯ"), ("どぅ", "dɯ"), ("にぇ", "ɲe"), ("にゃ", "ɲa"), ("にゅ", "ɲɨ"), ("にょ", "ɲo"),
    ("ひぇ", "çe"), ("ひゃ", "ça"), ("ひゅ", "çɨ"), ("ひょ", "ço"), ("びゃ", "bʲa"), ("びゅ", "bʲɨ"),
    ("びょ", "bʲo"), ("ぴゃ", "pʲa"), ("ぴゅ", "pʲɨ"), ("ぴょ", "pʲo"), ("ふぁ", "ɸa"), ("ふぃ", "ɸʲi"),
    ("ふぇ", "ɸe"), ("ふぉ", "ɸo"), ("ふゅ", "ɸʲɨ"), ("ふょ", "ɸʲo"), ("みゃ", "mʲa"), ("みゅ", "mʲɨ"),
    ("みょ", "mʲo"), ("りゃ", "ɾʲa"), ("りゅ", "ɾʲɨ"), ("りょ", "ɾʲo"), ("ゔぁ", "va"), ("ゔぃ", "vʲi"),
    ("ゔぇ", "ve"), ("ゔぉ", "vo"), ("ゔゅ", "bʲɨ"), ("ゔょ", "bʲo"),
];

/// What each mark is written as.
const MARKS: [(char, char); 26] = [
    ('。', '.'),
    ('、', ','),
    ('.', '.'),
    (',', ','),
    ('?', '?'),
    ('!', '!'),
    (':', ':'),
    (';', ';'),
    ('「', '“'),
    ('」', '”'),
    ('『', '“'),
    ('』', '”'),
    ('“', '“'),
    ('”', '”'),
    ('«', '“'),
    ('»', '”'),
    ('(', '«'),
    (')', '»'),
    ('《', '«'),
    ('》', '»'),
    ('【', '['),
    ('】', ']'),
    ('…', '…'),
    ('—', '—'),
    ('〜', '—'),
    ('~', '—'),
];

const E: &str = "えけせてねへめれげぜでべぺぇ";
const I: &str = "いきしちにひみりぎじびぴぃ";
const O: &str = "おこそとのほもよろごぞどぼぽょをぉ";
const U: &str = "うくすつぬふむゆるぐずづぶぷゅぅ";
const SMALL: &str = "ゃゅょぁぃぅぇぉ";

/// `kana`, each う that makes the お or う before it long an `ー`.
pub fn long(kana: &str) -> String {
    let mut last = ' ';
    let longer = |c| {
        let before = std::mem::replace(&mut last, c);
        let drawn = c == 'う' && (O.contains(before) || U.contains(before));
        if drawn { 'ー' } else { c }
    };
    kana.chars().map(longer).collect()
}

/// `kana` as one is heard: い after an え or い long too.
fn heard(kana: &str) -> Vec<char> {
    // (katakana as the hiragana it is)
    let kana: Vec<char> = (kana.chars())
        .map(|c| match c {
            'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
            _ => c,
        })
        .collect();
    (0..kana.len())
        .map(|i| match i.checked_sub(1).map(|i| kana[i]) {
            Some(before) if kana[i] == 'い' && E.contains(before) => 'ー',
            Some(before)
                if kana[i] == 'い' && I.contains(before) && kana.get(i + 1) != Some(&'い') =>
            {
                'ー'
            }
            _ => kana[i],
        })
        .collect()
}

fn one(kana: char) -> Option<&'static str> {
    ONE.iter()
        .find(|(k, _)| k.starts_with(kana))
        .map(|(_, sound)| *sound)
}

fn two(first: char, second: char) -> Option<&'static str> {
    TWO.iter()
        .find(|(k, _)| k.chars().eq([first, second]))
        .map(|(_, sound)| *sound)
}

/// What `kana` is said as.
fn phonemes(kana: &[char]) -> String {
    let mut out = String::new();
    for (i, &c) in kana.iter().enumerate() {
        let before = i.checked_sub(1).map(|i| kana[i]);
        let after = kana.get(i + 1).copied();
        let small = |c: char| SMALL.contains(c);
        if let Some(sound) = before.and_then(|before| two(before, c)) {
            out += sound;
        } else if after.is_some_and(|after| two(c, after).is_some()) || small(c) {
            // (said with the one after it, or the one before)
        } else if let Some(after) = after.filter(|&after| small(after)) {
            let mut sound = one(c).unwrap_or_default().chars();
            sound.next_back();
            out += sound.as_str();
            out += one(after).unwrap_or_default();
        } else {
            out += match c {
                'ー' => "ː",
                'っ' => "ʔ",
                'ん' => match after.and_then(one).and_then(|sound| sound.chars().next()) {
                    Some('m' | 'p' | 'b') => "m",
                    Some('k' | 'ɡ') => "ŋ",
                    Some('ɲ' | 'ʨ' | 'ʥ') => "ɲ",
                    Some('n' | 't' | 'd' | 'ɾ' | 'z') => "n",
                    _ => "ɴ",
                },
                _ => one(c).unwrap_or_default(),
            };
        }
    }
    out
}

/// What the word `written`, `english` in the English reader's phonemes, is said
/// as in Japanese.
#[must_use]
pub fn loaned(written: &str, english: &str) -> String {
    match loan::usual(written) {
        Some(kana) => phonemes(&heard(kana)),
        None => phonemes(&heard(&loan::kana(english))),
    }
}

/// Whether `c` stands for a name the caller says.
fn named(c: char) -> bool {
    ('\u{e000}'..='\u{f8ff}').contains(&c)
}

/// `text`, the signs beside its numbers in words: `%`, `℃`, a minus, a sum of
/// money, a time; and a number with hyphens that begins with 0 (a telephone's)
/// in its parts.
fn signed(text: &str) -> String {
    let text = text
        .replace("°C", "度")
        .replace('°', "度")
        .replace('%', "パーセント");
    let text: Vec<char> = text.chars().collect();
    let digits = |at: usize| {
        let rest = text.get(at..).unwrap_or_default();
        rest.iter().take_while(|c| c.is_ascii_digit()).count()
    };
    let is = |at: usize, c: char| text.get(at) == Some(&c);
    let (mut out, mut at) = (String::new(), 0);
    while at < text.len() {
        let c = text[at];
        let before = at.checked_sub(1).map_or(' ', |at| text[at]);
        let apart = !before.is_ascii_alphanumeric() && !named(before);
        let n = digits(at);
        if matches!(c, '-' | '−') && digits(at + 1) > 0 {
            out += if apart { "マイナス" } else { " " };
            at += 1;
        } else if let Some(money) = match c {
            '¥' => Some("円"),
            '$' => Some("ドル"),
            '€' => Some("ユーロ"),
            _ => None,
        } {
            let from = at + 1;
            let number = |c: &&char| c.is_ascii_digit() || ",.万億".contains(**c);
            let mut end = from + text[from..].iter().take_while(number).count();
            // (a sentence's end is none of it)
            while end > from && ",.".contains(text[end - 1]) {
                end -= 1;
            }
            out.extend(&text[from..end]);
            out += if end > from && !is(end, '円') {
                money
            } else {
                ""
            };
            at = end;
        } else if (1..=2).contains(&n)
            && apart
            && !":.".contains(before)
            && is(at + n, ':')
            && digits(at + n + 1) == 2
            && !is(at + n + 3, ':')
        {
            out.extend(&text[at..at + n]);
            out.push('時');
            let minutes = &text[at + n + 1..at + n + 3];
            if minutes != ['0', '0'] {
                out.extend(minutes.iter().skip_while(|c| **c == '0'));
                out.push('分');
            }
            at += n + 3;
        } else if n > 1 && c == '0' && apart {
            // (each part a digit at a time, whatever it begins with)
            let mut end = at + n;
            while is(end, '-') && digits(end + 1) > 0 {
                end += 1 + digits(end + 1);
            }
            for &c in &text[at..end] {
                match c.to_digit(10) {
                    Some(digit) => out += &count::written(u64::from(digit)),
                    None => out.push(' '),
                }
            }
            at = end;
        } else {
            let end = at + n.max(1);
            out.extend(&text[at..end]);
            at = end;
        }
    }
    out
}

/// `text`, its numbers in kanji: one that begins with 0, or is past what is
/// counted, a digit at a time.
fn numbered(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let len = (rest.find(|c: char| !c.is_ascii_digit())).unwrap_or(rest.len());
        if len == 0 {
            // (a point, between two digits)
            let after = &rest[c.len_utf8()..];
            let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
            let between = digit(text[..text.len() - rest.len()].chars().next_back())
                && digit(after.chars().next());
            match c {
                '.' if between => {
                    out.push('点');
                    let len = after.find(|c: char| !c.is_ascii_digit());
                    let (part, after) = after.split_at(len.unwrap_or(after.len()));
                    out.extend(part.bytes().map(|b| count::written(u64::from(b - b'0'))));
                    rest = after;
                    continue;
                }
                '〜' | '~' if digit(after.chars().next()) => out += "から",
                _ => out.push(c),
            }
            rest = after;
            continue;
        }
        let (mut digits, mut after) = (rest[..len].to_string(), &rest[len..]);
        // (its thousands apart)
        while let Some(three) = after.strip_prefix(',').and_then(|after| after.get(..3))
            && three.bytes().all(|b| b.is_ascii_digit())
            && !after[4..].starts_with(|c: char| c.is_ascii_digit())
        {
            digits += three;
            after = &after[4..];
        }
        match digits.parse::<u64>() {
            Ok(n) if n < 1_000_000_000_000 && (digits.len() == 1 || !digits.starts_with('0')) => {
                out += &count::written(n);
            }
            _ => out.extend(digits.bytes().map(|b| count::written(u64::from(b - b'0')))),
        }
        rest = after;
    }
    out
}

impl Dictionary {
    /// `text` as it is said: its words, and each mark between them, and whether
    /// a space follows it. A character of private use stands for a name the
    /// caller says.
    #[must_use]
    pub fn said(&self, text: &str) -> Vec<(String, bool)> {
        // (NFKC makes a full-width ～ and … ASCII)
        let text: String = text.replace('…', "\u{0}").nfkc().collect();
        let words = self.read(&numbered(&signed(&text.replace('\u{0}', "…"))));
        let mut out: Vec<(String, bool)> = Vec::new();
        // The kana of the word that is being said, those joined to it with it.
        let mut kana = String::new();
        for word in &words {
            if word.written.chars().all(named) {
                say(&mut kana, &mut out);
                out.push((word.written.clone(), true));
                continue;
            }
            if word.written.chars().all(|c| {
                c.is_whitespace() || c.is_ascii() || c == '・' || MARKS.iter().any(|(m, _)| *m == c)
            }) {
                say(&mut kana, &mut out);
                for c in word.written.chars() {
                    marked(c, &mut out);
                }
                continue;
            }
            let ends_in_o = kana.chars().next_back().is_some_and(|c| O.contains(c));
            if word.written == "う" && ends_in_o {
                kana.push('ー');
                continue;
            }
            if !word.joins {
                say(&mut kana, &mut out);
            }
            kana += match word.written.as_str() {
                "言う" | "いう" => "ゆー",
                "という" => "とゆー",
                _ => &word.said,
            };
        }
        say(&mut kana, &mut out);
        // Nothing parts a shut sound from what it shuts.
        for i in 1..out.len() {
            let shut = out[i].0.starts_with('ʔ') && !is_mark(&out[i - 1].0)
                || out[i - 1].0.ends_with('ʔ') && !["“", "«"].contains(&out[i].0.as_str());
            if shut {
                out[i - 1].1 = false;
            }
        }
        out
    }
}

fn is_mark(said: &str) -> bool {
    let mut chars = said.chars();
    matches!((chars.next(), chars.next()), (Some(c), None) if MARKS.iter().any(|(_, m)| *m == c))
}

/// Says the word `kana`, and leaves none of it.
fn say(kana: &mut String, out: &mut Vec<(String, bool)>) {
    let said = phonemes(&heard(&std::mem::take(kana)));
    if !said.is_empty() {
        out.push((said, true));
    }
}

/// Writes `c`, a mark, a space or an ASCII character.
fn marked(c: char, out: &mut Vec<(String, bool)>) {
    if c.is_whitespace() || c == '・' {
        if let Some(last) = out.last_mut() {
            last.1 = true;
        }
        return;
    }
    let mark = MARKS.iter().find(|(m, _)| *m == c).map(|(_, mark)| *mark);
    match (mark, out.last_mut()) {
        (Some('“' | '«' | '['), last) => {
            if let Some(last) = last {
                last.1 = true;
            }
            out.push((mark.unwrap_or(c).to_string(), false));
        }
        (Some('—' | '…'), _) => out.push((mark.unwrap_or(c).to_string(), true)),
        (Some(mark), last) => {
            if let Some(last) = last {
                last.1 = false;
            }
            out.push((mark.to_string(), true));
        }
        (None, Some(last)) if last.0.is_ascii() && !is_mark(&last.0) && last.1 => {
            last.0.push(c);
        }
        (None, _) => out.push((c.to_string(), true)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_is_written_in_kanji() {
        for (text, want) in [
            ("2024年3月15日", "二千二十四年三月十五日"),
            ("1,500円と3.05", "千五百円と三点〇五"),
            ("10000と0と007", "一万と〇と〇〇七"),
            ("3~5人", "三から五人"),
        ] {
            assert_eq!(numbered(text), want);
        }
    }

    #[test]
    fn a_sign_is_said_in_words() {
        for (text, want) in [
            ("気温は-5°C、湿度30%", "気温はマイナス5度、湿度30パーセント"),
            ("GPT-4と3-5", "GPT 4と3 5"),
            ("¥1,500と$20。€3.5万円", "1,500円と20ドル。3.5万円"),
            ("12:30から9:00", "12時30分から9時"),
            ("8:05、2:1", "8時5分、2:1"),
            ("090-1234-5678と007", "〇九〇 一二三四 五六七八と〇〇七"),
        ] {
            assert_eq!(signed(text), want);
        }
    }

    #[test]
    fn kana_are_the_sounds_they_make_together() {
        for (kana, want) in [
            ("とーきょー", "toːkʲoː"),
            ("せんせい", "seɴseː"),
            ("がっこー", "ɡaʔkoː"),
            ("さんぽ", "sampo"),
            ("フィルム", "ɸʲiɾɯmɯ"),
            ("あたらしい", "ataɾaɕiː"),
        ] {
            assert_eq!(phonemes(&heard(kana)), want);
        }
    }

    /// The packed dictionary's sayings and joins, in one sentence.
    #[test]
    fn a_text_is_said_as_its_words_are() {
        let packed = concat!(env!("CARGO_MANIFEST_DIR"), "/../tts/share/ipadic.bin");
        let by = Dictionary::unpacked(&std::fs::read(packed).unwrap()).unwrap();
        let said: String = (by.said("今日は、3人で東京へ行った。").into_iter())
            .map(|(word, spaced)| word + if spaced { " " } else { "" })
            .collect();
        assert_eq!(said, "kʲoː βa, saɲɲiɴ de toːkʲoː e iʔta. ");
    }
}
