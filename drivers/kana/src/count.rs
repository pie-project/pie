//! Numbers written in kanji, read with what they count: the sounds that meet
//! change (一本 いっぽん, 三百 さんびゃく), and small counts of people, days and
//! things have words of their own.

use crate::Word;

const DIGITS: &str = "〇一二三四五六七八九";

/// How what is counted changes the number before it, or is changed.
enum By {
    /// Of its own accord (円).
    Plain,
    /// か: 一回, 六回, 八回, 十回.
    K,
    /// さ and た: 一歳, 八歳, 十歳.
    S,
    /// は: 一本, 三本, 六本, 八本, 十本: its first sound as ぱ, and as ば after
    /// 三 (`P`: as ぱ there too).
    H,
    P,
}

/// What is counted, how it is read, and by which change.
const COUNTED: [(&str, &str, By); 42] = [
    ("人", "にん", By::Plain),
    ("日", "にち", By::Plain),
    ("時", "じ", By::Plain),
    ("年", "ねん", By::Plain),
    ("月", "がつ", By::Plain),
    ("円", "えん", By::Plain),
    ("番", "ばん", By::Plain),
    ("枚", "まい", By::Plain),
    ("台", "だい", By::Plain),
    ("度", "ど", By::Plain),
    ("名", "めい", By::Plain),
    ("秒", "びょう", By::Plain),
    ("号", "ごう", By::Plain),
    ("畳", "じょう", By::Plain),
    ("回", "かい", By::K),
    ("階", "かい", By::K),
    ("個", "こ", By::K),
    ("箇月", "かげつ", By::K),
    ("ヶ月", "かげつ", By::K),
    ("ヵ月", "かげつ", By::K),
    ("か月", "かげつ", By::K),
    ("カ国", "かこく", By::K),
    ("か国", "かこく", By::K),
    ("ヶ所", "かしょ", By::K),
    ("か所", "かしょ", By::K),
    ("曲", "きょく", By::K),
    ("件", "けん", By::K),
    ("軒", "けん", By::K),
    ("歳", "さい", By::S),
    ("才", "さい", By::S),
    ("冊", "さつ", By::S),
    ("週", "しゅう", By::S),
    ("週間", "しゅうかん", By::S),
    ("世紀", "せいき", By::S),
    ("足", "そく", By::S),
    ("点", "てん", By::S),
    ("頭", "とう", By::S),
    ("本", "ほん", By::H),
    ("匹", "ひき", By::H),
    ("杯", "はい", By::H),
    ("分", "ふん", By::P),
    ("泊", "はく", By::P),
];

fn digit(c: char) -> Option<usize> {
    DIGITS.chars().position(|d| d == c)
}

/// The number `written` in kanji, as its digits and the powers between them
/// say it; none where it is no such number.
fn number(written: &str) -> Option<u64> {
    let (mut whole, mut part, mut last) = (0u64, 0u64, None::<u64>);
    for c in written.chars() {
        let power = match c {
            '十' => 10,
            '百' => 100,
            '千' => 1000,
            '万' | '億' => {
                let by = if c == '万' { 10_000 } else { 100_000_000 };
                whole += (part + last.take().unwrap_or(0)).max(1) * by;
                part = 0;
                continue;
            }
            // (digits in a row, a year's: read each)
            _ if last.is_some() => return None,
            _ => {
                last = Some(digit(c)? as u64);
                continue;
            }
        };
        part += last.take().unwrap_or(1) * power;
    }
    Some(whole + part + last.unwrap_or(0))
}

const ONES: [&str; 10] = [
    "ゼロ",
    "いち",
    "に",
    "さん",
    "よん",
    "ご",
    "ろく",
    "なな",
    "はち",
    "きゅう",
];

/// `n` written in kanji, as [`number`] reads it.
pub fn written(n: u64) -> String {
    if n == 0 {
        return "〇".to_string();
    }
    let mut out = String::new();
    for (by, name) in [(100_000_000, "億"), (10_000, "万")] {
        let part = n / by % 10_000;
        if part > 0 {
            out += &written(part);
            out += name;
        }
    }
    for (by, name) in [(1000, "千"), (100, "百"), (10, "十"), (1, "")] {
        let d = (n / by % 10) as usize;
        if d > 1 || d == 1 && by == 1 {
            out.extend(DIGITS.chars().nth(d));
        }
        out += if d > 0 { name } else { "" };
    }
    out
}

/// `n` said, from ten thousands down.
fn said(n: u64) -> String {
    let mut out = String::new();
    for (by, name) in [(100_000_000, "おく"), (10_000, "まん")] {
        let part = n / by % 10_000;
        if part > 0 {
            out += &said(part);
            out += name;
        }
    }
    for (by, name, own) in [
        (1000, "せん", [(3, "さんぜん"), (8, "はっせん"), (0, "")]),
        (
            100,
            "ひゃく",
            [(3, "さんびゃく"), (6, "ろっぴゃく"), (8, "はっぴゃく")],
        ),
        (10, "じゅう", [(0, ""); 3]),
    ] {
        let d = (n / by % 10) as usize;
        match own.iter().find(|(of, _)| *of == d && d > 0) {
            Some((_, whole)) => out += whole,
            None if d > 0 => {
                out += if d > 1 { ONES[d] } else { "" };
                out += name;
            }
            None => {}
        }
    }
    if !n.is_multiple_of(10) || n == 0 {
        out += ONES[(n % 10) as usize];
    }
    out
}

/// `n`, its last sound shut before the next (いっ, ろっ, はっ, じゅっ, ひゃっ).
fn shut(n: u64, six: bool) -> Option<String> {
    let said = said(n);
    let (cut, tail) = match n {
        n if n % 10 == 1 => ("ち", "っ"),
        n if n % 10 == 6 && six => ("く", "っ"),
        n if n % 10 == 8 => ("ち", "っ"),
        n if n % 100 == 0 && n % 1000 != 0 && six => ("く", "っ"),
        n if n % 10 == 0 && n % 100 != 0 => ("う", "っ"),
        _ => return None,
    };
    Some(said.strip_suffix(cut)?.to_string() + tail)
}

/// `read` with its first sound changed, は's as `to`'s row.
fn voiced(read: &str, to: [char; 5]) -> String {
    let mut chars = read.chars();
    let first = chars
        .next()
        .map(|c| match "はひふへほ".chars().position(|h| h == c) {
            Some(at) => to[at],
            None => c,
        });
    first.into_iter().chain(chars).collect()
}

const PA: [char; 5] = ['ぱ', 'ぴ', 'ぷ', 'ぺ', 'ぽ'];
const BA: [char; 5] = ['ば', 'び', 'ぶ', 'べ', 'ぼ'];

/// What may follow a count as one word with it, and how it is read.
const AFTER: [(&str, &str); 4] = [("間", "かん"), ("半", "はん"), ("目", "め"), ("後", "ご")];

/// How `n` of `what` are read, `before` the word ahead of them.
fn together(n: u64, what: &str, before: &str) -> Option<String> {
    counting(n, what, before).or_else(|| {
        (AFTER.iter()).find_map(|(after, read)| {
            let counts = what.strip_suffix(after)?;
            Some(counting(n, counts, before)? + read)
        })
    })
}

fn counting(n: u64, what: &str, before: &str) -> Option<String> {
    let own = match (what, n) {
        ("人", 1) => "ひとり",
        ("人", 2) => "ふたり",
        ("日", 1) if before.ends_with('月') => "ついたち",
        ("日", 2) => "ふつか",
        ("日", 3) => "みっか",
        ("日", 4) => "よっか",
        ("日", 5) => "いつか",
        ("日", 6) => "むいか",
        ("日", 7) => "なのか",
        ("日", 8) => "ようか",
        ("日", 9) => "ここのか",
        ("日", 10) => "とおか",
        ("日", 14) => "じゅうよっか",
        ("日", 20) => "はつか",
        ("日", 24) => "にじゅうよっか",
        ("歳" | "才", 20) => "はたち",
        ("月", 4) => "しがつ",
        ("月", 7) => "しちがつ",
        ("月", 9) => "くがつ",
        ("階", 3) => "さんがい",
        ("つ", 1) => "ひとつ",
        ("つ", 2) => "ふたつ",
        ("つ", 3) => "みっつ",
        ("つ", 4) => "よっつ",
        ("つ", 5) => "いつつ",
        ("つ", 6) => "むっつ",
        ("つ", 7) => "ななつ",
        ("つ", 8) => "やっつ",
        ("つ", 9) => "ここのつ",
        _ => "",
    };
    if !own.is_empty() {
        return Some(own.to_string());
    }
    let (_, read, by) = COUNTED.iter().find(|(of, ..)| *of == what)?;
    // 四人, 四時, 四年, 四円; 九時; 七時.
    let last = n % 10;
    let number = match (what, last) {
        ("人" | "時" | "年" | "円", 4) => said(n).strip_suffix("ん")?.to_string(),
        ("時", 9) => said(n).strip_suffix("きゅう")?.to_string() + "く",
        ("時", 7) => said(n).strip_suffix("なな")?.to_string() + "しち",
        _ => said(n),
    };
    Some(match by {
        By::Plain => number + read,
        By::K => shut(n, true).unwrap_or(number) + read,
        By::S => shut(n, false).unwrap_or(number) + read,
        By::H | By::P => match shut(n, true) {
            Some(number) => number + &voiced(read, PA),
            None if last == 3
                || n.is_multiple_of(10_000) && n > 0
                || n % 10_000 >= 1000 && n.is_multiple_of(1000) =>
            {
                number + &voiced(read, if matches!(by, By::P) { PA } else { BA })
            }
            None if last == 4 && matches!(by, By::P) => number + &voiced(read, PA),
            None => number + read,
        },
    })
}

/// Each run of words that write a number, and what it counts, read as one.
pub fn counted(words: &mut Vec<Word>) {
    let numeral = |word: &Word| {
        word.written
            .chars()
            .all(|c| digit(c).is_some() || "十百千万億".contains(c))
    };
    let mut from = 0;
    while from < words.len() {
        let run = words[from..]
            .iter()
            .take_while(|word| numeral(word))
            .count();
        if run == 0 {
            from += 1;
            continue;
        }
        let written: String = words[from..from + run]
            .iter()
            .map(|w| w.written.as_str())
            .collect();
        let before = from
            .checked_sub(1)
            .map_or("", |i| words[i].written.as_str())
            .to_string();
        if let Some(n) = number(&written) {
            let next = words.get(from + run).map(|w| w.written.clone());
            let read = next.as_deref().and_then(|what| together(n, what, &before));
            let (more, read) = match read {
                Some(read) => (1, read),
                None if run > 1 || n >= 100 => (0, said(n)),
                None => (0, words[from].read.clone()),
            };
            if run + more > 1 || read != words[from].read {
                let written = written + next.as_deref().filter(|_| more == 1).unwrap_or_default();
                words.splice(from..from + run + more, [Word::new(written, &read)]);
            }
        }
        from += 1;
    }
}
