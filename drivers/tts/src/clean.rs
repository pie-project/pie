//! A text as a release cleans one before it is spoken, where its meta says
//! `cleans`: lines and dashes to stops, repeated marks to one, spaces kept
//! where a script takes them, and addresses, names of files and tags left as
//! they are. It spells out no number.

/// A character, or a run of them no rule reads into.
#[derive(Clone, Debug, PartialEq)]
enum Unit {
    Char(char),
    Kept(String),
}

use Unit::{Char, Kept};

const STOPS: &str = "。！？!?；;";
const ARROWS: &str = "→←↔⇒⇐⇔⟶⟵⟷⟹⟸⟺↦↤↪↩";

impl Unit {
    fn is(&self, test: impl Fn(char) -> bool) -> bool {
        matches!(self, Char(c) if test(*c))
    }

    fn of(&self, set: &str) -> bool {
        self.is(|c| set.contains(c))
    }

    fn space(&self) -> bool {
        self.is(char::is_whitespace)
    }

    fn letter_or_digit(&self) -> bool {
        self.is(|c| c.is_ascii_alphanumeric())
    }

    /// Of an ASCII word, as a kept run is.
    fn word(&self) -> bool {
        matches!(self, Kept(_)) || self.letter_or_digit() || self.of("_")
    }

    /// Of a script written without spaces: Han and kana.
    fn unspaced(&self) -> bool {
        self.is(|c| matches!(c, '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{3040}'..='\u{30ff}'))
    }

    /// Of a file's name, a version or a path.
    fn named(&self) -> bool {
        self.word() || self.of("./+:-")
    }

    /// A Latin letter, or a kept run.
    fn letter(&self) -> bool {
        matches!(self, Kept(_)) || self.is(|c| c.is_ascii_alphabetic())
    }

    fn push(&self, to: &mut String) {
        match self {
            Char(c) => to.push(*c),
            Kept(run) => to.push_str(run),
        }
    }
}

/// How many units from `at` on pass `test`.
fn run(units: &[Unit], at: usize, test: impl Fn(&Unit) -> bool) -> usize {
    units[at..].iter().take_while(|unit| test(unit)).count()
}

/// `units` with each match of `rule`, tried at every place from the left,
/// replaced: it answers how many units it takes there and what stands for them.
fn rewritten(
    units: Vec<Unit>,
    rule: impl Fn(&[Unit], usize) -> Option<(usize, Vec<Unit>)>,
) -> Vec<Unit> {
    let mut out = Vec::with_capacity(units.len());
    let mut at = 0;
    while at < units.len() {
        match rule(&units, at) {
            Some((taken, put)) => {
                out.extend(put);
                at += taken;
            }
            None => {
                out.push(units[at].clone());
                at += 1;
            }
        }
    }
    out
}

fn chars(text: &str) -> Vec<Unit> {
    text.chars().map(Char).collect()
}

/// `text` as it is spoken.
pub fn cleaned(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let shown: String = text
        .chars()
        .map(|c| if c == '\u{3000}' { ' ' } else { c })
        .filter(|&c| matches!(c, '\n' | '\t') || !(c.is_control() || unseen(c)))
        .collect();
    let lines: Vec<String> = links(&shown)
        .split(['\n', '\u{2028}', '\u{2029}'])
        .filter_map(line)
        .collect();
    let mut units = kept(chars(&lines.join("。")));
    units = spaced(units);
    units = single_marks(stopped(units));
    units = spaced(units);
    let mut out = String::new();
    units.iter().for_each(|unit| unit.push(&mut out));
    out.trim().to_string()
}

/// A character of no form of its own: a format's, or of private use.
fn unseen(c: char) -> bool {
    matches!(c,
        '\u{ad}' | '\u{600}'..='\u{605}' | '\u{61c}' | '\u{6dd}' | '\u{70f}'
        | '\u{890}'..='\u{891}' | '\u{8e2}' | '\u{180e}' | '\u{200b}'..='\u{200f}'
        | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2064}' | '\u{2066}'..='\u{206f}'
        | '\u{e000}'..='\u{f8ff}' | '\u{feff}' | '\u{fff9}'..='\u{fffb}'
        | '\u{e0001}' | '\u{e0020}'..='\u{e007f}' | '\u{f0000}'..='\u{10ffff}')
}

/// `[a name](https://...)` as the name and its address.
fn links(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let (before, link) = rest.split_at(open);
        out.push_str(before);
        let read = link[1..].find(['[', ']']).and_then(|end| {
            let (name, after) = link[1..].split_at(end);
            let address = after.strip_prefix("](")?;
            let end = address.find(|c: char| c == ')' || c.is_whitespace())?;
            let (address, after) = address.split_at(end);
            let at = ["http://", "https://"]
                .iter()
                .find_map(|scheme| address.strip_prefix(scheme))?;
            (!name.is_empty() && !at.is_empty()).then_some(())?;
            Some((format!("{name} {address}"), after.strip_prefix(')')?))
        });
        match read {
            Some((said, after)) => {
                out.push_str(&said);
                rest = after;
            }
            None => {
                out.push('[');
                rest = &link[1..];
            }
        }
    }
    out + rest
}

/// A line without its Markdown lead (a heading's, a quote's, a list's), or
/// none where it says nothing.
fn line(raw: &str) -> Option<String> {
    let mut line = raw.trim();
    if line.is_empty() {
        return None;
    }
    let after = |line: &str, lead: usize| {
        let left = &line[lead..];
        let text = left.trim_start();
        (lead > 0 && text.len() < left.len()).then(|| line.len() - text.len())
    };
    let hashes = |line: &str| line.bytes().take_while(|&b| b == b'#').count();
    let numbered = |line: &str| {
        let digits = line.bytes().take_while(u8::is_ascii_digit).count();
        let marked = line[digits..].starts_with(['.', ')']);
        if digits > 0 && marked { digits + 1 } else { 0 }
    };
    let leads: [&dyn Fn(&str) -> usize; 4] = [
        &|line| if hashes(line) <= 6 { hashes(line) } else { 0 },
        &|line| usize::from(line.starts_with('>')),
        &|line| usize::from(line.starts_with(['-', '*', '+'])),
        &numbered,
    ];
    for lead in leads {
        if let Some(cut) = after(line, lead(line)) {
            line = &line[cut..];
        }
    }
    Some(line.to_string())
}

/// `units` with what no rule may read into kept whole: addresses, mentions,
/// tags, names of files and versions.
fn kept(mut units: Vec<Unit>) -> Vec<Unit> {
    let finds: [fn(&[Unit], usize) -> usize; 7] =
        [url, email, mention, forum, hashtag, dotted, file];
    for find in finds {
        units = rewritten(units, |units, at| {
            let taken = find(units, at);
            let mut whole = String::new();
            units[at..at + taken]
                .iter()
                .for_each(|u| u.push(&mut whole));
            (taken > 0).then(|| (taken, vec![Kept(whole)]))
        });
    }
    units
}

fn starts(units: &[Unit], at: usize, with: &str) -> bool {
    with.chars()
        .enumerate()
        .all(|(i, c)| units.get(at + i) == Some(&Char(c)))
}

/// Whether no word runs into the place `at`.
fn fresh(units: &[Unit], at: usize) -> bool {
    at == 0 || !units[at - 1].word()
}

fn url(units: &[Unit], at: usize) -> usize {
    let lead = ["https://", "http://"]
        .iter()
        .find(|lead| starts(units, at, lead))
        .map_or(0, |lead| lead.len());
    let of = |u: &Unit| !u.space() && !u.of("，。！？；、）】》〉」』");
    match lead {
        0 => 0,
        lead => match run(units, at + lead, of) {
            0 => 0,
            n => lead + n,
        },
    }
}

fn email(units: &[Unit], at: usize) -> usize {
    let bound =
        |u: &Unit| matches!(u, Kept(_)) || u.is(|c| c.is_alphanumeric() || "_.-".contains(c));
    if at > 0 && (bound(&units[at - 1]) || units[at - 1].of("+")) {
        return 0;
    }
    let who = run(units, at, |u| u.letter_or_digit() || u.of("._%+-"));
    if who == 0 || units.get(at + who) != Some(&Char('@')) {
        return 0;
    }
    let host = at + who + 1;
    let long = run(units, host, |u| u.letter_or_digit() || u.of(".-"));
    let end = host + long;
    let last = units[host..end].iter().rposition(|u| u.of("."));
    let ends = last.is_some_and(|dot| {
        dot > 0
            && long - dot > 2
            && units[host + dot + 1..end]
                .iter()
                .all(|u| u.is(|c| c.is_ascii_alphabetic()))
    });
    if ends && !units.get(end).is_some_and(bound) {
        end - at
    } else {
        0
    }
}

fn mention(units: &[Unit], at: usize) -> usize {
    if !units[at].of("@") || !fresh(units, at) {
        return 0;
    }
    match run(units, at + 1, Unit::word).min(32) {
        0 => 0,
        n => 1 + n,
    }
}

/// `r/a_place` or `u/a_name`.
fn forum(units: &[Unit], at: usize) -> usize {
    if !fresh(units, at) || !(starts(units, at, "u/") || starts(units, at, "r/")) {
        return 0;
    }
    match run(units, at + 2, Unit::word) {
        0 => 0,
        n => 2 + n,
    }
}

fn hashtag(units: &[Unit], at: usize) -> usize {
    if !units[at].of("#") || !fresh(units, at) {
        return 0;
    }
    match run(units, at + 1, |u| !u.space() && !u.of("#")) {
        0 => 0,
        n => 1 + n,
    }
}

/// `.env`, `.map`.
fn dotted(units: &[Unit], at: usize) -> usize {
    if !units[at].of(".") || !fresh(units, at) {
        return 0;
    }
    let n = run(units, at + 1, |u| u.word() || u.of(".-"));
    let told = |u: &Unit| matches!(u, Kept(_)) || u.letter_or_digit();
    if units[at + 1..at + 1 + n].iter().any(told) {
        1 + n
    } else {
        0
    }
}

/// `app.js.map`, `v2.3.1`, `a/path-to.py`.
fn file(units: &[Unit], at: usize) -> usize {
    if !units[at].letter_or_digit() || !fresh(units, at) {
        return 0;
    }
    let whole = &units[at..at + run(units, at, Unit::named)];
    if !whole.iter().any(Unit::letter) || whole.iter().all(Unit::letter_or_digit) {
        return 0;
    }
    let ends =
        |i: &usize| whole[*i].letter_or_digit() && !units.get(at + i + 1).is_some_and(Unit::word);
    (0..whole.len()).rev().find(ends).map_or(0, |i| i + 1)
}

/// `units` spaced as their scripts are: none between Han or kana and before a
/// mark, one between those and a Latin word.
fn spaced(units: Vec<Unit>) -> Vec<Unit> {
    let blank = |u: &Unit| u.of(" \t\r\u{b}\u{c}");
    let one = |units: Vec<Unit>, blank: &dyn Fn(&Unit) -> bool| {
        rewritten(units, |units, at| {
            let n = run(units, at, blank);
            (n > 0).then(|| (n, vec![Char(' ')]))
        })
    };
    let mut units = one(units, &blank);
    let digit = |u: &Unit| u.is(|c| c.is_ascii_digit() || ('０'..='９').contains(&c));
    // Spaces between two units, dropped.
    let joined = |units, left: &dyn Fn(&Unit) -> bool, right: &dyn Fn(&Unit) -> bool| {
        rewritten(units, |units, at| {
            let n = run(units, at, Unit::space);
            let between =
                n > 0 && at > 0 && left(&units[at - 1]) && units.get(at + n).is_some_and(right);
            between.then(|| (n, Vec::new()))
        })
    };
    units = joined(units, &Unit::unspaced, &Unit::unspaced);
    units = joined(units, &Unit::unspaced, &digit);
    units = joined(units, &digit, &Unit::unspaced);

    // Whether a Latin word (or what is kept) is what `units` begin with.
    let latin = |units: &[Unit]| match units.first() {
        Some(Kept(_)) => true,
        Some(u) if u.letter_or_digit() => {
            units[..run(units, 0, Unit::named)].iter().any(Unit::letter)
        }
        _ => false,
    };
    units = rewritten(units, |units, at| {
        let meets = units[at].unspaced() && latin(&units[at + 1..]);
        meets.then(|| (1, vec![units[at].clone(), Char(' ')]))
    });
    units = rewritten(units, |units, at| {
        if !latin(&units[at..]) {
            return None;
        }
        let n = run(units, at, Unit::named);
        let mut put = units[at..at + n].to_vec();
        if units.get(at + n).is_some_and(Unit::unspaced) {
            put.push(Char(' '));
        }
        Some((n, put))
    });
    let space = |u: &Unit| u.of(" ");
    units = one(units, &space);

    // None before a mark, after an opening one, or after a wide one.
    let bare = |units, before: &str, after: &str| {
        rewritten(units, |units, at| {
            let n = run(units, at, Unit::space);
            let drops = n > 0
                && (units.get(at + n).is_some_and(|u| u.of(before))
                    || at > 0 && units[at - 1].of(after));
            drops.then(|| (n, Vec::new()))
        })
    };
    units = bare(units, "，。！？；：、”’」』】）》", "");
    units = bare(units, "", "（【「『《“‘");
    units = bare(units, "", "，。！？；：、");
    units = bare(units, ",.;!?", "");
    units = one(units, &space);
    let from = run(&units, 0, Unit::space);
    let to = units
        .iter()
        .rposition(|u| !u.space())
        .map_or(from, |i| i + 1);
    units[from..to].to_vec()
}

/// The marks that hold a text's parts apart as stops: brackets round a head,
/// a title that stands alone, arrows and long dashes.
fn stopped(mut units: Vec<Unit>) -> Vec<Unit> {
    // What leads a bracket that heads a part: nothing, or a stop.
    let headed = |units: &[Unit], at: usize, open: &str| {
        let opens = |i: usize| units.get(i).is_some_and(|u| u.of(open));
        if at == 0 && opens(0) {
            return Some(0);
        }
        let lead = 1 + run(units, at + 1, Unit::space);
        (units[at].of(STOPS) && opens(at + lead)).then_some(lead)
    };
    // The place of the mark of `close` that ends what follows the bracket.
    let closed = |units: &[Unit], from: usize, close: &str| {
        let n = run(units, from, |u| !u.of(close));
        (n > 0 && from + n < units.len()).then_some(from + n)
    };
    for _ in 0..2 {
        units = rewritten(units, |units, at| {
            let lead = headed(units, at, "【〖『「")?;
            let end = closed(units, at + lead + 1, "】〗』」")?;
            let mut put = units[at..at + lead].to_vec();
            put.extend_from_slice(&units[at + lead + 1..end]);
            put.push(Char('。'));
            Some((end + 1 + run(units, end + 1, Unit::space) - at, put))
        });
    }
    let dash = |u: &Unit| u.of("—–―-");
    units = rewritten(units, |units, at| {
        let lead = headed(units, at, "《")?;
        let end = closed(units, at + lead + 1, "》")?;
        let next = end + 1 + run(units, end + 1, Unit::space);
        let alone = match units.get(next) {
            None | Some(Kept(_)) => true,
            Some(u) => u.of(STOPS) || u.of("，,") || run(units, next, dash) > 1,
        };
        let mut put = units[at..at + lead].to_vec();
        put.extend_from_slice(&units[at + lead + 1..end]);
        alone.then(|| (end + 1 - at, put))
    });
    // A mark with the spaces round it, as `put`.
    let marked = |units, mark: &dyn Fn(&[Unit], usize) -> usize, put: char| {
        rewritten(units, |units, at| {
            let from = at + run(units, at, Unit::space);
            let n = if from < units.len() {
                mark(units, from)
            } else {
                0
            };
            let end = from + n;
            (n > 0).then(|| (end + run(units, end, Unit::space) - at, vec![Char(put)]))
        })
    };
    units = marked(
        units,
        &|units, at| {
            let back = usize::from(units[at].of("<"));
            let line = run(units, at + back, |u| u.of("-="));
            let on = units.get(at + back + line).is_some_and(|u| u.of(">"));
            match (units[at].of(ARROWS), line) {
                (true, _) => 1,
                (_, 0) => 0,
                _ if on => back + line + 1,
                _ if back == 1 => 1 + line,
                _ => 0,
            }
        },
        '，',
    );
    marked(
        units,
        &|units, at| match run(units, at, dash) {
            n if n > 1 => n,
            _ => 0,
        },
        '。',
    )
}

/// `units` with a mark said several times said once.
fn single_marks(mut units: Vec<Unit>) -> Vec<Unit> {
    for (marks, least, put) in [
        (".", 3, '。'),
        ("…", 2, '。'),
        ("。．", 2, '。'),
        ("，,", 2, '，'),
        ("!！", 2, '！'),
        ("?？", 2, '？'),
    ] {
        units = rewritten(units, |units, at| {
            let n = run(units, at, |u| u.of(marks));
            (n >= least).then(|| (n, vec![Char(put)]))
        });
    }
    rewritten(units, |units, at| {
        let n = run(units, at, |u| u.of("!?！？"));
        let has = |marks: &str| units[at..at + n].iter().any(|u| u.of(marks));
        let put = match (has("?？"), has("!！")) {
            (true, true) => "？！",
            (true, false) => "？",
            _ => "！",
        };
        (n > 1).then(|| (n, chars(put)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_cleaned_and_its_names_are_left() {
        for (text, said) in [
            (
                "- 修复 .map 泄露\n- 发布 v2.3.1",
                "修复 .map 泄露。发布 v2.3.1",
            ),
            (
                "【公告】今天 20:00 维护——预计 30 分钟。",
                "公告。今天20:00维护。预计30分钟。",
            ),
            (
                "A->B, see [it](https://a.b/c--d)",
                "A，B, see it https://a.b/c--d",
            ),
            (
                "Really???!!!  Well... ops+x@a.example",
                "Really？！Well。ops+x@a.example",
            ),
        ] {
            assert_eq!(cleaned(text), said);
        }
    }
}
