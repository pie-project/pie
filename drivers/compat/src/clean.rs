//! How a release cleans a text before its tokenizer reads it, by the steps its
//! program names in order (`"clean": ["ftfy", "unescape", "spaces", "strip"]`).
//!
//! `ftfy` is the library's `fix_text` as it is by default, written from what
//! its documentation says of each step. Text garbled by a wrong decoding
//! ("â€™" for "’") is left as it is: ftfy tells it by how odd it looks, which
//! has no statement but its own code.

use std::borrow::Cow;

use serde::Deserialize;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

/// A step of the cleaning.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Step {
    /// [`fixed`].
    Ftfy,
    /// HTML's character references read twice, as Python's `html.unescape`
    /// does.
    Unescape,
    /// Each run of white space one space.
    Spaces,
    /// Each run of white space that holds more than plain spaces (a line's end,
    /// a tab) one space.
    Lines,
    /// Each of these, in order, wherever it stands, by what stands for it.
    Replace(Vec<(String, String)>),
    /// No white space at either end.
    Strip,
}

/// The steps the model's meta states (`text.clean`), none where it states
/// none: its release reads a prompt as it is given.
///
/// # Errors
///
/// They are not a list of [`Step`]s.
pub fn stated(meta: &Value) -> Result<Vec<Step>, String> {
    match meta.pointer("/text/clean") {
        None => Ok(Vec::new()),
        Some(steps) => {
            Vec::deserialize(steps).map_err(|why| format!("the model's `text.clean`: {why}"))
        }
    }
}

/// `text` after `steps`.
#[must_use]
pub fn clean<'t>(text: &'t str, steps: &[Step]) -> Cow<'t, str> {
    steps.iter().fold(Cow::Borrowed(text), |text, step| {
        let cleaned = match step {
            Step::Ftfy => fixed(&text),
            Step::Unescape => unescaped(&unescaped(&text)).into_owned(),
            Step::Spaces => spaced(&text, false),
            Step::Lines => spaced(&text, true),
            Step::Replace(pairs) => (pairs.iter()).fold(text.into_owned(), |text, (from, to)| {
                text.replace(from.as_str(), to)
            }),
            Step::Strip => stripped(&text).to_string(),
        };
        Cow::Owned(cleaned)
    })
}

/// `text`, each run of white space one space; where `lines`, a run of plain
/// spaces alone as it is.
fn spaced(text: &str, lines: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(char::is_whitespace) {
        out += &rest[..at];
        let after = rest[at..].trim_start();
        let run = &rest[at..rest.len() - after.len()];
        let plain = lines && run.bytes().all(|b| b == b' ');
        out += if plain { run } else { " " };
        rest = after;
    }
    out + rest
}

/// `text` as Python's `str.strip` leaves it, which takes the four information
/// separators for white space too.
fn stripped(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// `text` as ftfy's `fix_text` fixes it, a line at a time, each step again
/// until none changes the line: its character references (of a text that
/// shows no `<` so far, so is no markup), Windows-1252's characters in the
/// place of the C1 controls, ligatures of Latin letters and full- and
/// halfwidth forms as the characters they stand for, straight quotes, `\n` for
/// each line's end, no terminal escapes or control characters, and NFC.
fn fixed(text: &str) -> String {
    let mut markup = false;
    text.split_inclusive('\n')
        .map(|line| {
            markup |= line.contains('<');
            let mut line = line.to_string();
            loop {
                let next = fixed_once(&line, markup);
                if next == line {
                    return line;
                }
                line = next;
            }
        })
        .collect()
}

fn fixed_once(line: &str, markup: bool) -> String {
    let read = match markup {
        true => Cow::Borrowed(line),
        false => references(line),
    };
    let mut wide = String::with_capacity(read.len());
    for c in read.chars() {
        match windows_1252(c) {
            '\u{132}' => wide.push_str("IJ"),
            '\u{133}' => wide.push_str("ij"),
            '\u{149}' => wide.push_str("'n"),
            c @ ('\u{1c4}'..='\u{1cc}'
            | '\u{1f1}'..='\u{1f3}'
            | '\u{fb00}'..='\u{fb04}'
            | '\u{fb06}'
            | '\u{3000}'
            | '\u{ff01}'..='\u{ffef}') => wide.extend(std::iter::once(c).nfkc()),
            '\u{fb05}' => wide.push_str("\u{17f}t"),
            '\u{2bc}' | '\u{2018}'..='\u{201b}' => wide.push('\''),
            '\u{201c}'..='\u{201f}' => wide.push('"'),
            c => wide.push(c),
        }
    }
    let lines =
        (wide.replace("\r\n", "\n")).replace(['\r', '\u{2028}', '\u{2029}', '\u{85}'], "\n");
    (unescaped_terminal(&lines)
        .chars()
        .filter(|&c| !is_control(c)))
    .nfc()
    .collect()
}

/// The controls of no use in a text: neither its white space nor what joins or
/// parts its characters.
fn is_control(c: char) -> bool {
    matches!(c, '\0'..='\u{8}' | '\u{b}' | '\u{e}'..='\u{1f}' | '\u{7f}'
        | '\u{206a}'..='\u{206f}' | '\u{feff}' | '\u{fff9}'..='\u{fffc}')
}

/// `text` without the escapes a terminal is coloured by (`ESC [ 1;31 m`).
fn unescaped_terminal(text: &str) -> String {
    let mut parts = text.split("\u{1b}[");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let rest = part.trim_start_matches(|c: char| c.is_ascii_digit() || c == ';');
        match rest.strip_prefix(|c: char| c.is_ascii_alphabetic()) {
            Some(rest) => out += rest,
            None => out.extend(["\u{1b}[", part]),
        }
    }
    out
}

/// What Windows-1252 has where Unicode has the C1 control `c`, where it has
/// any.
fn windows_1252(c: char) -> char {
    const HELD: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž',
        '\u{8f}', '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}',
        'ž', 'Ÿ',
    ];
    match c {
        '\u{80}'..='\u{9f}' => HELD[c as usize - 0x80],
        c => c,
    }
}

/// The references of `text` that end in `;`, as ftfy reads them: HTML's, and
/// those of a name in capitals that HTML reads nothing of and has in small
/// letters, the character's capital.
fn references(text: &str) -> Cow<'_, str> {
    replaced(text, |after| {
        let end = after.find(';')?;
        let name = &after[..end];
        let bare = name.strip_prefix('#').unwrap_or(name);
        let short = (1..=24).contains(&bare.len());
        if !short || !bare.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return None;
        }
        let read = match name.starts_with('#') {
            true => numbered(name).filter(|(_, read)| *read == name.len())?.0,
            false => match entity(name) {
                Some((value, _)) => value,
                None if name.bytes().any(|b| b.is_ascii_lowercase()) || begun(name).is_some() => {
                    return None;
                }
                None => entity(&name.to_ascii_lowercase())?.0.to_uppercase(),
            },
        };
        Some((read, end + 1))
    })
}

/// `text` with HTML's character references read, one that lacks its `;` too
/// where HTML reads it so.
fn unescaped(text: &str) -> Cow<'_, str> {
    replaced(text, |after| {
        let ended = |at: usize| at + usize::from(after[at..].starts_with(';'));
        if after.starts_with('#') {
            let (value, read) = numbered(after)?;
            return Some((value, ended(read)));
        }
        let name = after
            .find(['\t', '\n', '\u{c}', ' ', '<', '&', '#', ';'])
            .map_or(after, |end| &after[..end]);
        if after[name.len()..].starts_with(';')
            && let Some((value, _)) = entity(name)
        {
            return Some((value, name.len() + 1));
        }
        begun(name)
    })
}

/// The longest entity `name` begins with that is read without its `;`, and its
/// bytes: none is past six.
fn begun(name: &str) -> Option<(String, usize)> {
    (name.char_indices().map(|(at, c)| at + c.len_utf8()).rev())
        .filter(|&end| end <= 6)
        .find_map(|end| Some((entity(&name[..end]).filter(|(_, bare)| *bare)?.0, end)))
}

/// `text` with what follows each `&` that `read` reads in the place of both:
/// the text it stands for, and its bytes.
fn replaced(text: &str, read: impl Fn(&str) -> Option<(String, usize)>) -> Cow<'_, str> {
    let Some(first) = text.find('&') else {
        return Cow::Borrowed(text);
    };
    let (mut out, mut rest) = (text[..first].to_string(), &text[first..]);
    while let Some(at) = rest.find('&') {
        out += &rest[..at];
        rest = &rest[at + 1..];
        match read(rest) {
            Some((value, len)) => {
                out += &value;
                rest = &rest[len..];
            }
            None => out.push('&'),
        }
    }
    Cow::Owned(out + rest)
}

/// The character of a reference by number that `text` begins with (`#8217`,
/// `#x2019`), as HTML reads it, and the bytes it takes.
fn numbered(text: &str) -> Option<(String, usize)> {
    let digits = text.strip_prefix('#')?;
    let (radix, digits) = match digits.strip_prefix(['x', 'X']) {
        Some(digits) => (16, digits),
        None => (10, digits),
    };
    let len = digits
        .find(|c: char| !c.is_digit(radix))
        .unwrap_or(digits.len());
    if len == 0 {
        return None;
    }
    // (a number past any is past Unicode's last)
    let code = u32::from_str_radix(&digits[..len], radix).unwrap_or(u32::MAX);
    let value = match char::from_u32(code) {
        None | Some('\0') => "\u{fffd}".to_string(),
        Some(c @ '\u{80}'..='\u{9f}') => windows_1252(c).to_string(),
        Some(
            '\u{1}'..='\u{8}' | '\u{b}' | '\u{e}'..='\u{1f}' | '\u{7f}' | '\u{fdd0}'..='\u{fdef}',
        ) => String::new(),
        Some(_) if code & 0xfffe == 0xfffe => String::new(),
        Some(c) => c.to_string(),
    };
    Some((value, text.len() - digits.len() + len))
}

/// What HTML's entity `name` stands for, and whether it is read without its
/// `;`.
fn entity(name: &str) -> Option<(String, bool)> {
    // (the HTML Standard's table, a name and its characters a line, `!` before
    // one read without its `;`)
    static ENTITIES: &str = include_str!("clean/entities.txt");
    ENTITIES.lines().find_map(|line| {
        let bare = line.strip_prefix('!');
        let (held, value) = bare.unwrap_or(line).split_once(' ')?;
        let value = match value {
            "\\n" => "\n",
            "\\t" => "\t",
            value => value,
        };
        (held == name).then(|| (value.to_string(), bare.is_some()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_cleaned_as_its_release_does() {
        let wan = [Step::Ftfy, Step::Unescape, Step::Spaces, Step::Strip];
        for (text, want) in [
            ("色调艳丽，过曝，静态", "色调艳丽,过曝,静态"),
            ("ＡＢＣ　１２３！", "ABC 123!"),
            ("ｶﾞﾗｽの“猫”", "ガラスの\"猫\""),
            ("한국어, 그대로", "한국어, 그대로"),
            ("it’s a ‘ﬁne’ day", "it's a 'fine' day"),
            ("salt &amp; pepper", "salt & pepper"),
            ("&amp;lt;b&amp;gt; &EACUTE;", "<b> É"),
            ("<i>a &amp; b</i>", "<i>a & b</i>"),
            ("&copy 2026 &notit;", "© 2026 ¬it;"),
            ("cafe\u{301}\u{feff} \u{1b}[31mred\u{1b}[0m", "café red"),
            ("a\r\nb\u{2028}c\u{92}s", "a b c's"),
            (" 👩\u{200d}🚀  flies ", "👩\u{200d}🚀 flies"),
        ] {
            assert_eq!(clean(text, &wan), want, "{text:?}");
        }
        assert_eq!(clean(" a  “b”\n", &[Step::Strip]), "a  “b”");
        assert_eq!(clean(" “b” ", &[]), " “b” ");
        assert_eq!(clean("a  b \n c\t", &[Step::Lines]), "a  b c ");
        let pairs = [("[IMG]", ""), (";", ",")].map(|(a, b)| (a.into(), b.into()));
        assert_eq!(clean("a[IMG]; b", &[Step::Replace(pairs.into())]), "a, b");
    }

    #[test]
    fn a_model_states_its_steps_or_none() {
        let steps = |clean: Value| stated(&serde_json::json!({"text": {"clean": clean}}));
        let said = steps(serde_json::json!(["ftfy", {"replace": [["a", "b"]]}]));
        assert_eq!(
            said,
            Ok(vec![
                Step::Ftfy,
                Step::Replace(vec![("a".into(), "b".into())])
            ])
        );
        assert_eq!(stated(&serde_json::json!({"text": {}})), Ok(vec![]));
        let why = steps(serde_json::json!(["scrub"])).unwrap_err();
        assert!(why.contains("text.clean") && why.contains("scrub"), "{why}");
    }

    #[test]
    fn a_line_after_markup_keeps_its_references() {
        assert_eq!(fixed("a &lt; b\n<i>\n&amp;"), "a < b\n<i>\n&amp;");
    }
}
