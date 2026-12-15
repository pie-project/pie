//! A `tokenizer.json`'s regexes are Oniguruma's, as Hugging Face runs them.
//! They are compiled here by `fancy_regex`, which reads one form otherwise:
//! after an interval a `+` is possessive to it (`a{3}+` is `a{3}`, once) and
//! repeats the interval to Oniguruma (`(?:a{3})+`).

use std::borrow::Cow;

/// `pattern` spelled so `fancy_regex` reads it as Oniguruma does: each
/// interval a `+` follows grouped. A pattern without one is as it was.
pub(crate) fn as_fancy(pattern: &str) -> Cow<'_, str> {
    if !pattern.contains("}+") {
        return Cow::Borrowed(pattern);
    }
    let mut out = String::with_capacity(pattern.len() + 8);
    // Where in `out` the last whole atom starts, and each open group.
    let (mut atom, mut groups) = (0, Vec::new());
    let mut rest = pattern;
    while let Some(c) = rest.chars().next() {
        let taken = match c {
            '\\' => escape(rest),
            '[' => class(rest),
            '{' => interval(rest),
            _ => c.len_utf8(),
        };
        let (piece, after) = rest.split_at(taken);
        match c {
            '(' => {
                groups.push(out.len());
                out.push('(');
            }
            ')' => {
                atom = groups.pop().unwrap_or(atom);
                out.push(')');
            }
            '*' | '+' | '?' => out.push(c),
            '{' if taken > 1 => {
                out.push_str(piece);
                if after.starts_with('+') {
                    out.insert_str(atom, "(?:");
                    out.push(')');
                }
            }
            _ => {
                atom = out.len();
                out.push_str(piece);
            }
        }
        rest = after;
    }
    Cow::Owned(out)
}

/// The bytes of the escape `text` starts with, its braces or digits with it.
fn escape(text: &str) -> usize {
    let Some(kind) = text[1..].chars().next() else {
        return 1;
    };
    let head = 1 + kind.len_utf8();
    let tail = &text[head..];
    let close = match (kind, tail.chars().next()) {
        ('p' | 'P' | 'x', Some('{')) => tail.find('}'),
        ('k' | 'g', Some('<')) => tail.find('>'),
        ('x' | 'u', _) => {
            let most = if kind == 'x' { 2 } else { 4 };
            let digits = tail.bytes().take(most).take_while(u8::is_ascii_hexdigit);
            return head + digits.count();
        }
        _ => None,
    };
    head + close.map_or(0, |at| at + 1)
}

/// The bytes of the character class `text` starts with, those nested in it
/// included; a `]` first in one is its member.
fn class(text: &str) -> usize {
    let (mut at, mut depth) = (0, 0);
    while let Some(c) = text[at..].chars().next() {
        match c {
            '\\' => at += escape(&text[at..]),
            '[' => {
                depth += 1;
                at += 1;
                at += usize::from(text[at..].starts_with('^'));
                at += usize::from(text[at..].starts_with(']'));
            }
            ']' => {
                depth -= 1;
                at += 1;
                if depth == 0 {
                    return at;
                }
            }
            _ => at += c.len_utf8(),
        }
    }
    text.len()
}

/// The bytes of the interval `text` starts with, or of its `{` alone where
/// it starts none.
fn interval(text: &str) -> usize {
    let Some(end) = text.find('}') else {
        return 1;
    };
    let bounds = &text[1..end];
    let stated = bounds.starts_with(|c: char| c.is_ascii_digit())
        && bounds.bytes().all(|b| b.is_ascii_digit() || b == b',');
    if stated { end + 1 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::as_fancy;

    #[test]
    fn an_interval_a_plus_follows_is_grouped() {
        for (is, reads) in [
            (r"a{3}", r"a{3}"),
            (r"a++b{2}", r"a++b{2}"),
            (r"xa{3}+", r"x(?:a{3})+"),
            (
                r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)",
                r"\A\p{Nd}{1,2}(?=(?:\p{Nd}{3})+\z)",
            ),
            (r"[]a[b\]]]{2,}+c", r"(?:[]a[b\]]]{2,})+c"),
            (r"(?:é|(b)){1,2}+", r"(?:(?:é|(b)){1,2})+"),
            (r"é{2}+\{2}+", r"(?:é{2})+\{2}+"),
        ] {
            assert_eq!(as_fancy(is), reads);
            assert_eq!(as_fancy(reads), reads);
        }
    }
}
