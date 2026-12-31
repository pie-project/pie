//! Text in words, as a tagger reads them, and a word in the parts the lists
//! are asked of.

const OPENS: &str = "“\"‘'([{<«…*_~=#$£€¥₹@%&+—–-/\\|";
const CLOSES: &str = "”\"’')]}>»…*_~=%&+—–-/\\|,;:!?.$£€@#";
/// The words a full stop belongs to.
const CUT: &str = "mr mrs ms dr st jr sr prof rev gen col capt lt sgt gov sen rep hon vs etc inc ltd co corp jan feb mar apr jun jul aug sep sept oct nov dec no vol fig approx dept est ave blvd rd mt ft";
const JOINED: [&str; 7] = ["n't", "'ll", "'re", "'ve", "'s", "'m", "'d"];

pub struct Word<'t> {
    pub text: &'t str,
    /// Whether a space follows it.
    pub spaced: bool,
}

/// Whether the full stop `word` ends in is its own.
fn stops(word: &str) -> bool {
    let bare = &word[..word.len() - 1];
    let one = bare.chars().count() == 1 && bare.chars().all(char::is_alphabetic);
    one || bare.contains('.')
        && bare
            .split('.')
            .all(|part| part.chars().count() < 3 && part.chars().all(char::is_alphabetic))
        || CUT.split(' ').any(|cut| cut == bare.to_lowercase())
}

/// Where a word's last part ends short of `word`'s end: a mark, or what is
/// joined to it.
fn closing(word: &str) -> Option<usize> {
    let last = word.chars().next_back()?;
    if word.ends_with("...") {
        return Some(word.len() - 3);
    }
    if CLOSES.contains(last) && !(last == '.' && stops(word)) {
        return Some(word.len() - last.len_utf8());
    }
    let low = word.to_lowercase().replace('’', "'");
    let joined = JOINED
        .iter()
        .find(|end| low.ends_with(*end) && low.len() > end.len())?;
    let count = joined.chars().count();
    Some(word.char_indices().rev().nth(count - 1)?.0)
}

/// The words of `text`, each of its marks one.
pub fn words(text: &str) -> Vec<Word<'_>> {
    let mut out = Vec::new();
    for run in text.split_whitespace() {
        let mut rest = run;
        while let Some(c) = rest.chars().next().filter(|&c| OPENS.contains(c)) {
            let signed = c == '-' && rest[1..].starts_with(|c: char| c.is_ascii_digit());
            if signed || rest.len() == c.len_utf8() {
                break;
            }
            let n = if rest.starts_with("...") {
                3
            } else {
                c.len_utf8()
            };
            out.push(Word {
                text: &rest[..n],
                spaced: false,
            });
            rest = &rest[n..];
        }
        let mut ends = Vec::new();
        while let Some(at) = closing(rest).filter(|&at| at > 0) {
            ends.push(&rest[at..]);
            rest = &rest[..at];
        }
        within(rest, &mut out);
        out.extend(ends.into_iter().rev().map(|text| Word {
            text,
            spaced: false,
        }));
        if let Some(last) = out.last_mut() {
            last.spaced = true;
        }
    }
    out
}

/// `word` parted at the marks within it.
fn within<'t>(word: &'t str, out: &mut Vec<Word<'t>>) {
    let mut from = 0;
    let mut before: Option<char> = None;
    let mut chars = word.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let next = chars.peek().map(|&(_, c)| c);
        let letters = |c: Option<char>| c.is_some_and(char::is_alphabetic);
        let parts = match c {
            '—' | '–' | '…' | '“' | '”' | '"' | '(' | ')' | '[' | ']' | ';' | '!' | '?' => {
                true
            }
            '-' | '/' | ',' | ':' | '=' | '<' | '>' | '~' => letters(before) && letters(next),
            '.' => before.is_some_and(char::is_lowercase) && next.is_some_and(char::is_uppercase),
            _ => false,
        };
        if parts {
            let marks = [&word[from..at], &word[at..at + c.len_utf8()]];
            let marks = marks.into_iter().filter(|text| !text.is_empty());
            out.extend(marks.map(|text| Word {
                text,
                spaced: false,
            }));
            from = at + c.len_utf8();
        }
        before = Some(c);
    }
    if from < word.len() {
        let text = &word[from..];
        out.push(Word {
            text,
            spaced: false,
        });
    }
}

fn quote(c: char) -> bool {
    matches!(c, '\'' | '‘' | '’')
}

/// The digits from `at` on, with the points and commas within them.
fn digits(chars: &[char], mut at: usize) -> usize {
    let digit = |i: usize| chars.get(i).is_some_and(char::is_ascii_digit);
    let point = |i: usize| chars.get(i).is_some_and(|&c| c == '.' || c == ',');
    loop {
        at += match () {
            () if digit(at) => 1,
            () if point(at) && digit(at + 1) => 2,
            () => return at,
        };
    }
}

/// The parts of `word`: each run of letters (parted where a small one is
/// followed by a capital), of digits or of hyphens, and each other mark.
pub fn parts(word: &str) -> Vec<String> {
    let chars: Vec<char> = word.chars().collect();
    let is = |i: usize, kind: fn(char) -> bool| chars.get(i).is_some_and(|&c| kind(c));
    let run = |mut i: usize, kind: fn(char) -> bool| {
        while is(i, kind) {
            i += 1;
        }
        i
    };
    let (mut at, mut out) = (0, Vec::new());
    while at < chars.len() {
        let signed = at == 0 && chars[0] == '-' && digits(&chars, 1) > 1;
        let end = match chars[at] {
            c if quote(c) => {
                let end = run(at, quote);
                // (one within a word is read with neither side)
                if at > 0 && end < chars.len() && end == at + 1 {
                    at = end;
                    continue;
                }
                end
            }
            '-' if signed => digits(&chars, 1),
            '-' | '_' => run(at, |c| matches!(c, '-' | '_')),
            _ if digits(&chars, at) > at => digits(&chars, at),
            c if c.is_alphabetic() => {
                let capitals = is(at, char::is_uppercase)
                    && is(at + 1, char::is_uppercase)
                    && is(at + 2, char::is_lowercase);
                let letters = run(at, char::is_alphabetic);
                let turn = (at..letters)
                    .find(|&i| is(i, char::is_lowercase) && is(i + 1, char::is_uppercase));
                match turn {
                    _ if capitals => at + 1,
                    Some(turn) => turn + 1,
                    None => {
                        let mut end = letters;
                        while is(end, quote) && is(end + 1, char::is_alphabetic) {
                            end += 2;
                        }
                        end
                    }
                }
            }
            _ => at + 1,
        };
        out.push(chars[at..end].iter().collect());
        at = end;
    }
    out
}
