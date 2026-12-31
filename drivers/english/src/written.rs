//! What the lists do not read, written as they do: times, units, fractions,
//! addresses, and letters with marks on them.

use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// A unit after a number, one of it and more.
const UNITS: [(&str, &str, &str); 54] = [
    ("k", "thousand", "thousand"),
    ("M", "million", "million"),
    ("B", "billion", "billion"),
    ("bn", "billion", "billion"),
    ("mm", "millimeter", "millimeters"),
    ("cm", "centimeter", "centimeters"),
    ("m", "meter", "meters"),
    ("km", "kilometer", "kilometers"),
    ("ft", "foot", "feet"),
    ("yd", "yard", "yards"),
    ("mi", "mile", "miles"),
    ("mg", "milligram", "milligrams"),
    ("g", "gram", "grams"),
    ("kg", "kilogram", "kilograms"),
    ("oz", "ounce", "ounces"),
    ("lb", "pound", "pounds"),
    ("lbs", "pound", "pounds"),
    ("ml", "milliliter", "milliliters"),
    ("mL", "milliliter", "milliliters"),
    ("L", "liter", "liters"),
    ("ms", "millisecond", "milliseconds"),
    ("sec", "second", "seconds"),
    ("min", "minute", "minutes"),
    ("hr", "hour", "hours"),
    ("hrs", "hour", "hours"),
    ("Hz", "hertz", "hertz"),
    ("kHz", "kilohertz", "kilohertz"),
    ("MHz", "megahertz", "megahertz"),
    ("GHz", "gigahertz", "gigahertz"),
    ("KB", "kilobyte", "kilobytes"),
    ("kB", "kilobyte", "kilobytes"),
    ("MB", "megabyte", "megabytes"),
    ("GB", "gigabyte", "gigabytes"),
    ("TB", "terabyte", "terabytes"),
    ("W", "watt", "watts"),
    ("kW", "kilowatt", "kilowatts"),
    ("MW", "megawatt", "megawatts"),
    ("kWh", "kilowatt hour", "kilowatt hours"),
    ("V", "volt", "volts"),
    ("mAh", "milliamp hour", "milliamp hours"),
    ("dB", "decibel", "decibels"),
    ("mph", "mile per hour", "miles per hour"),
    ("km/h", "kilometer per hour", "kilometers per hour"),
    ("kph", "kilometer per hour", "kilometers per hour"),
    ("m/s", "meter per second", "meters per second"),
    ("°", "degree", "degrees"),
    ("°C", "degree Celsius", "degrees Celsius"),
    ("°F", "degree Fahrenheit", "degrees Fahrenheit"),
    ("m²", "square meter", "square meters"),
    ("km²", "square kilometer", "square kilometers"),
    ("cm³", "cubic centimeter", "cubic centimeters"),
    ("m³", "cubic meter", "cubic meters"),
    ("rpm", "R P M", "R P M"),
    ("fps", "frame per second", "frames per second"),
];
/// Words written short: what one is before a name, and elsewhere.
const SHORT: [(&str, &str, &str); 12] = [
    ("w/", "with", "with"),
    ("w/o", "without", "without"),
    ("CO2", "C O 2", "C O 2"),
    ("H2O", "H 2 O", "H 2 O"),
    ("St.", "Saint", "Street"),
    ("Mt.", "Mount", "Mount"),
    ("Ft.", "Fort", "feet"),
    ("Ave.", "Avenue", "Avenue"),
    ("Blvd.", "Boulevard", "Boulevard"),
    ("Rd.", "Road", "Road"),
    ("vs.", "versus", "versus"),
    ("vs", "versus", "versus"),
];

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
/// The Roman numbers of more than a letter, from 2 on; 5 and 10 are letters.
const ROMAN: [&str; 19] = [
    "II", "III", "IV", "", "VI", "VII", "VIII", "IX", "", "XI", "XII", "XIII", "XIV", "XV", "XVI",
    "XVII", "XVIII", "XIX", "XX",
];
/// What a file's name ends in.
const FILES: &str =
    "md txt py rs js ts json pdf html css csv jpg png zip exe sh cpp toml yaml yml wasm";
/// The letters of Cyrillic from а on and of Greek from α on, as English has them.
const CYRILLIC: [&str; 32] = [
    "a", "b", "v", "g", "d", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t",
    "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya",
];
const GREEK: [&str; 25] = [
    "a", "v", "g", "d", "e", "z", "i", "th", "i", "k", "l", "m", "n", "x", "o", "p", "r", "s", "s",
    "t", "y", "f", "ch", "ps", "o",
];

const PARTS: [(u32, &str, &str); 9] = [
    (2, "half", "halves"),
    (3, "third", "thirds"),
    (4, "quarter", "quarters"),
    (5, "fifth", "fifths"),
    (6, "sixth", "sixths"),
    (7, "seventh", "sevenths"),
    (8, "eighth", "eighths"),
    (9, "ninth", "ninths"),
    (10, "tenth", "tenths"),
];

/// `text` with no mark on a letter, and the letters English has not as those
/// it has.
pub fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.nfkd().filter(|&c| !is_combining_mark(c)) {
        match c {
            'ø' => out.push('o'),
            'Ø' => out.push('O'),
            'ł' => out.push('l'),
            'Ł' => out.push('L'),
            'đ' | 'ð' => out.push('d'),
            'Đ' | 'Ð' => out.push('D'),
            'ı' => out.push('i'),
            'æ' => out.push_str("ae"),
            'Æ' => out.push_str("Ae"),
            'œ' => out.push_str("oe"),
            'Œ' => out.push_str("Oe"),
            'ß' => out.push_str("ss"),
            'þ' => out.push_str("th"),
            c if c.is_alphabetic() && !c.is_ascii() => match other(c) {
                Some(letters) => out += &letters,
                None => out.push(c),
            },
            'Þ' => out.push_str("Th"),
            c => out.push(c),
        }
    }
    out
}

/// A Cyrillic or a Greek letter in English ones.
fn other(c: char) -> Option<String> {
    let low = c.to_lowercase().next()?;
    let at = |first: char| (low as usize).checked_sub(first as usize);
    let letters = (at('а').and_then(|at| CYRILLIC.get(at)))
        .or_else(|| at('α').and_then(|at| GREEK.get(at)))?;
    let mut chars = letters.chars();
    let first = chars.next().into_iter();
    Some(match c.is_uppercase() {
        true => first.flat_map(char::to_uppercase).chain(chars).collect(),
        false => letters.to_string(),
    })
}

/// A date in digits, the year's four first or last; the day before the month
/// where `british` or parted by points, but where that is no month.
fn dated(word: &str, british: bool) -> Option<String> {
    let mark = ['-', '/', '.']
        .into_iter()
        .find(|&mark| word.contains(mark))?;
    let parts: Vec<&str> = word.split(mark).collect();
    let digits = |part: &&str| part.bytes().all(|b| b.is_ascii_digit());
    let [a, b, c] = parts[..] else { return None };
    if !parts.iter().all(digits) {
        return None;
    }
    let (year, month, day) = match (a.len(), b.len(), c.len()) {
        (4, 1..=2, 1..=2) => (a, b, c),
        (1..=2, 1..=2, 4) => match british || mark == '.' {
            true => (c, b, a),
            false => (c, a, b),
        },
        _ => return None,
    };
    let (month, day): (usize, usize) = (month.parse().ok()?, day.parse().ok()?);
    let (month, day) = if month > 12 {
        (day, month)
    } else {
        (month, day)
    };
    let month = MONTHS.get(month.checked_sub(1)?)?;
    (1..=31)
        .contains(&day)
        .then(|| format!("{month} {}, {year}", nth(day)))
}

fn nth(day: usize) -> String {
    let end = match (day / 10, day % 10) {
        (1, _) => "th",
        (_, 1) => "st",
        (_, 2) => "nd",
        (_, 3) => "rd",
        _ => "th",
    };
    format!("{day}{end}")
}

/// The month `word` names, whole or cut short with a full stop.
fn month(word: &str) -> Option<&'static str> {
    let short = word.strip_suffix('.');
    let named = |name: &&str| {
        *name == word || short.is_some_and(|short| short.len() > 2 && name.starts_with(short))
    };
    MONTHS.into_iter().find(named)
}

/// Numbers with points between them (a version, an address), a file's name, or
/// a stretch of numbers.
fn pointed(word: &str) -> Option<String> {
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    if let Some((from, to)) = word.split_once('–') {
        return (number(from) && number(to)).then(|| format!("{from} to {to}"));
    }
    if let Some((name, end)) = word.rsplit_once('.')
        && name.len() > 1
        && FILES.split(' ').any(|file| file == end)
    {
        return Some(format!(
            "{name} dot {}",
            if end.len() < 4 {
                spread(end)
            } else {
                end.into()
            }
        ));
    }
    let (sign, rest) = match word.strip_prefix('v') {
        Some(rest) => ("version ", rest),
        None => ("", word),
    };
    let parts: Vec<&str> = rest.split('.').collect();
    (parts.len() > 2 && parts.iter().all(|part| digits(part)))
        .then(|| format!("{sign}{}", parts.join(" point ")))
}

const RAISED: &str = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻";
const LOWERED: &str = "₀₁₂₃₄₅₆₇₈₉";

/// `word` and the power it is raised to; a longer word's is its note's number.
fn raised(word: &str) -> Option<String> {
    let at = word.find(|c| RAISED.contains(c)).filter(|&at| at > 0)?;
    let (base, power) = word.split_at(at);
    if !power.chars().all(|c| RAISED.contains(c)) {
        return None;
    }
    let power = power
        .nfkd()
        .collect::<String>()
        .replace('\u{2212}', "minus ");
    let letters = base.chars().all(char::is_alphabetic);
    if letters && base.chars().count() > 3 {
        return Some(format!("{base} {power}"));
    }
    let base = if letters {
        spread(base)
    } else {
        base.to_string()
    };
    Some(match power.as_str() {
        "2" => format!("{base} squared"),
        "3" => format!("{base} cubed"),
        power => format!("{base} to the power of {power}"),
    })
}

/// A formula, `H₂O`: each letter by its name, its digits as a number.
fn lowered(word: &str) -> Option<String> {
    let low = |c: char| LOWERED.contains(c);
    if !word.contains(low) || !word.chars().all(|c| low(c) || c.is_ascii_alphabetic()) {
        return None;
    }
    let mut out = String::new();
    let mut digits = false;
    for c in word.chars() {
        if !out.is_empty() && !(digits && low(c)) {
            out.push(' ');
        }
        digits = low(c);
        out.extend(std::iter::once(c).nfkd().flat_map(char::to_uppercase));
    }
    Some(out)
}

/// The letters of `word` apart.
fn spread(word: &str) -> String {
    let letters: Vec<String> = word.chars().map(|c| c.to_uppercase().to_string()).collect();
    letters.join(" ")
}

fn number(text: &str) -> bool {
    let digits = |c: char| c.is_ascii_digit();
    text.starts_with(digits)
        && text.ends_with(digits)
        && text.chars().all(|c| digits(c) || matches!(c, '.' | ','))
}

/// `of` parts of `whole`, where that is a fraction.
fn fraction(of: &str, whole: &str) -> Option<String> {
    let (of, whole): (u32, u32) = (of.parse().ok()?, whole.parse().ok()?);
    let (_, one, more) = PARTS
        .iter()
        .find(|part| part.0 == whole && of < whole && of > 0)?;
    Some(format!("{of} {}", if of == 1 { one } else { more }))
}

/// A number with a fraction written in one sign, `1½`.
fn signed(word: &str) -> Option<String> {
    let sign = word.chars().next_back().filter(|c| !c.is_ascii())?;
    let parts: String = sign.nfkd().collect();
    let (of, whole) = parts.split_once('\u{2044}')?;
    let said = fraction(of, whole)?;
    let before = &word[..word.len() - sign.len_utf8()];
    match before {
        "" => Some(said),
        n if number(n) => Some(match said.strip_prefix("1 ") {
            Some(one) => format!("{n} and a {one}"),
            None => format!("{n} and {said}"),
        }),
        _ => None,
    }
}

/// A time of day, or how far one thing is to another (`16:9`).
fn clocked(word: &str) -> Option<String> {
    let (first, rest) = word.split_once(':')?;
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    if !digits(first) || first.len() > 2 || !rest.split(':').all(digits) {
        return None;
    }
    let bare = |part: &str| part.trim_start_matches('0').to_string();
    if rest.len() != 2 && !rest.contains(':') {
        return Some(format!("{first} to {rest}"));
    }
    let mut out = match bare(first).as_str() {
        "" => "zero".to_string(),
        hour => hour.to_string(),
    };
    for part in rest.split(':') {
        out += &match part {
            "00" if rest.len() == 2 => String::new(),
            "00" => " zero".into(),
            part if part.starts_with('0') => format!(" oh {}", bare(part)),
            part => format!(" {part}"),
        };
    }
    Some(out)
}

/// An address of a page or of a person.
fn address(word: &str) -> Option<String> {
    let bare = word.split_once("://").map_or(word, |(_, rest)| rest);
    let inner = |mark: char| bare.trim_matches(mark).contains(mark);
    let ends = bare
        .split(['/', '?', '#', ':'])
        .next()?
        .rsplit('.')
        .next()?;
    let site = inner('.') && ends.len() > 1 && ends.bytes().all(|b| b.is_ascii_lowercase());
    let named = bare.len() < word.len() || bare.starts_with("www.") || bare.contains('/');
    let tops = [
        "com", "org", "net", "io", "ai", "dev", "edu", "gov", "co", "uk", "app",
    ];
    if !site || !(named || bare.contains('@') || tops.contains(&ends)) {
        return None;
    }
    let mut out = String::new();
    let bare = bare
        .strip_prefix("www.")
        .map_or_else(|| bare.into(), |rest| format!("W W W.{rest}"));
    for c in bare.trim_end_matches('/').chars() {
        match c {
            '.' => out += " dot ",
            '/' => out += " slash ",
            '@' => out += " at ",
            '-' => out += " dash ",
            '_' => out += " underscore ",
            '?' => out += " question mark ",
            '=' => out += " equals ",
            '#' => out += " hash ",
            '&' => out += " and ",
            ':' => out += " colon ",
            '~' => out += " tilde ",
            c => out.push(c),
        }
    }
    Some(out)
}

/// The number `word` begins with and the unit after it.
fn measured(word: &str) -> Option<String> {
    let sign = word
        .chars()
        .next()
        .filter(|&c| crate::number::money(c.encode_utf8(&mut [0; 4])).is_some());
    let sign = sign.map_or(0, char::len_utf8);
    let at = word[sign..].find(|c: char| !c.is_ascii_digit() && !matches!(c, '.' | ',' | '-'))?;
    let (n, unit) = word.split_at(at + sign);
    let bare = n[sign..].strip_prefix('-').unwrap_or(&n[sign..]);
    number(bare).then(|| of_unit(n, unit)).flatten()
}

fn of_unit(n: &str, unit: &str) -> Option<String> {
    let (_, one, more) = UNITS.iter().find(|(sign, ..)| *sign == unit)?;
    Some(format!("{n} {}", if n == "1" { one } else { more }))
}

/// `word` up to its first full stop, that with it.
fn to_stop(word: &str) -> &str {
    let end = word.find('.').map_or(word.len(), |at| at + 1);
    match word[end..].contains(char::is_alphanumeric) {
        true => word,
        false if end == word.len() && !word.ends_with('.') => {
            word.trim_end_matches([',', ';', ':', '!', '?', ')'])
        }
        false => &word[..end],
    }
}

fn single(word: &str, british: bool) -> Option<String> {
    let (of, whole) = word.split_once('/').unwrap_or(("", ""));
    let sign = |sign: &str| match sign {
        "=" => Some("equals".to_string()),
        "*" => Some("times".into()),
        "<" => Some("less than".into()),
        ">" => Some("greater than".into()),
        _ => None,
    };
    (signed(word).or_else(|| clocked(word)))
        .or_else(|| sign(word))
        .or_else(|| dated(word, british))
        .or_else(|| fraction(of, whole))
        .or_else(|| measured(word))
        .or_else(|| raised(word))
        .or_else(|| lowered(word))
        .or_else(|| address(word))
        .or_else(|| pointed(word))
}

/// `text` with what the lists do not read written out, for the `british` accent
/// or the American.
pub fn out(text: &str, british: bool) -> String {
    let text = text.replace(['™', '®', '©', '\u{fe0f}'], "");
    let text = text.as_str();
    let mut said: Vec<String> = Vec::new();
    let mut last = "";
    for word in text.split_whitespace() {
        let from = word.len()
            - word
                .trim_start_matches(['(', '[', '"', '“', '\'', '‘'])
                .len();
        let body = &word[from..];
        let to =
            body.trim_end_matches([')', ']', '"', '”', '\'', '’', ',', ';', '!', '?', '.', ':']);
        let (open, close) = (&word[..from], &body[to.len()..]);
        let beside = number(last).then(|| of_unit(last, to));
        let hour = matches!(to, "AM" | "PM" | "am" | "pm")
            && last.starts_with(|c: char| c.is_ascii_digit());
        let whole = signed(to)
            .filter(|_| number(last))
            .map(|part| match part.strip_prefix("1 ") {
                Some(one) => format!("and a {one}"),
                None => format!("and {part}"),
            });
        if let Some(unit) = beside.flatten().or(whole) {
            let unit = unit
                .strip_prefix(last)
                .unwrap_or(&unit)
                .trim_start()
                .to_string();
            said.push(format!("{open}{unit}{close}"));
        } else if hour {
            said.push(format!(
                "{open}{}{close}",
                if to.starts_with(['A', 'a']) {
                    "a.m"
                } else {
                    "p.m"
                }
            ));
        } else if let Some((_, before, alone)) =
            SHORT.iter().find(|(short, ..)| *short == to_stop(body))
        {
            let rest = &text[word.as_ptr() as usize - text.as_ptr() as usize + word.len()..];
            let named = rest.trim_start().starts_with(char::is_uppercase);
            let after = body[to.len()..].trim_start_matches('.');
            said.push(format!(
                "{open}{}{after}",
                if named { before } else { alone }
            ));
        } else if let Some(name) = month(to_stop(body)).filter(|_| {
            let rest = &text[word.as_ptr() as usize - text.as_ptr() as usize + word.len()..];
            rest.trim_start().starts_with(|c: char| c.is_ascii_digit())
        }) {
            said.push(format!("{open}{name}"));
        } else if let Some(day) = (to.len() < 3 && month(last).is_some())
            .then(|| to.parse().ok().filter(|day| (1..=31).contains(day)))
            .flatten()
        {
            said.push(format!("{open}{}{close}", nth(day)));
        } else if let Some(at) = (!to.is_empty() && last.starts_with(char::is_uppercase))
            .then(|| ROMAN.iter().position(|roman| *roman == to))
            .flatten()
        {
            said.push(format!("{open}{}{close}", at + 2));
        } else if let Some(hash) = to.strip_prefix('#').filter(|rest| number(rest)) {
            said.push(format!("{open}number {hash}{close}"));
        } else if let Some(written) = single(to, british) {
            // (the hour on its own)
            let whole = to.ends_with(":00") && to.len() < 6;
            let day =
                text[word.as_ptr() as usize - text.as_ptr() as usize + word.len()..].trim_start();
            let day = ["AM", "PM", "am", "pm", "a.m", "p.m"]
                .iter()
                .any(|half| day.starts_with(half));
            let clock = if whole && !day { " o'clock" } else { "" };
            said.push(format!("{open}{written}{clock}{close}"));
        } else {
            said.push(word.replace('°', " degrees ").replace(['×'], " times "));
        }
        // (a month's own point is no sentence's end)
        last = if month(to_stop(body)).is_some() {
            to_stop(body)
        } else {
            to
        };
    }
    said.join(" ")
}
