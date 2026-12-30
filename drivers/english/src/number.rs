//! Numbers in words, as num2words writes them and misaki reads those.

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const THOUSANDS: [&str; 6] = [
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
];

/// What a sign's money is counted in: its unit and what a hundred of make one.
pub fn money(sign: &str) -> Option<(&'static str, &'static str)> {
    Some(match sign {
        "$" => ("dollar", "cent"),
        "£" => ("pound", "pence"),
        "€" => ("euro", "cent"),
        "¥" => ("yen", "sen"),
        "₹" => ("rupee", "paisa"),
        _ => return None,
    })
}

type Words = Vec<String>;

fn push(out: &mut Words, word: &str) {
    out.push(word.to_string());
}

/// `n` counted.
pub fn counted(n: u64, out: &mut Words) {
    if n < 20 {
        return push(out, ONES[n as usize]);
    }
    if n < 100 {
        push(out, TENS[n as usize / 10]);
        if !n.is_multiple_of(10) {
            counted(n % 10, out);
        }
        return;
    }
    let (size, name) = match n {
        ..1000 => (100, "hundred"),
        _ => {
            let at = n.ilog10() / 3;
            (1000u64.pow(at), THOUSANDS[at as usize - 1])
        }
    };
    counted(n / size, out);
    push(out, name);
    if !n.is_multiple_of(size) {
        counted(n % size, out);
    }
}

/// `n` as the one in a row it is.
fn ordered(n: u64, out: &mut Words) {
    counted(n, out);
    let last = out.last_mut().expect("a number has a word");
    *last = match last.as_str() {
        "one" => "first".into(),
        "two" => "second".into(),
        "three" => "third".into(),
        "five" => "fifth".into(),
        "eight" => "eighth".into(),
        "nine" => "ninth".into(),
        "twelve" => "twelfth".into(),
        ten if ten.ends_with('y') => format!("{}ieth", &ten[..ten.len() - 1]),
        other => format!("{other}th"),
    };
}

/// `n`, a year.
fn dated(n: u64, out: &mut Words) {
    let (high, low) = (n / 100, n % 100);
    if high.is_multiple_of(10) && low < 10 {
        return counted(n, out);
    }
    counted(high, out);
    match low {
        0 => push(out, "hundred"),
        1..10 => {
            push(out, "oh");
            counted(low, out);
        }
        _ => counted(low, out),
    }
}

fn each(digits: &str, out: &mut Words) {
    for d in digits.bytes().filter(u8::is_ascii_digit) {
        push(out, ONES[usize::from(d - b'0')]);
    }
}

fn whole(digits: &str, out: &mut Words, say: impl Fn(u64, &mut Words)) {
    match digits.parse() {
        Ok(n) => say(n, out),
        Err(_) => each(digits, out),
    }
}

/// The words of `digits` (with their commas and points) and the `ending` put
/// to them; `leads` where nothing is written against them before.
pub fn said(digits: &str, ending: &str, leads: bool, currency: Option<&str>) -> Words {
    let mut out = Vec::new();
    let plain = digits.replace(',', "");
    let pure = digits.bytes().all(|b| b.is_ascii_digit());
    let points = plain.matches('.').count();
    let money = currency.and_then(money);
    if ["st", "nd", "rd", "th"].contains(&ending) && points == 0 {
        whole(&plain, &mut out, ordered);
    } else if pure && digits.len() > 1 && digits.starts_with('0') {
        each(digits, &mut out);
    } else if pure && digits.len() == 4 && money.is_none() {
        whole(digits, &mut out, dated);
    } else if !leads && points == 0 {
        match plain.as_bytes() {
            [b'0', ..] | [_, _, _, _, ..] => each(&plain, &mut out),
            [_, middle, last] if [*middle, *last] != *b"00" => {
                each(&plain[..1], &mut out);
                match middle {
                    b'0' => {
                        push(&mut out, "O");
                        each(&plain[2..], &mut out);
                    }
                    _ => whole(&plain[1..], &mut out, counted),
                }
            }
            _ => whole(&plain, &mut out, counted),
        }
    } else if points > 1 || !leads {
        for part in plain.split('.').filter(|part| !part.is_empty()) {
            let round = part[1..].bytes().all(|b| b == b'0');
            match part.starts_with('0') || (part.len() != 2 && !round) {
                true => each(part, &mut out),
                false => whole(part, &mut out, counted),
            }
        }
    } else if let (Some((unit, part)), true) =
        (money, plain.split('.').nth(1).is_none_or(|c| c.len() < 3))
    {
        let (units, parts) = plain.split_once('.').unwrap_or((&plain, ""));
        let parts = if parts.len() == 1 {
            format!("{parts}0")
        } else {
            parts.into()
        };
        let none = |n: &str| n.bytes().all(|b| b == b'0');
        let count = |n: &str, unit: &str, out: &mut Words| {
            whole(n, out, counted);
            let one = n.trim_start_matches('0') == "1"
                || matches!(unit, "pence" | "yen" | "sen" | "paisa");
            out.push(if one { unit.into() } else { format!("{unit}s") });
        };
        if !none(units) || none(&parts) {
            count(if units.is_empty() { "0" } else { units }, unit, &mut out);
            if !none(&parts) {
                push(&mut out, "and");
            }
        }
        if !none(&parts) {
            count(&parts, part, &mut out);
        }
    } else if let Some((units, parts)) = plain.split_once('.') {
        if !units.is_empty() {
            whole(units, &mut out, counted);
        }
        if !parts.is_empty() {
            push(&mut out, "point");
            each(parts, &mut out);
        }
    } else {
        whole(&plain, &mut out, counted);
    }
    out
}
