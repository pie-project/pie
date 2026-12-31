//! Numbers written out as they are said: as cn2an's `transform` does, but where
//! an ear would hear it wrong (a time, a sum of money, a telephone number, a
//! hyphen that is no minus).

const DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

/// What a digit counts, from the last on.
const COUNTS: [&str; 16] = [
    "", "十", "百", "千", "万", "十", "百", "千", "亿", "十", "百", "千", "万", "十", "百", "千",
];

/// What two numbers with a dash between are a range before.
const MEASURES: &str = "斤克千公吨米厘毫升元角分个只条张块瓶杯份本辆台匹头位亩小秒天半";

/// `text`, its numbers in characters.
#[must_use]
pub fn written_out(text: &str) -> String {
    // (a full-width digit is one too, and any minus)
    let narrow = |c: char| match c {
        '０'..='９' => char::from_u32(c as u32 - 0xfee0).unwrap_or(c),
        '－' | '−' => '-',
        _ => c,
    };
    // (two hyphens are a dash)
    let text: String = text.chars().map(narrow).collect();
    let mut text: Vec<char> = text.replace("--", "—").chars().collect();
    for each in [
        thousands, time, money, spelt, range, date, part, percent, degrees, number,
    ] {
        text = replaced(&text, each);
    }
    text.into_iter().collect()
}

/// What is found where a text goes on, by the character before it: how many
/// characters, and what they are said as.
type Found = Option<(usize, String)>;

/// `text` with what `each` finds at a place in its stead.
fn replaced(text: &[char], each: fn(char, &[char]) -> Found) -> Vec<char> {
    let (mut out, mut at) = (Vec::with_capacity(text.len()), 0);
    while at < text.len() {
        let before = at.checked_sub(1).map_or(' ', |at| text[at]);
        match each(before, &text[at..]) {
            Some((len, said)) => {
                out.extend(said.chars());
                at += len;
            }
            None => {
                out.push(text[at]);
                at += 1;
            }
        }
    }
    out
}

/// How many digits `text` begins with.
fn digits(text: &[char]) -> usize {
    text.iter().take_while(|c| c.is_ascii_digit()).count()
}

/// How many characters of the number `text` begins with, a point in it.
fn decimal(text: &[char]) -> usize {
    let whole = digits(text);
    match digits(text.get(whole + 1..).unwrap_or_default()) {
        0 => whole,
        _ if whole == 0 || text[whole] != '.' => whole,
        more => whole + 1 + more,
    }
}

/// Whether `c` is of a name in Latin letters, or stands for one.
fn named(c: char) -> bool {
    c.is_ascii_alphabetic() || ('\u{e000}'..='\u{f8ff}').contains(&c)
}

/// `1,500`, its thousands together.
fn thousands(before: char, text: &[char]) -> Found {
    let mut at = digits(text);
    if !(1..=3).contains(&at) || before.is_ascii_digit() || ".,".contains(before) {
        return None;
    }
    let mut number: String = text[..at].iter().collect();
    while text.get(at) == Some(&',') && digits(&text[at + 1..]) == 3 {
        number.extend(&text[at + 1..at + 4]);
        at += 4;
    }
    (number.len() > 3).then_some((at, number))
}

/// `12:30`, and `12:30:45`.
fn time(before: char, text: &[char]) -> Found {
    let mut at = digits(text);
    let within = |of: &[char], most: u32| {
        let of: String = of.iter().collect();
        of.parse::<u32>().is_ok_and(|n| n < most)
    };
    if at > 2 || !within(&text[..at], 25) || before.is_ascii_digit() || ":：.".contains(before) {
        return None;
    }
    let mut out = counted(&text[..at])? + "点";
    for unit in ["分", "秒"] {
        let Some((':' | '：', rest)) = text[at..].split_first().map(|(c, rest)| (*c, rest)) else {
            break;
        };
        if digits(rest) != 2 || !within(&rest[..2], 60) {
            return None;
        }
        let last = !matches!(text.get(at + 3), Some(':' | '：'));
        // (on the hour no minutes are told)
        if !last || rest[..2] != ['0', '0'] || unit == "秒" {
            out += if rest[0] == '0' { "零" } else { "" };
            out += &counted(&rest[..2])
                .filter(|said| said != "零")
                .unwrap_or_default();
            out += unit;
        }
        at += 3;
    }
    (at > 2 && !text.get(at).is_some_and(char::is_ascii_digit)).then_some((at, out))
}

/// `¥100`: the money after its number.
fn money(_: char, text: &[char]) -> Found {
    let (_, money) = [
        ('¥', "元"),
        ('￥', "元"),
        ('$', "美元"),
        ('＄', "美元"),
        ('€', "欧元"),
    ]
    .into_iter()
    .find(|(sign, _)| text.first() == Some(sign))?;
    let gap = usize::from(text.get(1) == Some(&' '));
    let rest = &text[1 + gap..];
    let n = decimal(rest);
    let of = n + rest[n..]
        .iter()
        .take_while(|c| "十百千万亿".contains(**c))
        .count();
    let told = rest[of..].starts_with(&['元']) || rest[of..].starts_with(&['美', '元']);
    let said: String = rest[..of].iter().collect();
    (n > 0).then(|| (1 + gap + of, said + if told { "" } else { money }))
}

/// A number that is no count, a digit at a time: a mobile telephone's (its 1
/// said yāo), and one that begins with 0, with what a hyphen adds to it.
fn spelt(before: char, text: &[char]) -> Found {
    let mut at = digits(text);
    let mobile = at == 11 && text[0] == '1';
    let next = text.get(at).copied().unwrap_or(' ');
    let counts = "年月日号时点分秒元个人%％℃/.:：".contains(next);
    if before.is_ascii_digit() || ".,/".contains(before) || counts {
        return None;
    }
    if !mobile && (at < 2 || text[0] != '0') {
        return None;
    }
    while text.get(at) == Some(&'-') && digits(&text[at + 1..]) > 0 {
        at += 1 + digits(&text[at + 1..]);
    }
    let said = |&c: &char| match c {
        '-' => ' ',
        '1' if mobile => '幺',
        c => digit(c),
    };
    Some((at, text[..at].iter().map(said).collect()))
}

/// `3-5` before a measure.
fn range(_: char, text: &[char]) -> Found {
    let one = decimal(text);
    let rest = text[one..].strip_prefix(&['-']).filter(|_| one > 0)?;
    let other = decimal(rest);
    let measured = rest.get(other).is_some_and(|&c| match c {
        '厘' | '毫' => {
            rest[other + 1..].starts_with(&['米']) || rest[other..].starts_with(&['毫', '升'])
        }
        '千' => rest[other + 1..].starts_with(&['克']),
        '公' => (rest.get(other + 1)).is_some_and(|c| "斤里".contains(*c)),
        '小' => rest[other + 1..].starts_with(&['时']),
        _ => MEASURES.contains(c),
    });
    if other == 0 || !measured {
        return None;
    }
    let (from, to) = (counted(&text[..one])?, counted(&rest[..other])?);
    Some((one + 1 + other, format!("{from}到{to}")))
}

/// `2024年3月5日`, or some of it: a year a digit at a time.
fn date(_: char, text: &[char]) -> Found {
    let (mut at, mut out) = (0, String::new());
    for (unit, lengths) in [('年', 2..=4), ('月', 1..=2), ('日', 1..=2)] {
        let n = digits(&text[at..]);
        if lengths.contains(&n) && text.get(at + n) == Some(&unit) {
            let number = &text[at..at + n];
            match unit {
                '年' => out.extend(number.iter().map(|&c| digit(c))),
                _ => out += &counted(number)?,
            }
            out.push(unit);
            at += n + 1;
        }
    }
    (at > 0).then_some((at, out))
}

/// `1/3`.
fn part(_: char, text: &[char]) -> Found {
    let one = digits(text);
    let rest = text[one..].strip_prefix(&['/']).filter(|_| one > 0)?;
    let other = digits(rest);
    let (of, all) = (counted(&text[..one])?, counted(&rest[..other])?);
    Some((one + 1 + other, format!("{all}分之{of}")))
}

/// `30%`.
fn percent(before: char, text: &[char]) -> Found {
    let (len, said) = number(before, text)?;
    (matches!(text.get(len), Some('%' | '％'))).then(|| (len + 1, format!("百分之{said}")))
}

/// `30℃`.
fn degrees(before: char, text: &[char]) -> Found {
    let (len, said) = number(before, text).filter(|(len, _)| text.get(*len) == Some(&'℃'))?;
    // (what is under nought is said so)
    let said = match said.strip_prefix('负') {
        Some(under) => format!("零下{under}"),
        None => said,
    };
    Some((len + 1, said + "摄氏度"))
}

/// `-1.5`, as it is where it is past what is counted: no minus after a name
/// (`GPT-4`) or another number.
fn number(before: char, text: &[char]) -> Found {
    let minus = text[0] == '-' && !named(before) && !before.is_ascii_digit();
    let sign = usize::from(minus);
    let len = sign + decimal(&text[sign..]);
    if len == sign {
        return None;
    }
    let said = match counted(&text[sign..len]) {
        Some(said) => format!("{}{said}", ["", "负"][sign]),
        None => text[..len].iter().collect(),
    };
    Some((len, said))
}

fn digit(c: char) -> char {
    DIGITS[c.to_digit(10).unwrap_or_default() as usize]
}

/// `number` counted, none where it is none or past what is counted.
fn counted(number: &[char]) -> Option<String> {
    let mut parts = number.split(|&c| c == '.');
    let whole: String = parts.next()?.iter().collect();
    let digits = whole.trim_start_matches('0');
    let n = digits.len();
    if whole.is_empty() || n > COUNTS.len() {
        return None;
    }
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        let left = n - i - 1;
        if c != '0' {
            out.push(digit(c));
            out += COUNTS[left];
            continue;
        }
        if left.is_multiple_of(4) {
            out.push('零');
            out += COUNTS[left];
        }
        if !out.ends_with('零') {
            out.push('零');
        }
    }
    for (from, to) in [
        ("零零", "零"),
        ("零万", "万"),
        ("零亿", "亿"),
        ("亿万", "亿"),
    ] {
        out = out.replace(from, to);
    }
    let mut said: Vec<char> = out.trim_matches('零').chars().collect();
    // (no zero after 万 or 亿 before a full thousand)
    let mut i = 0;
    while i + 3 < said.len() {
        if "万亿".contains(said[i]) && said[i + 1] == '零' && said[i + 3] == '千' {
            said.remove(i + 1);
            i += 2;
        }
        i += 1;
    }
    if said.starts_with(&['一', '十']) {
        said.remove(0);
    }
    if said.is_empty() {
        said.push('零');
    }
    if let Some(after) = parts.next() {
        said.push('点');
        said.extend(after.iter().take(16).map(|&c| digit(c)));
    }
    Some(said.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::written_out;

    /// As cn2an 0.5.24 writes them.
    #[test]
    fn a_number_is_written_as_it_is_said() {
        for (text, want) in [
            ("2024年3月15日", "二零二四年三月十五日"),
            ("3.5公斤，25元", "三点五公斤，二十五元"),
            ("30℃，30%", "三十摄氏度，百分之三十"),
            ("1/3的人，10-20个", "三分之一的人，十到二十个"),
            ("10005，0，03月05日", "一万零五，零，三月五日"),
            ("99999999999999999", "99999999999999999"),
        ] {
            assert_eq!(written_out(text), want, "{text}");
        }
    }

    /// As an ear wants them, where cn2an does otherwise.
    #[test]
    fn a_number_that_is_no_count_is_not_counted() {
        for (text, want) in [
            ("GPT-4，3-5", "GPT-四，三-五"),
            ("13800138000", "幺三八零零幺三八零零零"),
            ("010-62345678，007", "零一零 六二三四五六七八，零零七"),
            ("-5℃，-3.5", "零下五摄氏度，负三点五"),
            ("我--我", "我—我"),
            ("12:30到8:05", "十二点三十分到八点零五分"),
            ("9:00，比分3:2", "九点，比分三:二"),
            ("08:30:15", "八点三十分十五秒"),
            ("¥100，¥3.5万，¥20元", "一百元，三点五万元，二十元"),
            ("1,500人，$20", "一千五百人，二十美元"),
        ] {
            assert_eq!(written_out(text), want, "{text}");
        }
    }
}
