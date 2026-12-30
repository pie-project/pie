//! A text as it is said, in the phonemes a model reads that is told no text: a
//! language an arm of [`said`], each by a reader of its own.

use inferlet::Result;

/// A word, or a mark, as it is said.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Said {
    pub phonemes: String,
    /// Whether a space follows it.
    pub spaced: bool,
}

/// `text` as it is said in `language`, a paragraph at a time; none where that is
/// not read here.
///
/// # Errors
///
/// The language's words are not there, or do not read.
pub async fn said(language: &str, text: &str) -> Result<Option<Vec<Vec<Said>>>> {
    let lines = text.lines();
    Ok(Some(match language {
        "en-us" | "en-gb" => {
            let file = format!("english-{}.bin", &language[3..]);
            let packed = crate::shipped(&file).await?;
            let reader = english::Reader::of(&packed, language == "en-gb")
                .ok_or_else(|| format!("`{file}` does not read"))?;
            let word = |(phonemes, spaced)| Said { phonemes, spaced };
            lines
                .map(|line| reader.read(line).into_iter().map(word).collect())
                .collect()
        }
        "zh" => {
            let packed = crate::shipped(crate::chinese::DICTIONARY).await?;
            let reader = pinyin::Reader::unpacked(&packed).map_err(|why| why.to_string())?;
            beside_names(text, 0, None, |line| reader.said(line)).await?
        }
        "ja" => {
            let packed = crate::shipped(crate::flow::DICTIONARY).await?;
            let reader = kana::Dictionary::unpacked(&packed).map_err(|why| why.to_string())?;
            beside_names(text, 1, Some(kana::loaned), |line| reader.said(line)).await?
        }
        _ => return Ok(None),
    }))
}

/// A measure in Latin letters after a number, in Chinese and in Japanese.
const MEASURES: [(&str, [&str; 2]); 6] = [
    ("km", ["公里", "キロメートル"]),
    ("kg", ["公斤", "キログラム"]),
    ("cm", ["厘米", "センチメートル"]),
    ("mm", ["毫米", "ミリメートル"]),
    ("m", ["米", "メートル"]),
    ("g", ["克", "グラム"]),
];

/// `line`, each measure after a number of it in words, the `of`th of
/// [`MEASURES`]' languages.
fn measured(line: &str, of: usize) -> String {
    let mut out = String::new();
    let mut rest = line;
    while let Some(c) = rest.chars().next() {
        let word = rest.find(|c: char| !c.is_ascii_alphabetic());
        let word = &rest[..word.unwrap_or(rest.len())];
        let counted = out
            .trim_end_matches(' ')
            .ends_with(|c: char| c.is_ascii_digit());
        let measure = MEASURES.iter().find(|(name, _)| counted && *name == word);
        if let Some((_, said)) = measure {
            out.truncate(out.trim_end_matches(' ').len());
            out += said[of];
        }
        let len = if word.is_empty() {
            c.len_utf8()
        } else {
            word.len()
        };
        if measure.is_none() {
            out += &rest[..len];
        }
        rest = &rest[len..];
    }
    out
}

/// The first of the characters that stand for a line's names, one each.
const NAMES: char = '\u{e000}';

/// `text`, a paragraph at a time, as `read` says it, and the names in Latin
/// letters in it as the American English reader does, `loaned` the words of one
/// that are not spelt; `language` is that of [`MEASURES`].
async fn beside_names(
    text: &str,
    language: usize,
    loaned: Option<fn(&str, &str) -> String>,
    read: impl Fn(&str) -> Vec<(String, bool)>,
) -> Result<Vec<Vec<Said>>> {
    let lines: Vec<(String, Vec<String>)> = (text.lines())
        .map(|line| names(&measured(line, language)))
        .collect();
    let packed = match lines.iter().any(|(_, names)| !names.is_empty()) {
        true => crate::shipped("english-us.bin").await?,
        false => Vec::new(),
    };
    let english = english::Reader::of(&packed, false);
    let word = |(phonemes, spaced)| Said { phonemes, spaced };
    let name = |name: &str| -> Vec<Said> {
        let said = english.as_ref().map(|by| {
            let letter = |c: char| match c {
                // (no article here)
                'A' => "ˈA".to_string(),
                _ => by
                    .read(&c.to_string())
                    .into_iter()
                    .map(|(said, _)| said)
                    .collect(),
            };
            let read = |name: &str| by.read(&spelled(name, letter)).into_iter().map(word);
            let Some(loaned) = loaned else {
                return whole(read(name).collect());
            };
            let words = name.split(' ').map(|name| {
                let said = joined(&read(name).collect::<Vec<_>>());
                let phonemes = if is_spelt(name) {
                    said
                } else {
                    loaned(name, &said)
                };
                Said {
                    phonemes,
                    spaced: true,
                }
            });
            whole(words.collect())
        });
        said.unwrap_or_default()
    };
    Ok((lines.iter())
        .map(|(line, names)| {
            let names: Vec<Vec<Said>> = names.iter().map(|of| name(of)).collect();
            woven(read(line).into_iter().map(word).collect(), &names)
        })
        .collect())
}

fn is_latin(c: char) -> bool {
    c.is_alphabetic() && c < '\u{250}'
}

/// `line` with one character for each name in Latin letters in it (its words
/// with a space, a hyphen, an `&` or an apostrophe between two), and the names.
fn names(line: &str) -> (String, Vec<String>) {
    let stands = |at: usize| char::from_u32(NAMES as u32 + at as u32).filter(|c| *c <= '\u{f8ff}');
    // (a full-width letter is one too; what stands for a name is none of a text)
    let line: Vec<char> = (line.replace("°C", "℃").chars())
        .filter(|c| !(NAMES..='\u{f8ff}').contains(c))
        .map(|c| match c {
            'Ａ'..='Ｚ' | 'ａ'..='ｚ' => char::from_u32(c as u32 - 0xfee0).unwrap_or(c),
            _ => c,
        })
        .collect();
    let (mut out, mut names, mut at) = (String::new(), Vec::new(), 0);
    while at < line.len() {
        let Some(stand) = stands(names.len()).filter(|_| is_latin(line[at])) else {
            out.push(line[at]);
            at += 1;
            continue;
        };
        let mut end = at;
        while end < line.len() && is_latin(line[end])
            || " -&'’".contains(*line.get(end).unwrap_or(&'\0'))
                && line.get(end + 1).copied().is_some_and(is_latin)
        {
            end += 1;
        }
        names.push(line[at..end].iter().collect());
        out.push(stand);
        at = end;
    }
    (out, names)
}

/// The most phonemes of a name: a run past them is a passage.
const LONGEST: usize = 100;

/// The words of a name as one, so that no piece of a long text ends within it.
fn whole(name: Vec<Said>) -> Vec<Said> {
    let phonemes = joined(&name);
    match phonemes.chars().count() {
        0 => Vec::new(),
        1..=LONGEST => vec![Said {
            phonemes,
            spaced: false,
        }],
        _ => name,
    }
}

/// Whether `word` is said letter by letter.
fn is_spelt(word: &str) -> bool {
    let capitals = word.len() <= 3 && word.chars().all(|c| c.is_ascii_uppercase());
    capitals || word.len() == 1 && word.is_ascii()
}

/// `name` as the English reader is told it: a letter alone, or two or three
/// capitals (IT, USB), each `letter`'s name and never a word, the last stressed.
fn spelled(name: &str, letter: impl Fn(char) -> String) -> String {
    let word = |word: &str| {
        if !is_spelt(word) {
            return word.to_string();
        }
        let count = word.len();
        let said: String = (word.to_ascii_uppercase().chars().enumerate())
            .map(|(i, c)| match i + 1 == count {
                true => letter(c),
                false => letter(c).replace('ˈ', "ˌ"),
            })
            .collect();
        format!("[{word}](/{said}/)")
    };
    name.split(' ').map(word).collect::<Vec<_>>().join(" ")
}

/// `said` with each of `names` where its character stands, apart from the words
/// beside it.
fn woven(said: Vec<Said>, names: &[Vec<Said>]) -> Vec<Said> {
    let mut out: Vec<Said> = Vec::new();
    let mut named = false;
    for word in said {
        let mut chars = word.phonemes.chars();
        let of = match (chars.next(), chars.next()) {
            (Some(c), None) if c >= NAMES => names.get((c as u32 - NAMES as u32) as usize),
            _ => None,
        };
        let opens = |word: &Said| matches!(word.phonemes.as_str(), "“" | "«" | "(" | "[");
        let sounds = word.phonemes.chars().any(char::is_alphabetic);
        if (of.is_some() || named && sounds)
            && let Some(last) = out.last_mut().filter(|last| !opens(last))
        {
            last.spaced = true;
        }
        named = of.is_some();
        match of {
            Some(of) => {
                out.extend(of.iter().cloned());
                if let Some(last) = out.last_mut() {
                    last.spaced = word.spaced;
                }
            }
            None => out.push(word),
        }
    }
    out
}

/// `phonemes` as they are given, in the words and marks they may be cut at:
/// [`joined`], they are what they were.
#[must_use]
pub fn given(phonemes: &str) -> Vec<Said> {
    let word = |word: &str| match word.strip_suffix(' ') {
        Some(word) if !word.is_empty() => Said {
            phonemes: word.into(),
            spaced: true,
        },
        _ => Said {
            phonemes: word.into(),
            spaced: false,
        },
    };
    let mark = |c: char| ".!?…:;,—".contains(c);
    (phonemes.split_inclusive(' '))
        .flat_map(|run| {
            let (said, marks) = run.split_at(run.find(mark).unwrap_or(run.len()));
            [said, marks]
        })
        .filter(|run| !run.is_empty())
        .map(word)
        .collect()
}

/// What `said` is said as.
#[must_use]
pub fn joined(said: &[Said]) -> String {
    let mut out = String::new();
    for word in said {
        out += &word.phonemes;
        out.extend((word.spaced && !out.ends_with(' ')).then_some(' '));
    }
    out.trim().to_string()
}

/// `said` in pieces of at most `most` phonemes, each ended where the last
/// sentence in it does, else its last clause, else its last word.
#[must_use]
pub fn pieces(said: &[Said], most: usize) -> Vec<&[Said]> {
    let count = |said: &[Said]| joined(said).chars().count();
    let (mut out, mut from) = (Vec::new(), 0);
    for to in 1..=said.len() {
        if to - from < 2 || count(&said[from..to]) <= most {
            continue;
        }
        let held = &said[from..to - 1];
        let end = [".!?…", ":;", ",—"].iter().find_map(|marks| {
            let last = |word: &Said| word.phonemes.len() < 4 && marks.contains(&word.phonemes);
            let at = held
                .iter()
                .rposition(|word| !word.phonemes.is_empty() && last(word))?
                + 1;
            let closes = |word: &&Said| matches!(word.phonemes.as_str(), ")" | "”");
            let at = at + usize::from(held.get(at).filter(closes).is_some());
            (count(&said[from + at..to]) <= most).then_some(at)
        });
        let end = from + end.unwrap_or(held.len());
        out.push(&said[from..end]);
        from = end;
    }
    out.push(&said[from..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_measure_is_said_in_the_line_s_language() {
        assert_eq!(
            measured("跑了5km，3 kg，5G，a m", 0),
            "跑了5公里，3公斤，5G，a m"
        );
        assert_eq!(measured("100mと20cm", 1), "100メートルと20センチメートル");
    }

    #[test]
    fn capitals_are_spelt() {
        let letter = |c: char| format!("ˈ{}", c.to_ascii_lowercase());
        assert_eq!(spelled("IT", letter), "[IT](/ˌiˈt/)");
        assert_eq!(spelled("Model Y NASA", letter), "Model [Y](/ˈy/) NASA");
    }

    #[test]
    fn a_name_is_said_where_it_stands() {
        let (line, held) = names("Peter买了iPhone 17 Pro Max，ＯＫ!");
        assert_eq!(line, "\u{e000}买了\u{e001} 17 \u{e002}，\u{e003}!");
        assert_eq!(held, ["Peter", "iPhone", "Pro Max", "OK"]);
        assert_eq!(names("-5°C").0, "-5℃");
        let word = |phonemes: &str, spaced| Said {
            phonemes: phonemes.into(),
            spaced,
        };
        let said = vec![
            word("jʊ↘ŋ", false),
            word("\u{e000}", false),
            word("ʂwo→", false),
            word(",", true),
            word("\u{e001}", false),
            word(".", true),
        ];
        let names = [
            vec![word("wˈAt", true), word("nˈW", false)],
            vec![word("bˈi", false)],
        ];
        let names = names.map(whole);
        let said = woven(said, &names);
        assert_eq!(joined(&said), "jʊ↘ŋ wˈAt nˈW ʂwo→, bˈi.");
        // (cut before the name of two words, not within it)
        assert_eq!(joined(pieces(&said, 9)[0]), "jʊ↘ŋ");
    }

    #[test]
    fn phonemes_given_are_cut_between_words_and_kept_as_they_are() {
        let text = "həlˈO wˈɜɹld. ðɪs  ɪz , ə tˈɛst!";
        let said = given(text);
        assert_eq!(joined(&said), text);
        let parts = pieces(&said, 16);
        assert_eq!(joined(parts[0]), "həlˈO wˈɜɹld.");
        assert_eq!(parts.concat(), said);
    }

    #[test]
    fn a_long_text_is_parted_where_a_sentence_ends() {
        let word = |phonemes: &str, spaced| Said {
            phonemes: phonemes.into(),
            spaced,
        };
        let text = [
            word("aa", false),
            word(".", true),
            word("bb", false),
            word(",", true),
            word("cc", true),
            word("dd", false),
        ];
        let of = |most| -> Vec<String> { pieces(&text, most).into_iter().map(joined).collect() };
        assert_eq!(of(99), ["aa. bb, cc dd"]);
        assert_eq!(of(9), ["aa.", "bb, cc dd"]);
        assert_eq!(of(6), ["aa.", "bb,", "cc dd"]);
    }
}
