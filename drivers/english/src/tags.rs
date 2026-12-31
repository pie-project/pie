//! The part of speech of each word, told by the words beside it: enough to
//! tell the record from to record.

const DETERMINERS: &str =
    "the a an this that these those every each some any no another all both either neither";
const OWNERS: &str = "my your his her its our their whose";
const PERSONS: &str =
    "i you he she it we they me him us them who myself himself herself itself themselves";
const DOING: &str = "i you we they who";
const ONE_DOING: &str = "he she it";
const MODALS: &str = "will would can could shall should may might must 'll 'd ca wo";
const BEFORE_A_VERB: &str = "do does did to let";
const HAVING: &str = "have has had 've having";
const BEING: &str = "is are was were be been being am 's 're 'm get gets got";
const RELATIONS: &str = "of in on at for from with by about into over after before under between through during without within against among toward towards upon as than like near via per since until despite behind beyond across along around above below off out up down if because while although though whether";
const LINKS: &str = "and or but nor";
const BETWEEN: &str = "not n't also never always often still just only really quickly slowly further then soon already usually sometimes generally even ever better best";
const ASKING: &str = "there here when where how why what which";
const COUNTS: &str = "one two three four five six seven eight nine ten hundred thousand first second third last next";
const DESCRIBING: [&str; 6] = ["ate", "ect", "ent", "act", "live", "close"];

fn of(list: &str, word: &str) -> bool {
    !word.is_empty() && list.split(' ').any(|held| held == word)
}

/// What a mark is tagged, where `word` is one.
fn mark(word: &str) -> Option<&'static str> {
    Some(match word {
        "“" => "``",
        "”" => "''",
        "(" | "[" | "{" => "-LRB-",
        ")" | "]" | "}" => "-RRB-",
        "$" | "£" | "€" | "¥" | "₹" => "$",
        "#" => "#",
        "," => ",",
        "." | "!" | "?" => ".",
        ":" | ";" | "-" | "–" | "—" | "--" | "..." | "…" => ":",
        _ => return None,
    })
}

/// A word that stands beside others for them, not for a thing or a deed.
fn small(word: &str) -> bool {
    [
        DETERMINERS,
        OWNERS,
        PERSONS,
        MODALS,
        BEFORE_A_VERB,
        HAVING,
        BEING,
        RELATIONS,
        LINKS,
        ASKING,
    ]
    .iter()
    .any(|list| of(list, word))
}

/// The tag of each of `words`, as the Penn Treebank names them; `against`
/// those written against the one before.
pub fn of_words(words: &[&str], against: &[bool]) -> Vec<&'static str> {
    let low: Vec<String> = (words.iter())
        .map(|word| word.to_lowercase().replace('’', "'"))
        .collect();
    let at = |i: Option<usize>| i.and_then(|i| low.get(i)).map_or("", String::as_str);
    let mut tags: Vec<&'static str> = Vec::with_capacity(words.len());
    let (mut quoted, mut begins) = (false, true);
    let opens = |i: usize| !against[i] || matches!(words[i - 1], "(" | "[" | "“" | "—" | "\"");
    for (i, word) in words.iter().enumerate() {
        let (this, last, next) = (at(Some(i)), at(i.checked_sub(1)), at(Some(i + 1)));
        let ends = next.is_empty() || next != "-" && mark(next).is_some() || next == "\"";
        let shouted = |word: Option<&&str>| {
            word.is_some_and(|word| {
                word.len() > 1 && !word.contains(|c: char| !c.is_ascii_uppercase())
            })
        };
        let shouted = shouted(Some(word))
            && (shouted(words.get(i + 1)) || shouted(i.checked_sub(1).and_then(|i| words.get(i))));
        let tag = if *word == "\"" {
            if opens(i) { "``" } else { "''" }
        } else if *word == "‘"
            || matches!(*word, "'" | "’")
                && opens(i)
                && !ends
                && !next.starts_with(|c: char| c.is_ascii_digit())
        {
            quoted = true;
            "``"
        } else if matches!(*word, "'" | "’") {
            // (one that closes nothing is an owner's)
            if std::mem::take(&mut quoted) {
                "''"
            } else {
                "POS"
            }
        } else if let Some(tag) = mark(word) {
            tag
        } else if !word.contains(char::is_alphanumeric) {
            "SYM"
        } else if word
            .trim_start_matches(['-', '.', ','])
            .starts_with(|c: char| c.is_ascii_digit())
            || of("hundred thousand million billion trillion", this) && tags.last() == Some(&"CD")
        {
            "CD"
        } else if matches!(this, "a" | "an" | "the") {
            if *word == "A" && !begins && ends || next == "/" {
                "NNP"
            } else {
                "DT"
            }
        } else if of(PERSONS, this) {
            "PRP"
        } else if this == "to" {
            "TO"
        } else if of(MODALS, this) {
            "MD"
        } else if this == "that" {
            let points = of(RELATIONS, last) && !matches!(last, "in" | "than");
            let said = (last.is_empty() || mark(last).is_some()) && of(BEING, next);
            let when = of(
                "morning day night evening afternoon time year week moment way one",
                next,
            );
            if ends || begins || points || said || when {
                "DT"
            } else {
                "IN"
            }
        } else if of(DETERMINERS, this) {
            "DT"
        } else if of(OWNERS, this) {
            "PRP$"
        } else if of(RELATIONS, this) {
            let alone = ends || this == "in" && matches!(next, "and" | "or" | "by");
            if alone && of("by in up down out over off", this) {
                "RP"
            } else {
                "IN"
            }
        } else if of(LINKS, this) {
            "CC"
        } else if !shouted
            && word.starts_with(char::is_uppercase)
            && (!begins || word.chars().count() > 1 && !word.contains(char::is_lowercase))
        {
            "NNP"
        } else {
            let before = (0..i).rev().find(|&j| {
                !(of(BETWEEN, at(Some(j))) || at(Some(j)).ends_with("ly") && at(Some(j)).len() > 4)
            });
            plain(this, at(before), next, last, begins, ends)
        };
        tags.push(tag);
        let speaks = word.contains(char::is_alphanumeric);
        begins = matches!(*word, "." | "!" | "?") || begins && !speaks;
    }
    tags
}

/// The tag of a word that names, does or describes: `before` the one before it
/// but for what stands between a verb and its own.
fn plain(
    this: &str,
    before: &str,
    next: &str,
    last: &str,
    begins: bool,
    ends: bool,
) -> &'static str {
    let one = this.ends_with('s');
    let past = this.ends_with("ed");
    let changed = matches!(this, "read" | "wound");
    let told = of(DETERMINERS, next) || of(OWNERS, next);
    let done_to = told || of("him them me us itself themselves himself herself", next);
    let describes = DESCRIBING.iter().any(|end| this.ends_with(end));
    let named = of(DETERMINERS, before) && before != "that"
        || [OWNERS, COUNTS, RELATIONS]
            .iter()
            .any(|list| of(list, before))
        || before.starts_with(|c: char| c.is_ascii_digit())
        || before == "'s";
    let owned = matches!(before, "a" | "an" | "the") || of(OWNERS, before);
    let thing = if one && !this.ends_with("ss") {
        "NNS"
    } else {
        "NN"
    };
    if this == "'s" {
        let person = of(PERSONS, last) || of("that there here what let", last);
        if person || last.is_empty() {
            "VBZ"
        } else {
            "POS"
        }
    } else if of(MODALS, before) || of(BEFORE_A_VERB, before) {
        "VB"
    } else if of(HAVING, before) {
        "VBN"
    } else if of(DOING, before) {
        if this == "wound" || past {
            "VBD"
        } else {
            "VBP"
        }
    } else if of(ONE_DOING, before) {
        if one && !past && !changed {
            "VBZ"
        } else {
            "VBD"
        }
    } else if of(BEING, before) && before != "'s" {
        if past || changed { "VBN" } else { "JJ" }
    } else if this.ends_with("ly") {
        "RB"
    } else if matches!(this, "use" | "uses") && !ends && !small(next) && next != "-" && !owned {
        if one { "VBZ" } else { "VBP" }
    } else if named {
        if !ends && !small(next) && describes {
            "JJ"
        } else {
            thing
        }
    } else if begins {
        if told || of(PERSONS, next) {
            "VB"
        } else {
            thing
        }
    } else if of(LINKS, before) && (told || of(PERSONS, next)) {
        "VB"
    } else if this == "close" && matches!(next, "to" | "by" | "enough") {
        "JJ"
    } else if this == "lives" {
        "VBZ"
    } else if this == "live" && small(next) && !of(BEING, before) || next == "to" && !one {
        "VBP"
    } else if done_to {
        if one { "VBZ" } else { "VBP" }
    } else if !ends && !small(next) && describes {
        "JJ"
    } else {
        thing
    }
}
