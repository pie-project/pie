//! Chinese text in the phonemes Kokoro reads, as misaki's first Chinese reader
//! writes them: a word's syllables each its sounds in IPA, an arrow for its
//! tone after the vowel (none where it has none).

use crate::{Reader, count};

/// What each mark is written as.
const MARKS: [(char, &str); 18] = [
    ('、', ", "),
    ('，', ", "),
    ('。', ". "),
    ('．', ". "),
    ('！', "! "),
    ('：', ": "),
    ('；', "; "),
    ('？', "? "),
    ('«', " “"),
    ('»', "” "),
    ('《', " “"),
    ('》', "” "),
    ('「', " “"),
    ('」', "” "),
    ('【', " “"),
    ('】', "” "),
    ('（', " ("),
    ('）', ") "),
];

/// The sounds that begin a syllable, the longer spelled first.
const BEGINNINGS: [(&str, &str); 21] = [
    ("zh", "ꭧ"),
    ("ch", "ꭧʰ"),
    ("sh", "ʂ"),
    ("b", "p"),
    ("p", "pʰ"),
    ("m", "m"),
    ("f", "f"),
    ("d", "t"),
    ("t", "tʰ"),
    ("n", "n"),
    ("l", "l"),
    ("g", "k"),
    ("k", "kʰ"),
    ("h", "x"),
    ("j", "ʨ"),
    ("q", "ʨʰ"),
    ("x", "ɕ"),
    ("r", "ɻ"),
    ("z", "ʦ"),
    ("c", "ʦʰ"),
    ("s", "s"),
];

/// The rest of one: its sounds up to its tone, and past it.
const RESTS: [(&str, &str, &str); 39] = [
    ("a", "a", ""),
    ("ai", "ai", ""),
    ("an", "a", "n"),
    ("ang", "a", "ŋ"),
    ("ao", "au", ""),
    ("e", "ɤ", ""),
    ("ei", "ei", ""),
    ("en", "ə", "n"),
    ("eng", "ə", "ŋ"),
    ("i", "i", ""),
    ("ia", "ja", ""),
    ("ian", "jɛ", "n"),
    ("iang", "ja", "ŋ"),
    ("iao", "jau", ""),
    ("ie", "je", ""),
    ("in", "i", "n"),
    ("ing", "i", "ŋ"),
    ("iong", "jʊ", "ŋ"),
    ("iou", "jou", ""),
    ("iu", "jou", ""),
    ("o", "wo", ""),
    ("ong", "ʊ", "ŋ"),
    ("ou", "ou", ""),
    ("u", "u", ""),
    ("ua", "wa", ""),
    ("uai", "wai", ""),
    ("uan", "wa", "n"),
    ("uang", "wa", "ŋ"),
    ("uei", "wei", ""),
    ("uen", "wə", "n"),
    ("ueng", "wə", "ŋ"),
    ("ui", "wei", ""),
    ("un", "wə", "n"),
    ("uo", "wo", ""),
    ("v", "y", ""),
    ("van", "ɥɛ", "n"),
    ("ve", "ɥe", ""),
    ("vn", "y", "n"),
    ("yo", "wo", ""),
];

/// The syllables that are one sound.
const ALONE: [(&str, &str); 8] = [
    ("er", "ɚ"),
    ("o", "ɔ"),
    ("ê", "ɛ"),
    ("m", "m"),
    ("n", "n"),
    ("ng", "ŋ"),
    ("hm", "hm"),
    ("hng", "hŋ"),
];

/// The sounds of `syllable` (`zhong1`, a neutral one no number), none where it
/// is none.
fn sounds(syllable: &str) -> Option<String> {
    let spelled = syllable.trim_end_matches(|c: char| c.is_ascii_digit());
    let tone = match &syllable[spelled.len()..] {
        "" | "5" => "",
        "1" => "→",
        "2" => "↗",
        "3" => "↓",
        "4" => "↘",
        _ => return None,
    };
    if let Some((_, alone)) = ALONE.iter().find(|(name, _)| *name == spelled) {
        return Some(format!("{alone}{tone}"));
    }
    let (begins, rest) = (BEGINNINGS.iter())
        .find_map(|(name, sound)| Some((*name, *sound, spelled.strip_prefix(name)?)))
        .map_or((("", ""), spelled), |(name, sound, rest)| {
            ((name, sound), rest)
        });
    // (as it is spelled with no sound before it, and `ü` after j, q and x)
    let rest = match (begins.0, rest) {
        ("", "yo") => rest.to_string(),
        ("", _) if rest.starts_with("yu") => rest.replacen("yu", "v", 1),
        ("", _) if rest.starts_with("yi") => rest[1..].to_string(),
        ("", _) if rest.starts_with('y') => rest.replacen('y', "i", 1),
        ("", _) if rest.starts_with("wu") => rest[1..].to_string(),
        ("", _) if rest.starts_with('w') => rest.replacen('w', "u", 1),
        ("j" | "q" | "x", _) if rest.starts_with('u') => rest.replacen('u', "v", 1),
        _ => rest.to_string(),
    };
    if rest == "i" && matches!(begins.0, "zh" | "ch" | "sh" | "r" | "z" | "c" | "s") {
        return Some(format!("{}ɨ{tone}", begins.1));
    }
    let (_, vowel, after) = RESTS.iter().find(|(name, ..)| *name == rest)?;
    Some(format!("{}{vowel}{tone}{after}", begins.1))
}

impl Reader {
    /// `text` as it is said: its words, and each mark and what is not Chinese
    /// between them, and whether a space follows it. A character of private use
    /// stands for a name the caller says.
    #[must_use]
    pub fn said(&self, text: &str) -> Vec<(String, bool)> {
        let chinese = |c: char| ('\u{4e00}'..='\u{9fff}').contains(&c);
        let mut marked = String::new();
        for c in count::written_out(text).chars() {
            match MARKS.iter().find(|(mark, _)| *mark == c) {
                Some((_, written)) => marked += written,
                None => marked.push(c),
            }
        }
        let mut out: Vec<(String, bool)> = Vec::new();
        let mut rest = marked.trim();
        while let Some(first) = rest.chars().next() {
            let end = rest.find(|c| chinese(c) != chinese(first));
            let (part, after) = rest.split_at(end.unwrap_or(rest.len()));
            rest = after;
            if chinese(first) {
                for word in self.words(part) {
                    let syllables = self.stands(word);
                    let said: String = syllables.iter().filter_map(|s| sounds(s)).collect();
                    out.push((said, true));
                }
                // (a space is between words alone)
                if let Some(last) = out.last_mut() {
                    last.1 = false;
                }
                continue;
            }
            for c in part.chars() {
                // (a hyphen is not heard: it parts what is beside it)
                let c = if c == '-' { ' ' } else { c };
                match out.last_mut() {
                    Some(last) if c == ' ' && !last.1 => last.1 = true,
                    Some((word, false))
                        if c.is_alphanumeric()
                            && word.ends_with(|c: char| c.is_ascii_alphanumeric()) =>
                    {
                        word.push(c);
                    }
                    // (a space past the first is one of its own)
                    _ => out.push((c.to_string(), false)),
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::sounds;

    /// As misaki writes them.
    #[test]
    fn a_syllable_is_its_sounds_and_its_tone() {
        for (syllable, want) in [
            ("zhong1", "ꭧʊ→ŋ"),
            ("shi4", "ʂɨ↘"),
            ("xi1", "ɕi→"),
            ("xue2", "ɕɥe↗"),
            ("lv4", "ly↘"),
            ("liu4", "ljou↘"),
            ("yuan2", "ɥɛ↗n"),
            ("yo", "wo"),
            ("wen4", "wə↘n"),
            ("er2", "ɚ↗"),
            ("de", "tɤ"),
        ] {
            assert_eq!(sounds(syllable).as_deref(), Some(want), "{syllable}");
        }
        assert_eq!(sounds("龥"), None);
    }
}
