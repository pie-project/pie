//! Japanese text as it is read: its kanji as hiragana, all else as it is
//! written. The words are the cheapest way through IPADIC's lattice (its words'
//! costs, and those of one's context beside another's), then read together
//! where Japanese does: a number with what it counts ([`count`]), and the few
//! words the dictionary has one reading of too many for ([`usual`]). And as it
//! is said, in phonemes ([`Dictionary::said`]).

mod count;
mod loan;
mod spoken;

pub use spoken::loaned;

use std::io::Read;

/// IPADIC: its surfaces sorted, one after another in `text`, each ending in
/// `ends` and its last entry in `lasts`; each entry's contexts, cost and
/// reading's end; what a context costs before another; and the readings.
pub struct Dictionary {
    ends: Vec<u32>,
    lasts: Vec<u32>,
    left: Vec<u16>,
    right: Vec<u16>,
    cost: Vec<i16>,
    reads: Vec<u32>,
    matrix: Vec<i16>,
    text: Vec<u8>,
    readings: String,
    /// How each entry is said ([`LONG`], [`OWN`], [`JOINS`]), where one's own
    /// saying ends, those before it counted, and the sayings.
    hows: Vec<u8>,
    own: Vec<u32>,
    sayings: String,
    ids: usize,
}

/// A word of a text, and how it is read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    pub written: String,
    pub read: String,
    /// The kana it is said as: a long vowel's `ー`, は as わ where it is.
    pub said: String,
    /// Whether it is said as one with the word before it (た, て).
    pub joins: bool,
}

/// An entry said as it is read but for its long vowels, one said otherwise, and
/// one said as one with the word before it.
const LONG: u8 = 1;
const OWN: u8 = 2;
const JOINS: u8 = 4;

impl Word {
    fn new(written: String, read: &str) -> Word {
        Word {
            written,
            read: read.to_string(),
            said: spoken::long(&read.replace("おお", "おー").replace("とお", "とー")),
            joins: false,
        }
    }
}

#[must_use]
pub fn is_kanji(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c) || c == '々'
}

/// What a character no word of the dictionary begins with costs, and its
/// context: a noun's (`unk.def`'s for symbols and kanji).
const UNKNOWN: (usize, i32) = (1285, 11_426);

/// The best way to a place of the text that ends in one context.
#[derive(Clone, Copy)]
struct Way {
    context: usize,
    cost: i32,
    /// Where its last word begins, the way before it there, and its entry.
    from: usize,
    before: usize,
    entry: Option<usize>,
}

/// The next `n` bytes of `rest`.
fn take<'d>(rest: &mut &'d [u8], n: usize) -> Option<&'d [u8]> {
    let (part, after) = rest.split_at_checked(n)?;
    *rest = after;
    Some(part)
}

/// The sums of `lengths` as they go: where each one ends.
fn ends(lengths: &[u8]) -> Vec<u32> {
    let add = |sum: &mut u32, &n: &u8| {
        *sum += u32::from(n);
        Some(*sum)
    };
    lengths.iter().scan(0, add).collect()
}

fn pairs(bytes: &[u8]) -> impl Iterator<Item = u16> + '_ {
    bytes.as_chunks().0.iter().map(|&b| u16::from_le_bytes(b))
}

impl Dictionary {
    /// The dictionary `packed` holds (`scripts/pack-ipadic.py`), unpacked:
    /// some 20 MB, held while it is read by.
    ///
    /// # Errors
    ///
    /// The packed file is not what this reads.
    pub fn unpacked(packed: &[u8]) -> std::io::Result<Dictionary> {
        let mut bytes = Vec::new();
        flate2::read::ZlibDecoder::new(packed).read_to_end(&mut bytes)?;
        Dictionary::of(&bytes).ok_or_else(|| std::io::ErrorKind::InvalidData.into())
    }

    fn of(mut rest: &[u8]) -> Option<Dictionary> {
        let rest = &mut rest;
        let head: Vec<usize> = (take(rest, 12)?.as_chunks().0.iter())
            .map(|&b| u32::from_le_bytes(b) as usize)
            .collect();
        let (words, entries, ids) = (head[0], head[1], head[2]);
        let (shared, own) = (take(rest, words)?, take(rest, words)?);
        let lasts = ends(take(rest, words)?);
        let left = pairs(take(rest, 2 * entries)?).collect();
        let right = pairs(take(rest, 2 * entries)?).collect();
        let cost = pairs(take(rest, 2 * entries)?).map(|b| b as i16).collect();
        let reads = take(rest, entries)?;
        let matrix = (pairs(take(rest, 2 * ids * ids)?))
            .map(|b| b as i16)
            .collect();
        // Each surface past what it shares with the one before.
        let (mut text, mut lengths, mut from) = (Vec::new(), Vec::new(), 0);
        for (&shared, &own) in shared.iter().zip(own) {
            let to = text.len();
            text.extend_from_within(from..from + usize::from(shared));
            text.extend_from_slice(take(rest, usize::from(own))?);
            lengths.push(text.len() as u32);
            from = to;
        }
        // (a kana is three bytes of UTF-8)
        let kana = |bytes: &[u8]| -> String {
            (bytes.iter())
                .filter_map(|&b| char::from_u32(0x3041 + u32::from(b)))
                .collect()
        };
        let reads: Vec<u32> = ends(reads).into_iter().map(|end| 3 * end).collect();
        let readings = kana(take(rest, *reads.last()? as usize / 3)?);
        let hows = take(rest, entries)?.to_vec();
        let owns = hows.iter().filter(|&how| how & OWN > 0).count();
        let lengths_own = take(rest, owns)?;
        let mut lengths_own = lengths_own.iter();
        let own = (hows.iter())
            .scan(0, |end, how| {
                if how & OWN > 0 {
                    *end += 3 * u32::from(*lengths_own.next()?);
                }
                Some(*end)
            })
            .collect();
        let sayings = kana(rest);
        Some(Dictionary {
            ends: lengths,
            lasts,
            left,
            right,
            cost,
            reads,
            matrix,
            text,
            readings,
            hows,
            own,
            sayings,
            ids,
        })
    }

    fn word(&self, i: usize) -> &[u8] {
        let from = i.checked_sub(1).map_or(0, |i| self.ends[i]);
        &self.text[from as usize..self.ends[i] as usize]
    }

    fn reading(&self, entry: usize) -> &str {
        let from = entry.checked_sub(1).map_or(0, |i| self.reads[i]);
        &self.readings[from as usize..self.reads[entry] as usize]
    }

    /// How `entry`, read as `read`, is said.
    fn saying(&self, entry: usize, read: &str) -> String {
        match self.hows[entry] & (LONG | OWN) {
            0 => read.to_string(),
            LONG => spoken::long(read),
            _ => {
                let from = entry.checked_sub(1).map_or(0, |i| self.own[i]);
                self.sayings[from as usize..self.own[entry] as usize].to_string()
            }
        }
    }

    /// Each word `text` begins with: its bytes, and its entries.
    fn begins(&self, text: &str, mut each: impl FnMut(usize, std::ops::Range<usize>)) {
        let (mut low, mut high) = (0, self.ends.len());
        for (i, c) in text.char_indices() {
            let prefix = &text.as_bytes()[..i + c.len_utf8()];
            // The words from `prefix` on, then those it does not begin.
            low = search(low, high, |w| self.word(w) < prefix);
            high = search(low, high, |w| self.word(w).starts_with(prefix));
            if low == high {
                return;
            }
            if self.word(low) == prefix {
                let first = low.checked_sub(1).map_or(0, |i| self.lasts[i]);
                each(prefix.len(), first as usize..self.lasts[low] as usize);
            }
        }
    }

    fn joint(&self, right: usize, left: usize) -> i32 {
        i32::from(self.matrix[right * self.ids + left])
    }

    /// `text`'s words, each as the dictionary reads it.
    fn words(&self, text: &str) -> Vec<Word> {
        let mut ways: Vec<Vec<Way>> = vec![Vec::new(); text.len() + 1];
        let start = Way {
            context: 0,
            cost: 0,
            from: 0,
            before: 0,
            entry: None,
        };
        ways[0].push(start);
        for (from, c) in text.char_indices() {
            if ways[from].is_empty() {
                continue;
            }
            let mut found = Vec::new();
            self.begins(&text[from..], |bytes, entries| {
                found.extend(entries.map(|entry| (from + bytes, Some(entry))));
            });
            if found.is_empty() {
                found.push((from + c.len_utf8(), None));
            }
            for (to, entry) in found {
                let (left, right, cost) = match entry {
                    Some(e) => (
                        usize::from(self.left[e]),
                        usize::from(self.right[e]),
                        i32::from(self.cost[e]),
                    ),
                    None => (UNKNOWN.0, UNKNOWN.0, UNKNOWN.1),
                };
                let to_here = |way: &Way| way.cost + self.joint(way.context, left);
                let Some((before, best)) =
                    (ways[from].iter().map(to_here).enumerate()).min_by_key(|&(_, cost)| cost)
                else {
                    continue;
                };
                let way = Way {
                    context: right,
                    cost: best + cost,
                    from,
                    before,
                    entry,
                };
                match ways[to].iter_mut().find(|held| held.context == right) {
                    Some(held) if held.cost <= way.cost => {}
                    Some(held) => *held = way,
                    None => ways[to].push(way),
                }
            }
        }
        let mut out = Vec::new();
        let mut at = text.len();
        let end = |way: &Way| way.cost + self.joint(way.context, 0);
        let mut way = (0..ways[at].len()).min_by_key(|&i| end(&ways[at][i]));
        while let Some(i) = way.filter(|_| at > 0) {
            let held = ways[at][i];
            let written = &text[held.from..at];
            let read = held.entry.map_or("", |entry| self.reading(entry));
            let read = if read.is_empty() { written } else { read };
            out.push(Word {
                written: written.to_string(),
                read: read.to_string(),
                said: held
                    .entry
                    .map_or_else(|| read.to_string(), |entry| self.saying(entry, read)),
                joins: held.entry.is_some_and(|entry| self.hows[entry] & JOINS > 0),
            });
            (at, way) = (held.from, Some(held.before));
        }
        out.reverse();
        out
    }

    /// `text` as its words are read, one after another.
    #[must_use]
    pub fn read(&self, text: &str) -> Vec<Word> {
        let mut words = self.words(text);
        count::counted(&mut words);
        usual(&mut words);
        words
    }
}

/// The first of `low..high` that is not `before`, all of those first.
fn search(mut low: usize, mut high: usize, before: impl Fn(usize) -> bool) -> usize {
    while low < high {
        let half = low.midpoint(high);
        match before(half) {
            true => low = half + 1,
            false => high = half,
        }
    }
    low
}

/// Words read as they usually are, of the readings IPADIC holds of one.
const USUAL: [(&str, &str); 16] = [
    ("の間", "のあいだ"),
    ("味", "あじ"),
    ("運動不足", "うんどうぶそく"),
    ("二、三日", "にさんにち"),
    ("他", "ほか"),
    ("夜中", "よなか"),
    ("大勢", "おおぜい"),
    ("一本道", "いっぽんみち"),
    ("八つ当たり", "やつあたり"),
    ("有り難う", "ありがとう"),
    ("この方", "このかた"),
    ("お腹が空い", "おなかがすい"),
    ("お腹が空く", "おなかがすく"),
    ("日の光", "ひのひかり"),
    ("金を", "かねを"),
    ("角を", "かどを"),
];

fn usual(words: &mut Vec<Word>) {
    for (written, read) in USUAL {
        let mut from = 0;
        while from < words.len() {
            // The words that spell it whole, from this one on.
            let mut spelled = String::new();
            let to = words[from..].iter().position(|word| {
                spelled += &word.written;
                spelled.len() >= written.len()
            });
            if let Some(more) = to.filter(|_| spelled == written) {
                let word = Word::new(spelled, read);
                words.splice(from..=from + more, [word]);
            }
            from += 1;
        }
    }
    for i in 0..words.len() {
        // 何 before the sounds it is なん before.
        if words[i].written == "何"
            && let Some(next) = words.get(i + 1)
            && next
                .read
                .starts_with(['た', 'だ', 'て', 'で', 'と', 'ど', 'な', 'の'])
        {
            words[i] = Word::new("何".to_string(), "なん");
        }
        // 々 says the word before again.
        if words[i].written == "々" && i > 0 {
            words[i].read = words[i - 1].read.clone();
            words[i].said = words[i - 1].said.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_is_read_with_what_it_counts() {
        let read = |written: &str| {
            let mut words: Vec<Word> = (written.split(' '))
                .map(|w| Word::new(w.to_string(), w))
                .collect();
            count::counted(&mut words);
            words.into_iter().map(|w| w.read).collect::<String>()
        };
        for (written, want) in [
            ("一 人", "ひとり"),
            ("四 人", "よにん"),
            ("一 月 一 日", "いちがつついたち"),
            ("二 十 日", "はつか"),
            ("九 時", "くじ"),
            ("三 分", "さんぷん"),
            ("六 本", "ろっぽん"),
            ("三 百 人", "さんびゃくにん"),
            ("八 千 円", "はっせんえん"),
            ("一 歳", "いっさい"),
            ("五 つ", "いつつ"),
            ("三 日間", "みっかかん"),
        ] {
            assert_eq!(read(written), want, "{written}");
        }
    }
}
