//! Chinese text in words, and its characters in pinyin, as jieba and pypinyin
//! make them: the words of the cheapest way through jieba's dictionary, those
//! it does not hold told by its model of where a character stands in one; a
//! word's characters read by pypinyin's phrases, else each by its own first
//! reading, with the tones that change beside one another.

mod count;
mod spoken;

use std::io::Read;

/// The tables, packed by `scripts/pack-pinyin.py`.
pub struct Reader {
    words: Words,
    /// What each of `words` costs.
    costs: Vec<f64>,
    /// What a character that is none costs.
    unknown: f64,
    model: Model,
    phrases: Words,
    syllables: Vec<String>,
    /// The characters with a reading, and each one's syllable.
    chars: Vec<u32>,
    reads: Vec<u16>,
    /// Where each phrase's own syllables end in `phrased`.
    phrase_ends: Vec<u32>,
    phrased: Vec<u16>,
}

/// Words, sorted, one after another in `text`, each ending in `ends`.
struct Words {
    text: Vec<u8>,
    ends: Vec<u32>,
}

/// Where a character stands in a word: it begins one, ends one, stands within
/// one or is one. What each costs first, after another, and of a character.
struct Model {
    first: [f32; 4],
    after: [[f32; 4]; 4],
    chars: Vec<u16>,
    costs: Vec<[f32; 4]>,
}

const BEGIN: usize = 0;
const END: usize = 1;
const WITHIN: usize = 2;
const ALONE: usize = 3;

/// The states a state follows, the one a tie leaves last.
const BEFORE: [[usize; 2]; 4] = [[END, ALONE], [BEGIN, WITHIN], [BEGIN, WITHIN], [END, ALONE]];

/// What never happens.
const NEVER: f32 = -1.0e20;

/// The characters the model tells of.
fn modelled(c: char) -> bool {
    ('\u{4e00}'..='\u{9fd5}').contains(&c)
}

/// The characters jieba looks for words in.
fn worded(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || "+#&._%-".contains(c)
        || matches!(c, '\u{4e00}'..='\u{9fff}' | '\u{3400}'..='\u{4dbf}' | '\u{f900}'..='\u{faff}'
            | '\u{20000}'..='\u{2a6df}' | '\u{2a700}'..='\u{2ebef}' | '\u{2f800}'..='\u{2fa1f}')
}

/// The characters pypinyin reads.
fn read(c: char) -> bool {
    matches!(c, '\u{3007}' | '\u{e815}'..='\u{e864}' | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{2a6df}'
        | '\u{2a703}'..='\u{2b73f}' | '\u{2b740}'..='\u{2b81d}' | '\u{2b825}'..='\u{2bf6e}'
        | '\u{2c029}'..='\u{2ce93}' | '\u{2d016}' | '\u{2d11b}'..='\u{2ebd9}'
        | '\u{2f80a}'..='\u{2fa1f}' | '\u{300f7}'..='\u{31288}')
}

/// The next `n` bytes of `rest`.
fn take<'d>(rest: &mut &'d [u8], n: usize) -> Option<&'d [u8]> {
    let (part, after) = rest.split_at_checked(n)?;
    *rest = after;
    Some(part)
}

fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect()
}

fn floats(bytes: &[u8]) -> Vec<[f32; 4]> {
    let all = bytes.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b));
    let all: Vec<f32> = all.collect();
    all.as_chunks().0.to_vec()
}

impl Words {
    fn of(rest: &mut &[u8], n: usize) -> Option<Words> {
        let (shared, own) = (take(rest, n)?, take(rest, n)?);
        let (mut text, mut ends, mut from) = (Vec::new(), Vec::with_capacity(n), 0);
        for (&shared, &own) in shared.iter().zip(own) {
            let to = text.len();
            text.extend_from_within(from..from + usize::from(shared));
            text.extend_from_slice(take(rest, usize::from(own))?);
            ends.push(text.len() as u32);
            from = to;
        }
        Some(Words { text, ends })
    }

    fn at(&self, i: usize) -> &[u8] {
        let from = i.checked_sub(1).map_or(0, |i| self.ends[i]);
        &self.text[from as usize..self.ends[i] as usize]
    }

    /// The first word that is no less than `word`, and whether any begins with
    /// it.
    fn find(&self, word: &str) -> (usize, bool) {
        let (mut low, mut high) = (0, self.ends.len());
        while low < high {
            let middle = low.midpoint(high);
            match self.at(middle) < word.as_bytes() {
                true => low = middle + 1,
                false => high = middle,
            }
        }
        (
            low,
            low < self.ends.len() && self.at(low).starts_with(word.as_bytes()),
        )
    }

    fn index(&self, word: &str) -> Option<usize> {
        let (at, begins) = self.find(word);
        (begins && self.at(at) == word.as_bytes()).then_some(at)
    }
}

impl Reader {
    /// The tables `packed` holds.
    ///
    /// # Errors
    ///
    /// It is not what this reads.
    pub fn unpacked(packed: &[u8]) -> std::io::Result<Reader> {
        let mut bytes = Vec::new();
        flate2::read::ZlibDecoder::new(packed).read_to_end(&mut bytes)?;
        Reader::of(&bytes).ok_or_else(|| std::io::ErrorKind::InvalidData.into())
    }

    fn of(mut rest: &[u8]) -> Option<Reader> {
        let rest = &mut rest;
        let head: Vec<usize> = (take(rest, 20)?.as_chunks().0.iter())
            .map(|&b| u32::from_le_bytes(b) as usize)
            .collect();
        let words = Words::of(rest, head[0])?;
        let mut counts = Vec::with_capacity(head[0]);
        for _ in 0..head[0] {
            let (mut count, mut shift) = (0u64, 0);
            loop {
                let byte = take(rest, 1)?[0];
                count |= u64::from(byte & 127) << shift;
                shift += 7;
                if byte < 128 {
                    break;
                }
            }
            counts.push(count as f64);
        }
        let total = counts.iter().sum::<f64>().ln();
        let phrases = Words::of(rest, head[1])?;
        let costs = floats(take(rest, 80)?);
        let model = Model {
            first: costs[0],
            after: [costs[1], costs[2], costs[3], costs[4]],
            chars: halves(take(rest, 2 * head[4])?),
            costs: floats(take(rest, 16 * head[4])?),
        };
        let mut syllables = Vec::with_capacity(head[2]);
        for _ in 0..head[2] {
            let end = rest.iter().position(|&b| b == b'\n')?;
            syllables.push(str::from_utf8(take(rest, end)?).ok()?.to_string());
            take(rest, 1)?;
        }
        let chars = take(rest, 4 * head[3])?.as_chunks().0.iter();
        let chars = chars.map(|&b| u32::from_le_bytes(b)).collect();
        let reads = halves(take(rest, 2 * head[3])?);
        let ends = take(rest, head[1])?.iter().scan(0, |sum, &n| {
            *sum += u32::from(n);
            Some(*sum)
        });
        Some(Reader {
            words,
            costs: counts.iter().map(|count| count.ln() - total).collect(),
            unknown: -total,
            model,
            phrases,
            syllables,
            chars,
            reads,
            phrase_ends: ends.collect(),
            phrased: halves(rest),
        })
    }

    /// `text` in words, all else in it a character each.
    #[must_use]
    pub fn words<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            let end = rest.find(|c| worded(c) != worded(first));
            let (block, after) = rest.split_at(end.unwrap_or(rest.len()));
            match worded(first) {
                true => self.cut(block, &mut out),
                false => apart(block, &mut out),
            }
            rest = after;
        }
        out
    }

    /// The words of `block`, all of whose characters may be a word's.
    fn cut<'t>(&self, block: &'t str, out: &mut Vec<&'t str>) {
        let ends: Vec<usize> = (block.char_indices().map(|(at, _)| at))
            .chain([block.len()])
            .collect();
        let n = ends.len() - 1;
        // The best way from each character to the end, and its first word's end.
        let mut ways = vec![(0.0, 0); n + 1];
        for i in (0..n).rev() {
            let mut best: Option<(f64, usize)> = None;
            for j in i + 1..=n {
                let word = &block[ends[i]..ends[j]];
                let (at, begins) = self.words.find(word);
                if !begins {
                    break;
                }
                if self.words.at(at).len() == word.len() {
                    let cost = self.costs[at] + ways[j].0;
                    if best.is_none_or(|(least, _)| cost >= least) {
                        best = Some((cost, j));
                    }
                }
            }
            ways[i] = best.unwrap_or((self.unknown + ways[i + 1].0, i + 1));
        }
        let (mut i, mut alone) = (0, 0);
        while i < n {
            let next = ways[i].1;
            if next > i + 1 {
                self.joined(&block[ends[alone]..ends[i]], out);
                out.push(&block[ends[i]..ends[next]]);
                alone = next;
            }
            i = next;
        }
        self.joined(&block[ends[alone]..], out);
    }

    /// The words of `run`, characters that are each a word by the dictionary:
    /// as the model joins them, but for a run it holds as one.
    fn joined<'t>(&self, run: &'t str, out: &mut Vec<&'t str>) {
        if run.is_empty() {
            return;
        }
        if run.chars().nth(1).is_none() {
            out.push(run);
            return;
        }
        if self.words.index(run).is_some() {
            out.extend(run.split_inclusive(|_| true));
            return;
        }
        let kind = |c: char| (modelled(c), c.is_ascii());
        let mut rest = run;
        while let Some(first) = rest.chars().next() {
            let end = rest.find(|c| kind(c) != kind(first));
            let (part, after) = rest.split_at(end.unwrap_or(rest.len()));
            match kind(first) {
                (true, _) => self.told(part, out),
                (_, true) => numbers(part, out),
                _ => out.extend(part.split_inclusive(|_| true)),
            }
            rest = after;
        }
    }

    /// The words of `run` by the model.
    fn told<'t>(&self, run: &'t str, out: &mut Vec<&'t str>) {
        let m = &self.model;
        let cost = |c: char| match m.chars.binary_search(&(c as u16)) {
            Ok(at) => m.costs[at],
            Err(_) => [NEVER; 4],
        };
        let mut costs = run.chars().map(cost);
        let first = costs.next().unwrap_or([NEVER; 4]);
        let mut best: [f32; 4] = std::array::from_fn(|s| m.first[s] + first[s]);
        let mut from = Vec::new();
        for of in costs {
            let ways = BEFORE.map(|befores| befores);
            let mut chosen = [0; 4];
            best = std::array::from_fn(|s| {
                let [a, b] = ways[s];
                let way = |p: usize| (best[p] + m.after[p][s]) + of[s];
                let (x, y) = (way(a), way(b));
                chosen[s] = if x > y { a } else { b };
                if x > y { x } else { y }
            });
            from.push(chosen);
        }
        let mut state = if best[END] > best[ALONE] { END } else { ALONE };
        let mut states = vec![state];
        for chosen in from.iter().rev() {
            state = chosen[state];
            states.push(state);
        }
        let mut begun = 0;
        for ((at, c), state) in run.char_indices().zip(states.into_iter().rev()) {
            let end = at + c.len_utf8();
            match state {
                BEGIN => begun = at,
                END => out.push(&run[begun..end]),
                ALONE => out.push(&run[at..end]),
                _ => {}
            }
        }
    }

    /// Each character of `word` in pinyin, its tone a number after it
    /// (`zhong1`), or as it is where it has none.
    #[must_use]
    pub fn read(&self, word: &str) -> Vec<String> {
        self.each(word, changed)
    }

    /// [`Reader::read`], no tone changed by another.
    #[must_use]
    pub fn stands(&self, word: &str) -> Vec<String> {
        self.each(word, |_, syllables| syllables)
    }

    /// The syllables of each phrase of `word`, as `told` changes them.
    fn each(&self, word: &str, told: fn(&str, Vec<String>) -> Vec<String>) -> Vec<String> {
        let mut out = Vec::new();
        let mut rest = word;
        while let Some(first) = rest.chars().next() {
            let end = rest.find(|c| read(c) != read(first));
            let (part, after) = rest.split_at(end.unwrap_or(rest.len()));
            match read(first) {
                true => {
                    for phrase in self.phrased(part) {
                        out.extend(told(phrase, self.syllables(phrase)));
                    }
                }
                false => out.extend(part.chars().map(String::from)),
            }
            rest = after;
        }
        out
    }

    /// `run` in the longest phrases there are from its start on, all else a
    /// character each.
    fn phrased<'t>(&self, run: &'t str) -> Vec<&'t str> {
        let mut out = Vec::new();
        let mut rest = run;
        while !rest.is_empty() {
            let ends = rest.char_indices().map(|(at, c)| at + c.len_utf8());
            // (the longest that a phrase begins with: a phrase, or none of it is)
            let longest = (ends.take_while(|&end| self.phrases.find(&rest[..end]).1)).last();
            let one = rest.chars().next().map_or(0, char::len_utf8);
            let end = longest.filter(|&end| self.phrases.index(&rest[..end]).is_some());
            let (phrase, after) = rest.split_at(end.unwrap_or(one));
            out.push(phrase);
            rest = after;
        }
        out
    }

    /// `phrase`'s syllables, its own where it has them.
    fn syllables(&self, phrase: &str) -> Vec<String> {
        let own = self.phrases.index(phrase).map_or(0..0, |at| {
            let from = at.checked_sub(1).map_or(0, |at| self.phrase_ends[at]);
            from as usize..self.phrase_ends[at] as usize
        });
        match own.is_empty() {
            false => (self.phrased[own].iter())
                .map(|&s| self.syllables[usize::from(s)].clone())
                .collect(),
            true => (phrase.chars())
                .map(|c| match self.chars.binary_search(&(c as u32)) {
                    Ok(at) => self.syllables[usize::from(self.reads[at])].clone(),
                    Err(_) => c.to_string(),
                })
                .collect(),
        }
    }
}

/// `block`'s characters apart, a line's two-byte end one.
fn apart<'t>(block: &'t str, out: &mut Vec<&'t str>) {
    let mut rest = block;
    while let Some(c) = rest.chars().next() {
        let len = if rest.starts_with("\r\n") {
            2
        } else {
            c.len_utf8()
        };
        let (one, after) = rest.split_at(len);
        out.push(one);
        rest = after;
    }
}

/// ASCII `text` in its words and numbers (`1.2.3`, `well-known`, `5%`), and
/// what is between them.
fn numbers<'t>(text: &'t str, out: &mut Vec<&'t str>) {
    let bytes = text.as_bytes();
    let letter = |at: usize| bytes.get(at).is_some_and(u8::is_ascii_alphanumeric);
    let mut at = 0;
    while at < bytes.len() {
        let begin = (at..bytes.len())
            .find(|&i| letter(i))
            .unwrap_or(bytes.len());
        if begin > at {
            out.push(&text[at..begin]);
        }
        let mut end = begin;
        while letter(end)
            || end > begin && b"._-".contains(bytes.get(end).unwrap_or(&0)) && letter(end + 1)
        {
            end += 1;
        }
        if end > begin {
            end += usize::from(bytes.get(end) == Some(&b'%'));
            out.push(&text[begin..end]);
        }
        at = end;
    }
}

/// `syllables`, those of `phrase`, with the tones that change in one: a third
/// before a third; and 不 and 一 by the one after them.
fn changed(phrase: &str, mut syllables: Vec<String>) -> Vec<String> {
    fn tone(syllable: &str) -> char {
        syllable.chars().last().unwrap_or_default()
    }
    fn toned(syllable: &mut String, tone: char) {
        if syllable.ends_with(|c: char| c.is_ascii_digit()) {
            syllable.pop();
            syllable.push(tone);
        }
    }
    // (as pypinyin counts them: how many end the phrase, and of all of them,
    // from the first, one fewer changes)
    let thirds = syllables
        .iter()
        .rev()
        .take_while(|s| tone(s) == '3')
        .count();
    if thirds > 1 {
        (syllables.iter_mut().filter(|s| tone(s) == '3'))
            .take(thirds - 1)
            .for_each(|s| toned(s, '2'));
    }
    for (char, own, last) in [('不', '4', '4'), ('一', '4', '1')] {
        for (i, c) in phrase.chars().enumerate() {
            if c != char || i >= syllables.len() {
                continue;
            }
            let becomes = match syllables.get(i + 1).map(|next| tone(next)) {
                None => last,
                Some('4') if tone(&syllables[i]) == '4' => '2',
                Some('4') => continue,
                Some(_) => own,
            };
            toned(&mut syllables[i], becomes);
        }
    }
    syllables
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_changes_beside_another() {
        let said = |phrase: &str, read: &str| {
            changed(phrase, read.split(' ').map(String::from).collect()).join(" ")
        };
        assert_eq!(said("你好", "ni3 hao3"), "ni2 hao3");
        assert_eq!(said("展览馆", "zhan3 lan3 guan3"), "zhan2 lan2 guan3");
        assert_eq!(said("不是", "bu4 shi4"), "bu2 shi4");
        assert_eq!(said("一起", "yi1 qi3"), "yi4 qi3");
        assert_eq!(said("统一", "tong3 yi1"), "tong3 yi1");
    }

    #[test]
    fn words_and_numbers_are_kept_whole() {
        let mut out = Vec::new();
        numbers("v1.2-a+b 5%.", &mut out);
        assert_eq!(out, ["v1.2-a", "+", "b", " ", "5%", "."]);
    }
}
