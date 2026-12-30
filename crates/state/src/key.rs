//! Content keys.
//!
//! A token slot's hash chains the one before it, its token and its position,
//! under a domain derived from the model's identity: it names the whole
//! prefix up to that slot. A page's key hashes its slots', so it names the
//! whole prefix up to the page's end too, the same on every worker of one
//! model and page size.
//!
//! A row a picture fills holds what its tokens do not say: its slot chains
//! what the picture is and which of its rows this is as well ([`Rows`]), and
//! so do all the slots after it.

use serde::{Deserialize, Serialize};

pub type Hash256 = [u8; 32];

const DOMAIN_CONTEXT: &str = "pie kv cache domain v1";
const SLOT_CONTEXT: &str = "pie kv token-slot hash v1";
const MEDIA_CONTEXT: &str = "pie kv media-slot hash v1";
const PAGE_CONTEXT: &str = "pie kv page hash v1";

pub fn cache_domain(seed: &[u8]) -> Hash256 {
    let mut hasher = blake3::Hasher::new_derive_key(DOMAIN_CONTEXT);
    hasher.update(seed);
    *hasher.finalize().as_bytes()
}

pub fn chain_token_slot_hash(
    domain: &Hash256,
    prev: Option<&Hash256>,
    token: u32,
    position: u32,
) -> Hash256 {
    // The same bytes as one update each, into the context's key derived once.
    let mut bytes = [0u8; 32 + 1 + 32 + 4 + 4];
    bytes[..32].copy_from_slice(domain);
    let mut at = 32;
    match prev {
        Some(prev) => {
            bytes[at] = 1;
            bytes[at + 1..at + 33].copy_from_slice(prev);
            at += 33;
        }
        None => {
            bytes[at] = 0;
            at += 1;
        }
    }
    bytes[at..at + 4].copy_from_slice(&token.to_le_bytes());
    bytes[at + 4..at + 8].copy_from_slice(&position.to_le_bytes());
    let mut hasher = derived(SLOT_CONTEXT).clone();
    hasher.update(&bytes[..at + 8]);
    *hasher.finalize().as_bytes()
}

/// `blake3::Hasher::new_derive_key(context)`, derived once a context.
fn derived(context: &'static str) -> &'static blake3::Hasher {
    use std::sync::OnceLock;
    static SLOT: OnceLock<blake3::Hasher> = OnceLock::new();
    static PAGE: OnceLock<blake3::Hasher> = OnceLock::new();
    let cell = if context == SLOT_CONTEXT {
        &SLOT
    } else {
        &PAGE
    };
    debug_assert!(context == SLOT_CONTEXT || context == PAGE_CONTEXT);
    cell.get_or_init(|| blake3::Hasher::new_derive_key(context))
}

pub fn chain_slots(
    domain: &Hash256,
    mut prev: Option<Hash256>,
    start: u64,
    tokens: &[u32],
) -> Vec<Hash256> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| {
            let hash =
                chain_token_slot_hash(domain, prev.as_ref(), token, (start + i as u64) as u32);
            prev = Some(hash);
            hash
        })
        .collect()
}

/// The slot of a row a media run fills: row `row` of the run `name` hashes.
fn chain_media_slot_hash(
    domain: &Hash256,
    prev: Option<&Hash256>,
    token: u32,
    position: u32,
    name: &Hash256,
    row: u32,
) -> Hash256 {
    let slot = chain_token_slot_hash(domain, prev, token, position);
    let mut hasher = blake3::Hasher::new_derive_key(MEDIA_CONTEXT);
    hasher.update(&slot);
    hasher.update(name);
    hasher.update(&row.to_le_bytes());
    *hasher.finalize().as_bytes()
}

/// What the rows from `at` on hold, to the next one's.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Segment {
    at: u32,
    /// The media run they are of, by its hash, and which of its rows the
    /// first is; none where they are their tokens'.
    media: Option<(Hash256, u32)>,
    /// How far their positions run behind their slots: a run's rows are
    /// keyed at its first's.
    lag: u32,
}

/// Rows as their keys name them: a token each, what the media among them
/// is, and how far that moved the positions of the rows after it. A part of
/// a sequence that states nothing of its first rows goes on as the rows
/// before it stand.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rows {
    tokens: Vec<u32>,
    segments: Vec<Segment>,
}

impl From<&[u32]> for Rows {
    fn from(tokens: &[u32]) -> Rows {
        Rows {
            tokens: tokens.to_vec(),
            segments: Vec::new(),
        }
    }
}

impl Rows {
    /// `tokens` whose positions run `lag` behind their slots, up to the
    /// first of `media`: runs of `(at, rows, name, lag)`, in order, each
    /// setting the positions after it `lag` further back.
    #[must_use]
    pub fn holding(tokens: &[u32], lag: u32, media: &[(u32, u32, Hash256, u32)]) -> Rows {
        let mut rows = Rows::from(tokens);
        let mut behind = lag;
        rows.state(0, None, behind);
        for &(at, count, name, lag) in media {
            rows.state(at, Some((name, 0)), behind);
            behind += lag;
            rows.state(at + count, None, behind);
        }
        rows
    }

    /// `count` rows of the media run `name` hashes, from its row `first`,
    /// their positions `lag` behind their slots.
    #[must_use]
    pub fn of_run(count: u32, lag: u32, name: Hash256, first: u32) -> Rows {
        let mut rows = Rows::from(&vec![0; count as usize][..]);
        rows.state(0, Some((name, first)), lag);
        rows.state(count, None, lag);
        rows
    }

    fn state(&mut self, at: u32, media: Option<(Hash256, u32)>, lag: u32) {
        if self.segments.last().is_some_and(|last| last.at == at) {
            self.segments.pop();
        }
        self.segments.push(Segment { at, media, lag });
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The rows' tokens, where they say all the rows hold.
    #[must_use]
    pub fn text(&self) -> Option<&[u32]> {
        let plain = |s: &Segment| s.media.is_none() && s.lag == 0;
        self.segments.iter().all(plain).then_some(&self.tokens)
    }

    /// Rows `[from, to)`, stating what they hold.
    #[must_use]
    pub fn cut(&self, from: usize, to: usize) -> Rows {
        let mut cut = Rows::from(&self.tokens[from..to]);
        for segment in &self.segments {
            let at = segment.at as usize;
            if at > to {
                break;
            }
            let into = from.saturating_sub(at) as u32;
            let media = segment.media.map(|(name, row)| (name, row + into));
            cut.state(at.saturating_sub(from) as u32, media, segment.lag);
        }
        cut
    }

    pub fn truncate(&mut self, rows: usize) {
        if rows < self.len() {
            self.tokens.truncate(rows);
            self.segments.retain(|segment| segment.at as usize <= rows);
        }
    }

    /// `after`, following these rows.
    pub fn extend(&mut self, after: &Rows) {
        let base = self.tokens.len() as u32;
        self.tokens.extend_from_slice(&after.tokens);
        for segment in &after.segments {
            self.state(base + segment.at, segment.media, segment.lag);
        }
    }

    /// The most of the first `rows` that end inside no media run, by whole
    /// pages counted from slot `held`, where these rows start.
    #[must_use]
    pub fn whole(&self, held: u64, rows: u64, page: u64) -> u64 {
        let inside = |row: u64| {
            let after = self.segments.partition_point(|s| u64::from(s.at) <= row);
            let of = after.checked_sub(1).map(|i| &self.segments[i]);
            of.is_some_and(|s| {
                s.media
                    .is_some_and(|(_, first)| first > 0 || row > u64::from(s.at))
            })
        };
        let mut end = (held + rows) / page * page;
        while end > held && inside(end - held) {
            end -= page;
        }
        end.saturating_sub(held)
    }

    /// The rows a media run ends before, first to last: what follows starts
    /// inside none.
    pub fn run_ends(&self) -> impl DoubleEndedIterator<Item = u64> + '_ {
        self.segments.windows(2).filter_map(|pair| {
            let (name, first) = pair[0].media?;
            let goes_on = Some((name, first + (pair[1].at - pair[0].at)));
            (pair[1].media != goes_on).then_some(u64::from(pair[1].at))
        })
    }

    /// The slots' hashes of rows `[from, to)`, row 0 at slot 0 of `start`,
    /// `prev` the hash of the slot before `from`.
    #[must_use]
    pub fn chain(
        &self,
        domain: &Hash256,
        mut prev: Option<Hash256>,
        start: u64,
        from: usize,
        to: usize,
    ) -> Vec<Hash256> {
        let mut next = self.segments.partition_point(|s| s.at as usize <= from);
        (from..to)
            .map(|row| {
                while self
                    .segments
                    .get(next)
                    .is_some_and(|s| s.at as usize <= row)
                {
                    next += 1;
                }
                let segment = next.checked_sub(1).map(|i| &self.segments[i]);
                let position = (start + row as u64) as u32 - segment.map_or(0, |s| s.lag);
                let token = self.tokens[row];
                let hash = match segment.and_then(|s| Some((s, s.media.as_ref()?))) {
                    Some((s, (name, first))) => chain_media_slot_hash(
                        domain,
                        prev.as_ref(),
                        token,
                        position,
                        name,
                        first + (row as u32 - s.at),
                    ),
                    None => chain_token_slot_hash(domain, prev.as_ref(), token, position),
                };
                prev = Some(hash);
                hash
            })
            .collect()
    }
}

/// A page's hash over its slots: what one engine's cache keys a page by. It
/// depends on the page size.
pub fn page_hash(slot_hashes: &[Option<Hash256>]) -> Hash256 {
    let mut bytes = Vec::with_capacity(8 + slot_hashes.len() * 33);
    bytes.extend_from_slice(&(slot_hashes.len() as u64).to_le_bytes());
    for slot in slot_hashes {
        match slot {
            Some(hash) => {
                bytes.push(1);
                bytes.extend_from_slice(hash);
            }
            None => bytes.push(0),
        }
    }
    let mut hasher = derived(PAGE_CONTEXT).clone();
    hasher.update(&bytes);
    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_names_its_whole_prefix() {
        let domain = cache_domain(b"model");
        let a = chain_slots(&domain, None, 0, &[1, 2, 3]);
        let b = chain_slots(&domain, None, 0, &[9, 2, 3]);
        assert_ne!(a[2], b[2], "an earlier token changes every later key");
        let other = chain_slots(&cache_domain(b"other"), None, 0, &[1, 2, 3]);
        assert_ne!(a[2], other[2], "another model's domain changes every key");
    }

    /// Tokens 0..40, a run of 10 rows at `at` whose positions span 4.
    fn pictured(at: u32, name: u8) -> Rows {
        let tokens: Vec<u32> = (0..40)
            .map(|i| if (at..at + 10).contains(&i) { 99 } else { i })
            .collect();
        Rows::holding(&tokens, 0, &[(at, 10, [name; 32], 6)])
    }

    #[test]
    fn a_pictures_rows_and_all_after_them_are_keyed_by_what_it_is() {
        let domain = cache_domain(b"model");
        let all = |rows: &Rows| rows.chain(&domain, None, 0, 0, rows.len());
        let (a, b) = (all(&pictured(5, 1)), all(&pictured(5, 2)));
        assert_eq!(a[..5], b[..5]);
        assert!((5..40).all(|row| a[row] != b[row]));
        // The same picture a row later: nothing past where they part.
        let later = all(&pictured(6, 1));
        assert_eq!(a[..5], later[..5]);
        assert!((5..40).all(|row| a[row] != later[row]));
        // Pads that hold no picture are not one's rows, and rows whose
        // positions a picture did not move are not those it did.
        let pads = all(&Rows::from(&pictured(5, 1).tokens[..]));
        assert!((5..40).all(|row| a[row] != pads[row]));
        let prev = Some(a[14]);
        let moved = pictured(5, 1).chain(&domain, prev, 0, 15, 16);
        let still = Rows::from(&pictured(5, 1).tokens[..]).chain(&domain, prev, 0, 15, 16);
        assert_ne!(moved, still);
    }

    /// Two clips of the same frames at other times: one run by its name,
    /// apart from the first token of a stamp between its frames that differs.
    #[test]
    fn a_run_s_own_text_keys_its_rows() {
        let domain = cache_domain(b"model");
        let stamped = |stamp: u32| {
            let mut tokens = vec![99; 12];
            tokens[5] = stamp;
            Rows::holding(&tokens, 0, &[(1, 10, [7; 32], 0)]).chain(&domain, None, 0, 0, 12)
        };
        let (a, b) = (stamped(1), stamped(2));
        assert_eq!(a[..5], b[..5]);
        assert!((5..12).all(|row| a[row] != b[row]));
    }

    #[test]
    fn rows_logged_in_parts_are_keyed_as_whole() {
        let domain = cache_domain(b"model");
        let whole = pictured(5, 1);
        let keys = whole.chain(&domain, None, 0, 0, 40);
        for cuts in [[5, 15], [8, 12], [4, 30], [15, 16]] {
            let mut log = Rows::default();
            for (from, to) in [(0, cuts[0]), (cuts[0], cuts[1]), (cuts[1], 40)] {
                log.extend(&whole.cut(from, to));
            }
            assert_eq!(log.chain(&domain, None, 0, 0, 40), keys);
            assert_eq!(log.run_ends().collect::<Vec<_>>(), [15]);
            log.truncate(cuts[1]);
            // Rows that state nothing go on as the log stands.
            if cuts[1] >= 15 {
                log.extend(&Rows::from(&whole.tokens[cuts[1]..]));
                assert_eq!(log.chain(&domain, None, 0, 0, 40), keys);
            }
        }
        assert_eq!(whole.whole(0, 40, 4), 40);
        assert_eq!(whole.whole(0, 13, 4), 4);
        assert_eq!(whole.whole(3, 12, 4), 5);
    }

    #[test]
    fn the_keys_are_the_ones_hashed_piece_by_piece() {
        let slot = |domain: &Hash256, prev: Option<&Hash256>, token: u32, position: u32| {
            let mut hasher = blake3::Hasher::new_derive_key(SLOT_CONTEXT);
            hasher.update(domain);
            match prev {
                Some(prev) => {
                    hasher.update(&[1]);
                    hasher.update(prev);
                }
                None => {
                    hasher.update(&[0]);
                }
            }
            hasher.update(&token.to_le_bytes());
            hasher.update(&position.to_le_bytes());
            *hasher.finalize().as_bytes()
        };
        let page = |slots: &[Option<Hash256>]| {
            let mut hasher = blake3::Hasher::new_derive_key(PAGE_CONTEXT);
            hasher.update(&(slots.len() as u64).to_le_bytes());
            for slot in slots {
                match slot {
                    Some(hash) => {
                        hasher.update(&[1]);
                        hasher.update(hash);
                    }
                    None => {
                        hasher.update(&[0]);
                    }
                }
            }
            *hasher.finalize().as_bytes()
        };
        let domain = cache_domain(b"model");
        let slots = chain_slots(&domain, None, 7, &[5, 0, u32::MAX, 42]);
        assert_eq!(slots[0], slot(&domain, None, 5, 7));
        assert_eq!(slots[3], slot(&domain, Some(&slots[2]), 42, 10));
        let mixed = [Some(slots[0]), None, Some(slots[2]), Some(slots[3])];
        assert_eq!(page_hash(&mixed), page(&mixed));
        assert_eq!(page_hash(&[]), page(&[]));
    }
}
