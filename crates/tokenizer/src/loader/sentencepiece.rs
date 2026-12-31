//! A SentencePiece model (`tokenizer.model`): its pieces with their scores
//! and kinds, and how it normalizes a text, as its protobuf states them. A
//! BPE is read; a model of another kind is refused by its name. The file may
//! be anyone's: every length is held against what is left of it.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::bpe::BpeTable;
use crate::normalize::{Charsmap, Step};
use crate::{AddedToken, DummyPrefix, Pipeline, Tokenizer};

const NORMAL: u64 = 1;
const UNKNOWN: u64 = 2;
const CONTROL: u64 = 3;
const USER_DEFINED: u64 = 4;
const BYTE: u64 = 6;

/// The marker a space is written as.
const MARKER: &str = "\u{2581}";

/// The most bytes a piece spells: its every split is looked up.
const LONGEST: usize = 4096;

/// Whether `path` is one by its name: a `*.model` but tiktoken's.
pub(crate) fn is_sentencepiece_path(path: &Path) -> bool {
    path.extension().and_then(|extension| extension.to_str()) == Some("model")
        && !super::is_tiktoken_path(path)
}

pub fn from_file(path: &Path) -> Result<Tokenizer> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    from_slice(&bytes).with_context(|| format!("reading {}", path.display()))
}

/// What a protobuf message holds under a field: a number, or bytes.
enum Held<'a> {
    Varint(u64),
    Fixed32(u32),
    Fixed64,
    Bytes(&'a [u8]),
}

impl<'a> Held<'a> {
    fn number(&self) -> Result<u64> {
        match self {
            Self::Varint(n) => Ok(*n),
            _ => bail!("a number of the model is stored as something else"),
        }
    }

    fn bytes(&self) -> Result<&'a [u8]> {
        match self {
            Self::Bytes(bytes) => Ok(bytes),
            _ => bail!("a string or message of the model is stored as a number"),
        }
    }
}

/// The fields of a protobuf message, in the order they lie.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let (&byte, rest) = self.0.split_first().context("the model is cut short")?;
            self.0 = rest;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        bail!("a number of the model runs past ten bytes")
    }

    fn take(&mut self, len: u64) -> Result<&'a [u8]> {
        let len = usize::try_from(len).ok().filter(|len| *len <= self.0.len());
        let len = len.context("the model is cut short: a field runs past its end")?;
        let (taken, rest) = self.0.split_at(len);
        self.0 = rest;
        Ok(taken)
    }

    fn field(&mut self) -> Result<(u64, Held<'a>)> {
        let key = self.varint()?;
        let held = match key & 7 {
            0 => Held::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Held::Fixed64
            }
            2 => {
                let len = self.varint()?;
                Held::Bytes(self.take(len)?)
            }
            5 => {
                let mut word = [0; 4];
                word.copy_from_slice(self.take(4)?);
                Held::Fixed32(u32::from_le_bytes(word))
            }
            wire => bail!("this is no SentencePiece model: a field of wire type {wire}"),
        };
        Ok((key >> 3, held))
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Held<'a>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_empty() {
            return None;
        }
        let field = self.field();
        if field.is_err() {
            self.0 = &[];
        }
        Some(field)
    }
}

struct Piece {
    text: String,
    score: f32,
    kind: u64,
}

fn piece(message: &[u8]) -> Result<Piece> {
    let mut piece = Piece {
        text: String::new(),
        score: 0.0,
        kind: NORMAL,
    };
    for field in Fields(message) {
        match field? {
            (1, held) => {
                let text = std::str::from_utf8(held.bytes()?).context("a piece is text")?;
                piece.text = text.to_string();
            }
            (2, Held::Fixed32(bits)) => piece.score = f32::from_bits(bits),
            (3, held) => piece.kind = held.number()?,
            _ => {}
        }
    }
    ensure!(!piece.text.is_empty(), "a piece spells nothing");
    ensure!(
        piece.text.len() <= LONGEST,
        "a piece of {} bytes is longer than any vocabulary's",
        piece.text.len()
    );
    ensure!(
        !piece.score.is_nan(),
        "the score of the piece {:?} is no number",
        piece.text
    );
    Ok(piece)
}

/// What the model states besides its pieces, each at the format's default
/// where it states nothing.
struct Stated<'a> {
    model_type: u64,
    whitespace_as_suffix: bool,
    charsmap: &'a [u8],
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

/// The tokenizer a SentencePiece model holds.
///
/// # Errors
///
/// A file that is none, a model that is no BPE, or one that states what this
/// build does not do.
pub fn from_slice(model: &[u8]) -> Result<Tokenizer> {
    let mut pieces = Vec::new();
    let mut stated = Stated {
        model_type: 1,
        whitespace_as_suffix: false,
        charsmap: &[],
        add_dummy_prefix: true,
        remove_extra_whitespaces: true,
        escape_whitespaces: true,
    };
    for field in Fields(model) {
        match field? {
            (1, held) => {
                let at = pieces.len();
                let read = held.bytes().and_then(piece);
                pieces.push(read.with_context(|| format!("piece {at}"))?);
            }
            (2, held) => {
                for field in Fields(held.bytes()?) {
                    match field? {
                        (3, held) => stated.model_type = held.number()?,
                        (24, held) => stated.whitespace_as_suffix = held.number()? != 0,
                        _ => {}
                    }
                }
            }
            (3, held) => {
                for field in Fields(held.bytes()?) {
                    match field? {
                        (2, held) => stated.charsmap = held.bytes()?,
                        (3, held) => stated.add_dummy_prefix = held.number()? != 0,
                        (4, held) => stated.remove_extra_whitespaces = held.number()? != 0,
                        (5, held) => stated.escape_whitespaces = held.number()? != 0,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    ensure!(!pieces.is_empty(), "this SentencePiece model has no pieces");
    match stated.model_type {
        2 => {}
        kind => bail!(
            "this SentencePiece model is a {}; a BPE is read, and a unigram from a \
             tokenizer.json",
            match kind {
                1 => "unigram",
                3 => "word model",
                4 => "character model",
                _ => "model of a kind this build does not know",
            }
        ),
    }
    ensure!(
        !stated.whitespace_as_suffix,
        "this SentencePiece model writes a space after its word (`treat_whitespace_as_suffix`), \
         which this build does not"
    );
    build(&pieces, &stated)
}

fn build(pieces: &[Piece], stated: &Stated) -> Result<Tokenizer> {
    u32::try_from(pieces.len()).context("a vocabulary that size cannot be indexed")?;
    let mut ids: HashMap<&str, u32> = HashMap::with_capacity(pieces.len());
    let mut added = Vec::new();
    let mut byte_ids = [None; 256];
    let mut unknown = None;
    for (id, piece) in (0u32..).zip(pieces) {
        let text = piece.text.as_str();
        ensure!(
            ids.insert(text, id).is_none(),
            "the piece {text:?} is stated twice"
        );
        match piece.kind {
            NORMAL => {}
            BYTE => {
                let byte = crate::byte_fallback_value(text.as_bytes())
                    .with_context(|| format!("the byte piece {text:?} names no byte"))?;
                byte_ids[byte as usize] = Some(id);
            }
            UNKNOWN | CONTROL | USER_DEFINED => {
                if piece.kind == UNKNOWN {
                    ensure!(unknown.is_none(), "two pieces are the unknown one");
                    unknown = Some(id);
                }
                added.push(AddedToken {
                    id,
                    content: text.to_string(),
                    special: piece.kind != USER_DEFINED,
                    lstrip: false,
                    rstrip: false,
                    text: false,
                });
            }
            kind => bail!("the piece {text:?} is of kind {kind}, which this build does not read"),
        }
    }
    let unknown = unknown.context("no piece is the unknown one")?;
    let missing = byte_ids.iter().filter(|id| id.is_none()).count();
    ensure!(
        missing == 0 || missing == 256,
        "{missing} bytes have no piece of their own, and the others have"
    );

    let vocab = pieces
        .iter()
        .map(|piece| piece.text.clone().into_bytes())
        .collect();
    let bpe = BpeTable::from_canonical(vocab, &merges(pieces, &ids)?, byte_ids)?;

    let mut normalizers = Vec::new();
    let defined = || (added.iter()).filter(|token| !token.special);
    if !stated.charsmap.is_empty() {
        let map = Charsmap::read(stated.charsmap.to_vec())?;
        if let Some(token) = defined().find(|token| map.apply(&token.content) != token.content) {
            bail!(
                "the character map rewrites the piece {:?}, which stands as it is written",
                token.content
            );
        }
        normalizers.push(Step::Charsmap(map));
    }
    let after: Vec<u32> = defined().map(|token| token.id).collect();
    let pipeline = Pipeline::ByteFallbackReplace {
        normalizer_from: " ".to_string(),
        normalizer_to: if stated.escape_whitespaces {
            MARKER.to_string()
        } else {
            " ".to_string()
        },
        unk_token_id: Some(unknown),
        dummy_prefix: if stated.add_dummy_prefix {
            DummyPrefix::Input
        } else {
            DummyPrefix::None
        },
        strip_decoder_marker: stated.add_dummy_prefix || stated.remove_extra_whitespaces,
        normalizers,
        split_markers: false,
        split_cjk: false,
        squeeze_spaces: stated.remove_extra_whitespaces,
    };
    Tokenizer::new(bpe, pipeline, added)?.match_after_normalizer(&after)
}

/// Every two pieces that join into a third, the third's score first: pieces
/// of one score rank alike, and the leftmost pair of a text merges first.
fn merges(pieces: &[Piece], ids: &HashMap<&str, u32>) -> Result<Vec<(u32, u32, u32, u32)>> {
    let normal = |id: &u32| pieces[*id as usize].kind == NORMAL;
    let part = |text: &str| ids.get(text).copied().filter(normal);
    let mut order: Vec<u32> = (0..pieces.len() as u32).filter(normal).collect();
    let score = |id: u32| pieces[id as usize].score;
    order.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
    let mut merges = Vec::new();
    let mut rank = 0;
    for (i, &id) in order.iter().enumerate() {
        if i > 0 && score(id) != score(order[i - 1]) {
            rank += 1;
        }
        let text = pieces[id as usize].text.as_str();
        // Pieces merge by their ids here, so each character has to be one.
        let mut chars = text.chars();
        if text.chars().nth(1).is_some()
            && let Some(c) = chars.find(|c| !ids.contains_key(c.encode_utf8(&mut [0; 4]) as &str))
        {
            bail!("the piece {text:?} is made of {c:?}, which is no piece");
        }
        for (at, _) in text.char_indices().skip(1) {
            let (left, right) = text.split_at(at);
            if let (Some(left), Some(right)) = (part(left), part(right)) {
                merges.push((left, right, rank, id));
            }
        }
    }
    Ok(merges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mark, Specials};

    fn field(number: u8, body: &[u8]) -> Vec<u8> {
        let len = body.len();
        assert!(len < 1 << 14, "two bytes of length are written");
        let mut out = vec![number << 3 | 2, len as u8 | 0x80, (len >> 7) as u8];
        out.extend(body);
        out
    }

    /// A model of `kind` that keeps 256 byte pieces, `<unk>`, the marker
    /// `<m>` and the letters and joins below, best first.
    fn model(kind: u8) -> Vec<u8> {
        let mut pieces = vec![("<unk>".to_string(), 0.0f32, UNKNOWN)];
        pieces.extend((0..=255u8).map(|b| (format!("<0x{b:02X}>"), 0.0, BYTE)));
        pieces.push(("<m>".into(), 0.0, USER_DEFINED));
        let joins = ["aa", "aaa", "\u{2581}b", "\u{2581}", "a", "b"];
        for (score, piece) in (1u8..).zip(joins) {
            pieces.push((piece.into(), -f32::from(score), NORMAL));
        }
        let mut out = Vec::new();
        for (text, score, kind) in &pieces {
            let mut body = field(1, text.as_bytes());
            body.push(2 << 3 | 5);
            body.extend(score.to_le_bytes());
            body.extend([3 << 3, *kind as u8]);
            out.extend(field(1, &body));
        }
        out.extend(field(2, &[3 << 3, kind]));
        // A map of one key, a newline to a space.
        let mut units = [0u32; 256];
        units[0] = 64 << 10;
        units[64 ^ 10] = (1 << 8 | 10) | (1 << 10);
        units[64 ^ 10 ^ 1] = 1 << 31;
        let mut map = 1024u32.to_le_bytes().to_vec();
        map.extend(units.iter().flat_map(|unit| unit.to_le_bytes()));
        map.extend(b" \0");
        out.extend(field(3, &field(2, &map)));
        out
    }

    #[test]
    fn a_sentencepiece_model_reads_as_it_states_itself() {
        let bytes = model(2);
        let read = from_slice(&bytes).expect("it reads");
        let [m, aa, aaa, b_word, space, a, b] = [257u32, 258, 259, 260, 261, 262, 263];
        // Spaces run into one and none is kept at an end; a newline is one.
        assert_eq!(read.encode(" aa \n b "), [space, aa, b_word]);
        // Two pairs of one score: the leftmost merges.
        assert_eq!(read.encode("aaaa"), [space, aa, aa]);
        assert_eq!(read.encode("aaa"), [space, aaa]);
        assert_eq!(read.encode("b\u{e9}"), [b_word, 1 + 0xC3, 1 + 0xA9]);
        // A marker stands in a template, and is text in a request.
        assert_eq!(read.encode("<m>\nb"), [space, m, b_word]);
        let data = read.encode_marked(&[(Mark::Control, "a <m> "), (Mark::Data, " b<m>")]);
        assert_eq!(data[..5], [space, a, space, m, b_word]);
        assert!(!data[5..].contains(&m));
        let text = read.decode(&[b_word, 1 + 0xC3, 1 + 0xA9, space, b], Specials::Skip);
        assert_eq!(text, "b\u{e9} b");
        let kept = Tokenizer::from_canonical(&read.to_canonical().unwrap()).unwrap();
        assert_eq!(kept.encode(" aa \n b "), [space, aa, b_word]);

        let why = |model: &[u8]| format!("{:#}", from_slice(model).err().expect("a refusal"));
        assert!(why(&model(1)).contains("unigram"));
        for cut in (1..bytes.len()).step_by(97) {
            // Cut at a field's end it is a smaller model; anywhere else, none.
            let _ = from_slice(&bytes[..cut]);
        }
        assert!(why(&[0x0a, 0xff, 0xff, 0xff, 0xff, 0x7f]).contains("cut short"));
    }
}
