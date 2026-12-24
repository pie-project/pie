use std::sync::{Arc, OnceLock};

use crate::error::{Error, Result, Rule};
use crate::format::cbor::Value;
use crate::format::{align_up, Leaf, Object, Plane, Term, PLANE_ALIGN};

pub trait Layout: Send + Sync {
    fn id(&self) -> &str;
    fn validate(&self, name: &str, obj: &Object) -> Result<()>;
}

/// What an object stands for that is no tensor of the model's: a profile
/// names it in the object's `profile` attribute, and validates it.
pub trait Profile: Send + Sync {
    fn id(&self) -> &str;
    fn validate(&self, name: &str, obj: &Object) -> Result<()>;
}

/// The attribute an object names its [`Profile`] by.
pub const PROFILE: &str = "profile";

/// A compiled tokenizer's objects, each one of its files' bytes.
pub const TOKENIZER: &str = "pie.tokenizer/1";

/// A model's configuration as its release states it: JSON bytes.
pub const CONFIG: &str = "pie.config/1";

/// The attribute a foreign tensor saved permuted states its storage's order
/// by (a transposed view a torch file keeps as it lies): its dims, outermost
/// first, as its storage lays them. Its bytes lie in that order under its
/// own (logical) shape; a reader of them lays them back.
pub const LAID: &str = "laid";

/// The storage order of a `rank`-dim tensor's dims its `attributes` state
/// ([`LAID`]), where they state one.
///
/// # Errors
///
/// A stated order that is no order of the tensor's `rank` dims (a dim twice
/// or missing, one past them, no list of dims): read as it lies, the tensor
/// would land permuted with nothing to tell.
pub fn laid_in(
    attributes: Option<&Value>,
    rank: usize,
) -> std::result::Result<Option<Vec<usize>>, String> {
    let Some(stated) = attributes.and_then(|a| a.get(LAID)) else {
        return Ok(None);
    };
    let order: Option<Vec<usize>> = stated.as_array().and_then(|dims| {
        dims.iter()
            .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
            .collect()
    });
    let mut held = order.clone().unwrap_or_default();
    held.sort_unstable();
    match order {
        Some(order) if held.iter().copied().eq(0..rank) => Ok(Some(order)),
        Some(order) => Err(format!(
            "its storage order `{LAID}` is stated as {order:?}, which is no order of its {rank} dims"
        )),
        None => Err(format!(
            "its storage order `{LAID}` is stated as {stated:?}, which is no list of dims"
        )),
    }
}

/// The profile `obj` names, where it names one.
pub fn profile_of(obj: &Object) -> Option<&str> {
    profile_in(obj.attributes.as_ref())
}

/// The profile an object's `attributes` name, where they name one.
pub fn profile_in(attributes: Option<&Value>) -> Option<&str> {
    attr_text(attributes, PROFILE)
}

/// An object of bytes: one rank of `u8`, laid out by no layout.
struct Bytes(&'static str);

impl Profile for Bytes {
    fn id(&self) -> &str {
        self.0
    }

    fn validate(&self, name: &str, obj: &Object) -> Result<()> {
        if obj.layout.is_some() || obj.term != Some(Term::Leaf(Leaf::U8)) || obj.shape.len() != 1 {
            return Err(Error::reject(
                Rule::LayoutRule,
                format!(
                    "{name:?}: a {} object is one rank of u8 bytes, laid out by no layout",
                    self.0
                ),
            ));
        }
        Ok(())
    }
}

pub trait Encoding: Send + Sync {
    fn id(&self) -> &str;
    fn encode(&self, decoded: &[u8]) -> Result<Vec<u8>>;
    fn decode(&self, stored: &[u8], decoded_length: u64) -> Result<Vec<u8>>;
}

#[derive(Clone, Default)]
pub struct Vocabulary {
    layouts: Vec<Arc<dyn Layout>>,
    encodings: Vec<Arc<dyn Encoding>>,
    profiles: Vec<Arc<dyn Profile>>,
}

impl std::fmt::Debug for Vocabulary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vocabulary")
            .field(
                "layouts",
                &self.layouts.iter().map(|p| p.id()).collect::<Vec<_>>(),
            )
            .field(
                "encodings",
                &self.encodings.iter().map(|p| p.id()).collect::<Vec<_>>(),
            )
            .field(
                "profiles",
                &self.profiles.iter().map(|p| p.id()).collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl Vocabulary {
    pub fn standard() -> Self {
        let mut v = Self::default()
            .with_layout(SparseCsr)
            .with_profile(Bytes(TOKENIZER))
            .with_profile(Bytes(CONFIG));
        for row in gguf::TABLE {
            v = v.with_layout(gguf::Gguf::new(row));
        }
        #[cfg(feature = "zstd")]
        {
            v = v.with_encoding(zstd_seekable::ZstdSeekable);
        }
        v
    }

    pub(crate) fn shared() -> Arc<Vocabulary> {
        static STANDARD: OnceLock<Arc<Vocabulary>> = OnceLock::new();
        STANDARD
            .get_or_init(|| Arc::new(Vocabulary::standard()))
            .clone()
    }

    pub fn with_layout(mut self, profile: impl Layout + 'static) -> Self {
        self.layouts.push(Arc::new(profile));
        self
    }

    pub fn with_profile(mut self, profile: impl Profile + 'static) -> Self {
        self.profiles.push(Arc::new(profile));
        self
    }

    pub fn profile(&self, id: &str) -> Option<&dyn Profile> {
        self.profiles
            .iter()
            .rev()
            .find(|p| p.id() == id)
            .map(Arc::as_ref)
    }

    pub fn with_encoding(mut self, profile: impl Encoding + 'static) -> Self {
        self.encodings.push(Arc::new(profile));
        self
    }

    pub fn layout(&self, id: &str) -> Option<&dyn Layout> {
        self.layouts
            .iter()
            .rev()
            .find(|p| p.id() == id)
            .map(Arc::as_ref)
    }

    pub fn encoding(&self, id: &str) -> Option<&dyn Encoding> {
        self.encodings
            .iter()
            .rev()
            .find(|p| p.id() == id)
            .map(Arc::as_ref)
    }
}

fn attr_u64(attributes: Option<&Value>, key: &str) -> Option<u64> {
    attributes?.get(key)?.as_u64()
}

fn attr_text<'a>(attributes: Option<&'a Value>, key: &str) -> Option<&'a str> {
    attributes?.get(key)?.as_text()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrPlan {
    pub rows: u64,
    pub cols: u64,
    pub nnz: u64,
    pub index: Leaf,
    pub indptr: Plane,
    pub indices: Plane,
    pub values: Vec<Plane>,
    pub size: u64,
}

impl CsrPlan {
    pub fn of(
        name: &str,
        shape: &[u64],
        term: Option<&Term>,
        attributes: Option<&Value>,
    ) -> Result<CsrPlan> {
        let fail = |detail: String| {
            Err(Error::reject(
                Rule::LayoutRule,
                format!("{name:?}: {detail}"),
            ))
        };
        let [rows, cols] = shape[..] else {
            return fail("sparse_csr requires rank-2 shape".into());
        };
        let Some(term) = term else {
            return fail("sparse_csr requires a type for its values".into());
        };
        let Some(nnz) = attr_u64(attributes, "nnz") else {
            return fail("sparse_csr requires attribute 'nnz'".into());
        };
        let index = match attr_text(attributes, "index") {
            Some("u32") => Leaf::U32,
            Some("u64") => Leaf::U64,
            _ => return fail("sparse_csr requires attribute 'index' of \"u32\" or \"u64\"".into()),
        };
        let overflow = || Error::reject(Rule::Shape, format!("{name:?}: size overflows u64"));
        let indptr_len = rows
            .checked_add(1)
            .and_then(|n| index.size(n))
            .ok_or_else(overflow)?;
        let indices_at = align_up(indptr_len, PLANE_ALIGN).ok_or_else(overflow)?;
        let indices_len = index.size(nnz).ok_or_else(overflow)?;
        let values_at = indices_at
            .checked_add(indices_len)
            .and_then(|end| align_up(end, PLANE_ALIGN))
            .ok_or_else(overflow)?;
        let mut values = term.planes(&[nnz]).map_err(|e| e.at(name))?;
        for p in &mut values {
            p.offset = p.offset.checked_add(values_at).ok_or_else(overflow)?;
        }
        let size = match values.last() {
            Some(p) => p.offset.checked_add(p.len).ok_or_else(overflow)?,
            None => values_at,
        };
        Ok(CsrPlan {
            rows,
            cols,
            nnz,
            index,
            indptr: Plane {
                path: "indptr".into(),
                leaf: index,
                shape: vec![rows + 1],
                offset: 0,
                len: indptr_len,
            },
            indices: Plane {
                path: "indices".into(),
                leaf: index,
                shape: vec![nnz],
                offset: indices_at,
                len: indices_len,
            },
            values,
            size,
        })
    }
}

struct SparseCsr;

impl Layout for SparseCsr {
    fn id(&self) -> &str {
        "zt.sparse_csr/2"
    }

    fn validate(&self, name: &str, obj: &Object) -> Result<()> {
        let plan = CsrPlan::of(name, &obj.shape, obj.term.as_ref(), obj.attributes.as_ref())?;
        if obj.blob.decoded_size() != plan.size {
            return Err(Error::reject(
                Rule::Size,
                format!(
                    "{name:?}: decoded size {} != the {} sparse_csr requires",
                    obj.blob.decoded_size(),
                    plan.size
                ),
            ));
        }
        Ok(())
    }
}

pub mod gguf {

    use super::*;

    pub struct Row {
        pub name: &'static str,
        pub elems_per_block: u64,
        pub block_bytes: u64,
        pub term: Option<&'static str>,
    }

    const fn row(name: &'static str, epb: u64, bytes: u64, term: Option<&'static str>) -> Row {
        Row {
            name,
            elems_per_block: epb,
            block_bytes: bytes,
            term,
        }
    }

    pub const TABLE: &[Row] = &[
        row("q4_0", 32, 18, Some("g32_i4_f16_n")),
        row("q4_1", 32, 20, Some("g32_u4_f16_b_f16")),
        row("q5_0", 32, 22, Some("g32_i5_f16_n")),
        row("q5_1", 32, 24, Some("g32_u5_f16_b_f16")),
        row("q8_0", 32, 34, Some("g32_i8_f16_n")),
        row("q8_1", 32, 36, Some("g32_i8_f16_n")),
        row("q2_k", 256, 84, Some("g16_u2_g16_u4_f16_n_b_g16_u4_f16_n")),
        row("q3_k", 256, 110, Some("g16_i3_g16_i6_f16_n_n")),
        row("q4_k", 256, 144, Some("g32_u4_g8_u6_f16_n_b_g8_u6_f16_n")),
        row("q5_k", 256, 176, Some("g32_u5_g8_u6_f16_n_b_g8_u6_f16_n")),
        row("q6_k", 256, 210, Some("g16_i6_g16_i8_f16_n_n")),
        row("q8_k", 256, 292, Some("g256_i8_f32_n")),
        row("iq1_s", 256, 50, None),
        row("iq1_m", 256, 56, None),
        row("iq2_xxs", 256, 66, None),
        row("iq2_xs", 256, 74, None),
        row("iq2_s", 256, 82, None),
        row("iq3_xxs", 256, 98, None),
        row("iq3_s", 256, 110, None),
        row("iq4_nl", 32, 18, None),
        row("iq4_xs", 256, 136, None),
        row("mxfp4", 32, 17, Some("g32_e2m1_e8m0_n")),
        // PTQ1_0 (Prism-private ternary, `g128_t3_f16_n`): 128 weights per block,
        // 28 bytes (`qs[24]` + `qh[2]` + fp16 scale) = 1.75 bpw. Like the IQ
        // lattices it carries no ztensor term — the ternary `t3` code is not in
        // this crate's term grammar — so it is addressed by its layout id and the
        // block geometry alone (the checkpoint side owns the ternary arithmetic).
        row("ptq1_0", 128, 28, None),
        // TQ1_0 (ggml's ternary block): 256 weights per block, 54 bytes
        // (`qs[48]` + `qh[4]` + fp16 scale) = 1.6875 bpw. No ztensor term, as
        // PTQ1_0; the checkpoint side owns its arithmetic.
        row("tq1_0", 256, 54, None),
    ];

    pub fn row_of(name: &str) -> Option<&'static Row> {
        TABLE.iter().find(|r| r.name == name)
    }

    impl Row {
        pub fn layout_id(&self) -> String {
            format!("gguf.{}/2", self.name)
        }

        pub fn term(&self) -> Option<Term> {
            self.term
                .map(|t| Term::parse(t).expect("the table spells terms correctly"))
        }
    }

    pub(super) struct Gguf {
        row: &'static Row,
        id: String,
        term: Option<Term>,
    }

    impl Gguf {
        pub(super) fn new(row: &'static Row) -> Self {
            Gguf {
                row,
                id: row.layout_id(),
                term: row.term(),
            }
        }
    }

    impl Layout for Gguf {
        fn id(&self) -> &str {
            &self.id
        }

        fn validate(&self, name: &str, obj: &Object) -> Result<()> {
            let row = self.row;
            let fail = |detail: String| {
                Err(Error::reject(
                    Rule::LayoutRule,
                    format!("{name:?}: {detail}"),
                ))
            };
            match (&obj.term, &self.term) {
                (None, None) => {}
                (Some(got), Some(want)) if got == want => {}
                (Some(got), Some(want)) => {
                    return fail(format!("{} holds {want}, not {got}", row.layout_id()))
                }
                (Some(_), None) => {
                    return fail(format!(
                        "{} is a codebook format and takes no type",
                        row.layout_id()
                    ))
                }
                (None, Some(want)) => {
                    return fail(format!("{} requires type {want}", row.layout_id()))
                }
            }
            let attributes = obj.attributes.as_ref();
            if attr_u64(attributes, "elems_per_block") != Some(row.elems_per_block)
                || attr_u64(attributes, "block_bytes") != Some(row.block_bytes)
            {
                return fail(format!(
                    "{} requires elems_per_block {} and block_bytes {}",
                    row.layout_id(),
                    row.elems_per_block,
                    row.block_bytes
                ));
            }
            let fastest = obj.shape.last().copied().unwrap_or(1);
            if fastest % row.elems_per_block != 0 {
                return fail(format!(
                    "fastest axis {fastest} is not a multiple of {} elements per block",
                    row.elems_per_block
                ));
            }
            let blocks = obj.num_elements()? / row.elems_per_block;
            let expected = blocks.checked_mul(row.block_bytes).ok_or_else(|| {
                Error::reject(Rule::Shape, format!("{name:?}: size overflows u64"))
            })?;
            if obj.blob.decoded_size() != expected {
                return Err(Error::reject(
                    Rule::Size,
                    format!(
                        "{name:?}: decoded size {} != {expected} ({blocks} blocks of {})",
                        obj.blob.decoded_size(),
                        row.block_bytes
                    ),
                ));
            }
            Ok(())
        }
    }
}

#[cfg(feature = "zstd")]
mod zstd_seekable {
    use std::io::Write;

    use super::Encoding;
    use crate::error::{Error, Result, Rule};

    const CHUNK: usize = 1 << 20;
    const MAX_FRAME: u64 = 16 << 20;
    const LEVEL: i32 = 3;
    const SKIPPABLE_MAGIC: u32 = 0x184D2A5E;
    const SEEKABLE_MAGIC: u32 = 0x8F92EAB1;

    pub struct ZstdSeekable;

    fn bad(detail: impl Into<String>) -> Error {
        Error::reject(Rule::Encoding, detail.into())
    }

    impl Encoding for ZstdSeekable {
        fn id(&self) -> &str {
            "zt.zstd-seekable/1"
        }

        fn encode(&self, decoded: &[u8]) -> Result<Vec<u8>> {
            let mut out = Vec::new();
            let mut entries: Vec<(u32, u32)> = Vec::new();
            for chunk in decoded.chunks(CHUNK) {
                let mut enc = zstd::stream::write::Encoder::new(Vec::new(), LEVEL)?;
                enc.include_checksum(true)?;
                enc.write_all(chunk)?;
                let frame = enc.finish()?;
                entries.push((frame.len() as u32, chunk.len() as u32));
                out.extend_from_slice(&frame);
            }
            let content_len = entries.len() * 8 + 9;
            out.extend(SKIPPABLE_MAGIC.to_le_bytes());
            out.extend((content_len as u32).to_le_bytes());
            for (c, d) in &entries {
                out.extend(c.to_le_bytes());
                out.extend(d.to_le_bytes());
            }
            out.extend((entries.len() as u32).to_le_bytes());
            out.push(0u8);
            out.extend(SEEKABLE_MAGIC.to_le_bytes());
            Ok(out)
        }

        fn decode(&self, stored: &[u8], decoded_length: u64) -> Result<Vec<u8>> {
            let n = stored.len();
            if n < 17 {
                return Err(bad("stream too short for a seek table"));
            }
            if stored[n - 4..] != SEEKABLE_MAGIC.to_le_bytes() {
                return Err(bad("missing seekable footer magic"));
            }
            let descriptor = stored[n - 5];
            if descriptor & 0x7f != 0 {
                return Err(bad("reserved descriptor bits set"));
            }
            let entry_size = if descriptor & 0x80 != 0 { 12 } else { 8 };
            let frames_n = u32::from_le_bytes(stored[n - 9..n - 5].try_into().unwrap()) as usize;
            let content_len = frames_n
                .checked_mul(entry_size)
                .and_then(|v| v.checked_add(9))
                .ok_or_else(|| bad("seek table size overflow"))?;
            let table_start = n
                .checked_sub(8 + content_len)
                .ok_or_else(|| bad("seek table larger than stream"))?;
            if stored[table_start..table_start + 4] != SKIPPABLE_MAGIC.to_le_bytes()
                || stored[table_start + 4..table_start + 8] != (content_len as u32).to_le_bytes()
            {
                return Err(bad("malformed seek table skippable frame"));
            }

            let mut expected: Vec<(u64, u64)> = Vec::with_capacity(frames_n);
            let mut pos = table_start + 8;
            let mut total_c = 0u64;
            let mut total_d = 0u64;
            for _ in 0..frames_n {
                let c = u32::from_le_bytes(stored[pos..pos + 4].try_into().unwrap()) as u64;
                let d = u32::from_le_bytes(stored[pos + 4..pos + 8].try_into().unwrap()) as u64;
                pos += entry_size;
                if d > MAX_FRAME {
                    return Err(bad("frame content exceeds 16 MiB"));
                }
                total_c += c;
                total_d += d;
                expected.push((c, d));
            }
            if total_d != decoded_length {
                return Err(bad(format!(
                    "seek table totals {total_d} bytes, declared decoded_length {decoded_length}"
                )));
            }
            if total_c != table_start as u64 {
                return Err(bad("frame sizes do not cover the stream"));
            }
            if let Some((_, first_d)) = expected.first() {
                for (_, d) in &expected[..expected.len() - 1] {
                    if d != first_d {
                        return Err(bad("non-final frames must be equal-sized"));
                    }
                }
            }

            let mut out = Vec::with_capacity(decoded_length as usize);
            let mut fpos = 0usize;
            for (c, d) in expected {
                let frame = &stored[fpos..fpos + c as usize];
                let decoded = zstd::bulk::decompress(frame, d as usize)
                    .map_err(|e| bad(format!("frame decompression failed: {e}")))?;
                if decoded.len() as u64 != d {
                    return Err(bad("frame decoded to a different size than declared"));
                }
                out.extend_from_slice(&decoded);
                fpos += c as usize;
            }
            Ok(out)
        }
    }
}
