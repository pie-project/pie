//! A location describes stored bytes. Only a checked read can attest to decoded bytes.
use crate::{Container, Error, Header, wire::Shard};
use spec_macros::{sketch, spec};
use std::{ops::Range, pin::Pin};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Hint {
    Prefetch,
    Scattered,
    Evict,
}

#[spec(
    "A handle pins one immutable generation. Files, mappings, chunk sequences and lazy remote sources expose the same half-open byte ranges.",
    "A successful read returns exactly the requested bytes, including across empty chunks. An in-bounds empty read performs no I/O. Short reads, changed generations and fetch failures are errors.",
    "Lazy sources fetch on demand within their supplied cache budget. Never fetch the entire model to inspect a header. Retain the failure cause. No process-wide mount table is required."
)]
pub trait Source: Send + Sync {
    fn size(&self) -> u64;
    fn read(&self, range: Range<u64>) -> Result<Vec<u8>, Error>;

    /// A browser source can suspend here and decline synchronous reads.
    /// Local implementations may complete immediately.
    fn fetch(
        &self,
        range: Range<u64>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, Error>> + '_>> {
        Box::pin(async move { self.read(range) })
    }

    /// Return a stable contiguous borrow or None. Never copy or fetch to manufacture a borrow.
    fn borrow(&self, _range: Range<u64>) -> Result<Option<&[u8]>, Error> {
        Ok(None)
    }

    /// Report whether an exact, stable borrow is possible without copying or fetching.
    fn contiguous(&self, range: Range<u64>) -> Result<bool, Error> {
        Ok(self.borrow(range)?.is_some())
    }

    /// Report exclusive coverage only if the enclosing pages contain no other live data.
    fn page_exclusive(&self, _range: Range<u64>) -> bool {
        false
    }

    /// A hint cannot invalidate a live borrow. Return false if the source cannot honor it.
    fn advise(&self, _range: Range<u64>, _hint: Hint) -> Result<bool, Error> {
        Ok(false)
    }
}

#[spec(
    "Resolve by validated shard ID and the declared identity in this root. The application chooses the location. Never interpret the ID as a path.",
    "A resolver may return a lazy handle. Pin its generation, check actual size before use and treat the source as raw bytes even when it contains a root."
)]
pub trait Resolver: Send + Sync {
    fn resolve(&self, shard: &str, expected: &Shard) -> Result<Box<dyn Source>, Error>;
}

#[spec(
    "A direct address refers to raw bytes of one source generation. File alignment alone cannot prove pointer, device or transfer alignment."
)]
pub struct Location<'a> {
    pub source: &'a dyn Source,
    pub bytes: Range<u64>,
}

#[spec(
    "Capabilities describe the current source, never evidence of integrity. Resolve only the selected shard. A chunk boundary can prevent borrowing while still permitting a direct read."
)]
pub struct Capabilities {
    pub raw_location: bool,
    pub contiguous_borrow: bool,
    pub source_alignment: Option<u64>,
    pub page_exclusive: bool,
    pub block_verification: bool,
    pub can_decode: bool,
    pub can_interpret: bool,
}

#[spec(
    "The header, resolver, verification cache and any direct views belong to the same open root."
)]
pub struct Tensor<'a> {
    container: &'a Container,
    header: &'a Header,
}

impl Container {
    #[spec(
        "Exact name lookup examines the index alone. Tensor names carry no source or path information."
    )]
    pub fn tensor(&self, name: &str) -> Result<Tensor<'_>, Error> {
        let header = self
            .headers()
            .iter()
            .find(|h| h.name == name)
            .ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
        Ok(Tensor {
            container: self,
            header,
        })
    }

    #[spec(
        "Open the same checked index as open using asynchronous range reads. Do not block the browser thread or require contiguous storage."
    )]
    pub async fn open_async(
        root: Box<dyn Source>,
        shards: Box<dyn Resolver>,
    ) -> Result<Self, Error> {
        sketch!(
            "Fetch the suffix, leading magic and manifest from the pinned generation. Apply the same wire checks as synchronous open."
        )
    }
}

impl Tensor<'_> {
    pub fn header(&self) -> &Header {
        self.header
    }

    #[spec(
        "Expose capabilities without materializing a payload. Compression prevents direct addressing. A caller must still handle an unavailable mapping or a failed verification."
    )]
    pub fn capabilities(&self) -> Result<Capabilities, Error> {
        sketch!(
            "Check source generation, contiguity, page sharing, actual offset and available interpretations independently."
        )
    }

    #[spec(
        "Locate raw decoded bytes without reading them. A compressed payload has no such address. A location carries no integrity claim."
    )]
    pub fn locate(&self) -> Result<Location<'_>, Error> {
        sketch!(
            "Resolve and pin this source only. Keep the full source with the range, including a shard starting at zero."
        )
    }

    #[spec(
        "Borrow verified raw bytes only if the source can keep the contiguous mapping stable. Return Unsupported if copying or decoding is necessary."
    )]
    pub fn map(&self) -> Result<&[u8], Error> {
        sketch!(
            "Check the complete direct borrow against the tensor checksum. Preserve the borrow across concurrent reads and cache eviction."
        )
    }

    #[spec(
        "A hint changes no values or verification state. Decline eviction when a page also holds unrelated or live data, a checksum table or part of the index."
    )]
    pub fn advise(&self, hint: Hint) -> Result<bool, Error> {
        sketch!(
            "Check the actual page span, aliases and outstanding users. A best-effort hint never counts as confirmed release."
        )
    }

    #[spec(
        "Apply the same bounds, generation and verification rules as Container::read. Yield while waiting for a remote source."
    )]
    pub async fn read_async(&self, decoded: Range<u64>) -> Result<Vec<u8>, Error> {
        sketch!(
            "Fetch covering pages and ranges once. Keep incomplete work private across cancellation."
        )
    }

    #[spec(
        "Stream a decoded interval in order using bounded scratch. Verify each complete unit before exposing its requested portion.",
        "Without blocks, verify the entire tensor first or decline. On error a delivered prefix does not constitute a complete tensor."
    )]
    pub fn stream(
        &self,
        decoded: Range<u64>,
        output: &mut dyn std::io::Write,
    ) -> Result<(), Error> {
        sketch!(
            "Coalesce reads only within a pinned source. Check actual transfer alignment, capacity and EOF. Trim I/O padding and propagate any sink failure."
        )
    }

    #[spec(
        "Verify a complete decoded block supplied by a peer or direct I/O against the corresponding checked page of this tensor's table."
    )]
    #[ensures(
        "Refuse an absent table, invalid ordinal, wrong byte count or bad digest. A successful check applies only to these bytes at this ordinal."
    )]
    pub fn verify_block(&self, ordinal: u64, bytes: &[u8]) -> Result<(), Error> {
        sketch!(
            "Check the full containing table page before comparing its big-endian entry with the digest of the supplied block."
        )
    }

    #[spec(
        "Verify the tensor checksum over all decoded planes and padding independently of optional block checks. Unknown codecs cannot be verified."
    )]
    pub fn verify(&self) -> Result<(), Error> {
        sketch!(
            "Decode into a streaming checksum and compare at the exact end. Avoid materializing a second model-sized buffer."
        )
    }
}
