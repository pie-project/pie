//! Select and verify decoded blocks first. Map to stored frames afterwards.
use crate::{Error, Header};
use spec_macros::{sketch, spec};
use std::ops::Range;

#[derive(Clone, Debug, Eq, PartialEq)]
#[spec(
    "A codec is independent of shape, type and layout. Consume exactly the stored range and reproduce exactly the declared decoded bytes including padding."
)]
pub struct Encoding {
    pub id: String,
    pub decoded_bytes: u64,
}

impl Encoding {
    #[spec(
        "For zt.zstd-seekable/1 require independent 1 byte to 16 MiB data frames followed by one seek table. All but the last have equal decoded size. The last cannot be larger.",
        "Check actual frame boundaries, checksums, full stored coverage and total decoded length. Reject external dictionaries and other skippable frames."
    )]
    #[ensures(
        "Corrupt, truncated or trailing frames must fail. Never zero-fill missing bytes or require an external dictionary."
    )]
    pub fn decode(&self, stored: &[u8]) -> Result<Vec<u8>, Error> {
        sketch!(
            "Reject an unavailable codec. Bound each decode and check every supplied frame and table checksum."
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[spec(
    "Split decoded bytes from zero. Use the actual final block and table page lengths. Store block and page hashes as big-endian u64 words."
)]
pub struct Blocks {
    pub size: u64,
    pub at: u64,
    pub pages: Vec<u8>,
}

impl Blocks {
    #[spec(
        "Block size is a power of two of at least 4096. The table starts on an eight-byte boundary in the same source. Each 16 KiB table page has one hash."
    )]
    pub fn table(&self, decoded_bytes: u64) -> Result<Range<u64>, Error> {
        if decoded_bytes == 0
            || self.size < 4096
            || !self.size.is_power_of_two()
            || !self.at.is_multiple_of(8)
        {
            return Err(Error::InvalidIndex);
        }
        let bytes = decoded_bytes.div_ceil(self.size) * 8;
        if self.pages.len() as u64 != bytes.div_ceil(16384) * 8 {
            return Err(Error::InvalidIndex);
        }
        Ok(self.at..self.at.checked_add(bytes).ok_or(Error::InvalidRange)?)
    }
}

impl Header {
    #[spec(
        "For raw storage the stored and decoded lengths coincide. Reject reversed intervals and inconsistent empty lengths."
    )]
    pub fn decoded_bytes(&self) -> Result<u64, Error> {
        let stored = self
            .stored
            .end
            .checked_sub(self.stored.start)
            .ok_or(Error::InvalidRange)?;
        let decoded = self.encoding.as_ref().map_or(stored, |e| e.decoded_bytes);
        if (stored == 0) != (decoded == 0) {
            return Err(Error::InvalidIndex);
        }
        Ok(decoded)
    }

    #[spec(
        "Return the smallest decoded interval covered by complete verification units. Without blocks the unit is the entire tensor."
    )]
    #[ensures(
        "Bounds are checked before the empty case. No file offset, compression frame or I/O alignment can change this interval."
    )]
    pub fn verification_range(&self, request: Range<u64>) -> Result<Range<u64>, Error> {
        let length = self.decoded_bytes()?;
        if request.start > request.end || request.end > length {
            return Err(Error::InvalidRange);
        }
        if request.is_empty() {
            return Ok(request);
        }
        let Some(blocks) = &self.blocks else {
            return Ok(0..length);
        };
        blocks.table(length)?;
        let start = request.start - request.start % blocks.size;
        let end = request
            .end
            .checked_next_multiple_of(blocks.size)
            .unwrap_or(length);
        Ok(start..end.min(length))
    }

    #[spec(
        "Verify table pages before trusting block checksums. Verify the full decoded blocks before exposing the request. A valid frame checksum alone is insufficient."
    )]
    #[ensures(
        "A whole-tensor check covers every decoded byte including padding. Failed checks cannot populate a verified cache entry."
    )]
    pub(crate) fn read_verified(
        &self,
        source: &dyn crate::Source,
        request: Range<u64>,
    ) -> Result<Vec<u8>, Error> {
        sketch!(
            "Widen with verification_range. Read raw intervals or intersecting frames. Strip I/O padding, decode, verify and trim."
        )
    }
}

#[derive(Debug, Eq, PartialEq)]
#[spec(
    "A block points to decoded bytes, a page range in the source, an entry within that page and the page's expected checksum."
)]
pub struct Block {
    pub decoded: Range<u64>,
    pub page: Range<u64>,
    pub entry: Range<usize>,
    pub page_xxh3: u64,
}

impl Blocks {
    #[spec(
        "The final decoded block and table page may both be short. The page hash covers the actual table bytes, never extra I/O padding."
    )]
    pub fn block(&self, length: u64, ordinal: u64) -> Result<Block, Error> {
        let table = self.table(length)?;
        if ordinal >= length.div_ceil(self.size) {
            return Err(Error::InvalidRange);
        }
        let first = ordinal * self.size;
        let page = ordinal / 2048;
        let at = table.start + page * 16384;
        let entry = (ordinal % 2048) as usize * 8;
        let hash = page as usize * 8;
        Ok(Block {
            decoded: first..first + self.size.min(length - first),
            page: at..at + 16384.min(table.end - at),
            entry: entry..entry + 8,
            page_xxh3: u64::from_be_bytes(self.pages[hash..hash + 8].try_into().unwrap()),
        })
    }
}
