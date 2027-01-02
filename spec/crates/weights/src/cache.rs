//! Optional application-supplied storage for disposable repacked images.
use crate::Reader;
use spec_macros::spec;
use tensor::parameter::ParameterSlice;
use ztensor::{Source, wire::Content};

#[derive(Debug, PartialEq, Eq)]
#[spec(
    "Match the complete typed content declaration, exposed parameter and version, original box, destination layout and mapping revision. Equal names, offsets, sizes or debug labels cannot identify an entry.",
    "This key locates a candidate only. A reader still checks its authority to use this source generation."
)]
pub struct CacheKey<'a> {
    pub content: Content<'a>,
    pub request: &'a ParameterSlice,
    pub revision: u64,
}

#[spec(
    "Supply isolated storage and eviction policy externally. A missing, truncated, stale or corrupt candidate is a miss. Cache unavailability cannot change a valid delivery into a failure.",
    "A lookup pins the returned bytes across eviction. Staging is private. Writers racing on a key may only replace one complete entry with another."
)]
pub trait RepackCache: Send + Sync {
    fn lookup(&self, key: &CacheKey<'_>) -> Option<Box<dyn Source>>;
    fn stage(&self, key: &CacheKey<'_>, bytes: u64) -> Option<Box<dyn Pending + '_>>;
}

#[spec(
    "Stage a complete image in increasing byte order. Drop without commit abandons the entry. Publish atomically on commit only after the promised length and all writes succeed."
)]
pub trait Pending: std::io::Write {
    fn commit(self: Box<Self>) -> std::io::Result<()>;
}

impl Reader {
    #[spec(
        "The reader starts without a repack cache. Cache use is optional and must fit the same delivery bound. Skip any blocking cache path during async delivery.",
        "Before using cached bytes, verify length and exact mapping against independent evidence of a completed repack of the selected, verified source. A checksum supplied by the candidate itself is insufficient. Without proof, revalidate against the pinned source or rebuild.",
        "Validate before the first cache-derived write. Discard a bad candidate. Never mask a source integrity, generation or destination failure with a retry. Publish only a complete verified image, never a partial transfer."
    )]
    pub fn with_cache(mut self, cache: Box<dyn RepackCache>) -> Self {
        self.cache = Some(cache);
        self
    }
}
