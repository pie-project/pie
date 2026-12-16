use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;

pub use ztensor::DigestAlgorithm;
use ztensor::{Manifest, Object};

use crate::error::Error;
use crate::file::meta::META_PREFIX;
pub use crate::term::{MMA_TILED, plane_name};

pub const PROFILE_FAMILY: &str = "pie.serving/";

pub const LAYOUT_REVISION: u64 = 1;

pub const BLOCK_BYTES: u64 = 64 << 20;

#[must_use]
pub fn rebuild(source: Option<&str>) -> String {
    match source {
        Some(source) => format!("ztensor import --force {source}"),
        None => "ztensor import --force <this deployment's checkpoint>".to_string(),
    }
}

struct MmaTiled;

impl ztensor::vocab::Layout for MmaTiled {
    fn id(&self) -> &str {
        MMA_TILED
    }

    fn validate(&self, name: &str, obj: &Object) -> Result<(), ztensor::Error> {
        let fail = |detail: String| {
            Err(ztensor::Error::reject(
                ztensor::Rule::LayoutRule,
                format!("{name:?}: {detail}"),
            ))
        };
        let Some(term) = &obj.term else {
            return fail(format!("{MMA_TILED} requires a type"));
        };
        let attr = |key: &str| obj.attributes.as_ref()?.get(key)?.as_u64();
        if attr("band") != Some(u64::from(dtype::TILED_BAND))
            || attr("step") != Some(u64::from(dtype::TILED_STEP))
        {
            return fail(format!(
                "{MMA_TILED} requires band {} and step {}",
                dtype::TILED_BAND,
                dtype::TILED_STEP
            ));
        }
        let [rows, cols] = obj.shape[..] else {
            return fail(format!("{MMA_TILED} tiles a rank-2 weight"));
        };
        if rows % u64::from(dtype::TILED_BAND) != 0 || cols % u64::from(dtype::TILED_STEP) != 0 {
            return fail(format!(
                "{MMA_TILED} holds {rows}×{cols}, which is not whole bands by whole steps"
            ));
        }
        let expected = term.canonical_size(&obj.shape)?;
        if obj.blob.decoded_size() != expected {
            return Err(ztensor::Error::reject(
                ztensor::Rule::Size,
                format!(
                    "{name:?}: decoded size {} != the {expected} its padded shape and type require",
                    obj.blob.decoded_size()
                ),
            ));
        }
        Ok(())
    }
}

#[must_use]
pub fn vocabulary() -> ztensor::Vocabulary {
    ztensor::Vocabulary::standard().with_layout(MmaTiled)
}

#[derive(Debug, Clone, Copy)]
pub struct Blocks<'a> {
    algorithm: DigestAlgorithm,
    blocks: &'a ztensor::Blocks,
    size: u64,
}

impl<'a> Blocks<'a> {
    pub fn of(name: &str, object: &'a Object) -> Result<Blocks<'a>, Error> {
        let Some(digest) = &object.blob.digest else {
            return Err(Error::Checkpoint(format!(
                "{name:?} carries no digest, so its blocks cannot be checked"
            )));
        };
        let algorithm = digest.algorithm().map_err(Error::from)?;
        let Some(blocks) = &object.blob.blocks else {
            return Err(Error::Checkpoint(format!(
                "{name:?} states no block digests, so no prefix of it can be verified \
                 without hashing the rest"
            )));
        };
        Ok(Blocks {
            algorithm,
            blocks,
            size: object.blob.decoded_size(),
        })
    }

    #[must_use]
    pub fn algorithm(&self) -> DigestAlgorithm {
        self.algorithm
    }

    #[must_use]
    pub fn block_bytes(&self) -> u64 {
        self.blocks.size
    }

    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    #[must_use]
    pub fn count(&self) -> u64 {
        self.blocks.digests.len() as u64
    }

    #[must_use]
    pub fn digest(&self, which: u64) -> Option<&'a [u8]> {
        self.blocks
            .digests
            .get(usize::try_from(which).ok()?)
            .map(Vec::as_slice)
    }

    #[must_use]
    pub fn span(&self, which: u64) -> Option<Range<u64>> {
        self.blocks.span(which, self.size)
    }

    pub fn iter(&self) -> impl Iterator<Item = (Range<u64>, &'a [u8])> + '_ {
        (0..self.count()).filter_map(|which| Some((self.span(which)?, self.digest(which)?)))
    }
}

pub enum Digesting {
    Xxh3(Box<xxhash_rust::xxh3::Xxh3>),
    Sha256(Box<sha2::Sha256>),
}

impl Digesting {
    #[must_use]
    pub fn new(algorithm: DigestAlgorithm) -> Digesting {
        match algorithm {
            DigestAlgorithm::Xxh3 => Digesting::Xxh3(Box::default()),
            DigestAlgorithm::Sha256 => {
                Digesting::Sha256(Box::new(<sha2::Sha256 as sha2::Digest>::new()))
            }
        }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        match self {
            Digesting::Xxh3(h) => h.update(bytes),
            Digesting::Sha256(h) => sha2::Digest::update(h.as_mut(), bytes),
        }
    }

    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        match self {
            Digesting::Xxh3(h) => h.digest().to_be_bytes().to_vec(),
            Digesting::Sha256(h) => sha2::Digest::finalize(*h).to_vec(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span<'a> {
    pub object: &'a str,
    pub shard: Option<&'a str>,
    pub offset: u64,
    pub length: u64,
}

impl Span<'_> {
    #[must_use]
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.length)
    }
}

#[must_use]
pub fn is_serving(name: &str) -> bool {
    !name.starts_with(META_PREFIX)
}

#[must_use]
pub fn sequence(manifest: &Manifest) -> Vec<&str> {
    spans(manifest)
        .into_iter()
        .map(|span| span.object)
        .collect()
}

#[must_use]
pub fn spans(manifest: &Manifest) -> Vec<Span<'_>> {
    let shards: BTreeMap<&str, usize> = manifest
        .shards
        .keys()
        .enumerate()
        .map(|(at, name)| (name.as_str(), at + 1))
        .collect();
    let mut out: Vec<(usize, u64, Span<'_>)> = manifest
        .objects
        .iter()
        .filter(|(name, _)| is_serving(name))
        .map(|(name, object)| {
            let shard = object.blob.shard.as_deref();
            let index = shard.map_or(0, |it| shards.get(it).copied().unwrap_or(usize::MAX));
            (
                index,
                object.blob.offset,
                Span {
                    object: name.as_str(),
                    shard,
                    offset: object.blob.offset,
                    length: object.blob.length,
                },
            )
        })
        .collect();
    out.sort_unstable_by_key(|(index, offset, span)| (*index, *offset, span.object));
    out.into_iter().map(|(_, _, span)| span).collect()
}

#[must_use]
pub fn alignment(spans: &[Span<'_>]) -> u64 {
    let mut gcd = 0u64;
    for span in spans {
        gcd = gcd_of(gcd, span.offset);
    }
    if gcd == 0 {
        return 0;
    }
    1u64 << gcd.trailing_zeros()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    Gap {
        after: String,
        at: u64,
        before: String,
        starts: u64,
    },
    Overlap {
        held: String,
        upto: u64,
        by: String,
        starts: u64,
    },
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fault::Gap {
                after,
                at,
                before,
                starts,
            } => write!(
                f,
                "leaves a gap in its payload run: {after} ends at byte {at} and {before} \
                 starts at {starts}, and the bytes between belong to no serving object, so \
                 the run is not one read"
            ),
            Fault::Overlap {
                held,
                upto,
                by,
                starts,
            } => write!(
                f,
                "overlaps in its payload run: {held} runs to byte {upto} and {by} starts \
                 at {starts}, which is inside it without being the same span, so two \
                 objects claim one stretch of bytes"
            ),
        }
    }
}

#[must_use]
pub fn tiling_fault(spans: &[Span<'_>], align: u64) -> Option<Fault> {
    let step = align.max(1);
    let mut seen: BTreeSet<(Option<&str>, u64, u64)> = BTreeSet::new();
    let mut reached: Option<(&Span<'_>, u64)> = None;
    for span in spans {
        let key = (span.shard, span.offset, span.length);
        if seen.contains(&key) {
            continue;
        }
        if let Some((previous, at)) = reached
            && previous.shard == span.shard
        {
            if span.offset < at {
                return Some(Fault::Overlap {
                    held: previous.object.to_string(),
                    upto: at,
                    by: span.object.to_string(),
                    starts: span.offset,
                });
            }
            let padded = at.div_ceil(step).saturating_mul(step);
            if span.offset > padded {
                return Some(Fault::Gap {
                    after: previous.object.to_string(),
                    at: padded,
                    before: span.object.to_string(),
                    starts: span.offset,
                });
            }
        }
        seen.insert(key);
        reached = Some((span, span.end()));
    }
    None
}

fn gcd_of(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd_of(b, a % b) }
}
