use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};

use ztensor::{DigestAlgorithm, Manifest, Object, Plane};

use crate::error::Error;
use crate::layout::Records;
pub use crate::term::plane_name;
use crate::term::{blob_planes, plane_of};

pub const READERS: usize = 8;

/// The artifact attribute naming the pie that wrote it.
pub const VERSION_KEY: &str = "pie_version";

/// The artifact attribute naming the release it was imported from.
pub const SOURCE_KEY: &str = "pie_source";

/// The artifact attribute naming how that release stored its weights.
pub const SOURCE_ENCODING_KEY: &str = "pie_source_encoding";

/// The object an artifact carries its release's configuration under
/// (`ztensor::vocab::CONFIG`).
pub const CONFIG_OBJECT: &str = "model/config";

pub struct Artifact {
    path: PathBuf,
    source: ztensor::Source,
}

impl std::fmt::Debug for Artifact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Artifact")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Located {
    pub object: String,
    pub at: u64,
    pub plane: Plane,
}

impl Artifact {
    pub fn open(path: &Path) -> Result<Artifact, Error> {
        let source = ztensor::Source::options()
            .vocabulary(&ztensor::Vocabulary::standard())
            .open(path)
            .map_err(Error::from)?;
        if let Some(attributes) = source.attributes() {
            Records::refuse_a_layout(attributes).map_err(|why| refuse(path, why))?;
        }
        if source.provenance().as_root().is_none() {
            return Err(Error::Checkpoint(format!(
                "{} carries no manifest of its own, so nothing in it says where a \
                 plane lies",
                path.display(),
            )));
        }
        Ok(Artifact {
            path: path.to_path_buf(),
            source,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        self.source
            .provenance()
            .as_root()
            .expect("open refused a source with no manifest")
    }

    #[must_use]
    pub fn source(&self) -> &ztensor::Source {
        &self.source
    }

    #[must_use]
    pub fn mapped_len(&self) -> u64 {
        self.source.store(ztensor::StoreId(0)).len()
    }

    #[must_use]
    pub fn sequence(&self) -> Vec<&str> {
        sequence(self.manifest())
    }

    #[must_use]
    pub fn spans(&self) -> Vec<Span<'_>> {
        spans(self.manifest())
    }

    #[must_use]
    pub fn alignment(&self) -> u64 {
        alignment(&self.spans())
    }

    pub fn object(&self, name: &str) -> Result<&[u8], Error> {
        match self.object_bytes(name)? {
            Cow::Borrowed(bytes) => Ok(bytes),
            Cow::Owned(_) => Err(Error::Checkpoint(format!(
                "{name:?} lies across two chunks of the memory mount {}, which has no \
                 zero-copy view of it",
                self.path.display()
            ))),
        }
    }

    pub fn object_bytes(&self, name: &str) -> Result<Cow<'_, [u8]>, Error> {
        self.source
            .tensor(name)
            .and_then(|tensor| tensor.bytes())
            .map_err(Error::from)
    }

    pub fn locate(&self, name: &str) -> Result<Located, Error> {
        for (object, path) in plane_of(name) {
            let Some(tensor) = self.source.get(&object) else {
                continue;
            };
            let planes = blob_planes(
                &object,
                tensor.layout(),
                tensor.term(),
                tensor.shape(),
                tensor.nbytes(),
            )?;
            let lone = path == "code" && planes.len() == 1;
            let Some(plane) = planes.into_iter().find(|plane| lone || plane.path == path) else {
                continue;
            };
            let at = tensor.locate().map_err(Error::from)?;
            if at.store.0 != 0 {
                return Err(Error::Checkpoint(format!(
                    "{object:?} lives in a shard of the serving artifact {}, which is served \
                     out of its one mapped file",
                    self.path.display()
                )));
            }
            return Ok(Located {
                object,
                at: at.offset,
                plane,
            });
        }
        Err(Error::Checkpoint(format!(
            "the serving artifact {} carries no plane named {name:?}",
            self.path.display()
        )))
    }

    pub fn plane(&self, name: &str) -> Result<&[u8], Error> {
        let located = self.locate(name)?;
        let blob = self.object(&located.object)?;
        blob.get(located.plane.range()).ok_or_else(|| {
            Error::Checkpoint(format!(
                "{name:?} lies at {:?} of {:?}, past its {} bytes",
                located.plane.range(),
                located.object,
                blob.len()
            ))
        })
    }

    pub fn blocks(&self, object: &str) -> Result<Blocks<'_>, Error> {
        let entry = self.manifest().object(object).map_err(Error::from)?;
        Blocks::of(object, entry)
    }

    pub fn verify(&self, objects: &[&str]) -> Result<(), Error> {
        let mut blobs = Vec::with_capacity(objects.len());
        for object in objects {
            let entry = self.manifest().object(object).map_err(Error::from)?;
            if !is_serving(entry) {
                return Err(Error::Checkpoint(format!(
                    "{object:?} is an object a profile names, which is not served"
                )));
            }
            blobs.push(self.object_bytes(object)?);
        }
        let mut work = Vec::new();
        for (object, bytes) in objects.iter().zip(&blobs) {
            self.gather(object, bytes, &mut work)?;
        }
        self.hash(&work)
    }

    pub fn verify_all(&self) -> Result<(), Error> {
        let sequence = self.sequence();
        self.verify(&sequence)?;
        for name in &sequence {
            let tensor = self.source.tensor(name).map_err(Error::from)?;
            tensor.verify().map_err(Error::from)?;
        }
        Ok(())
    }

    fn gather<'a>(
        &'a self,
        object: &'a str,
        bytes: &'a [u8],
        into: &mut Vec<Work<'a>>,
    ) -> Result<(), Error> {
        let blocks = self.blocks(object)?;
        if bytes.len() as u64 != blocks.size() {
            return Err(Error::Checkpoint(format!(
                "the serving artifact {} maps {} bytes for {object:?} and its block table \
                 covers {}",
                self.path.display(),
                bytes.len(),
                blocks.size()
            )));
        }
        for (span, stated) in blocks.iter() {
            let from = usize::try_from(span.start).unwrap_or(usize::MAX);
            let upto = usize::try_from(span.end).unwrap_or(usize::MAX);
            into.push(Work {
                object,
                algorithm: blocks.algorithm(),
                which: span.start / blocks.block_bytes(),
                span,
                bytes: &bytes[from..upto],
                stated,
            });
        }
        Ok(())
    }

    fn hash(&self, work: &[Work<'_>]) -> Result<(), Error> {
        let found =
            if cfg!(target_arch = "wasm32") || self.source.store(ztensor::StoreId(0)).is_memory() {
                work.iter()
                    .map(|item| item.algorithm.digest(item.bytes).value)
                    .collect()
            } else {
                self.hash_across_readers(work)?
            };
        if found.len() != work.len() {
            return Err(Error::Internal(format!(
                "{} blocks were hashed for {} of work",
                found.len(),
                work.len()
            )));
        }
        for (item, found) in work.iter().zip(&found) {
            if found.as_slice() != item.stated {
                return Err(Error::Checkpoint(item.refusal(self.path.as_path(), found)));
            }
        }
        Ok(())
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "hash() hashes serially on wasm32 and never calls this; off wasm32 (the host build poem-compiler's build script needs) threads are the host's"
    )]
    fn hash_across_readers(&self, work: &[Work<'_>]) -> Result<Vec<Vec<u8>>, Error> {
        let width = READERS.min(work.len().max(1));
        let per = work.len().div_ceil(width);
        let found: Vec<Vec<u8>> = std::thread::scope(|scope| {
            let hashing: Vec<_> = work
                .chunks(per.max(1))
                .map(|mine| {
                    scope.spawn(move || {
                        mine.iter()
                            .map(|item| item.algorithm.digest(item.bytes).value)
                            .collect::<Vec<Vec<u8>>>()
                    })
                })
                .collect();
            let mut found = Vec::with_capacity(work.len());
            for thread in hashing {
                found.extend(thread.join().map_err(|_| {
                    Error::Checkpoint(format!(
                        "a hash lane panicked verifying the serving artifact {}",
                        self.path.display()
                    ))
                })?);
            }
            Ok::<_, Error>(found)
        })?;
        Ok(found)
    }
}

struct Work<'a> {
    object: &'a str,
    algorithm: DigestAlgorithm,
    which: u64,
    span: Range<u64>,
    bytes: &'a [u8],
    stated: &'a [u8],
}

impl Work<'_> {
    fn refusal(&self, path: &Path, found: &[u8]) -> String {
        format!(
            "the serving artifact {} states {} {} for block {} of {:?} (bytes {}..{}), \
             whose bytes hash to {}",
            path.display(),
            self.algorithm.as_str(),
            hex(self.stated),
            self.which,
            self.object,
            self.span.start,
            self.span.end,
            hex(found),
        )
    }
}

/// Refuses the file at `path` where an older import laid its planes out for
/// one backend: a load lays each plane out itself, and such a file is
/// imported again. A file that is no artifact passes.
pub fn refuse_a_layout(path: &Path) -> Result<(), Error> {
    let Ok(Some(manifest)) = ztensor::read::manifest_of(path) else {
        return Ok(());
    };
    match manifest.attributes.as_ref() {
        Some(attributes) => Records::refuse_a_layout(attributes).map_err(|why| refuse(path, why)),
        None => Ok(()),
    }
}

/// The provenance the file at `path` states, if any; a file an older import
/// laid out for one backend is refused.
pub fn source_of(path: &Path) -> Result<Option<crate::layout::Source>, Error> {
    let Ok(Some(manifest)) = ztensor::read::manifest_of(path) else {
        return Ok(None);
    };
    let Some(attributes) = manifest.attributes.as_ref() else {
        return Ok(None);
    };
    Records::refuse_a_layout(attributes).map_err(|why| refuse(path, why))?;
    crate::layout::Source::decode(attributes).map_err(|why| refuse(path, why))
}

/// The manifest of the artifact at `path`, read without opening its
/// planes; an artifact an older import laid out for one backend is refused.
pub fn read_head(path: &Path) -> Result<Manifest, Error> {
    let manifest = ztensor::read::manifest_of(path)
        .map_err(Error::from)?
        .ok_or_else(|| {
            Error::Checkpoint(format!(
                "{} carries no manifest, so nothing in it says what it is for",
                path.display(),
            ))
        })?;
    if let Some(attributes) = manifest.attributes.as_ref() {
        Records::refuse_a_layout(attributes).map_err(|why| refuse(path, why))?;
    }
    Ok(manifest)
}

/// The command that writes the artifact at `source` again.
#[must_use]
pub fn rebuild(source: Option<&str>) -> String {
    match source {
        Some(source) => format!("ztensor import --force {source}"),
        None => "ztensor import --force <this deployment's checkpoint>".to_string(),
    }
}

fn refuse(path: &Path, why: Error) -> Error {
    let say = |what: String| {
        format!(
            "{what} This file is how this machine holds the model, not a cache of a \
             boot, so nothing here rewrites it and nothing here deletes it — run `{}` \
             to write it again.",
            rebuild(Some(&path.to_string_lossy())),
        )
    };
    match why {
        Error::Unsupported(what) => Error::Unsupported(say(what)),
        Error::Checkpoint(what) => Error::Checkpoint(say(what)),
        other => other,
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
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
fn is_serving(object: &Object) -> bool {
    ztensor::vocab::profile_of(object).is_none()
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
        .filter(|(_, object)| is_serving(object))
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
