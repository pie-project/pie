use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ztensor::{DigestAlgorithm, Manifest, Object, Plane};

use crate::error::Error;
pub use crate::term::plane_name;
use crate::term::{blob_planes, plane_of};

pub const READERS: usize = 8;

/// The artifact attribute naming the pie that wrote it.
pub const VERSION_KEY: &str = "pie_version";

/// The artifact attribute naming the release it was imported from.
pub const SOURCE_KEY: &str = "pie_source";

/// The artifact attribute naming how that release stored its weights.
pub const SOURCE_ENCODING_KEY: &str = "pie_source_encoding";

/// The artifact attribute holding the digest of the rules it was imported by
/// (`poem::star::rules`).
pub const RULES_KEY: &str = "pie_import_rules";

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

    /// Verifies `blocks`, each an object and which of its blocks.
    pub fn verify_blocks(&self, blocks: &[(&str, u64)]) -> Result<(), Error> {
        let mut work = Vec::with_capacity(blocks.len());
        for &(object, which) in blocks {
            let bytes = self.object(object)?;
            let table = self.blocks(object)?;
            let piece = table
                .span(which)
                .zip(table.digest(which))
                .and_then(|(span, stated)| {
                    let run = usize::try_from(span.start).ok()?..usize::try_from(span.end).ok()?;
                    Some((bytes.get(run)?, span, stated))
                });
            let Some((bytes, span, stated)) = piece else {
                return Err(Error::Internal(format!("{object:?} has no block {which}")));
            };
            work.push(Work {
                object,
                algorithm: table.algorithm(),
                which,
                span,
                bytes,
                stated,
            });
        }
        self.hash(&work)
    }

    /// Verifies each block a load takes whole among the bytes it `reads` of
    /// the file, those it maps included, and answers how many it takes a part
    /// of, which no digest checks. An object stating none is passed over, as
    /// a walk passes it.
    pub fn verify_reads(&self, reads: &Reads) -> Result<usize, Error> {
        // Two objects of the same bytes lie in one span: one is checked.
        let (mut whole, mut parts) = (BTreeMap::new(), BTreeSet::new());
        for (name, object) in &self.manifest().objects {
            let blob = &object.blob;
            if blob.encoding.is_some() || blob.shard.is_some() {
                continue;
            }
            let Ok(table) = Blocks::of(name, object) else {
                continue;
            };
            for (which, (span, _)) in (0u64..).zip(table.iter()) {
                let at = blob.offset + span.start..blob.offset + span.end;
                match reads.whole(&at) {
                    Some(true) => {
                        whole.entry(at.start).or_insert((name.as_str(), which));
                    }
                    Some(false) => {
                        parts.insert(at.start);
                    }
                    None => {}
                }
            }
        }
        let blocks: Vec<(&str, u64)> = whole.into_values().collect();
        self.verify_blocks(&blocks)?;
        Ok(parts.len())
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
        let (algorithm, which) = (self.algorithm, self.which);
        refusal(
            path,
            self.object,
            which,
            &self.span,
            algorithm,
            self.stated,
            found,
        )
    }
}

/// The runs a load reads of a file, joined across gaps under a page: padding
/// between planes, which a read of the ones beside it brings in.
pub struct Reads(Vec<Range<u64>>);

impl Reads {
    #[must_use]
    pub fn of(mut runs: Vec<Range<u64>>) -> Reads {
        const PAGE: u64 = 4096;
        runs.retain(|run| !run.is_empty());
        runs.sort_by_key(|run| run.start);
        let mut joined: Vec<Range<u64>> = Vec::new();
        for run in runs {
            match joined.last_mut() {
                Some(last) if run.start < last.end + PAGE => last.end = last.end.max(run.end),
                _ => joined.push(run),
            }
        }
        Reads(joined)
    }

    /// Whether the load reads all of `block`; none where it reads none of it.
    #[must_use]
    pub fn whole(&self, block: &Range<u64>) -> Option<bool> {
        const PAGE: u64 = 4096;
        let run = self
            .0
            .get(self.0.partition_point(|run| run.end <= block.start))?;
        let whole = run.start < block.start + PAGE && block.end < run.end + PAGE;
        (run.start < block.end).then_some(whole)
    }
}

/// The planes a load leaves in the serving file, each block checked against
/// its digest when bytes of it are first read.
#[derive(Debug)]
pub struct FirstReads {
    artifact: Arc<Artifact>,
    /// Each object stating its blocks' digests, by where its bytes lie.
    objects: Vec<(Range<u64>, String)>,
    /// The blocks checked, each its object's place in `objects` and which.
    checked: BTreeSet<(usize, u64)>,
    /// Whether the load said that it cannot check some.
    said: bool,
}

impl FirstReads {
    /// Of `artifact`, whose file the engine maps at `base`: the reads are
    /// named by their addresses there (by their places in the file, at 0).
    #[must_use]
    pub fn of(artifact: Arc<Artifact>, base: u64) -> FirstReads {
        let manifest = artifact.manifest();
        let mut objects: Vec<(Range<u64>, String)> = manifest
            .objects
            .iter()
            .filter(|(name, object)| {
                object.blob.encoding.is_none()
                    && object.blob.shard.is_none()
                    && Blocks::of(name, object).is_ok()
            })
            .map(|(name, object)| {
                let at = base + object.blob.offset;
                (at..at + object.blob.length, name.clone())
            })
            .collect();
        objects.sort_by_key(|(span, _)| span.start);
        FirstReads {
            artifact,
            objects,
            checked: BTreeSet::new(),
            said: false,
        }
    }

    /// Lets go of the pages the checks read, where the engine reads a
    /// mapping of its own.
    pub fn let_go(&self) {
        let store = self.artifact.source().store(ztensor::StoreId(0));
        // Advice: pages kept are the kernel's to reclaim.
        let _ = store.evict(0, store.len());
    }

    /// Runs `read`, which reads `spans` (`(address, bytes)`), and beside it
    /// checks the blocks of the file among them that were not yet read; one
    /// that is not what the file states is refused through `refused`.
    #[allow(
        clippy::disallowed_methods,
        reason = "a tab's artifact is a memory mount, checked on the caller's thread"
    )]
    pub fn beside<T, E>(
        &mut self,
        spans: impl Iterator<Item = (u64, u64)>,
        read: impl FnOnce() -> Result<T, E>,
        refused: impl FnOnce(String) -> E,
    ) -> Result<T, E> {
        let mut new = BTreeSet::new();
        let mut parts = 0usize;
        let spans: Vec<Range<u64>> = spans
            .filter(|(_, bytes)| *bytes > 0)
            .map(|(at, bytes)| at..at + bytes)
            .collect();
        let reads = Reads::of(spans.clone());
        for Range { start: at, end } in spans {
            let nth = self.objects.partition_point(|(span, _)| span.end <= at);
            let Some((span, name)) = self.objects.get(nth).filter(|(span, _)| span.start <= at)
            else {
                continue;
            };
            let block = match self.artifact.blocks(name) {
                Ok(blocks) => blocks.block_bytes(),
                Err(why) => return Err(refused(why.to_string())),
            };
            let (from, upto) = (at - span.start, end - span.start - 1);
            new.extend((from / block..=upto / block).map(|which| (nth, which, block)));
        }
        let new: Vec<(usize, u64)> = new
            .into_iter()
            .filter(|&(nth, which, _)| !self.checked.contains(&(nth, which)))
            .filter(|&(nth, which, block)| {
                let object = &self.objects[nth].0;
                let from = object.start + which * block;
                let whole = reads.whole(&(from..object.end.min(from + block))) == Some(true);
                parts += usize::from(!whole);
                whole
            })
            .map(|(nth, which, _)| (nth, which))
            .collect();
        if parts > 0 && !self.said {
            self.said = true;
            tracing::info!(
                "{parts} of the {} blocks of {} these weights are copied from are read in part, \
                 and could not be checked against their digests",
                parts + new.len(),
                self.artifact.path().display(),
            );
        }
        let blocks: Vec<(&str, u64)> = new
            .iter()
            .map(|&(nth, which)| (self.objects[nth].1.as_str(), which))
            .collect();
        let artifact = &self.artifact;
        let (read, checked) = if cfg!(target_arch = "wasm32") {
            (read(), artifact.verify_blocks(&blocks))
        } else {
            std::thread::scope(|scope| {
                let checking = scope.spawn(|| artifact.verify_blocks(&blocks));
                let read = read();
                let checked = checking.join();
                (
                    read,
                    checked.unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
                )
            })
        };
        if let Err(why) = checked {
            return Err(refused(format!(
                "a weight left in the checkpoint does not read back ({why}). {}",
                rebuild(None),
            )));
        }
        self.checked.extend(new);
        read
    }
}

/// What a block whose bytes are not the ones its artifact states is refused
/// with.
pub(crate) fn refusal(
    path: &Path,
    object: &str,
    which: u64,
    span: &Range<u64>,
    algorithm: DigestAlgorithm,
    stated: &[u8],
    found: &[u8],
) -> String {
    format!(
        "the serving artifact {} states {} {} for block {which} of {object:?} (bytes {}..{}), \
         whose bytes hash to {}",
        path.display(),
        algorithm.as_str(),
        hex(stated),
        span.start,
        span.end,
        hex(found),
    )
}

/// Whether the file at `path` is a `.zt` container, its tensors bound by
/// name at load: a file, or one mounted in memory (a browser's).
#[must_use]
pub fn is_artifact(path: &Path) -> bool {
    (path.is_file() || ztensor::memfs::is_mounted(path))
        && matches!(ztensor::read::manifest_of(path), Ok(Some(_)))
}

/// The manifest of the artifact at `path`, read without opening its
/// planes.
pub fn read_head(path: &Path) -> Result<Manifest, Error> {
    ztensor::read::manifest_of(path)
        .map_err(Error::from)?
        .ok_or_else(|| {
            Error::Checkpoint(format!(
                "{} carries no manifest, so nothing in it says what it is for",
                path.display(),
            ))
        })
}

/// The command that writes the artifact at `source` again.
#[must_use]
pub fn rebuild(source: Option<&str>) -> String {
    match source {
        Some(source) => format!("ztensor import --force {source}"),
        None => "ztensor import --force <this deployment's checkpoint>".to_string(),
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
