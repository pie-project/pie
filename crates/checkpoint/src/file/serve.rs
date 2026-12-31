use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ztensor::format::cbor::Value;
use ztensor::{DigestAlgorithm, Manifest, Object, Plane};

use super::lanes::{Lanes, PAGE};
use crate::error::Error;
pub use crate::term::plane_name;
use crate::term::{blob_planes, plane_of};

pub const READERS: usize = 8;

/// What an artifact names beside its tensors, as its root attributes: the
/// .poem that serves it and the driver that answers for it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pointers {
    pub poem: Option<PoemPointer>,
    pub driver: Option<DriverPointer>,
}

/// A driver's file (`chatml.wasm`) and the arguments it reads, as a route's:
/// each any value, which the host carries and does not read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DriverPointer {
    pub file: String,
    pub args: Vec<(String, Value)>,
}

/// A .poem's file (`qwen35.poem`) and the arguments its `model` takes, each
/// a scalar.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PoemPointer {
    pub file: String,
    pub args: Vec<(String, Value)>,
}

impl Pointers {
    /// Those the artifact at `path` states.
    ///
    /// # Errors
    ///
    /// A file that does not open.
    pub fn of(path: &Path) -> Result<Pointers, Error> {
        let source = ztensor::Source::open(path).map_err(Error::from)?;
        Ok(Pointers::read(source.attributes()))
    }

    fn read(attributes: Option<&Value>) -> Pointers {
        let file = |at: &Value| at.get("file")?.as_text().map(str::to_string);
        let named = |key: &str| attributes?.get(key);
        let args = |at: &Value| -> Vec<(String, Value)> {
            let entries = at.get("args").and_then(Value::as_map).unwrap_or_default();
            (entries.iter())
                .filter_map(|(key, value)| Some((key.as_text()?.to_string(), value.clone())))
                .collect()
        };
        let poem = named("poem").and_then(|at| {
            Some(PoemPointer {
                file: file(at)?,
                args: args(at),
            })
        });
        let driver = named("driver").and_then(|at| {
            Some(DriverPointer {
                file: file(at)?,
                args: args(at),
            })
        });
        Pointers { poem, driver }
    }

    /// The root attributes stating them.
    pub(crate) fn attributes(&self) -> Value {
        let text = |text: &str| Value::Text(text.to_string());
        let named = |name: &str, file: &str, args: &[(String, Value)]| {
            let args = (args.iter()).map(|(key, value)| (text(key), value.clone()));
            let mut fields = vec![(text("file"), text(file))];
            if args.len() > 0 {
                fields.insert(0, (text("args"), Value::Map(args.collect())));
            }
            (text(name), Value::Map(fields))
        };
        let poem = self
            .poem
            .as_ref()
            .map(|at| named("poem", &at.file, &at.args));
        let driver = (self.driver.as_ref()).map(|at| named("driver", &at.file, &at.args));
        Value::Map(poem.into_iter().chain(driver).collect())
    }
}

pub struct Artifact {
    path: PathBuf,
    source: ztensor::Source,
    /// The pages of block digests checked, by object.
    pages: HashMap<String, Checked>,
    /// The bytes its checks have read: blocks and pages of their digests.
    read: AtomicU64,
}

/// Which of a run of blocks, or of pages, were checked. One is marked after
/// it passed alone, so two threads that need one may both check it.
#[derive(Debug)]
struct Checked(Box<[AtomicU64]>);

impl Checked {
    fn none_of(count: u64) -> Checked {
        Checked((0..count.div_ceil(64)).map(|_| AtomicU64::new(0)).collect())
    }

    fn holds(&self, nth: u64) -> bool {
        (self.0.get((nth / 64) as usize))
            .is_some_and(|word| word.load(Ordering::Acquire) >> (nth % 64) & 1 == 1)
    }

    fn mark(&self, nth: u64) {
        self.0[(nth / 64) as usize].fetch_or(1 << (nth % 64), Ordering::Release);
    }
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
        let Some(manifest) = source.provenance().as_root() else {
            return Err(Error::Checkpoint(format!(
                "{} carries no manifest of its own, so nothing in it says where a \
                 plane lies",
                path.display(),
            )));
        };
        let pages = (manifest.objects.iter())
            .filter_map(|(name, object)| {
                let pages = object.blob.blocks.as_ref()?.pages();
                Some((name.clone(), Checked::none_of(pages)))
            })
            .collect();
        Ok(Artifact {
            path: path.to_path_buf(),
            source,
            pages,
            read: AtomicU64::new(0),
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
        Blocks::of(self, object, entry)
    }

    /// How many bytes of the file its checks have read: the blocks, and the
    /// pages of digests that say what they are.
    #[must_use]
    pub fn checked_bytes(&self) -> u64 {
        self.read.load(Ordering::Relaxed)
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
            let every = 0..blocks.count();
            blocks.runs(every, bytes, &mut work);
        }
        self.hash(&work)
    }

    /// Verifies `blocks`, each an object and a run of its blocks.
    pub fn verify_blocks(&self, blocks: &[(&str, Range<u64>)]) -> Result<(), Error> {
        let mut work = Vec::with_capacity(blocks.len());
        for (object, which) in blocks {
            let (bytes, table) = (self.object(object)?, self.blocks(object)?);
            if which.end > table.count() || bytes.len() as u64 != table.size() {
                return Err(Error::Internal(format!(
                    "{object:?} has no blocks {which:?}"
                )));
            }
            table.runs(which.clone(), bytes, &mut work);
        }
        self.hash(&work)
    }

    /// Verifies each block a load takes whole among the bytes it `reads` of
    /// the file, those it maps included, and answers how many it takes a part
    /// of, which no digest checks. An object stating none is passed over, as
    /// a walk passes it.
    pub fn verify_reads(&self, reads: &Reads) -> Result<usize, Error> {
        // Two objects of the same bytes lie in one span: one is checked.
        let mut seen = BTreeSet::new();
        let (mut whole, mut parts) = (Vec::new(), 0);
        for (name, object) in &self.manifest().objects {
            let blob = &object.blob;
            if blob.encoding.is_some() || blob.shard.is_some() {
                continue;
            }
            let Ok(table) = Blocks::of(self, name, object) else {
                continue;
            };
            if !seen.insert((blob.offset, blob.length, table.block_bytes())) {
                continue;
            }
            let (runs, cut) = table.read_whole(blob.offset, reads);
            whole.extend(
                runs.into_iter()
                    .map(|run| (blob.offset, name.as_str(), run)),
            );
            parts += cut;
        }
        whole.sort_by_key(|(at, ..)| *at);
        let blocks: Vec<(&str, Range<u64>)> = whole
            .into_iter()
            .map(|(_, name, run)| (name, run))
            .collect();
        self.verify_blocks(&blocks)?;
        Ok(parts)
    }

    /// Checks the blocks of `work`, by as many threads as there are runs of
    /// [`crate::BLOCK_BYTES`] in it, up to [`READERS`].
    #[allow(
        clippy::disallowed_methods,
        reason = "threads off wasm32 alone, whose are the host's (the host build poem-compiler's build script needs)"
    )]
    fn hash(&self, work: &[Work<'_>]) -> Result<(), Error> {
        let bytes: usize = work.iter().map(|run| run.bytes.len()).sum();
        let alone =
            cfg!(target_arch = "wasm32") || self.source.store(ztensor::StoreId(0)).is_memory();
        let lanes = match alone {
            true => 1,
            false => READERS.min(bytes.div_ceil(crate::BLOCK_BYTES as usize)),
        };
        if lanes <= 1 {
            return work.iter().try_for_each(Work::check);
        }
        let next = AtomicU64::new(0);
        let lane = || -> Result<(), Error> {
            while let Some(run) = work.get(next.fetch_add(1, Ordering::Relaxed) as usize) {
                run.check()?;
            }
            Ok(())
        };
        std::thread::scope(|scope| {
            let hashing: Vec<_> = (0..lanes).map(|_| scope.spawn(lane)).collect();
            hashing.into_iter().try_for_each(|thread| {
                thread
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
        })
    }
}

/// A run of an object's blocks, from block `first` on, whose bytes `bytes`
/// are.
struct Work<'a> {
    table: Blocks<'a>,
    first: u64,
    bytes: &'a [u8],
}

impl Work<'_> {
    fn check(&self) -> Result<(), Error> {
        let table = &self.table;
        if let (Some(at), Some(span)) = (table.at, table.span(self.first)) {
            // The run in one read, not a fault at a time. Advice: a refusal
            // costs time alone, and the bytes are hashed either way.
            let store = table.artifact.source.store(ztensor::StoreId(0));
            let _ = store.prefetch(at + span.start, self.bytes.len() as u64);
        }
        (table.artifact.read).fetch_add(self.bytes.len() as u64, Ordering::Relaxed);
        for (which, bytes) in
            (self.first..).zip(self.bytes.chunks(table.block_bytes().min(1 << 40) as usize))
        {
            let stated = table.digest(which)?;
            let found = table.algorithm.digest(bytes).value;
            if found == *stated {
                continue;
            }
            return Err(Error::Checkpoint(refusal(
                &table.artifact.path,
                table.object.name(),
                which,
                &table.span(which).unwrap_or_default(),
                table.algorithm,
                &stated,
                &found,
            )));
        }
        Ok(())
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

/// The largest block a read checks that takes a part of it: hashed in well
/// under a millisecond, so a fire may wait on one.
const WIDENED: u64 = 4 << 20;

/// Bytes a load reads of the planes it left in the serving file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub at: u64,
    pub bytes: u64,
    /// One of a cut through the rows: the bytes beside it are no read of
    /// this load's.
    pub cut: bool,
}

impl Piece {
    /// A run of whole rows.
    #[must_use]
    pub fn rows(at: u64, bytes: u64) -> Piece {
        Piece {
            at,
            bytes,
            cut: false,
        }
    }
}

/// The planes a load leaves in the serving file, each block checked against
/// its digest when bytes of it are first read.
#[derive(Debug)]
pub struct FirstReads {
    artifact: Arc<Artifact>,
    /// Where the engine maps the file.
    base: u64,
    /// Each object stating its blocks' digests, by where its bytes lie.
    objects: Vec<Stating>,
    /// Whether the load said that it cannot check some.
    said: AtomicBool,
    lanes: Lanes,
}

#[derive(Debug)]
struct Stating {
    /// Where its bytes lie in the file.
    at: Range<u64>,
    name: String,
    block: u64,
    checked: Checked,
}

impl Stating {
    /// Whether the file states its blocks small, as it does those of a table
    /// read a few rows here and there.
    fn by_rows(&self) -> bool {
        self.block < crate::BLOCK_BYTES
    }
}

impl FirstReads {
    /// Of `artifact`, whose file the engine maps at `base`: the reads are
    /// named by their addresses there (by their places in the file, at 0).
    #[must_use]
    pub fn of(artifact: Arc<Artifact>, base: u64) -> FirstReads {
        let store = artifact.source.store(ztensor::StoreId(0));
        let mut objects: Vec<Stating> = (artifact.manifest().objects.iter())
            .filter(|(_, object)| object.blob.encoding.is_none() && object.blob.shard.is_none())
            .filter_map(|(name, object)| {
                let table = Blocks::of(&artifact, name, object).ok()?;
                let at = object.blob.offset;
                Some(Stating {
                    at: at..at + object.blob.length,
                    name: name.clone(),
                    block: table.block_bytes(),
                    checked: Checked::none_of(table.count()),
                })
            })
            .collect();
        objects.sort_by_key(|object| object.at.start);
        for object in objects.iter().filter(|object| object.by_rows()) {
            // Advice: a refusal costs reads alone.
            let _ = store.scattered(object.at.start, object.at.end - object.at.start);
        }
        FirstReads {
            lanes: Lanes::of(Arc::clone(&artifact)),
            artifact,
            base,
            objects,
            said: AtomicBool::new(false),
        }
    }

    /// How many threads wait on the disk for its rows: none before a pass that
    /// waits.
    #[must_use]
    pub fn lanes(&self) -> usize {
        self.lanes.started()
    }

    /// Lets go of the pages the checks read, where the engine reads a
    /// mapping of its own.
    pub fn let_go(&self) {
        let store = self.artifact.source().store(ztensor::StoreId(0));
        // Advice: pages kept are the kernel's to reclaim.
        let _ = store.evict(0, store.len());
    }

    /// Runs `read`, which fills weight slots from `pieces`, and beside it
    /// checks the blocks they lie in that were not yet; one that is not what
    /// the file states is refused through `refused`.
    #[allow(
        clippy::disallowed_methods,
        reason = "a tab's artifact is a memory mount, checked on the caller's thread"
    )]
    pub fn beside<T, E>(
        &self,
        pieces: impl Iterator<Item = Piece>,
        read: impl FnOnce() -> Result<T, E>,
        refused: impl FnOnce(String) -> E,
    ) -> Result<T, E> {
        let pieces = self.placed(pieces);
        if let Err(why) = self.fetch(&pieces) {
            return Err(refused(why));
        }
        let new = self.unchecked(&pieces, u64::MAX);
        if new.is_empty() {
            return read();
        }
        let (read, checked) = if cfg!(target_arch = "wasm32") {
            (read(), self.check(&new))
        } else {
            std::thread::scope(|scope| {
                let checking = scope.spawn(|| self.check(&new));
                let read = read();
                let checked = checking.join();
                (
                    read,
                    checked.unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
                )
            })
        };
        match checked {
            Ok(()) => read,
            Err(why) => Err(refused(why)),
        }
    }

    /// Checks, before a fire reads `pieces` for atoms no slot holds, the
    /// blocks they lie in that were not yet: those a fire may wait on.
    ///
    /// # Errors
    ///
    /// A block that is not what the file states.
    pub fn missed(&self, pieces: impl Iterator<Item = Piece>) -> Result<(), String> {
        let pieces = self.placed(pieces);
        self.fetch(&pieces)?;
        self.check(&self.unchecked(&pieces, WIDENED))
    }

    /// `pieces` by their places in the file, each with the object it lies in.
    fn placed(&self, pieces: impl Iterator<Item = Piece>) -> Vec<(usize, Piece)> {
        pieces
            .filter(|piece| piece.bytes > 0)
            .filter_map(|piece| {
                let at = piece.at.checked_sub(self.base)?;
                let nth = self.objects.partition_point(|object| object.at.end <= at);
                let object = self.objects.get(nth)?;
                (object.at.start <= at).then_some((nth, Piece { at, ..piece }))
            })
            .collect()
    }

    /// Brings the rows among `pieces` into memory together: each faulted in
    /// where it is read would wait on the disk by itself.
    fn fetch(&self, pieces: &[(usize, Piece)]) -> Result<(), String> {
        // (from here on a run is one the system reads ahead well)
        const LONG: u64 = 32 * PAGE;
        let store = self.artifact.source.store(ztensor::StoreId(0));
        if store.is_memory() {
            return Ok(());
        }
        let rows = (pieces.iter()).filter(|(nth, _)| self.objects[*nth].by_rows());
        let mut pages: Vec<u64> = Vec::new();
        for run in Reads::of(rows.map(|(_, p)| p.at..p.at + p.bytes).collect()).0 {
            if run.end - run.start >= LONG {
                // Advice: a refusal costs time alone.
                let _ = store.prefetch(run.start, run.end - run.start);
            } else {
                pages.extend(run.start / PAGE..run.end.div_ceil(PAGE));
            }
        }
        self.lanes.read(pages).map_err(|(at, why)| {
            let nth = (self.objects).partition_point(|object| object.at.end <= at);
            let name = self.objects.get(nth).map_or("", |object| &object.name);
            unreadable(&Error::Checkpoint(format!(
                "{name:?} at {at} of {}: {why}",
                self.artifact.path.display()
            )))
        })
    }

    /// Checks `new`, each an object's place in `objects` and which block.
    fn check(&self, new: &BTreeSet<(usize, u64)>) -> Result<(), String> {
        let mut runs: Vec<(usize, Range<u64>)> = Vec::new();
        for &(nth, which) in new {
            match runs.last_mut() {
                Some((of, run)) if *of == nth && run.end == which => run.end += 1,
                _ => runs.push((nth, which..which + 1)),
            }
        }
        let blocks: Vec<(&str, Range<u64>)> = (runs.iter())
            .map(|(nth, run)| (self.objects[*nth].name.as_str(), run.clone()))
            .collect();
        (self.artifact.verify_blocks(&blocks)).map_err(|why| unreadable(&why))?;
        for &(nth, which) in new {
            self.objects[nth].checked.mark(which);
        }
        Ok(())
    }

    /// The blocks of at most `most` bytes that `pieces` lie in and that were
    /// not checked: each its object's place in `objects` and which. One read
    /// in part is among them where it is small and the read is of whole rows;
    /// the load says once that others go unchecked.
    fn unchecked(&self, pieces: &[(usize, Piece)], most: u64) -> BTreeSet<(usize, u64)> {
        // Each block touched, its bytes, and whether whole rows touch it.
        let mut touched: BTreeMap<(usize, u64), (Range<u64>, bool)> = BTreeMap::new();
        for &(nth, piece) in pieces {
            let Stating {
                at: span,
                block,
                checked,
                ..
            } = &self.objects[nth];
            let end = span.end.min(piece.at + piece.bytes);
            for which in (piece.at - span.start) / block..=(end - span.start - 1) / block {
                if checked.holds(which) {
                    continue;
                }
                let from = span.start + which * block;
                let of = from..span.end.min(from + block);
                touched.entry((nth, which)).or_insert((of, false)).1 |= !piece.cut;
            }
        }
        if touched.is_empty() {
            return BTreeSet::new();
        }
        let reads = Reads::of(pieces.iter().map(|(_, p)| p.at..p.at + p.bytes).collect());
        let all = touched.len();
        let new: BTreeSet<(usize, u64)> = touched
            .into_iter()
            .filter(|(_, (of, rows))| {
                let bytes = of.end - of.start;
                bytes <= most && (*rows && bytes <= WIDENED || reads.whole(of) == Some(true))
            })
            .map(|(block, _)| block)
            .collect();
        if new.len() < all && !self.said.swap(true, Ordering::Relaxed) {
            tracing::info!(
                "blocks of {} that these weights lie in are not checked against their digests, \
                 where a read takes a part of one: by a cut, or one of more than {} MiB",
                self.artifact.path().display(),
                WIDENED >> 20,
            );
        }
        new
    }
}

fn unreadable(why: &Error) -> String {
    format!(
        "a weight left in the checkpoint does not read back ({why}). {}",
        REIMPORT,
    )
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
/// name at load: a file, or one mounted in memory (a browser's). One of a
/// version this build does not read is too: opening it says so.
#[must_use]
pub fn is_artifact(path: &Path) -> bool {
    let of_another_version = |why: &ztensor::Error| why.rule() == Some(ztensor::Rule::Version);
    (path.is_file() || ztensor::memfs::is_mounted(path))
        && match ztensor::read::manifest_of(path) {
            Ok(manifest) => manifest.is_some(),
            Err(why) => of_another_version(&why),
        }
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

/// What a reader of an artifact that is damaged, or that another pie wrote, is
/// told to do.
pub const REIMPORT: &str = "Import its maker's release again: `ztensor import --force -o <this \
                            file> <the release's folder>`, and the options it was imported \
                            with (as `--precision u4g64`)";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// An object's blocks, each digest read of the file where it is asked for.
#[derive(Debug, Clone, Copy)]
pub struct Blocks<'a> {
    artifact: &'a Artifact,
    object: ztensor::Tensor<'a>,
    /// The pages of its digests checked.
    pages: &'a Checked,
    algorithm: DigestAlgorithm,
    blocks: &'a ztensor::Blocks,
    size: u64,
    /// Where its bytes lie in the file, as they are.
    at: Option<u64>,
}

impl<'a> Blocks<'a> {
    fn of(artifact: &'a Artifact, name: &str, object: &'a Object) -> Result<Blocks<'a>, Error> {
        let Some(digest) = &object.blob.digest else {
            return Err(Error::Checkpoint(format!(
                "{name:?} carries no digest, so its blocks cannot be checked"
            )));
        };
        let algorithm = digest.algorithm().map_err(Error::from)?;
        let (Some(blocks), Some(pages)) = (&object.blob.blocks, artifact.pages.get(name)) else {
            return Err(Error::Checkpoint(format!(
                "{name:?} states no block digests, so no prefix of it can be verified \
                 without hashing the rest"
            )));
        };
        Ok(Blocks {
            artifact,
            object: artifact.source.tensor(name).map_err(Error::from)?,
            pages,
            algorithm,
            blocks,
            size: object.blob.decoded_size(),
            at: (object.blob.encoding.is_none() && object.blob.shard.is_none())
                .then_some(object.blob.offset),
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
        ztensor::Blocks::count(self.blocks.size, self.size)
    }

    /// Block `which`'s digest, of a page of them checked when one of it is
    /// first read.
    ///
    /// # Errors
    ///
    /// No such block, or a page that is not what the manifest states.
    pub fn digest(&self, which: u64) -> Result<Cow<'a, [u8]>, Error> {
        if which >= self.count() {
            return Err(Error::Internal(format!(
                "{:?} has no block {which}",
                self.object.name()
            )));
        }
        let (nth, within) = self.blocks.place(which);
        Ok(match self.page(nth)? {
            Cow::Borrowed(page) => Cow::Borrowed(&page[within]),
            Cow::Owned(page) => Cow::Owned(page[within].to_vec()),
        })
    }

    /// The digests of all its blocks, one after another.
    pub(crate) fn digests(&self) -> Result<Vec<u8>, Error> {
        let mut all = Vec::new();
        for nth in 0..self.blocks.pages() {
            all.extend_from_slice(&self.page(nth)?);
        }
        Ok(all)
    }

    fn page(&self, nth: u64) -> Result<Cow<'a, [u8]>, Error> {
        let new = !self.pages.holds(nth);
        let page = self
            .object
            .digest_page(nth, new)
            .map_err(|why| Error::Checkpoint(format!("{}: {why}", self.artifact.path.display())))?;
        if new {
            (self.artifact.read).fetch_add(page.len() as u64, Ordering::Relaxed);
            self.pages.mark(nth);
        }
        Ok(page)
    }

    #[must_use]
    pub fn span(&self, which: u64) -> Option<Range<u64>> {
        self.blocks.span(which, self.size)
    }

    pub fn iter(&self) -> impl Iterator<Item = Result<(Range<u64>, Cow<'a, [u8]>), Error>> + '_ {
        (0..self.count()).filter_map(|which| {
            let span = self.span(which)?;
            Some(self.digest(which).map(|digest| (span, digest)))
        })
    }

    /// How many blocks lie in [`crate::BLOCK_BYTES`]: what is hashed, or
    /// read, in one go.
    pub(crate) fn a_run(&self) -> u64 {
        (crate::BLOCK_BYTES / self.block_bytes()).max(1)
    }

    /// Of a blob at `at` in the file, the runs of blocks that `reads` take
    /// whole, and how many blocks they take a part of.
    pub(crate) fn read_whole(&self, at: u64, reads: &Reads) -> (Vec<Range<u64>>, usize) {
        let (mut whole, mut parts) = (Vec::<Range<u64>>::new(), 0);
        for which in 0..self.count() {
            let span = self.span(which).unwrap_or_default();
            match reads.whole(&(at + span.start..at + span.end)) {
                Some(true) => match whole.last_mut() {
                    Some(run) if run.end == which => run.end += 1,
                    _ => whole.push(which..which + 1),
                },
                Some(false) => parts += 1,
                None => {}
            }
        }
        (whole, parts)
    }

    /// The blocks `which` of the object, whose bytes are `bytes`, as work.
    fn runs(&self, which: Range<u64>, bytes: &'a [u8], into: &mut Vec<Work<'a>>) {
        for first in which.clone().step_by(self.a_run() as usize) {
            let last = (first + self.a_run()).min(which.end) - 1;
            let (Some(from), Some(upto)) = (self.span(first), self.span(last)) else {
                continue;
            };
            into.push(Work {
                table: *self,
                first,
                bytes: &bytes[from.start as usize..upto.end as usize],
            });
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span<'a> {
    pub object: &'a str,
    pub shard: Option<&'a str>,
    pub offset: u64,
    pub length: u64,
    /// Where its blocks' digests end, where they lie behind it; its own end
    /// where none do.
    pub digests: u64,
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
                    digests: digests_end(&object.blob),
                },
            )
        })
        .collect();
    out.sort_unstable_by_key(|(index, offset, span)| (*index, *offset, span.object));
    out.into_iter().map(|(_, _, span)| span).collect()
}

fn digests_end(blob: &ztensor::Blob) -> u64 {
    let end = blob.offset.saturating_add(blob.length);
    let digests = (blob.blocks.as_ref()).map(|blocks| blocks.digests(blob.decoded_size()));
    (digests.filter(|digests| digests.start == end)).map_or(end, |digests| digests.end)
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
        reached = Some((span, span.digests));
    }
    None
}

fn gcd_of(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd_of(b, a % b) }
}
