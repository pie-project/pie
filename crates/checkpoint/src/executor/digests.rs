//! The digests a `.zt` states of its blocks, checked as a walk reads it: a
//! byte is hashed as it is read, once, and a block whose bytes are not the
//! ones stated is refused by its object's name. A block the walk reads part of
//! (a rank's cut) is not read whole to check it; the load says how many.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{Error as IoError, Result as IoResult};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, mpsc};

use ztensor::{DigestAlgorithm, Hasher};

use crate::error::Error;
use crate::file::serve::{Reads, refusal};

/// What one thread reads before it hashes: within a core's cache, so the
/// hash finds the bytes there.
const PIECE: usize = 256 << 10;
/// What each of several threads reads of one block at a time, hashed in
/// order by the one that waits for them.
const SHARED_PIECE: usize = 2 << 20;

pub(super) struct Digests {
    path: PathBuf,
    /// None for a file mounted in memory.
    file: Option<File>,
    /// The objects stating the blocks' digests.
    objects: Vec<Stating>,
    /// The ones the walk reads whole, by where each starts in the file.
    blocks: Vec<Block>,
}

struct Stating {
    name: String,
    algorithm: DigestAlgorithm,
    blocks: ztensor::Blocks,
}

/// Block `which` of object `of`, at `at` in the file.
struct Block {
    of: usize,
    which: u64,
    at: Range<u64>,
    hashed: Mutex<Hashed>,
}

/// The block's bytes up to `upto` (in the file) are hashed, by `hasher`
/// from the first of them until the last is.
struct Hashed {
    upto: u64,
    hasher: Option<Hasher>,
}

/// A run of a read: within one block, or of bytes no block covers.
struct Run<'a, 'b> {
    block: Option<&'a Block>,
    at: u64,
    out: &'b mut [u8],
    /// Whether `out` holds the bytes already.
    held: bool,
}

impl Digests {
    /// The blocks a walk that reads `reads` of the artifact at `path` can
    /// check; none where it is no artifact, or states no digests.
    pub(super) fn of(path: &Path, reads: Reads) -> Option<Digests> {
        let manifest = ztensor::read::manifest_of(path).ok()??;
        let (mut objects, mut blocks) = (Vec::new(), Vec::new());
        let mut parts = BTreeSet::new();
        for (name, object) in manifest.objects {
            let blob = object.blob;
            // A compressed blob's digests are of what it decodes to, which
            // no walk reads by its extent; a shard's blob lies in its file.
            if blob.encoding.is_some() || blob.shard.is_some() {
                continue;
            }
            let size = blob.decoded_size();
            let (Some(Ok(algorithm)), Some(table)) =
                (blob.digest.map(|digest| digest.algorithm()), blob.blocks)
            else {
                continue;
            };
            let of = objects.len();
            for which in 0..table.len() {
                let Some(span) = table.span(which, size) else {
                    break;
                };
                let at = blob.offset + span.start..blob.offset + span.end;
                match reads.whole(&at) {
                    None => continue,
                    Some(false) => {
                        parts.insert(at.start);
                        continue;
                    }
                    Some(true) => {}
                }
                blocks.push(Block {
                    of,
                    which,
                    hashed: Mutex::new(Hashed {
                        upto: at.start,
                        hasher: None,
                    }),
                    at,
                });
            }
            objects.push(Stating {
                name,
                algorithm,
                blocks: table,
            });
        }
        // Two objects of the same bytes lie in one span: one is checked.
        blocks.sort_by_key(|block| block.at.start);
        blocks.dedup_by_key(|block| block.at.start);
        if !parts.is_empty() {
            tracing::info!(
                "{} of the {} blocks this load reads of {} are read in part, by a cut, and \
                 could not be checked against their digests",
                parts.len(),
                parts.len() + blocks.len(),
                path.display(),
            );
        }
        let file = match ztensor::memfs::is_mounted(path) {
            true => None,
            false => Some(File::open(path).ok()?),
        };
        (!blocks.is_empty()).then(|| Digests {
            path: path.to_path_buf(),
            file,
            objects,
            blocks,
        })
    }

    /// Reads `out.len()` bytes at `offset` by up to `workers` threads.
    #[allow(
        clippy::disallowed_methods,
        reason = "more than one worker only off wasm32, whose threads are the host's"
    )]
    pub(super) fn read(&self, offset: u64, out: &mut [u8], workers: usize) -> Result<(), Error> {
        // A mount may fetch what it is asked for: the page serves a run in one
        // request, not in one for each block of it.
        let held = self.file.is_none();
        if held {
            self.read_at(offset, out).map_err(|why| self.unread(&why))?;
        }
        let mut runs = self.runs(offset, out, held);
        let lanes = workers.min(runs.len());
        if lanes <= 1 {
            return runs
                .into_iter()
                .try_for_each(|run| self.read_run(run, workers));
        }
        let per = runs.len().div_ceil(lanes);
        std::thread::scope(|scope| {
            let mut reading = Vec::with_capacity(lanes);
            while !runs.is_empty() {
                let mine: Vec<Run<'_, '_>> = runs.drain(..per.min(runs.len())).collect();
                reading.push(scope.spawn(move || {
                    mine.into_iter()
                        .try_for_each(|run| self.read_run(run, workers / lanes))
                }));
            }
            reading
                .into_iter()
                .try_for_each(|lane| lane.join().expect("a read worker does not panic"))
        })
    }

    /// Checks the blocks whose last bytes are padding no plane reads.
    pub(super) fn finish(&self) -> Result<(), Error> {
        for block in &self.blocks {
            let mut hashed = block.lock();
            if (block.at.start + 1..block.at.end).contains(&hashed.upto) {
                self.hash_to(block, &mut hashed, block.at.end)?;
                self.check(block, &mut hashed)?;
            }
        }
        Ok(())
    }

    fn runs<'b>(&self, mut at: u64, mut out: &'b mut [u8], held: bool) -> Vec<Run<'_, 'b>> {
        let mut next = self.blocks.partition_point(|block| block.at.end <= at);
        let mut runs = Vec::new();
        while !out.is_empty() {
            let (block, end) = match self.blocks.get(next) {
                Some(block) if block.at.start <= at => (Some(block), block.at.end),
                Some(block) => (None, block.at.start),
                None => (None, u64::MAX),
            };
            let len = usize::try_from(end - at).map_or(out.len(), |len| len.min(out.len()));
            let (run, rest) = out.split_at_mut(len);
            next += usize::from(block.is_some());
            runs.push(Run {
                block,
                at,
                out: run,
                held,
            });
            at += len as u64;
            out = rest;
        }
        runs
    }

    fn read_run(&self, run: Run<'_, '_>, workers: usize) -> Result<(), Error> {
        let Run {
            block,
            at,
            out,
            held,
        } = run;
        let Some(block) = block else {
            if held {
                return Ok(());
            }
            return self
                .read_split(at, out, workers)
                .map_err(|why| self.unread(&why));
        };
        let end = at + out.len() as u64;
        let mut hashed = block.lock();
        if hashed.upto < at {
            self.hash_to(block, &mut hashed, at)?;
        }
        let known = usize::try_from(hashed.upto - at).map_or(out.len(), |n| n.min(out.len()));
        let (known, new) = out.split_at_mut(known);
        if !held {
            self.read_split(at, known, workers)
                .map_err(|why| self.unread(&why))?;
        }
        if new.is_empty() {
            return Ok(());
        }
        let from = hashed.upto;
        let hasher = self.hasher(block, &mut hashed);
        if held {
            hasher.update(new);
        } else {
            self.read_hashed(from, new, hasher, workers)
                .map_err(|why| self.unread(&why))?;
        }
        hashed.upto = end;
        self.check(block, &mut hashed)
    }

    /// Reads `out` by `workers` threads, hashing none of it.
    #[allow(
        clippy::disallowed_methods,
        reason = "more than one worker only off wasm32, whose threads are the host's"
    )]
    fn read_split(&self, at: u64, out: &mut [u8], workers: usize) -> IoResult<()> {
        if workers <= 1 || out.len() < SHARED_PIECE {
            return self.read_at(at, out);
        }
        let per = out.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let reading: Vec<_> = out
                .chunks_mut(per)
                .enumerate()
                .map(|(nth, piece)| {
                    scope.spawn(move || self.read_at(at + (nth * per) as u64, piece))
                })
                .collect();
            reading
                .into_iter()
                .try_for_each(|lane| lane.join().expect("a read worker does not panic"))
        })
    }

    /// Reads `out`, hashing it in order beside the reads.
    #[allow(
        clippy::disallowed_methods,
        reason = "more than one worker only off wasm32, whose threads are the host's"
    )]
    fn read_hashed(
        &self,
        at: u64,
        out: &mut [u8],
        hasher: &mut Hasher,
        workers: usize,
    ) -> IoResult<()> {
        let shared = out.len().div_ceil(SHARED_PIECE);
        let workers = workers.min(shared);
        if workers <= 1 {
            for (nth, piece) in out.chunks_mut(PIECE).enumerate() {
                self.read_at(at + (nth * PIECE) as u64, piece)?;
                hasher.update(piece);
            }
            return Ok(());
        }
        let mut lanes: Vec<Vec<(u64, &mut [u8])>> = (0..workers).map(|_| Vec::new()).collect();
        for (nth, piece) in out.chunks_mut(SHARED_PIECE).enumerate() {
            lanes[nth % workers].push((at + (nth * SHARED_PIECE) as u64, piece));
        }
        std::thread::scope(|scope| {
            let read: Vec<mpsc::Receiver<IoResult<&[u8]>>> = lanes
                .into_iter()
                .map(|pieces| {
                    let (done, read) = mpsc::channel();
                    scope.spawn(move || {
                        for (at, piece) in pieces {
                            let piece = self.read_at(at, piece).map(|()| &*piece);
                            if done.send(piece).is_err() {
                                return;
                            }
                        }
                    });
                    read
                })
                .collect();
            for nth in 0..shared {
                let piece = read[nth % workers].recv();
                hasher.update(piece.expect("a read worker does not panic")?);
            }
            Ok(())
        })
    }

    /// Hashes a block's bytes up to `end` ahead of the walk: padding, or a
    /// plane it reads later.
    fn hash_to(&self, block: &Block, hashed: &mut Hashed, end: u64) -> Result<(), Error> {
        let mut piece = vec![0u8; PIECE.min(usize::try_from(end - hashed.upto).unwrap_or(PIECE))];
        while hashed.upto < end {
            let len = piece
                .len()
                .min(usize::try_from(end - hashed.upto).unwrap_or(PIECE));
            let bytes = &mut piece[..len];
            self.read_at(hashed.upto, bytes)
                .map_err(|why| self.unread(&why))?;
            self.hasher(block, hashed).update(bytes);
            hashed.upto += len as u64;
        }
        Ok(())
    }

    /// What hashes `block`, begun with its first byte.
    fn hasher<'h>(&self, block: &Block, hashed: &'h mut Hashed) -> &'h mut Hasher {
        let algorithm = self.objects[block.of].algorithm;
        hashed.hasher.get_or_insert_with(|| Hasher::new(algorithm))
    }

    /// Checks `block` against its digest, once it is hashed to its end.
    fn check(&self, block: &Block, hashed: &mut Hashed) -> Result<(), Error> {
        if hashed.upto < block.at.end {
            return Ok(());
        }
        let Some(hasher) = hashed.hasher.take() else {
            return Ok(());
        };
        let found = hasher.finish().value;
        let object = &self.objects[block.of];
        let stated = object.blocks.digest(block.which).unwrap_or_default();
        if found == stated {
            return Ok(());
        }
        let start = block.which * object.blocks.size;
        Err(Error::Checkpoint(refusal(
            &self.path,
            &object.name,
            block.which,
            &(start..start + (block.at.end - block.at.start)),
            object.algorithm,
            stated,
            &found,
        )))
    }

    fn read_at(&self, at: u64, out: &mut [u8]) -> IoResult<()> {
        let Some(file) = &self.file else {
            return ztensor::memfs::read(&self.path, at, out).ok_or_else(|| {
                IoError::other(format!(
                    "{at}+{} is outside its mounted bytes{}",
                    out.len(),
                    ztensor::memfs::read_failure(&self.path)
                ))
            });
        };
        #[cfg(unix)]
        {
            std::os::unix::fs::FileExt::read_exact_at(file, out, at)
        }
        // One worker reads where a read moves the file's own cursor.
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut file = file;
            file.seek(SeekFrom::Start(at))?;
            file.read_exact(out)
        }
    }

    fn unread(&self, why: &IoError) -> Error {
        Error::Contract(format!("read {}: {why}", self.path.display()))
    }
}

impl Block {
    fn lock(&self) -> std::sync::MutexGuard<'_, Hashed> {
        self.hashed.lock().expect("a read worker does not panic")
    }
}
