pub mod arena;
mod digests;
#[cfg(feature = "import")]
pub mod iq_grid;
pub mod sink;
pub mod walk;

use std::collections::HashMap;
use std::path::Path;

use crate::blobs::BlobStore;
use crate::error::Error;
use crate::executor::arena::ArenaBacking;
use crate::executor::sink::{MemorySink, TensorSink};
use crate::plan::LoadPlan;

/// Live counters emitted by [`Execution::run`] for M7 orthogonal weight layout
/// (`TensorRecipe` zero-copy slices + `$PIE_HOME/cache/blobs/<xxh3>` hits/misses).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlobStats {
    pub zero_copy_slices: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cached_bytes_read: u64,
    pub cached_bytes_written: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HostStorage {
    pub arena: Vec<u8>,
    pub tensors: HashMap<String, Vec<u8>>,
}

/// How this machine's reads go, as a walk splits them across threads
/// (`walk`'s `Split`): one thread's spawn and join (seconds), the fastest
/// one thread has read (bytes a second), and the most several have read
/// together. A walk given them splits its first read by them; it leaves the
/// fastest it saw in them, so a caller may keep them for the next. Zero
/// where unknown.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ReadRates {
    pub spawn_s: f64,
    pub thread_bytes_per_s: f64,
    pub whole_bytes_per_s: f64,
}

pub enum Residency<'a> {
    Arena(&'a mut dyn ArenaBacking),
    Streaming,
}

pub struct Execution<'a> {
    plan: &'a LoadPlan,
    snapshot_dir: &'a Path,
    arena: Option<&'a mut dyn ArenaBacking>,
    streaming: bool,
    sink: Option<&'a mut dyn TensorSink>,
    progress: Option<&'a mut dyn FnMut(Progress<'_>)>,
    consume: Option<&'a crate::consume::SourceLedger>,
    reads: Option<&'a mut ReadRates>,
    blob_store: Option<BlobStore>,
    blob_stats: Option<&'a mut BlobStats>,
}

impl<'a> Execution<'a> {
    pub fn new(plan: &'a LoadPlan, snapshot_dir: &'a Path) -> Self {
        Self {
            plan,
            snapshot_dir,
            arena: None,
            streaming: false,
            sink: None,
            progress: None,
            consume: None,
            reads: None,
            blob_store: None,
            blob_stats: None,
        }
    }

    /// Overrides the `$PIE_HOME/cache/blobs` LRU blob cache used for layout
    /// transforms (defaults to [`BlobStore::default_home`]).
    #[must_use]
    pub fn blob_store(mut self, store: BlobStore) -> Self {
        self.blob_store = Some(store);
        self
    }

    /// Records live zero-copy / blob-cache hit & miss counters into `stats`.
    #[must_use]
    pub fn blob_stats(mut self, stats: &'a mut BlobStats) -> Self {
        self.blob_stats = Some(stats);
        self
    }

    /// Splits reads by `rates` (what an earlier walk on this machine saw),
    /// and leaves in them what this walk sees.
    #[must_use]
    pub fn read_rates(mut self, rates: &'a mut ReadRates) -> Self {
        self.reads = Some(rates);
        self
    }

    #[must_use]
    pub fn consuming(mut self, ledger: &'a crate::consume::SourceLedger) -> Self {
        self.consume = Some(ledger);
        self
    }

    #[must_use]
    pub fn arena(mut self, arena: &'a mut dyn ArenaBacking) -> Self {
        self.arena = Some(arena);
        self.streaming = false;
        self
    }

    #[must_use]
    pub fn streaming(mut self) -> Self {
        self.streaming = true;
        self.arena = None;
        self
    }

    #[must_use]
    pub fn sink(mut self, sink: &'a mut dyn TensorSink) -> Self {
        self.sink = Some(sink);
        self
    }

    #[must_use]
    pub fn progress(mut self, progress: &'a mut dyn FnMut(Progress<'_>)) -> Self {
        self.progress = Some(progress);
        self
    }

    pub fn run(self) -> Result<HostStorage, Error> {
        let Self {
            plan,
            snapshot_dir,
            arena,
            streaming,
            sink,
            progress,
            consume,
            reads,
            blob_store,
            blob_stats,
        } = self;
        let resolved_blobs = blob_store.or_else(|| BlobStore::default_home().ok());
        let mut owned_sink = MemorySink::default();
        let mut unwatched = |_: Progress<'_>| {};
        let progress = progress.unwrap_or(&mut unwatched);
        let mut owned_arena = match (&arena, streaming) {
            (None, false) => vec![
                0u8;
                usize::try_from(plan.memory.arena_bytes()).map_err(|_| {
                    Error::Contract("persistent arena does not fit host address space".into())
                })?
            ],
            _ => Vec::new(),
        };
        {
            let mut owned_backing: &mut [u8] = &mut owned_arena;
            let residency = match (arena, streaming) {
                (Some(arena), _) => Residency::Arena(arena),
                (None, true) => Residency::Streaming,
                (None, false) => Residency::Arena(&mut owned_backing),
            };
            match sink {
                Some(sink) => walk::run(
                    plan,
                    snapshot_dir,
                    residency,
                    sink,
                    progress,
                    consume,
                    reads,
                    resolved_blobs.as_ref(),
                    blob_stats,
                )?,
                None => {
                    walk::run(
                        plan,
                        snapshot_dir,
                        residency,
                        &mut owned_sink,
                        progress,
                        consume,
                        reads,
                        resolved_blobs.as_ref(),
                        blob_stats,
                    )?;
                }
            }
        }
        Ok(HostStorage {
            arena: owned_arena,
            tensors: owned_sink.tensors,
        })
    }
}

pub struct Progress<'a> {
    pub read_bytes: u64,
    pub total_read_bytes: u64,
    pub finalized: Option<&'a str>,
}
