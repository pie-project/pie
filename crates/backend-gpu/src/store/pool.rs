//! The state pool: `total_chunks` chunks of `chunk_bytes` in up to
//! [`crate::kernels_slang::SEGMENTS`] segments, each a buffer of its own no larger
//! than the device binds (SPEC 11: Vulkan and WebGPU bind no buffer past
//! their limit, so the pool is cut where Metal and CUDA map one range).
//! Physical chunk `p` lies in segment `p / segment_chunks` at `(p %
//! segment_chunks) * chunk_bytes`; a chunk never straddles two. Kernels read
//! the segments as one virtual space (`kernels/prim/pool.slang`): virtual
//! byte `p * chunk_bytes` is chunk `p`'s first.
//!
//! The top `span` chunks are the activation span ([`crate::arena`]): they
//! lie in the last segment, never across two, and every segment holding
//! one of them is backed from the load on (`Growth::TwoEnded`). Below
//! them, segments come and go as a prefix, a whole buffer at a time and
//! never on a fire's path ([`Pool::commit_segments`],
//! [`Pool::release_segments`]). A rung lower than the largest lends the
//! span under its carve to state; raising it moves that state out first
//! ([`Pool::evacuate`]).
//! The runtime names chunks logically; the pool places each on a physical
//! chunk through its [`ChunkTable`], so emptying the top segment
//! ([`Pool::evacuate`]) moves bytes and never renames a held slot.

use crate::kernels_slang::{SEGMENTS, Segments};
use engine::chunk::{ChunkTable, Evacuation, Growth};

use crate::backend::{Buffer as _, Frame as _, GpuApi};
use crate::error::{Fault, Result};
use crate::handles::Handles;

#[derive(Debug)]
pub struct Pool<B: GpuApi> {
    segments: Vec<Option<B::Buffer>>,
    /// A buffer of a few bytes for each segment, bound in its place while
    /// it is not backed: what a fire binds of the pool is the same places
    /// whatever is backed, and a backend that keeps recordings rebinds each
    /// place as its segment comes and goes ([`Pool::placed`]). Laid with the
    /// load's first commit.
    stand_ins: Vec<B::Buffer>,
    /// Whether segments commit and release while serving: the backend's
    /// statement ([`GpuApi::RESIZES_POOL`]), unless its device lays the
    /// pool whole ([`Pool::lay_whole`]).
    resizes: bool,
    chunk_bytes: u64,
    total_chunks: u32,
    segment_chunks: u32,
    /// The u32 words of one whole segment, as kernels are told it.
    segment_words: u32,
    /// The activation span's chunks, the top ones.
    span: u32,
    /// The first segment holding a chunk of the span (the segment count
    /// where there is none): it and every one above are backed for good.
    top: u32,
    table: ChunkTable,
}

/// The chunks one binding holds, at least one.
fn binding_chunks(chunk_bytes: u64, binding: u64) -> u32 {
    u32::try_from(binding / chunk_bytes.max(1))
        .unwrap_or(u32::MAX)
        .max(1)
}

/// The most segments a pool of `total_chunks` is cut into with its top
/// `span` whole in the last ([`segment_chunks`]), of the `segs` the
/// kernels bind; none where the pool is shorter than the span.
fn spanned_segments(total_chunks: u32, span: u32, segs: u32) -> u32 {
    if span == 0 {
        segs
    } else {
        (1..=segs)
            .rev()
            .find(|&n| total_chunks.saturating_sub((n - 1) * total_chunks.div_ceil(n)) >= span)
            .unwrap_or(0)
    }
}

/// The most of `total_chunks` that `segments` of at most `fits` chunks hold,
/// each but the last as long as the first, with the top `span` whole in the
/// last; 0 where none do.
fn spanned_chunks(total_chunks: u32, span: u32, segments: u32, fits: u32) -> u32 {
    let each = total_chunks.div_ceil(segments).min(fits);
    let ahead = (segments - 1) * each;
    let last = total_chunks.saturating_sub(ahead).min(each);
    if last >= span {
        (ahead + last).min(total_chunks)
    } else if each > span {
        segments * (each - 1)
    } else {
        0
    }
}

/// The chunks a segment holds for a pool of `total_chunks` whose top `span`
/// lie in its last segment: the pool cut into as many segments as it may
/// be (the kernels bind `segs`: [`SEGMENTS`], or one where the device
/// binds a stage too few storage buffers for four), so commits stay fine,
/// with each segment within one binding and the last, what the others leave of
/// the pool, at least the span. `None`: no count of segments does both (the load is refused).
#[must_use]
pub fn segment_chunks(
    chunk_bytes: u64,
    total_chunks: u32,
    binding: u64,
    span: u32,
    segs: u32,
) -> Option<u32> {
    let fits = binding_chunks(chunk_bytes, binding);
    let most = spanned_segments(total_chunks, span, segs);
    let least = total_chunks.div_ceil(fits);
    (most > 0 && least <= most).then(|| total_chunks.div_ceil(most))
}

/// A pool's size: the room it is cut from, its chunks, the chunks of each
/// segment, and the chunks the kernels index state in (a whole count of
/// segments' worth).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sized {
    pub room: u64,
    pub total: u32,
    pub segment_chunks: u32,
    pub words: u32,
}

/// The pool `left` bytes hold (or `kv_budget` of state beside the span,
/// within `left`) in chunks of `chunk_bytes`: `least_chunks` of state (one
/// working set) beside a top rung's `act` chunks, bound in at most `segs`
/// segments of no more than `binding` bytes, with the span in the last.
pub fn sized(
    left: u64,
    kv_budget: Option<u64>,
    chunk_bytes: u64,
    act: u32,
    least_chunks: u32,
    binding: u64,
    segs: u32,
) -> Result<Sized> {
    let chunk = chunk_bytes;
    let room = kv_budget.map_or(left, |budget| {
        budget.saturating_add(u64::from(act) * chunk).min(left)
    });
    let total = engine::chunk::fit(room, chunk, act, least_chunks)
        .map_err(|short| Fault::Residency(short.to_string()))?;
    let binds =
        u32::try_from((binding / chunk).saturating_mul(u64::from(segs))).unwrap_or(u32::MAX);
    // Whole segments of an equal share of the pool, all within the
    // bf16-element index the kernels address the pool by.
    let words = u32::try_from(2 * u64::from(u32::MAX) / chunk).unwrap_or(u32::MAX) / segs * segs;
    // State lies within that index; the span past it is the fire's
    // alone (bound by offset, never indexed), at every rung.
    let total = total.min(binds).min(words.saturating_add(act));
    // The most chunks that segments within one binding hold with the span
    // whole in the last: those past them are not laid.
    let fits = binding_chunks(chunk, binding);
    let held = (1..=segs)
        .map(|n| spanned_chunks(total, act, n, fits))
        .max();
    let total = match held.unwrap_or(0) {
        // (a span past one binding: refused below, by the segments it takes)
        0 => total.min(spanned_segments(total, act, segs).saturating_mul(fits)),
        held => held,
    };
    let segment_chunks = segment_chunks(chunk, total, binding, act, segs).ok_or_else(|| {
        Fault::Residency(format!(
            "a pool of {total} chunks of {chunk} bytes takes {} segments of at most {} MiB, and \
             no more than {} hold a fire's {act} whole in the last",
            total.div_ceil(binding_chunks(chunk, binding)),
            binding >> 20,
            spanned_segments(total, act, segs)
        ))
    })?;
    if total < least_chunks + act {
        // What the pool stops at: the kernels' index, or what they bind.
        let limit = if total == words.saturating_add(act) {
            format!("the kernels index {words} of state")
        } else {
            let bound = match segs {
                1 if cfg!(target_arch = "wasm32") => {
                    "one segment (the tab's pool is always one)".to_string()
                }
                1 => "one segment (its stage binds too few storage buffers for four)".to_string(),
                4 => "four segments".to_string(),
                n => format!("{n} segments"),
            };
            format!(
                "this device binds {total} in all, in {bound} of {} MiB",
                binding >> 20
            )
        };
        return Err(Fault::Residency(format!(
            "one working set takes {least_chunks} chunks of {chunk} bytes beside a fire's \
             {act}, and {limit}"
        )));
    }
    Ok(Sized {
        room,
        total,
        segment_chunks,
        words,
    })
}

/// What stands in for a segment the pool does not back.
const STAND_IN: u64 = 16;

/// What the stand-ins of a pool's segments take beside it, laid with it: of
/// the room it is sized to.
pub const STAND_INS: u64 = STAND_IN * SEGMENTS as u64;

/// The most bytes of state a pool holds: what its kernels index (a bf16 at a
/// time, in u32) and what `segs` segments of one `binding` each bind.
#[must_use]
pub fn reach(binding: u64, segs: u32) -> u64 {
    (2 * u64::from(u32::MAX)).min(binding.saturating_mul(u64::from(segs)))
}

/// Why a rung is no rung of this device: one of its reservations (the span,
/// an arm's readout seat, pixel plane or inputs store) passes one binding.
pub const PAST_ONE_BINDING: &str = "past one binding";

/// Why a rung is no rung of this device: its span and one working set at
/// the context lie in no pool the device's room leaves, cut into segments
/// with the span whole in the last.
pub const PAST_THE_POOL: &str = "its span and one working set past the pool the room leaves";

/// A top rung as the pool weighs it: its fires' `tokens`, its span's `act`
/// chunks, the bytes the device leaves a pool of a load cut to it, and the
/// widest reservation one of its fires binds whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rung {
    pub tokens: u32,
    pub act: u32,
    pub left: u64,
    pub widest: u64,
}

/// Why `rung` cannot be a load's top: a reservation past one `binding`
/// ([`PAST_ONE_BINDING`]), or its span and one working set of
/// `least_chunks` past the pool its room gives (or `kv_budget` of state
/// beside the span), cut into segments of at most `binding` bytes with the
/// span whole in the last ([`sized`], [`PAST_THE_POOL`]). `None`: it can.
#[must_use]
pub fn infeasible(
    rung: &Rung,
    kv_budget: Option<u64>,
    chunk_bytes: u64,
    least_chunks: u32,
    binding: u64,
    segs: u32,
) -> Option<&'static str> {
    if rung.widest > binding {
        Some(PAST_ONE_BINDING)
    } else if sized(
        rung.left,
        kv_budget,
        chunk_bytes,
        rung.act,
        least_chunks,
        binding,
        segs,
    )
    .is_err()
    {
        Some(PAST_THE_POOL)
    } else {
        None
    }
}

/// What a load of `weights` bytes leaves a pool of the `room` a device has,
/// beside what a rung takes of it, `[model, fire]`: in whole chunks a class of
/// `ledger`, as the pool is sized.
#[must_use]
pub fn left(
    ledger: &engine::memory::Ledger,
    room: u64,
    weights: u64,
    [model, fire]: [u64; 2],
) -> u64 {
    use engine::memory::Class;
    let chunked = ledger.room_beside(&[
        (Class::Model, weights.min(room).saturating_add(model)),
        (Class::Fire, fire),
    ]);
    (room.saturating_sub(weights))
        .saturating_sub(fire.saturating_add(model))
        .min(chunked)
}

/// How a load's weights were weighed that left no rung a pool.
#[derive(Debug, Clone)]
pub struct Weighed {
    /// The device's books before them, and what it had left.
    pub ledger: engine::memory::Ledger,
    pub left: u64,
    /// Each rung, and what it takes beside them ([`left`]).
    pub rungs: Vec<(Rung, [u64; 2])>,
    /// The params the load streams.
    pub streamed: Vec<usize>,
    pub kv_budget: Option<u64>,
    pub chunk_bytes: u64,
    pub least_chunks: u32,
    pub binding: u64,
    pub segs: u32,
}

impl Weighed {
    /// Whether some rung can be a load's top beside `weights` bytes of them.
    #[must_use]
    pub fn holds(&self, weights: u64) -> bool {
        self.rungs.iter().any(|&(rung, beside)| {
            let left = left(&self.ledger, self.left, weights, beside);
            infeasible(
                &Rung { left, ..rung },
                self.kv_budget,
                self.chunk_bytes,
                self.least_chunks,
                self.binding,
                self.segs,
            )
            .is_none()
        })
    }
}

/// The widest of `rungs` that can be a load's top ([`infeasible`]).
/// `None`: none can.
#[must_use]
pub fn widest_rung(
    rungs: &[Rung],
    kv_budget: Option<u64>,
    chunk_bytes: u64,
    least_chunks: u32,
    binding: u64,
    segs: u32,
) -> Option<u32> {
    rungs
        .iter()
        .filter(|rung| {
            infeasible(rung, kv_budget, chunk_bytes, least_chunks, binding, segs).is_none()
        })
        .map(|rung| rung.tokens)
        .max()
}

/// The u32 words of a segment of `segment_chunks` chunks of `chunk_bytes`,
/// which every kernel reading the pool is told: a segment too long for the
/// count is refused at the load, never stated short.
fn segment_words(chunk_bytes: u64, segment_chunks: u32) -> Result<u32> {
    let words = u64::from(segment_chunks) * chunk_bytes / 4;
    u32::try_from(words).map_err(|_| Fault::Ceiling {
        what: "words of one segment of the state pool (a kernel is told a segment in u32 words)",
        need: words,
        have: u64::from(u32::MAX),
    })
}

impl<B: GpuApi> Pool<B> {
    /// A pool of `total_chunks` chunks of `chunk_bytes`, segments of
    /// `segment_chunks`, the top `span` the activation's; nothing committed.
    pub fn reserve(
        chunk_bytes: u64,
        total_chunks: u32,
        segment_chunks: u32,
        [lent, span]: [u32; 2],
    ) -> Result<Pool<B>> {
        if chunk_bytes == 0 || total_chunks == 0 || segment_chunks == 0 {
            return Err(Fault::Ceiling {
                what: "chunks of the state pool",
                need: 1,
                have: 0,
            });
        }
        let segments = total_chunks.div_ceil(segment_chunks);
        if segments as usize > SEGMENTS {
            return Err(Fault::Ceiling {
                what: "segments a kernel binds of the state pool",
                need: u64::from(segments),
                have: SEGMENTS as u64,
            });
        }
        // The kernels index state in u32 words, a bf16 at a time: every
        // chunk under the smallest rung's activation (`lent` chunks); what
        // lies past it is the fire's alone, bound by offset.
        let bytes = chunk_bytes * u64::from(total_chunks.saturating_sub(lent));
        if bytes / 2 > u64::from(u32::MAX) {
            return Err(Fault::Ceiling {
                what: "bytes of the state pool (a kernel indexes it a bf16 at a time)",
                need: bytes,
                have: 2 * u64::from(u32::MAX),
            });
        }
        if span >= total_chunks
            || (span > 0 && (total_chunks - span) / segment_chunks + 1 != segments)
        {
            return Err(Fault::Ceiling {
                what: "chunks of the activation span in the pool's last segment",
                need: u64::from(span),
                have: u64::from(total_chunks - (segments - 1) * segment_chunks),
            });
        }
        Ok(Pool {
            segments: (0..segments).map(|_| None).collect(),
            stand_ins: Vec::new(),
            resizes: B::RESIZES_POOL,
            chunk_bytes,
            total_chunks,
            segment_chunks,
            segment_words: segment_words(chunk_bytes, segment_chunks)?,
            span,
            top: if span == 0 {
                segments
            } else {
                (total_chunks - span) / segment_chunks
            },
            table: ChunkTable::identity(total_chunks),
        })
    }

    #[must_use]
    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    #[must_use]
    pub fn total_chunks(&self) -> u32 {
        self.total_chunks
    }

    #[must_use]
    pub fn segment_chunks(&self) -> u32 {
        self.segment_chunks
    }

    /// The segments the pool's range holds.
    #[must_use]
    pub fn segments(&self) -> u32 {
        self.segments.len() as u32
    }

    /// The buffers of the segments backed, in order.
    #[must_use]
    pub fn segment_buffers(&self) -> Vec<&B::Buffer> {
        self.segments.iter().flatten().collect()
    }

    /// The segments backed from the first on, without a gap.
    #[must_use]
    pub fn committed_segments(&self) -> u32 {
        self.segments
            .iter()
            .take_while(|segment| segment.is_some())
            .count() as u32
    }

    /// The activation span's chunks.
    #[must_use]
    pub fn span(&self) -> u32 {
        self.span
    }

    /// The pool is laid whole and stands so: its device cannot rebind what a
    /// recording binds of it ([`crate::backend::Context::resizes_pool`]).
    pub fn lay_whole(&mut self) {
        self.resizes = false;
    }

    /// Whether segments commit and release while serving.
    #[must_use]
    pub fn resizes(&self) -> bool {
        self.resizes
    }

    #[must_use]
    pub fn growth(&self) -> Growth {
        if !self.resizes {
            Growth::Fixed
        } else if self.span > 0 {
            Growth::TwoEnded
        } else {
            Growth::Bottom
        }
    }

    /// The bytes one segment's buffer holds: its chunks (the last one
    /// short where the pool ends).
    fn segment_bytes(&self, segment: u32) -> u64 {
        let first = segment * self.segment_chunks;
        let chunks = self.segment_chunks.min(self.total_chunks - first);
        u64::from(chunks) * self.chunk_bytes
    }

    /// The pool's whole range.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.chunk_bytes * u64::from(self.total_chunks)
    }

    /// The bytes with memory behind them now.
    #[must_use]
    pub fn committed_bytes(&self) -> u64 {
        self.segments.iter().flatten().map(B::Buffer::bytes).sum()
    }

    /// The physical chunk logical chunk `logical` sits on.
    pub fn physical(&self, logical: u32) -> Result<u32> {
        self.table.physical(logical).ok_or(Fault::Ceiling {
            what: "chunks of the state pool",
            need: u64::from(logical) + 1,
            have: u64::from(self.total_chunks),
        })
    }

    /// Refuses a physical chunk with no memory behind it.
    pub fn admit(&self, physical: u32) -> Result<()> {
        let segment = physical / self.segment_chunks;
        let backed = physical < self.total_chunks
            && self
                .segments
                .get(segment as usize)
                .is_some_and(Option::is_some);
        if !backed {
            return Err(Fault::Ceiling {
                what: "committed segments of the state pool",
                need: u64::from(segment) + 1,
                have: u64::from(self.committed_segments()),
            });
        }
        Ok(())
    }

    /// The span's buffer, the pool's last segment, and the byte in it the
    /// span (the pool) ends at; `None` until that segment is backed.
    #[must_use]
    pub fn span_place(&self) -> Option<(&B::Buffer, u64)> {
        let last = self.segments() - 1;
        self.segments[last as usize]
            .as_ref()
            .map(|buffer| (buffer, self.segment_bytes(last)))
    }

    /// The virtual byte the span's buffer (the last segment's,
    /// [`Self::span_place`]) starts at.
    #[must_use]
    pub fn span_base(&self) -> u64 {
        u64::from(self.segments().saturating_sub(1))
            * u64::from(self.segment_chunks)
            * self.chunk_bytes
    }

    /// The segment buffer virtual byte `at` lies in and its offset there;
    /// refuses an uncommitted one.
    pub fn locate(&self, at: u64) -> Result<(&B::Buffer, u64)> {
        let span = u64::from(self.segment_chunks) * self.chunk_bytes;
        let segment = at / span;
        let buffer = self
            .segments
            .get(usize::try_from(segment).unwrap_or(usize::MAX))
            .and_then(Option::as_ref)
            .ok_or(Fault::Ceiling {
                what: "committed segments of the state pool",
                need: segment + 1,
                have: u64::from(self.committed_segments()),
            })?;
        Ok((buffer, at % span))
    }

    /// Each segment's buffer where it is backed, beside its stand-in
    /// ([`Pool::bind`]), for the segments below the span's (those commit
    /// and release; the span's stand for good); empty before the load's
    /// first commit.
    #[must_use]
    pub fn placed(&self) -> Vec<(Option<&B::Buffer>, &B::Buffer)> {
        self.segments
            .iter()
            .take(self.top as usize)
            .zip(&self.stand_ins)
            .map(|(backed, stand_in)| (backed.as_ref(), stand_in))
            .collect()
    }

    /// The pool as kernels bind it: every committed segment, the rest
    /// their stand-ins (absent before the first commit). Where `below` is
    /// stated (a fire's rung's carve start in the last segment, on a device
    /// whose pool is one segment), the last segment is bound up to it: the
    /// fire's activations lie past it, in their own bindings, and the
    /// state below it, so no two views of the buffer overlap.
    pub fn bind(&self, handles: &Handles<B>, below: Option<u64>) -> Result<Segments> {
        let mut bufs = [crate::kernels_slang::ABSENT; SEGMENTS];
        let last = self.segments.len().saturating_sub(1);
        for (at, segment) in self.segments.iter().enumerate() {
            if let Some(buffer) = segment.as_ref().or(self.stand_ins.get(at)) {
                let bytes = match below {
                    Some(below) if at == last && segment.is_some() => below.min(buffer.bytes()),
                    _ => buffer.bytes(),
                };
                bufs[at] = handles.bind(buffer, 0, bytes)?;
            }
        }
        Ok(Segments {
            bufs,
            words: self.segment_words,
        })
    }

    /// Backs the first `segments` segments and every one holding the span,
    /// each zeroed; what is backed already stands. The span's bytes are
    /// entered as the fire's in the device's books.
    pub fn commit_segments(&mut self, device: &B::Context, segments: u32) -> Result<()> {
        use crate::backend::Context as _;
        let max = self.segments();
        if segments > max {
            return Err(Fault::Ceiling {
                what: "segments of the state pool",
                need: u64::from(segments),
                have: u64::from(max),
            });
        }
        if self.stand_ins.is_empty() {
            self.stand_ins = (0..max)
                .map(|_| B::Buffer::zeroed(device, STAND_IN, crate::books::owners::DUMMY))
                .collect::<Result<Vec<_>>>()?;
        }
        for segment in (0..segments).chain(self.top..max) {
            if self.segments[segment as usize].is_some() {
                continue;
            }
            let buffer = B::Buffer::zeroed(
                device,
                self.segment_bytes(segment),
                crate::books::owners::POOL,
            )?;
            self.segments[segment as usize] = Some(buffer);
            if segment == max - 1 && self.span > 0 {
                device.books().relabel(
                    crate::books::owners::POOL,
                    crate::books::owners::SPAN,
                    u64::from(self.span) * self.chunk_bytes,
                );
            }
        }
        Ok(())
    }

    /// Gives back every segment at and past `segments` below the span's.
    /// The caller has drained every frame, and the runtime evacuated their
    /// chunks first.
    ///
    /// The buffers given back are answered, for the caller to drop once
    /// nothing binds them (a recording is rebound to the stand-ins first).
    #[must_use = "the buffers given back are dropped once nothing binds them"]
    pub fn release_segments(&mut self, segments: u32) -> Vec<B::Buffer> {
        (segments..self.top)
            .filter_map(|segment| self.segments[segment as usize].take())
            .collect()
    }

    /// Records each moved chunk's copy onto its new physical chunk in
    /// `frame`, then takes the moves into the table and hands back the
    /// table as it stood. Nothing is committed: the caller resolves what
    /// the moves leave to repoint against the new table, then commits
    /// `frame` before any later fire is encoded (the copies land first), or
    /// puts the old table back ([`Pool::restore`]) and drops `frame`, its
    /// copies unsubmitted. Refused with the table as it stood.
    pub fn evacuate(
        &mut self,
        frame: &mut B::Frame,
        evacuation: &Evacuation,
    ) -> Result<ChunkTable> {
        let mut table = self.table.clone();
        table.apply(evacuation).map_err(|why| Fault::Program {
            at: "store::pool::evacuate",
            why: why.to_string(),
        })?;
        for &(logical, physical) in &evacuation.moves {
            let from = self.physical(logical)?;
            self.admit(from)?;
            self.admit(physical)?;
            if from == physical {
                continue;
            }
            self.copy(
                frame,
                u64::from(from) * self.chunk_bytes,
                u64::from(physical) * self.chunk_bytes,
                self.chunk_bytes,
            )?;
        }
        Ok(std::mem::replace(&mut self.table, table))
    }

    /// Puts back the table an evacuation replaced ([`Pool::evacuate`]),
    /// its copies dropped unsubmitted.
    pub fn restore(&mut self, table: ChunkTable) {
        self.table = table;
    }

    /// The chunk table as it stands.
    #[must_use]
    pub fn table(&self) -> &ChunkTable {
        &self.table
    }

    /// Writes `from` at virtual byte `at` through the queue, after every
    /// submitted frame.
    pub fn write(&mut self, at: u64, from: &[u8]) -> Result<()> {
        let span = u64::from(self.segment_chunks) * self.chunk_bytes;
        let segment = usize::try_from(at / span).unwrap_or(usize::MAX);
        let committed = self.committed_segments();
        let buffer = self
            .segments
            .get_mut(segment)
            .and_then(Option::as_mut)
            .ok_or(Fault::Ceiling {
                what: "committed segments of the state pool",
                need: segment as u64 + 1,
                have: u64::from(committed),
            })?;
        buffer.write(at % span, from)
    }

    /// Copies `bytes` from virtual byte `from` to `to` in `frame`; neither
    /// run crosses a chunk.
    pub fn copy(&self, frame: &mut B::Frame, from: u64, to: u64, bytes: u64) -> Result<()> {
        let (src, src_at) = self.locate(from)?;
        let (dst, dst_at) = self.locate(to)?;
        frame.copy(src, src_at, dst, dst_at, bytes)
    }

    /// `into.len()` bytes from virtual byte `at`, read on the host.
    pub fn read(&self, at: u64, into: &mut [u8]) -> Result<()> {
        let (buffer, local) = self.locate(at)?;
        buffer.read(local, into)
    }

    /// Zeroes `len` bytes at virtual byte `at` in `frame`; the run crosses
    /// no segment.
    pub fn zero(&self, frame: &mut B::Frame, at: u64, len: u64) -> Result<()> {
        let (buffer, local) = self.locate(at)?;
        frame.fill_zero(buffer, local, len)
    }
}

#[cfg(test)]
mod tests {
    use super::segment_words;
    use crate::error::Fault;

    /// A segment's length in words is stated whole or the load is refused:
    /// 16 GiB is one word past what a u32 counts.
    #[test]
    fn a_segment_past_u32_words_is_refused() {
        let chunk = 4 << 20;
        assert_eq!(segment_words(chunk, 1).ok(), Some(1 << 20));
        assert_eq!(segment_words(chunk, 4095).ok(), Some(4095 << 20));
        let refused = segment_words(chunk, 4096).expect_err("2^32 words");
        assert!(
            matches!(
                refused,
                Fault::Ceiling { need, have, .. } if need == 1 << 32 && have == u64::from(u32::MAX)
            ),
            "{refused}"
        );
    }

    /// Qwen3-8B on a 32 GiB card binding 4095 MiB (14.5 GiB of weights):
    /// its widest rungs' spans pass one binding, so the top is the widest
    /// that lies in one, and the load boots; at the top asked it is refused.
    #[test]
    fn a_top_rung_past_one_binding_is_no_rung() {
        const MIB: u64 = 1 << 20;
        let chunk: u64 = 2_425_856;
        let binding = 4095 * MIB;
        // What the fit leaves the pool beside the weights, and one working
        // set at the declared context.
        let (left, least) = (18_390_605_824, 257);
        // `(rung tokens, span bytes)` as the load lays them, asked 10240.
        let spans: [(u32, u64); 15] = [
            (1, 9_880_832),
            (2, 19_728_384),
            (4, 39_390_720),
            (8, 78_715_392),
            (16, 157_364_736),
            (32, 314_663_424),
            (64, 629_260_800),
            (128, 1_258_455_552),
            (256, 2_516_845_056),
            (512, 5_033_624_064),
            (1024, 5_235_343_872),
            (2048, 5_638_783_488),
            (4096, 5_978_915_328),
            (8192, 6_348_014_080),
            (10240, 6_532_563_456),
        ];
        let bound_top = |binding: u64| {
            let held = spans.iter().filter(|&&(_, bytes)| bytes <= binding);
            held.map(|&(tokens, _)| tokens).max()
        };
        let act = |top: u32| {
            let bytes = spans.iter().find(|&&(tokens, _)| tokens == top).unwrap().1;
            u32::try_from(bytes.div_ceil(chunk)).unwrap()
        };
        let top = bound_top(binding).expect("a rung lies in one binding");
        assert_eq!(top, 256);
        let pool = super::sized(left, None, chunk, act(top), least, binding, 4)
            .expect("the bounded load boots");
        assert!(u64::from(pool.segment_chunks) * chunk <= binding);
        assert!(pool.total >= least + act(top));
        // The top asked is refused as the load refused it.
        let refused = super::sized(left, None, chunk, act(10240), least, binding, 4)
            .expect_err("a span past one binding");
        assert_eq!(
            refused.to_string(),
            Fault::Residency(
                "a pool of 3540 chunks of 2425856 bytes takes 2 segments of at most 4095 MiB, \
                 and no more than 1 hold a fire's 2693 whole in the last"
                    .to_string()
            )
            .to_string()
        );
        // No rung at all lies in a binding narrower than the least span.
        assert_eq!(bound_top(8 * MIB), None);
    }

    /// Mixtral 8x22B at bf16, a chunk an expert: a binding of 2047 MiB holds
    /// three, and its one working set and a fire take four. Four segments hold
    /// twelve, a fire's one in the last.
    #[test]
    fn a_pool_of_few_chunks_is_cut_by_what_its_segments_hold() {
        let binding = (1 << 31) - 4;
        let pool = super::sized(1 << 42, None, 605_721_600, 1, 3, binding, 4)
            .expect("twelve chunks lie in four segments");
        assert_eq!((pool.total, pool.segment_chunks), (12, 3));
    }

    /// Whatever a binding holds of the pool's chunks and a fire takes of them,
    /// the pool is the most that some count of segments holds.
    #[test]
    fn a_pool_takes_every_chunk_its_segments_hold() {
        let lies = |total: u32, span: u32, fits: u32, n: u32| {
            let each = total.div_ceil(n);
            each <= fits && total >= (n - 1) * each + span
        };
        let chunk = 1 << 20;
        for segs in [1, 4] {
            for (fits, span) in (1..12).flat_map(|fits| (1..=fits).map(move |span| (fits, span))) {
                for total in span + 1..50 {
                    let most = (1..=total)
                        .rfind(|&held| (1..=segs).any(|n| lies(held, span, fits, n)))
                        .expect("a span within a binding");
                    let binding = u64::from(fits) * chunk;
                    let pool = super::sized(
                        u64::from(total) * chunk,
                        None,
                        chunk,
                        span,
                        0,
                        binding,
                        segs,
                    )
                    .unwrap_or_else(|why| panic!("{total}, {span}, {fits}: {why}"));
                    assert_eq!(pool.total, most, "{total}, {span}, {fits}, {segs}");
                    let n = most.div_ceil(pool.segment_chunks);
                    assert!(lies(most, span, fits, n), "{pool:?}: {span}, {fits}");
                }
            }
        }
        // (a binding of one chunk: a span of one in the last of four)
        let pool = super::sized(1 << 30, None, 4_177_920, 1, 1, 4 << 20, 4).expect("four chunks");
        assert_eq!((pool.total, pool.segment_chunks), (4, 1));
    }

    /// A working set past the pool is refused by what the pool stops at: the
    /// kernels' index where the bindings hold more, else the bindings.
    #[test]
    fn a_working_set_past_the_pool_names_what_bounds_it() {
        let refused = |binding| {
            super::sized(1 << 42, None, 41_944_064, 1, 257, binding, 4)
                .expect_err("257 chunks and a fire's")
                .to_string()
        };
        let indexed = refused(u64::from(u32::MAX));
        assert!(
            indexed.contains("the kernels index 204 of state"),
            "{indexed}"
        );
        let bound = refused((1 << 31) - 4);
        assert!(
            bound.contains("this device binds 204 in all, in four segments of 2047 MiB"),
            "{bound}"
        );
    }
}
