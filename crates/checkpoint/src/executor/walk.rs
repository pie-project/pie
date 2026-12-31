use crate::contract::UnaryOp;
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use half::bf16;

use std::collections::HashSet;

#[cfg(feature = "import")]
use super::iq_grid;
use super::{Progress, Residency};
use crate::codec::cast::{Elements, cast_elements, decode_values, encode_values};
use crate::codec::coded::Operand;
use crate::codec::e8m0::exp2_e8m0;
use crate::codec::fp8::f32_to_fp8_e4m3;
#[cfg(feature = "import")]
use crate::codec::mlx::encode_mlx_affine_group;
use crate::codec::mxfp4::encode_mxfp4_group;
use crate::codec::rows::{EncodeOperand, EncodeRow, Fp8Blocks, encode_rows, fp8_block_grid};
use crate::consume::SourceLedger;
use crate::error::Error;
use crate::executor::arena::{ArenaBacking, ArenaSpan, TileMapOp};
use crate::executor::digests::Digests;
use crate::executor::sink::TensorSink;
use crate::plan::index::{PlanIndex, instr_by_id};
use crate::plan::{
    CONVERT_TILE_MAP_MASK, DestExtent, Extent, GatherSpec, LoadPlan, SourceExtent, StorageInstr,
    TileMapKind, TransformSpec,
};
use crate::types::{BufferId, DType, Encoding, QuantScheme, RepackLayout, TILED_BAND, TILED_STEP};

#[derive(Debug, Clone)]
enum BufferLoc {
    Arena {
        offset: usize,
        len: usize,
    },
    Owned(Vec<u8>),
    View {
        input: BufferId,
        offset: usize,
        len: usize,
    },
}

/// What an elementwise transform does to each value it reads.
enum Op {
    Scale(f32),
    Bias(f32),
    Unary(crate::contract::UnaryOp),
    /// Times (or, `bias`, plus) the factor of the value's block: `factors`
    /// laid out row-major over the blocks of `shape`, `blocks` wide.
    PerBlock {
        factors: Vec<f32>,
        shape: Vec<i64>,
        blocks: Vec<i64>,
        strides: Vec<i64>,
        bias: bool,
    },
}

/// A Scale, Bias or Unary transform over the values it reads, landed as
/// `to` a value at a time: no value is held wider than the bytes it is
/// read from and the bytes it lands as.
struct Elementwise<'b> {
    elements: Elements<'b>,
    to: DType,
    op: Op,
}

/// An elementwise transform's landing: values through `f32`, or integers
/// folded modulo `modulus` exactly, at their own width.
enum Landing<'b> {
    Values(Elementwise<'b>),
    Rem {
        bytes: &'b [u8],
        width: usize,
        signed: bool,
        modulus: u32,
    },
}

impl Landing<'_> {
    /// The bytes it lands.
    fn bytes(&self) -> usize {
        match self {
            Self::Values(values) => values.elements.len() * values.to.bytes_ceil() as usize,
            Self::Rem { bytes, .. } => bytes.len(),
        }
    }

    /// Lands every value into `out`, which holds exactly [`Self::bytes`].
    fn run(self, out: &mut [u8]) -> Result<(), Error> {
        match self {
            Self::Values(values) => values.run(out),
            Self::Rem {
                bytes,
                width,
                signed,
                modulus,
            } => {
                if out.len() != bytes.len() {
                    return Err(invalid("a remainder lands as many bytes as it reads"));
                }
                for (from, to) in bytes.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
                    let mut wide = [0u8; 8];
                    wide[..width].copy_from_slice(from);
                    // A signed id sign-extended and folded into `[0, m)`; an
                    // unsigned one folded as the u64 it is.
                    let folded = if signed {
                        if from[width - 1] & 0x80 != 0 {
                            wide[width..].fill(0xff);
                        }
                        i64::from_le_bytes(wide)
                            .rem_euclid(i64::from(modulus))
                            .to_le_bytes()
                    } else {
                        (u64::from_le_bytes(wide) % u64::from(modulus)).to_le_bytes()
                    };
                    to.copy_from_slice(&folded[..width]);
                }
                Ok(())
            }
        }
    }
}

impl Elementwise<'_> {
    /// Lands every value into `out`, which holds exactly its elements at `to`.
    fn run(self, out: &mut [u8]) -> Result<(), Error> {
        let Self { elements, to, op } = self;
        match op {
            Op::Scale(factor) => elements.map_into(to, out, |v| v * factor),
            Op::Bias(by) => elements.map_into(to, out, |v| v + by),
            Op::Unary(op) => {
                let mut undefined = None;
                let mut at = 0usize;
                elements.map_into(to, out, |v| {
                    let value = f64::from(v);
                    if undefined.is_none() && !op.defined_at(value) {
                        undefined = Some((at, value));
                    }
                    at += 1;
                    op.apply(value) as f32
                })?;
                match undefined {
                    Some((at, value)) => Err(invalid(format!(
                        "{op:?} is defined for {} elements and element {at} is {value}; \
                         the checkpoint does not hold what this contract reads",
                        op.domain()
                    ))),
                    None => Ok(()),
                }
            }
            Op::PerBlock {
                factors,
                shape,
                blocks,
                strides,
                bias,
            } => {
                let mut coord = vec![0i64; shape.len()];
                elements.map_into(to, out, |v| {
                    let mut index = 0i64;
                    for axis in 0..shape.len() {
                        index += (coord[axis] / blocks[axis]) * strides[axis];
                    }
                    let factor = factors[index as usize];
                    for axis in (0..shape.len()).rev() {
                        coord[axis] += 1;
                        if coord[axis] < shape[axis] {
                            break;
                        }
                        coord[axis] = 0;
                    }
                    if bias { v + factor } else { v * factor }
                })
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Root {
    Arena,
    Owned(BufferId),
}

/// What a debug or test build lays over every byte a plan has not written
/// yet, so a read of one shows as this pattern, not as plausible zeros. A
/// release build lays nothing: a plan's fill order is validated
/// (`validate-fill-order`), and laying it is a pass over every byte of the
/// arena before the first read (most of a large model's landing).
const POISON: u8 = 0xAB;

/// Whether this build lays [`POISON`].
const POISONS: bool = cfg!(debug_assertions);

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    plan: &LoadPlan,
    snapshot_dir: &Path,
    residency: Residency<'_>,
    sink: &mut dyn TensorSink,
    progress: &mut dyn FnMut(Progress<'_>),
    consume: Option<&SourceLedger>,
    reads: Option<&mut super::ReadRates>,
    blobs: Option<&crate::blobs::BlobStore>,
    blob_stats: Option<&mut super::BlobStats>,
) -> Result<(), Error> {
    if plan.target.tile_map_mask & !CONVERT_TILE_MAP_MASK != 0 {
        return Err(invalid(
            "executor received a plan advertising TileMap transforms the host \
             does not implement",
        ));
    }
    let mut nothing: &mut [u8] = &mut [];
    let (arena, stream): (&mut dyn ArenaBacking, bool) = match residency {
        Residency::Arena(arena) => (arena, false),
        Residency::Streaming => (&mut nothing, true),
    };
    let arena_runs_kernels = arena.runs_named_kernels();
    let files = plan
        .files
        .iter()
        .map(|file| {
            let path = PathBuf::from(&file.path);
            let path = if path.is_absolute() {
                path
            } else {
                snapshot_dir.join(path)
            };
            (file.id.0, path)
        })
        .collect::<HashMap<_, _>>();
    let digests = files
        .iter()
        .filter_map(|(&id, path)| Some((id, Digests::of(path, planned_reads(plan, id))?)))
        .collect();
    let arena_len = if stream {
        0
    } else {
        usize::try_from(plan.memory.arena_bytes())
            .map_err(|_| invalid("persistent arena does not fit host address space"))?
    };
    if ArenaBacking::len(arena) < arena_len {
        return Err(invalid(format!(
            "arena is {} bytes and the plan needs {arena_len}",
            ArenaBacking::len(arena)
        )));
    }
    if POISONS {
        arena.fill(0, arena_len, POISON)?;
    }
    // Every walk lets a buffer go past its last use, an arena's as a
    // stream's: what an arena holds lies in it, and what the walk owns
    // (each transform's operands and results) is the model's widening a
    // tensor at a time, never all of it at once.
    let last_use = last_uses(plan)?;
    let mut executor = Walk {
        plan,
        index: PlanIndex::new(plan),
        files,
        digests,
        arena,
        buffers: HashMap::new(),
        sink,
        finalized: HashSet::new(),
        stream,
        last_use,
        progress,
        read_bytes: 0,
        arena_runs_kernels,
        consume,
        split: Split::of(reads.as_deref().copied().unwrap_or_default()),
        blobs,
        blob_stats: super::BlobStats::default(),
    };
    executor.execute()?;
    for digests in executor.digests.values() {
        digests.finish()?;
    }
    executor.arena.finish()?;
    if let Some(reads) = reads {
        *reads = executor.split.rates();
    }
    if let Some(stats) = blob_stats {
        *stats = executor.blob_stats;
    }
    Ok(())
}

/// What `plan` reads of file `id`.
fn planned_reads(plan: &LoadPlan, id: u32) -> crate::file::serve::Reads {
    let sources = plan.instrs.iter().filter_map(|instr| match instr {
        StorageInstr::ExtentWrite { source, .. }
        | StorageInstr::BulkExtentWrite { source, .. }
        | StorageInstr::GatherWrite { source, .. } => Some(source),
        StorageInstr::TileMap { source, .. } => source.as_ref(),
        _ => None,
    });
    let runs = sources
        .filter(|source| source.file_id.0 == id)
        .filter_map(crate::consume::physical_range)
        .map(|(start, end)| start..end);
    crate::file::serve::Reads::of(runs.collect())
}

fn last_uses(plan: &LoadPlan) -> Result<HashMap<BufferId, usize>, Error> {
    let mut roots: HashMap<BufferId, BufferId> = HashMap::new();
    let mut last: HashMap<BufferId, usize> = HashMap::new();
    for (position, id) in plan.schedule.iter().enumerate() {
        let instr = instr_by_id(&plan.instrs, *id)?;
        let mut touch = |buffer: BufferId| {
            let mut buffer = buffer;
            loop {
                last.insert(buffer, position);
                match roots.get(&buffer) {
                    Some(root) => buffer = *root,
                    None => break,
                }
            }
        };
        match instr {
            StorageInstr::Allocate { buffer, .. } | StorageInstr::Fill { buffer, .. } => {
                touch(*buffer);
            }
            StorageInstr::ExtentWrite { dest, .. } | StorageInstr::GatherWrite { dest, .. } => {
                touch(dest.buffer)
            }
            StorageInstr::BulkExtentWrite { .. } => {}
            StorageInstr::TileMap {
                inputs,
                outputs,
                dest,
                ..
            } => {
                for buffer in inputs.iter().chain(outputs) {
                    touch(*buffer);
                }
                if let Some(dest) = dest {
                    touch(dest.buffer);
                }
            }
            StorageInstr::CreateView { input, output, .. } => {
                touch(*input);
                touch(*output);
                roots.insert(*output, *input);
            }
            StorageInstr::Finalize { tensor, .. } => touch(*tensor),
        }
    }
    Ok(last)
}

/// How a scheme codes one row: the bytes of its codes and of each plane
/// beside them, and what writes them from the row's values, the planes one
/// after another.
struct RowCodec {
    codes: usize,
    beside: Vec<usize>,
    /// Its values are read at bf16, not as they are held.
    narrows: bool,
    encode: Box<EncodeRow>,
}

/// How a read is split across threads, learned from the walk's own reads
/// (or an earlier walk's, [`super::ReadRates`]). `k` threads take about
/// `k * spawn + len / (k * rate)`: each costs a spawn on the reading
/// thread, and the bytes divide among them. That is least at `k =
/// sqrt(len / (rate * spawn))`, rounded. The threads share one memory: past
/// `whole / rate` of them (the most they have read at together over one
/// thread's rate) another adds nothing, so a split takes one past that, to
/// see whether more read faster still; at most the machine's threads.
/// `spawn` is timed once; `rate` is the fastest one thread has read (a
/// first read is one thread's, to learn it), `whole` the fastest a split
/// read has.
#[derive(Default)]
struct Split {
    spawn: std::cell::Cell<Option<f64>>,
    rate: std::cell::Cell<f64>,
    whole: std::cell::Cell<f64>,
}

impl Split {
    fn of(rates: super::ReadRates) -> Split {
        Split {
            spawn: std::cell::Cell::new((rates.spawn_s > 0.0).then_some(rates.spawn_s)),
            rate: std::cell::Cell::new(rates.thread_bytes_per_s),
            whole: std::cell::Cell::new(rates.whole_bytes_per_s),
        }
    }

    fn rates(&self) -> super::ReadRates {
        super::ReadRates {
            spawn_s: self.spawn.get().unwrap_or(0.0),
            thread_bytes_per_s: self.rate.get(),
            whole_bytes_per_s: self.whole.get(),
        }
    }

    #[cfg(unix)]
    fn workers(&self, len: usize) -> usize {
        let rate = self.rate.get();
        if rate <= 0.0 {
            return 1;
        }
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let spawn = self.spawn();
        let best = (len as f64 / (rate * spawn)).sqrt().round() as usize;
        let whole = self.whole.get();
        let shared = if whole > 0.0 {
            (whole / rate).ceil() as usize + 1
        } else {
            threads
        };
        best.min(shared).clamp(1, threads)
    }

    /// A read of `len` bytes by `workers` threads took `took`.
    fn observe(&self, len: usize, workers: usize, took: std::time::Duration) {
        let seconds = took.as_secs_f64();
        if seconds <= 0.0 || len == 0 {
            return;
        }
        let rate = len as f64 / seconds;
        if workers <= 1 {
            self.rate.set(self.rate.get().max(rate));
        } else {
            self.whole.set(self.whole.get().max(rate));
        }
    }

    /// What one thread's spawn and join cost on this machine.
    #[allow(
        clippy::disallowed_methods,
        reason = "a unix measurement the tab never builds; the host's threads"
    )]
    #[cfg(unix)]
    fn spawn(&self) -> f64 {
        if let Some(spawn) = self.spawn.get() {
            return spawn;
        }
        let started = std::time::Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| {});
        });
        let spawn = started.elapsed().as_secs_f64().max(f64::MIN_POSITIVE);
        self.spawn.set(Some(spawn));
        spawn
    }
}

struct Walk<'a, 'p> {
    plan: &'a LoadPlan,
    index: PlanIndex,
    files: HashMap<u32, PathBuf>,
    /// What each file states of its blocks, where it states digests.
    digests: HashMap<u32, Digests>,
    arena: &'p mut dyn ArenaBacking,
    buffers: HashMap<BufferId, BufferLoc>,
    sink: &'p mut dyn TensorSink,
    finalized: HashSet<String>,
    stream: bool,
    last_use: HashMap<BufferId, usize>,
    progress: &'p mut dyn FnMut(Progress<'_>),
    read_bytes: u64,
    arena_runs_kernels: bool,
    consume: Option<&'p SourceLedger>,
    split: Split,
    blobs: Option<&'p crate::blobs::BlobStore>,
    blob_stats: super::BlobStats,
}

/// AWQ's nibble order: the `j`th nibble of a word, from the low end, holds
/// the code at column `AWQ_ORDER[j]` of its eight.
const AWQ_ORDER: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];

/// Int4 words of a `[rows, cols]` rectangle of codes (counted one by one),
/// landed as `[cols, rows]`: 4-bit codes two a byte along `rows`, the low
/// nibble first, or (zeros) one a byte.
fn int4_transposed(
    bytes: &[u8],
    layout: RepackLayout,
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, Error> {
    let down = layout == RepackLayout::GptqU4Codes;
    let shaped = if down {
        rows.is_multiple_of(8)
    } else {
        cols.is_multiple_of(8)
    };
    if !shaped || !rows.is_multiple_of(2) || bytes.len() != rows * cols / 2 {
        return Err(invalid(format!(
            "{layout:?} Repack reads {rows} x {cols} 4-bit codes from a {}-byte operand",
            bytes.len()
        )));
    }
    let word = |at: usize| {
        let at = at * 4;
        u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
    };
    let mut nibble_of = [0usize; 8];
    for (j, &column) in AWQ_ORDER.iter().enumerate() {
        nibble_of[column] = j;
    }
    let awq = matches!(layout, RepackLayout::AwqU4Codes | RepackLayout::AwqU4Zeros);
    let code = |r: usize, c: usize| -> u8 {
        let (w, nibble) = if down {
            (word((r / 8) * cols + c), r % 8)
        } else if awq {
            (word(r * (cols / 8) + c / 8), nibble_of[c % 8])
        } else {
            (word(r * (cols / 8) + c / 8), c % 8)
        };
        ((w >> (4 * nibble)) & 0xF) as u8
    };
    let wide = matches!(layout, RepackLayout::AwqU4Zeros | RepackLayout::GptqU4Zeros);
    let mut out = vec![0u8; if wide { rows * cols } else { rows * cols / 2 }];
    for r in 0..rows {
        for c in 0..cols {
            let q = code(r, c);
            let at = c * rows + r;
            if wide {
                out[at] = q;
            } else {
                out[at / 2] |= q << (4 * (at % 2));
            }
        }
    }
    Ok(out)
}

fn decode_gguf_q4_0_block_into(block: &[u8; 18], values: &mut [f32; 32]) {
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    for i in 0..16 {
        let packed = block[2 + i];
        let lo = (packed & 0x0f) as i32 - 8;
        let hi = ((packed >> 4) & 0x0f) as i32 - 8;
        values[i] = scale * lo as f32;
        values[i + 16] = scale * hi as f32;
    }
}

fn decode_gguf_q5_0_block_into(block: &[u8; 22], values: &mut [f32; 32]) {
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let plane = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    for i in 0..16 {
        let packed = block[6 + i];
        let lo_bit = ((plane >> i) & 1) << 4;
        let hi_bit = ((plane >> (i + 16)) & 1) << 4;
        let lo = ((packed & 0x0f) as i32 | lo_bit as i32) - 16;
        let hi = ((packed >> 4) as i32 | hi_bit as i32) - 16;
        values[i] = scale * lo as f32;
        values[i + 16] = scale * hi as f32;
    }
}

fn decode_gguf_q8_0_block_into(block: &[u8; 34], values: &mut [f32; 32]) {
    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    for i in 0..32 {
        values[i] = scale * f32::from(block[2 + i] as i8);
    }
}

fn decode_gguf_q4_1_block_into(block: &[u8; 20], values: &mut [f32; 32]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let m = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
    for i in 0..16 {
        let packed = block[4 + i];
        values[i] = f32::from(packed & 0x0f) * d + m;
        values[i + 16] = f32::from(packed >> 4) * d + m;
    }
}

fn decode_gguf_q5_1_block_into(block: &[u8; 24], values: &mut [f32; 32]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let m = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
    let plane = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    for i in 0..16 {
        let packed = block[8 + i];
        let lo = (packed & 0x0f) as u32 | (((plane >> i) & 1) << 4);
        let hi = (packed >> 4) as u32 | (((plane >> (i + 16)) & 1) << 4);
        values[i] = lo as f32 * d + m;
        values[i + 16] = hi as f32 * d + m;
    }
}

fn decode_gguf_q2_k_block_into(block: &[u8; 84], values: &mut [f32; 256]) {
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = half::f16::from_le_bytes([block[80], block[81]]).to_f32();
    let dmin = half::f16::from_le_bytes([block[82], block[83]]).to_f32();
    let mut out = 0;
    let mut sub = 0;
    for window in 0..2 {
        let q = &qs[window * 32..window * 32 + 32];
        for step in 0..4 {
            let shift = 2 * step;
            for half in 0..2 {
                let packed = scales[sub];
                sub += 1;
                let dl = d * f32::from(packed & 0x0f);
                let ml = dmin * f32::from(packed >> 4);
                for l in 0..16 {
                    values[out] = dl * f32::from((q[half * 16 + l] >> shift) & 3) - ml;
                    out += 1;
                }
            }
        }
    }
}

fn gguf_q3_k_scales(raw: &[u8; 12]) -> [i8; 16] {
    const LOW_NIBBLES: u32 = 0x0f0f_0f0f;
    const BIT_PAIRS: u32 = 0x0303_0303;
    let word =
        |i: usize| u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
    let (a, b, top) = (word(0), word(1), word(2));
    let aux = [
        (a & LOW_NIBBLES) | ((top & BIT_PAIRS) << 4),
        (b & LOW_NIBBLES) | (((top >> 2) & BIT_PAIRS) << 4),
        ((a >> 4) & LOW_NIBBLES) | (((top >> 4) & BIT_PAIRS) << 4),
        ((b >> 4) & LOW_NIBBLES) | (((top >> 6) & BIT_PAIRS) << 4),
    ];
    let mut scales = [0i8; 16];
    for (i, slot) in scales.iter_mut().enumerate() {
        *slot = aux[i / 4].to_le_bytes()[i % 4] as i8;
    }
    scales
}

fn decode_gguf_q3_k_block_into(block: &[u8; 110], values: &mut [f32; 256]) {
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let raw: &[u8; 12] = block[96..108].try_into().expect("twelve scale bytes");
    let d = half::f16::from_le_bytes([block[108], block[109]]).to_f32();
    let scales = gguf_q3_k_scales(raw);
    let mut out = 0;
    let mut sub = 0;
    let mut selector = 1u8;
    for window in 0..2 {
        let q = &qs[window * 32..window * 32 + 32];
        for step in 0..4 {
            let shift = 2 * step;
            for half in 0..2 {
                let dl = d * f32::from(scales[sub] - 32);
                sub += 1;
                for l in 0..16 {
                    let at = half * 16 + l;
                    let borrow = if hmask[at] & selector == 0 { 4 } else { 0 };
                    values[out] = dl * f32::from(i16::from((q[at] >> shift) & 3) - borrow);
                    out += 1;
                }
            }
            selector <<= 1;
        }
    }
}

pub(crate) fn gguf_k_scale_min(index: usize, scales: &[u8; 12]) -> (u8, u8) {
    if index < 4 {
        (scales[index] & 63, scales[index + 4] & 63)
    } else {
        let scale = (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4);
        let min = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
        (scale, min)
    }
}

fn decode_gguf_q4_k_block_into(block: &[u8; 144], values: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
    let scales: &[u8; 12] = block[4..16].try_into().expect("twelve scale bytes");
    let qs = &block[16..144];
    for pair in 0..4 {
        let (sc_lo, m_lo) = gguf_k_scale_min(pair * 2, scales);
        let (sc_hi, m_hi) = gguf_k_scale_min(pair * 2 + 1, scales);
        let (d_lo, min_lo) = (d * f32::from(sc_lo), dmin * f32::from(m_lo));
        let (d_hi, min_hi) = (d * f32::from(sc_hi), dmin * f32::from(m_hi));
        let packed = &qs[pair * 32..pair * 32 + 32];
        let out = pair * 64;
        for i in 0..32 {
            values[out + i] = d_lo * f32::from(packed[i] & 0x0f) - min_lo;
            values[out + 32 + i] = d_hi * f32::from(packed[i] >> 4) - min_hi;
        }
    }
}

fn decode_gguf_q5_k_block_into(block: &[u8; 176], values: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
    let scales: &[u8; 12] = block[4..16].try_into().expect("twelve scale bytes");
    let plane = &block[16..48];
    let qs = &block[48..176];
    for pair in 0..4 {
        let (sc_lo, m_lo) = gguf_k_scale_min(pair * 2, scales);
        let (sc_hi, m_hi) = gguf_k_scale_min(pair * 2 + 1, scales);
        let (d_lo, min_lo) = (d * f32::from(sc_lo), dmin * f32::from(m_lo));
        let (d_hi, min_hi) = (d * f32::from(sc_hi), dmin * f32::from(m_hi));
        let packed = &qs[pair * 32..pair * 32 + 32];
        let (bit_lo, bit_hi) = (1u8 << (pair * 2), 1u8 << (pair * 2 + 1));
        let out = pair * 64;
        for i in 0..32 {
            let fifth_lo = u8::from(plane[i] & bit_lo != 0) << 4;
            let fifth_hi = u8::from(plane[i] & bit_hi != 0) << 4;
            values[out + i] = d_lo * f32::from((packed[i] & 0x0f) + fifth_lo) - min_lo;
            values[out + 32 + i] = d_hi * f32::from((packed[i] >> 4) + fifth_hi) - min_hi;
        }
    }
}

fn decode_gguf_q6_k_block_into(block: &[u8; 210], values: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([block[208], block[209]]).to_f32();
    for half_index in 0..2 {
        let ql = &block[half_index * 64..half_index * 64 + 64];
        let qh = &block[128 + half_index * 32..128 + half_index * 32 + 32];
        let scales = &block[192 + half_index * 8..192 + half_index * 8 + 8];
        let out = half_index * 128;
        for i in 0..32 {
            let sub = i / 16;
            for quarter in 0..4 {
                let nibble = if quarter < 2 {
                    ql[i + 32 * quarter] & 0x0f
                } else {
                    ql[i + 32 * (quarter - 2)] >> 4
                };
                let top = (qh[i] >> (2 * quarter)) & 3;
                let q = i32::from(nibble | (top << 4)) - 32;
                let scale = f32::from(scales[sub + 2 * quarter] as i8);
                values[out + quarter * 32 + i] = d * scale * q as f32;
            }
        }
    }
}

const IQ4_LEVELS: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn decode_gguf_iq4_nl_block_into(block: &[u8; 18], values: &mut [f32; 32]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let qs = &block[2..18];
    for j in 0..16 {
        values[j] = d * f32::from(IQ4_LEVELS[usize::from(qs[j] & 0x0f)]);
        values[j + 16] = d * f32::from(IQ4_LEVELS[usize::from(qs[j] >> 4)]);
    }
}

fn decode_gguf_iq4_xs_block_into(block: &[u8; 136], values: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..8];
    let qs = &block[8..136];
    for sub in 0..8 {
        let low = (scales_l[sub / 2] >> (4 * (sub % 2))) & 0x0f;
        let high = ((scales_h >> (2 * sub)) & 3) as u8;
        let ls = i32::from(low | (high << 4)) - 32;
        let dl = d * ls as f32;
        let packed = &qs[sub * 16..sub * 16 + 16];
        let out = sub * 32;
        for j in 0..16 {
            values[out + j] = dl * f32::from(IQ4_LEVELS[usize::from(packed[j] & 0x0f)]);
            values[out + j + 16] = dl * f32::from(IQ4_LEVELS[usize::from(packed[j] >> 4)]);
        }
    }
}

const MXFP4_LEVELS: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

fn decode_gguf_mxfp4_block_into(block: &[u8; 17], values: &mut [f32; 32]) {
    let d = mxfp4_scale(block[0]);
    let qs = &block[1..17];
    for j in 0..16 {
        values[j] = d * f32::from(MXFP4_LEVELS[usize::from(qs[j] & 0x0f)]);
        values[j + 16] = d * f32::from(MXFP4_LEVELS[usize::from(qs[j] >> 4)]);
    }
}

fn mxfp4_scale(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000 << e)
    } else {
        f32::from_bits(u32::from(e - 1) << 23)
    }
}

#[cfg(feature = "import")]
fn iq_sign_byte(index: u8) -> u8 {
    let index = index & 0x7f;
    index | (((index.count_ones() & 1) as u8) << 7)
}

#[cfg(feature = "import")]
fn iq_signed(value: f32, signs: u8, bit: usize) -> f32 {
    if (signs >> bit) & 1 == 1 {
        -value
    } else {
        value
    }
}

#[cfg(feature = "import")]
fn decode_gguf_iq2_xxs_block_into(block: &[u8; 66], values: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    for group in 0..8 {
        let at = 2 + group * 8;
        let points = u32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]]);
        let aux = u32::from_le_bytes([block[at + 4], block[at + 5], block[at + 6], block[at + 7]]);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.25;
        for sub in 0..4 {
            let point = ((points >> (8 * sub)) & 0xff) as usize;
            let signs = iq_sign_byte(((aux >> (7 * sub)) & 0x7f) as u8);
            let out = group * 32 + sub * 8;
            for bit in 0..8 {
                let g = f32::from(iq_grid::IQ2XXS_GRID[point * 8 + bit]);
                values[out + bit] = iq_signed(db * g, signs, bit);
            }
        }
    }
}

#[cfg(feature = "import")]
fn decode_gguf_iq2_xs_block_into(block: &[u8; 74], values: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let scales = &block[66..74];
    for k in 0..32 {
        let q = u16::from_le_bytes([block[2 + k * 2], block[3 + k * 2]]);
        let sub = k / 2;
        let s = (scales[sub / 2] >> (4 * (sub % 2))) & 0x0f;
        let db = d * (0.5 + f32::from(s)) * 0.25;
        let point = usize::from(q & 511);
        let signs = iq_sign_byte((q >> 9) as u8);
        for bit in 0..8 {
            let g = f32::from(iq_grid::IQ2XS_GRID[point * 8 + bit]);
            values[k * 8 + bit] = iq_signed(db * g, signs, bit);
        }
    }
}

#[cfg(feature = "import")]
fn decode_gguf_iq2_s_block_into(block: &[u8; 82], values: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let qs = &block[2..34];
    let signs = &block[34..66];
    let qh = &block[66..74];
    let scales = &block[74..82];
    for k in 0..32 {
        let high = (qh[k / 4] >> (2 * (k % 4))) & 3;
        let point = usize::from(qs[k]) | (usize::from(high) << 8);
        let sub = k / 2;
        let s = (scales[sub / 2] >> (4 * (sub % 2))) & 0x0f;
        let db = d * (0.5 + f32::from(s)) * 0.25;
        for bit in 0..8 {
            let g = f32::from(iq_grid::IQ2S_GRID[point * 8 + bit]);
            values[k * 8 + bit] = iq_signed(db * g, signs[k], bit);
        }
    }
}

#[cfg(feature = "import")]
fn decode_gguf_iq3_xxs_block_into(block: &[u8; 98], values: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let qs = &block[2..66];
    for group in 0..8 {
        let at = 66 + group * 4;
        let aux = u32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]]);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for sub in 0..4 {
            let signs = iq_sign_byte(((aux >> (7 * sub)) & 0x7f) as u8);
            let out = group * 32 + sub * 8;
            for bit in 0..8 {
                let point = usize::from(qs[(out + bit) / 4]);
                let g = f32::from(iq_grid::IQ3XXS_GRID[point * 4 + (out + bit) % 4]);
                values[out + bit] = iq_signed(db * g, signs, bit);
            }
        }
    }
}

#[cfg(feature = "import")]
fn decode_gguf_iq3_s_block_into(block: &[u8; 110], values: &mut [f32; 256]) {
    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
    let qs = &block[2..66];
    let qh = &block[66..74];
    let signs = &block[74..106];
    let scales = &block[106..110];
    for i in 0..256 {
        let sub = i / 32;
        let s = (scales[sub / 2] >> (4 * (sub % 2))) & 0x0f;
        let db = d * (1.0 + 2.0 * f32::from(s));
        let p = i / 4;
        let point = usize::from(qs[p]) | (usize::from((qh[p / 8] >> (p % 8)) & 1) << 8);
        let g = f32::from(iq_grid::IQ3S_GRID[point * 4 + i % 4]);
        values[i] = iq_signed(db * g, signs[i / 8], i % 8);
    }
}

/// One GGUF block of `scheme` decoded to the f32 weights it holds, as
/// llama.cpp's `dequantize_row_*` decodes it: what a backend that reads the
/// block as stored must land.
pub fn decode_gguf_block_into(scheme: QuantScheme, block: &[u8], values: &mut [f32]) {
    let bad = "block and value lengths must match the scheme's layout";
    match scheme {
        QuantScheme::GgufQ4_0 => {
            decode_gguf_q4_0_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufQ4_1 => {
            decode_gguf_q4_1_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufQ5_0 => {
            decode_gguf_q5_0_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufQ5_1 => {
            decode_gguf_q5_1_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufQ8_0 => {
            decode_gguf_q8_0_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufQ2K => {
            decode_gguf_q2_k_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufQ3K => {
            decode_gguf_q3_k_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufQ4K => {
            decode_gguf_q4_k_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufQ5K => {
            decode_gguf_q5_k_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufQ6K => {
            decode_gguf_q6_k_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufIq4Nl => {
            decode_gguf_iq4_nl_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufIq4Xs => {
            decode_gguf_iq4_xs_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::GgufMxfp4 => {
            decode_gguf_mxfp4_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        #[cfg(feature = "import")]
        QuantScheme::GgufIq2Xxs => {
            decode_gguf_iq2_xxs_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        #[cfg(feature = "import")]
        QuantScheme::GgufIq2Xs => {
            decode_gguf_iq2_xs_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        #[cfg(feature = "import")]
        QuantScheme::GgufIq2S => {
            decode_gguf_iq2_s_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        #[cfg(feature = "import")]
        QuantScheme::GgufIq3Xxs => {
            decode_gguf_iq3_xxs_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        #[cfg(feature = "import")]
        QuantScheme::GgufIq3S => {
            decode_gguf_iq3_s_block_into(
                block.try_into().expect(bad),
                values.try_into().expect(bad),
            );
        }
        QuantScheme::Ptq1_0 => {
            values.copy_from_slice(&crate::codec::ptq1_0::decode_block(block));
        }
        QuantScheme::GgufTq1_0 => crate::codec::tq1_0::decode_block_into(block, values),
        #[cfg(not(feature = "import"))]
        scheme @ (QuantScheme::GgufIq2Xxs
        | QuantScheme::GgufIq2Xs
        | QuantScheme::GgufIq2S
        | QuantScheme::GgufIq3Xxs
        | QuantScheme::GgufIq3S) => {
            unreachable!("{scheme:?} is a GGUF code `ztensor import` reads; no `.zt` stores it")
        }
        other => unreachable!("{other:?} reports no GGUF block layout"),
    }
}

/// `bytes`, whole `in_bytes` blocks, mapped block for block into
/// `out_bytes` blocks by `run` (given a run of source blocks and the output
/// they land in), across the host's threads where there are many.
#[allow(
    clippy::disallowed_methods,
    reason = "available_parallelism is Err on wasm32, so one worker: the serial branch returns before the scope; off wasm32 threads are the host's"
)]
fn par_blocks(
    bytes: &[u8],
    in_bytes: usize,
    out_bytes: usize,
    run: impl Fn(&[u8], &mut [u8]) + Sync,
) -> Vec<u8> {
    let blocks = bytes.len() / in_bytes;
    let mut out = vec![0u8; blocks * out_bytes];
    let workers = if blocks < (1 << 15) {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .min(blocks)
    };
    if workers <= 1 {
        run(bytes, &mut out);
        return out;
    }
    let per_worker = blocks.div_ceil(workers);
    let run = &run;
    std::thread::scope(|scope| {
        let mut rest = &mut out[..];
        let mut start = 0usize;
        while start < blocks {
            let count = per_worker.min(blocks - start);
            let (chunk, tail) = std::mem::take(&mut rest).split_at_mut(count * out_bytes);
            rest = tail;
            let source = &bytes[start * in_bytes..(start + count) * in_bytes];
            scope.spawn(move || run(source, chunk));
            start += count;
        }
    });
    out
}

/// `bytes`, codes of `from` bits each in one little-endian bit stream, as the
/// same codes of `to` bits each.
fn widened_codes(bytes: &[u8], from: u8, to: u8) -> Result<Vec<u8>, Error> {
    let (from, to) = (usize::from(from), usize::from(to));
    // Eight codes fill whole bytes at any width.
    if from == 0 || from >= to || to > 8 || !bytes.len().is_multiple_of(from) {
        return Err(invalid(format!(
            "host Transcode widens no {} bytes of {from}-bit codes to {to} bits",
            bytes.len()
        )));
    }
    Ok(par_blocks(
        bytes,
        from,
        to,
        |source: &[u8], chunk: &mut [u8]| {
            for (eight, out) in source.chunks_exact(from).zip(chunk.chunks_exact_mut(to)) {
                let read =
                    |bits: u64, (at, &byte): (usize, &u8)| bits | u64::from(byte) << (8 * at);
                let held = eight.iter().enumerate().fold(0u64, read);
                let mask = (1u64 << from) - 1;
                let wide = (0..8).fold(0u64, |wide, code| {
                    wide | (held >> (from * code) & mask) << (to * code)
                });
                out.copy_from_slice(&wide.to_le_bytes()[..to]);
            }
        },
    ))
}

/// `bytes`, whole blocks of `transform.from`, landed as the blocks of
/// `transform.to` holding the same weights.
fn transcode_bytes(bytes: &[u8], transform: &TransformSpec) -> Result<Vec<u8>, Error> {
    if let Some((from, to)) = transform.code_bits {
        return widened_codes(bytes, from, to);
    }
    let (Some(from), Some(to)) = (transform.from, transform.to) else {
        return Err(invalid("host Transcode names no source and target scheme"));
    };
    let Some(transcode) = from.transcode_to(to) else {
        return Err(invalid(format!(
            "host Transcode lands no {from:?} block as {to:?}"
        )));
    };
    if !bytes.len().is_multiple_of(transcode.in_bytes) {
        return Err(invalid(format!(
            "host Transcode read {} bytes, not whole {}-byte {from:?} blocks",
            bytes.len(),
            transcode.in_bytes
        )));
    }
    Ok(par_blocks(
        bytes,
        transcode.in_bytes,
        transcode.out_bytes,
        |source: &[u8], chunk: &mut [u8]| {
            for (block, out) in source
                .chunks_exact(transcode.in_bytes)
                .zip(chunk.chunks_exact_mut(transcode.out_bytes))
            {
                (transcode.block)(block, out);
            }
        },
    ))
}

/// `bytes`, whole blocks of `transform.from`, landed as the codes of
/// `transform.to`, then each of their factors' planes, one factor a group.
fn split_bytes(bytes: &[u8], transform: &TransformSpec) -> Result<Vec<Vec<u8>>, Error> {
    let (Some(from), Some(to)) = (transform.from, transform.to) else {
        return Err(invalid("host Split names no source and target scheme"));
    };
    let Some(split) = from.split_to(to) else {
        return Err(invalid(format!(
            "host Split lands no {from:?} block as {to:?}"
        )));
    };
    if !bytes.len().is_multiple_of(split.in_bytes) {
        return Err(invalid(format!(
            "host Split read {} bytes, not whole {}-byte {from:?} blocks",
            bytes.len(),
            split.in_bytes
        )));
    }
    let blocks = bytes.len() / split.in_bytes;
    let mut codes = vec![0u8; blocks * split.code_bytes];
    let mut planes = vec![Vec::with_capacity(blocks * split.groups * 2); split.factors];
    let mut factors = vec![[0u8; 2]; split.factors * split.groups];
    for (block, code) in bytes
        .chunks_exact(split.in_bytes)
        .zip(codes.chunks_exact_mut(split.code_bytes))
    {
        (split.block)(block, code, &mut factors);
        for (plane, factors) in planes.iter_mut().zip(factors.chunks_exact(split.groups)) {
            plane.extend_from_slice(factors.as_flattened());
        }
    }
    planes.insert(0, codes);
    Ok(planes)
}

impl Walk<'_, '_> {
    fn execute(&mut self) -> Result<(), Error> {
        for (position, id) in self.plan.schedule.iter().enumerate() {
            let instr = instr_by_id(&self.plan.instrs, *id)?.clone();
            let consumed = match &instr {
                StorageInstr::ExtentWrite { source, .. }
                | StorageInstr::BulkExtentWrite { source, .. }
                | StorageInstr::GatherWrite { source, .. } => source.span_bytes,
                StorageInstr::TileMap { source, .. } => {
                    source.as_ref().map_or(0, |source| source.span_bytes)
                }
                _ => 0,
            };
            let finalized = match &instr {
                StorageInstr::Finalize { name, .. } => Some(name.clone()),
                _ => None,
            };
            match instr {
                StorageInstr::Allocate { buffer, .. } => self.allocate(buffer)?,
                StorageInstr::Fill { buffer, .. } => self.fill(buffer)?,
                StorageInstr::ExtentWrite { source, dest, .. } => {
                    self.blob_stats.zero_copy_slices += 1;
                    if !self.read_extent_into(&source, &dest)? {
                        let bytes = self.read_extent(&source)?;
                        self.write_extent(&dest, &bytes, &source.stride)?;
                    }
                }
                StorageInstr::BulkExtentWrite {
                    source,
                    dest_offset,
                    ..
                } => {
                    self.blob_stats.zero_copy_slices += 1;
                    if self.stream {
                        return Err(invalid(
                            "streaming execution has no persistent arena for this \
                             BulkExtentWrite to target; compile the plan with \
                             plan::compile_streaming, or give the execution an \
                             arena",
                        ));
                    }
                    let bytes = self.read_extent(&source)?;
                    self.write_arena(dest_offset, &bytes)?;
                }
                StorageInstr::GatherWrite {
                    source,
                    dest,
                    gather,
                    ..
                } => {
                    let bytes = self.read_extent(&source)?;
                    let permuted = permute(&bytes, &gather)?;
                    self.write_extent(&dest, &permuted, &Extent::byte_run(permuted.len() as u64))?;
                }
                StorageInstr::TileMap { .. } => self.tile_map(&instr)?,
                StorageInstr::CreateView {
                    input,
                    output,
                    view,
                    ..
                } => {
                    let len = extent_bytes(&view.stride)?;
                    let offset = checked_usize(view.offset)?
                        .checked_add(checked_usize(view.stride.base_offset)?)
                        .ok_or_else(|| invalid("view offset overflow"))?;
                    self.resolve(input, offset, len)?;
                    self.buffers
                        .insert(output, BufferLoc::View { input, offset, len });
                }
                StorageInstr::Finalize { tensor, name, .. } => self.finalize(tensor, &name)?,
            }
            self.buffers
                .retain(|buffer, _| self.last_use.get(buffer) != Some(&position));
            self.read_bytes += consumed;
            (self.progress)(Progress {
                read_bytes: self.read_bytes,
                total_read_bytes: self.plan.memory.checkpoint_read_bytes,
                finalized: finalized.as_deref(),
            });
        }
        Ok(())
    }

    fn allocate(&mut self, id: BufferId) -> Result<(), Error> {
        let decl = self.plan.buffer(id)?;
        let len = checked_usize(decl.bytes)?;
        let loc = if !self.stream
            && let Some(offset) = decl.arena_offset()
        {
            let offset = checked_usize(offset)?;
            let end = offset
                .checked_add(len)
                .ok_or_else(|| invalid("persistent buffer range overflow"))?;
            if end > ArenaBacking::len(self.arena) {
                return Err(invalid(format!("persistent buffer {} exceeds arena", id.0)));
            }
            BufferLoc::Arena { offset, len }
        } else {
            BufferLoc::Owned(vec![if POISONS { POISON } else { 0 }; len])
        };
        if self.buffers.insert(id, loc).is_some() {
            return Err(invalid(format!("buffer {} was allocated twice", id.0)));
        }
        Ok(())
    }

    fn fill(&mut self, id: BufferId) -> Result<(), Error> {
        let (root, offset, len) = self.resolve(id, 0, usize::MAX)?;
        match root {
            Root::Arena => self.arena.fill(offset, len, 0)?,
            Root::Owned(owner) => match self.buffers.get_mut(&owner) {
                Some(BufferLoc::Owned(bytes)) => bytes[offset..offset + len].fill(0),
                _ => return Err(invalid(format!("buffer {} is not writable", id.0))),
            },
        }
        Ok(())
    }

    fn read_extent(&self, source: &SourceExtent) -> Result<Vec<u8>, Error> {
        let mut normalized = source.stride.clone();
        let base_offset = normalized.base_offset;
        normalized.base_offset = 0;
        let physical = physical_source_bytes(&normalized)?;
        let raw = self.read_file(
            source.file_id.0,
            source
                .file_offset
                .checked_add(base_offset)
                .ok_or_else(|| invalid("source base offset overflow"))?,
            physical,
            self.plan.target.max_tile_bytes,
        )?;
        gather_strided(raw, &normalized)
    }

    fn read_file(
        &self,
        file_id: u32,
        offset: u64,
        len: u64,
        tile_bound: u64,
    ) -> Result<Vec<u8>, Error> {
        let mut out = vec![0u8; checked_usize(len)?];
        self.read_file_into(file_id, offset, &mut out, tile_bound)?;
        Ok(out)
    }

    /// Reads `out.len()` bytes of file `file_id` at `offset` into `out`.
    #[allow(
        clippy::disallowed_methods,
        reason = "a file path: the tab has no file system, so its open fails before the clock; off wasm32 (the host build poem-compiler's build script needs) threads are the host's"
    )]
    fn read_file_into(
        &self,
        file_id: u32,
        offset: u64,
        out: &mut [u8],
        tile_bound: u64,
    ) -> Result<(), Error> {
        let path = self
            .files
            .get(&file_id)
            .ok_or_else(|| invalid(format!("plan references unknown file id {file_id}")))?;
        let len = out.len();
        let span = len as u64;
        let digests = self.digests.get(&file_id);
        if let Some(digests) = digests.filter(|_| ztensor::memfs::is_mounted(path)) {
            return digests.read(offset, out, 1);
        }
        if let Some(mounted) = ztensor::memfs::len(path) {
            ztensor::memfs::read(path, offset, out).ok_or_else(|| {
                invalid(format!(
                    "read {}: {offset}+{span} is outside its {mounted} mounted bytes{}",
                    path.display(),
                    ztensor::memfs::read_failure(path)
                ))
            })?;
            return Ok(());
        }
        let mut file = File::options()
            .read(true)
            .write(self.consume.is_some())
            .open(path)
            .map_err(|err| invalid(format!("open {}: {err}", path.display())))?;

        let started = std::time::Instant::now();
        #[cfg(unix)]
        let workers = self.split.workers(len);
        #[cfg(not(unix))]
        let workers = 1;
        if let Some(digests) = digests {
            digests.read(offset, out, workers)?;
            self.split.observe(len, workers, started.elapsed());
            self.release_if_spent(&file, path, offset, span);
            return Ok(());
        }
        #[cfg(unix)]
        {
            if workers > 1 {
                use std::os::unix::fs::FileExt;
                let chunk = len.div_ceil(workers);
                let failures: Vec<std::io::Result<()>> = std::thread::scope(|scope| {
                    out.chunks_mut(chunk)
                        .enumerate()
                        .map(|(at, buf)| {
                            let file = &file;
                            scope.spawn(move || {
                                file.read_exact_at(buf, offset + (at * chunk) as u64)
                            })
                        })
                        .collect::<Vec<_>>()
                        .into_iter()
                        .map(|worker| worker.join().expect("a read worker does not panic"))
                        .collect()
                });
                for failure in failures {
                    failure.map_err(|err| invalid(format!("read {}: {err}", path.display())))?;
                }
                self.split.observe(len, workers, started.elapsed());
                self.release_if_spent(&file, path, offset, span);
                return Ok(());
            }
        }

        file.seek(SeekFrom::Start(offset))
            .map_err(|err| invalid(format!("seek {}: {err}", path.display())))?;
        let tile = if tile_bound == 0 {
            len.max(1)
        } else {
            checked_usize(tile_bound)?.max(1)
        };
        for chunk in out.chunks_mut(tile) {
            file.read_exact(chunk)
                .map_err(|err| invalid(format!("read {}: {err}", path.display())))?;
        }
        self.split.observe(len, 1, started.elapsed());
        self.release_if_spent(&file, path, offset, span);
        Ok(())
    }

    fn release_if_spent(&self, file: &File, path: &Path, offset: u64, len: u64) {
        let Some(ledger) = self.consume else { return };
        if ledger.last_read(path, offset, len) {
            crate::consume::release(file, offset, len);
        }
    }

    /// Publishes tensor `tensor` as `name`. A tensor in a buffer this walk
    /// owns is handed to the sink where it lies, not copied first.
    fn finalize(&mut self, tensor: BufferId, name: &str) -> Result<(), Error> {
        if !self.finalized.insert(name.to_string()) {
            return Err(invalid(format!("tensor '{name}' was finalized twice")));
        }
        let (root, offset, len) = self.resolve(tensor, 0, usize::MAX)?;
        let Root::Owned(root) = root else {
            let bytes = self.buffer_bytes(tensor)?.to_vec();
            self.sink.publish(name, &bytes)?;
            return Ok(());
        };
        let Some(BufferLoc::Owned(bytes)) = self.buffers.remove(&root) else {
            return Err(invalid("resolved owned buffer is missing"));
        };
        let published = match bytes.get(offset..offset + len) {
            Some(slice) => self.sink.publish(name, slice),
            None => Err(invalid("owned buffer range is out of bounds")),
        };
        self.buffers.insert(root, BufferLoc::Owned(bytes));
        published
    }

    /// Reads `source` straight into the bytes of `dest`, where both are
    /// dense runs and `dest` lies in a buffer this walk owns: no copy of
    /// the read is made first. False (nothing read) where they are not.
    fn read_extent_into(
        &mut self,
        source: &SourceExtent,
        dest: &DestExtent,
    ) -> Result<bool, Error> {
        if !source.stride.is_dense() || !dest.stride.has_dense_destination() {
            return Ok(false);
        }
        let mut normalized = source.stride.clone();
        let base_offset = normalized.base_offset;
        normalized.base_offset = 0;
        let physical = physical_source_bytes(&normalized)?;
        let len = extent_bytes(&dest.stride)?;
        if physical != len as u64 || extent_bytes(&source.stride)? != len {
            return Ok(false);
        }
        let base = checked_usize(dest.offset)?
            .checked_add(checked_usize(dest.stride.base_offset)?)
            .ok_or_else(|| invalid("destination offset overflow"))?;
        let (root, at, _) = self.resolve(dest.buffer, base, len)?;
        let Root::Owned(root) = root else {
            return Ok(false);
        };
        let Some(BufferLoc::Owned(mut bytes)) = self.buffers.remove(&root) else {
            return Err(invalid("resolved owned buffer is missing"));
        };
        let read = match bytes.get_mut(at..at + len) {
            Some(into) => self.read_file_into(
                source.file_id.0,
                source
                    .file_offset
                    .checked_add(base_offset)
                    .ok_or_else(|| invalid("source base offset overflow"))?,
                into,
                self.plan.target.max_tile_bytes,
            ),
            None => Err(invalid("owned buffer write is out of bounds")),
        };
        self.buffers.insert(root, BufferLoc::Owned(bytes));
        read.map(|()| true)
    }

    fn write_extent(
        &mut self,
        dest: &DestExtent,
        compact: &[u8],
        source_stride: &Extent,
    ) -> Result<(), Error> {
        require_same_byte_count(source_stride, &dest.stride)?;
        if !dest.stride.has_dense_destination() {
            return Err(invalid(
                "non-compact ExtentWrite destinations are unsupported",
            ));
        }
        let base = checked_usize(dest.offset)?
            .checked_add(checked_usize(dest.stride.base_offset)?)
            .ok_or_else(|| invalid("destination offset overflow"))?;
        self.write_buffer(dest.buffer, base, compact)
    }

    fn write_arena(&mut self, offset: u64, bytes: &[u8]) -> Result<(), Error> {
        let offset = checked_usize(offset)?;
        let end = offset
            .checked_add(bytes.len())
            .ok_or_else(|| invalid("arena write range overflow"))?;
        debug_assert!(end <= ArenaBacking::len(self.arena));
        self.arena.write(offset, bytes)
    }

    fn tile_map(&mut self, instr: &StorageInstr) -> Result<(), Error> {
        let StorageInstr::TileMap {
            kind,
            source,
            dest,
            inputs,
            outputs,
            tile,
            transform,
            ..
        } = instr
        else {
            return Err(invalid("tile_map was handed something else"));
        };
        let (kind, max_tile_bytes) = (*kind, tile.max_tile_bytes);
        let (source, dest) = (source.as_ref(), dest.as_ref());
        let transform = transform.clone();
        if self.arena_runs_kernels
            && let Some(op) =
                self.arena_tile_map_op(kind, source, dest, inputs, outputs, &transform)?
        {
            self.arena.run_tile_map(&op)?;
            return Ok(());
        }
        if kind == TileMapKind::Encode {
            return self.encode(source, inputs, outputs, &transform, max_tile_bytes);
        }
        let elementwise = matches!(
            kind,
            TileMapKind::Scale | TileMapKind::Bias | TileMapKind::Unary
        );
        if elementwise
            && self.elementwise_in_place(kind, source, dest, inputs, outputs, &transform)?
        {
            return Ok(());
        }
        // The input where it lies: a buffer's own bytes, not a copy of them
        // (but for a transform that writes as it goes, which owns its copy).
        let output = {
            let input: Cow<'_, [u8]> = if let Some(source) = source {
                Cow::Owned(self.read_extent(source)?)
            } else {
                let input = inputs
                    .first()
                    .ok_or_else(|| invalid("TileMap has no source or input buffer"))?;
                self.buffer_bytes(*input)?
            };
            match kind {
                TileMapKind::Reblock => input.into_owned(),
                TileMapKind::Cast => self.cast_bytes(
                    source,
                    inputs.first().copied(),
                    outputs.first().copied(),
                    &input,
                    &transform,
                )?,
                TileMapKind::Scale | TileMapKind::Bias | TileMapKind::Unary => {
                    let op = self.elementwise(
                        kind,
                        source,
                        inputs,
                        outputs.first().copied(),
                        &input,
                        &transform,
                    )?;
                    let mut out = vec![0u8; op.bytes()];
                    op.run(&mut out)?;
                    out
                }
                TileMapKind::Sum => self.sum_bytes(source, inputs, &input, &transform)?,
                TileMapKind::Coded => {
                    self.coded_bytes(source.is_some(), inputs, &input, &transform)?
                }
                TileMapKind::Gather => permute(
                    &input,
                    transform
                        .gather
                        .as_ref()
                        .ok_or_else(|| invalid("a Gather TileMap states no gather"))?,
                )?,
                TileMapKind::Decode => {
                    self.decode_bytes(outputs.first().copied(), &input, &transform)?
                }
                TileMapKind::Transcode => transcode_bytes(&input, &transform)?,
                TileMapKind::Split => {
                    let planes = split_bytes(&input, &transform)?;
                    drop(input);
                    if planes.len() != outputs.len() {
                        return Err(invalid(format!(
                            "a Split TileMap lands codes and their factors, {} planes, not {} \
                             outputs",
                            planes.len(),
                            outputs.len()
                        )));
                    }
                    for (&buffer, plane) in outputs.iter().zip(&planes) {
                        self.write_buffer(buffer, 0, plane)?;
                    }
                    return Ok(());
                }
                TileMapKind::Repack => {
                    let input = input.into_owned();
                    self.repack_bytes(&input, &transform)?
                }
                TileMapKind::Encode => unreachable!("an Encode is run a range at a time"),
            }
        };
        let tile = if max_tile_bytes == 0 {
            output.len().max(1)
        } else {
            checked_usize(max_tile_bytes)?.max(1)
        };
        if let Some(dest) = dest {
            let source_stride = source.map(|source| &source.stride).unwrap_or(&dest.stride);
            // A cast re-encodes, a sum reduces and a transcode lands other
            // bytes than it reads: the output is the destination's size.
            if matches!(
                kind,
                TileMapKind::Cast | TileMapKind::Sum | TileMapKind::Transcode | TileMapKind::Coded
            ) {
                let _ = source_stride;
                require_cast_output_fits(output.len(), &dest.stride)?;
            } else if transform.scale_blocks.is_empty()
                && kind != TileMapKind::Decode
                && kind != TileMapKind::Repack
            {
                require_same_byte_count(source_stride, &dest.stride)?;
            }
            if !dest.stride.has_dense_destination() {
                return Err(invalid("non-compact TileMap destinations are unsupported"));
            }
            let base = checked_usize(dest.offset)?
                .checked_add(checked_usize(dest.stride.base_offset)?)
                .ok_or_else(|| invalid("destination offset overflow"))?;
            for (offset, chunk) in output.chunks(tile).enumerate() {
                self.write_buffer(dest.buffer, base + offset * tile, chunk)?;
            }
            return Ok(());
        }
        let output_id = outputs
            .first()
            .copied()
            .ok_or_else(|| invalid("TileMap has no output buffer"))?;
        if output.len() != self.buffer_bytes(output_id)?.len() {
            return Err(invalid(format!(
                "TileMap produced {} bytes for {}-byte output buffer",
                output.len(),
                self.buffer_bytes(output_id)?.len()
            )));
        }
        for (offset, chunk) in output.chunks(tile).enumerate() {
            self.write_buffer(output_id, offset * tile, chunk)?;
        }
        Ok(())
    }

    /// Lands an elementwise transform straight into the buffer it writes
    /// (its destination, or else its output), where the walk owns that
    /// buffer and no operand lies in the same allocation: no copy of its
    /// input, and no result beside the buffer it lands in. False (nothing
    /// done) where it cannot.
    fn elementwise_in_place(
        &mut self,
        kind: TileMapKind,
        source: Option<&SourceExtent>,
        dest: Option<&DestExtent>,
        inputs: &[BufferId],
        outputs: &[BufferId],
        transform: &TransformSpec,
    ) -> Result<bool, Error> {
        let (target, at) = match dest {
            Some(dest) => {
                if !dest.stride.has_dense_destination() {
                    return Ok(false);
                }
                if transform.scale_blocks.is_empty() {
                    let source_stride = source.map_or(&dest.stride, |source| &source.stride);
                    require_same_byte_count(source_stride, &dest.stride)?;
                }
                let at = checked_usize(dest.offset)?
                    .checked_add(checked_usize(dest.stride.base_offset)?)
                    .ok_or_else(|| invalid("destination offset overflow"))?;
                (dest.buffer, at)
            }
            None => match outputs.first() {
                Some(&output) => (output, 0),
                None => return Ok(false),
            },
        };
        let (Root::Owned(root), offset, len) = self.resolve(target, 0, usize::MAX)? else {
            return Ok(false);
        };
        for input in inputs {
            if matches!(self.resolve(*input, 0, usize::MAX)?.0, Root::Owned(r) if r == root) {
                return Ok(false);
            }
        }
        let Some(BufferLoc::Owned(mut held)) = self.buffers.remove(&root) else {
            return Err(invalid("resolved owned buffer is missing"));
        };
        let landed = (|| {
            let input: Cow<'_, [u8]> = match (source, inputs.first()) {
                (Some(source), _) => Cow::Owned(self.read_extent(source)?),
                (None, Some(input)) => self.buffer_bytes(*input)?,
                (None, None) => return Err(invalid("TileMap has no source or input buffer")),
            };
            let op = self.elementwise(
                kind,
                source,
                inputs,
                outputs.first().copied(),
                &input,
                transform,
            )?;
            let produced = op.bytes();
            // a destination takes what it is written; an output buffer is
            // exactly what lands in it
            let fits = if dest.is_some() {
                at + produced <= len
            } else {
                produced == len
            };
            if !fits {
                return Err(invalid(format!(
                    "TileMap produced {produced} bytes for {}-byte output buffer",
                    len - at.min(len)
                )));
            }
            op.run(&mut held[offset + at..offset + at + produced])
        })();
        self.buffers.insert(root, BufferLoc::Owned(held));
        landed.map(|()| true)
    }

    fn arena_tile_map_op<'t>(
        &self,
        kind: TileMapKind,
        source: Option<&SourceExtent>,
        dest: Option<&DestExtent>,
        inputs: &[BufferId],
        outputs: &[BufferId],
        transform: &'t TransformSpec,
    ) -> Result<Option<TileMapOp<'t>>, Error> {
        let Some(kernel) = transform.kernel.as_deref() else {
            return Ok(None);
        };
        if source.is_some() {
            return Ok(None);
        }
        let Some(&input) = inputs.first() else {
            return Ok(None);
        };
        let Some(src) = self.arena_span(input)? else {
            return Ok(None);
        };
        let dst_scales = if kind == TileMapKind::Encode {
            match outputs.get(1) {
                Some(&scales) => match self.arena_span(scales)? {
                    Some(span) => Some(span),
                    None => return Ok(None),
                },
                None => return Ok(None),
            }
        } else {
            None
        };
        let (dst, dst_buffer) = match dest {
            Some(dest) => {
                if !dest.stride.has_dense_destination() {
                    return Ok(None);
                }
                let Some(whole) = self.arena_span(dest.buffer)? else {
                    return Ok(None);
                };
                let base = checked_usize(dest.offset)?
                    .checked_add(checked_usize(dest.stride.base_offset)?)
                    .ok_or_else(|| invalid("destination offset overflow"))?;
                let len = extent_bytes(&dest.stride)?;
                let end = base
                    .checked_add(len)
                    .ok_or_else(|| invalid("destination range overflow"))?;
                if end > whole.len {
                    return Err(invalid("TileMap destination leaves its buffer"));
                }
                let offset = whole
                    .offset
                    .checked_add(base)
                    .ok_or_else(|| invalid("destination offset overflow"))?;
                (ArenaSpan { offset, len }, dest.buffer)
            }
            None => {
                let Some(&output) = outputs.first() else {
                    return Ok(None);
                };
                let Some(span) = self.arena_span(output)? else {
                    return Ok(None);
                };
                (span, output)
            }
        };
        let factors = if transform.scale_blocks.is_empty() {
            None
        } else {
            match inputs.get(1) {
                Some(&factor_buffer) => match self.arena_span(factor_buffer)? {
                    Some(span) => Some(span),
                    None => return Ok(None),
                },
                None => return Ok(None),
            }
        };
        Ok(Some(TileMapOp {
            kernel,
            src,
            dst,
            dst_scales,
            factors,
            shape: self.buffer_rectangle(dst_buffer),
        }))
    }

    fn arena_span(&self, id: BufferId) -> Result<Option<ArenaSpan>, Error> {
        let (root, offset, len) = self.resolve(id, 0, usize::MAX)?;
        Ok(match root {
            Root::Arena => Some(ArenaSpan { offset, len }),
            Root::Owned(_) => None,
        })
    }

    fn buffer_rectangle(&self, id: BufferId) -> Option<(u32, u32)> {
        let (rows, cols) = crate::types::rectangle(&self.plan.buffer(id).ok()?.ty.shape)?;
        Some((u32::try_from(rows).ok()?, u32::try_from(cols).ok()?))
    }

    fn repack_bytes(&mut self, bytes: &[u8], transform: &TransformSpec) -> Result<Vec<u8>, Error> {
        let spec = transform
            .repack
            .ok_or_else(|| invalid("a Repack instruction carries no layout"))?;
        let (rows, cols) = (spec.source_rows as usize, spec.source_cols as usize);
        let (target_rows, target_cols) = (spec.target_rows as usize, spec.target_cols as usize);

        let compute = || -> Result<Vec<u8>, Error> {
            match spec.layout {
                RepackLayout::TiledAffineU4Weight => {
                    if target_cols != cols {
                        return Err(invalid(format!(
                            "TiledAffineU4Weight Repack pads columns ({cols} -> {target_cols}), \
                             and the fragment map has no column padding"
                        )));
                    }
                    let row_bytes = cols / 2;
                    if bytes.len() < rows * row_bytes {
                        return Err(invalid(format!(
                            "TiledAffineU4Weight Repack reads {rows} rows of {row_bytes} bytes \
                             from a {}-byte operand",
                            bytes.len()
                        )));
                    }
                    let band = TILED_BAND as usize;
                    if target_rows == rows.div_ceil(band) * band
                        && cols.is_multiple_of(TILED_STEP as usize)
                    {
                        return crate::recipe::pack_u4g64_tiled(bytes, rows, cols);
                    }
                    let quad = (TILED_STEP / TILED_BAND) as usize;
                    let bands = target_rows / band;
                    let k_tiles = cols / band;
                    let quads = k_tiles / quad;
                    let mut out = vec![0u8; target_rows * row_bytes];
                    let mut at = 0usize;
                    for b in 0..bands {
                        for kq in 0..quads {
                            for lane in 0..32usize {
                                for word in 0..quad {
                                    let kt = kq * quad + word;
                                    let col_of = lane / 4;
                                    let k_base = kt * band + 2 * (lane % 4);
                                    let mut res = 0u32;
                                    for s in 0..4usize {
                                        let col = b * band + col_of + usize::from(s >= 2) * 8;
                                        let k_off = usize::from(s % 2 == 1) * 8;
                                        for h in 0..2usize {
                                            if col >= rows {
                                                continue;
                                            }
                                            let kk = k_base + k_off + h;
                                            let byte = bytes[col * row_bytes + kk / 2];
                                            let code = if kk.is_multiple_of(2) {
                                                u32::from(byte & 0xF)
                                            } else {
                                                u32::from(byte >> 4)
                                            };
                                            res |= code << (4 * (s + 4 * h));
                                        }
                                    }
                                    out[at * 4..at * 4 + 4].copy_from_slice(&res.to_le_bytes());
                                    at += 1;
                                }
                            }
                        }
                    }
                    Ok(out)
                }
                RepackLayout::TiledAffineFactor => {
                    if target_cols != cols {
                        return Err(invalid(format!(
                            "TiledAffineFactor Repack pads groups ({cols} -> {target_cols}), \
                             and a band's padding is rows and not groups"
                        )));
                    }
                    crate::recipe::pack_tiled_factor(bytes, rows, cols, target_rows)
                }
                RepackLayout::AwqU4Codes
                | RepackLayout::AwqU4Zeros
                | RepackLayout::GptqU4Codes
                | RepackLayout::GptqU4Zeros => int4_transposed(bytes, spec.layout, rows, cols),
                RepackLayout::Bicubic { from, antialias } => {
                    let batch = spec.batch as usize;
                    let width = if from == DType::F32 { 4 } else { 2 };
                    if bytes.len() != batch * rows * cols * width {
                        return Err(invalid(format!(
                            "Bicubic Repack reads {batch} planes of {rows} x {cols} {from:?} \
                             from a {}-byte operand",
                            bytes.len()
                        )));
                    }
                    let values: Vec<f32> = match from {
                        DType::F32 => (bytes.as_chunks::<4>().0.iter())
                            .map(|b| f32::from_le_bytes(*b))
                            .collect(),
                        DType::Bf16 => (bytes.as_chunks::<2>().0.iter())
                            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                            .collect(),
                        DType::F16 => (bytes.as_chunks::<2>().0.iter())
                            .map(|b| half::f16::from_le_bytes(*b).to_f32())
                            .collect(),
                        other => {
                            return Err(invalid(format!(
                                "Bicubic Repack reads planes of {other:?}, not of a float"
                            )));
                        }
                    };
                    let resize = if antialias {
                        crate::bicubic::resize_antialiased
                    } else {
                        crate::bicubic::resize
                    };
                    let out = resize(&values, batch, [rows, cols], [target_rows, target_cols]);
                    Ok(out.iter().flat_map(|v| v.to_le_bytes()).collect())
                }
                RepackLayout::Transposed => {
                    let count = rows * cols;
                    if count == 0 || !bytes.len().is_multiple_of(count) {
                        return Err(invalid(format!(
                            "Transposed Repack reads {rows} x {cols} elements from a {}-byte \
                             operand",
                            bytes.len()
                        )));
                    }
                    let width = bytes.len() / count;
                    Ok(crate::recipe::transpose_elems(bytes, rows, cols, width))
                }
                other => Err(invalid(format!(
                    "host storage executor does not implement the {other:?} Repack layout; it \
                     is the mxfp4 MoE device path's, and no plan in this tree lowers one here"
                ))),
            }
        };

        let Some(store) = self.blobs else {
            return compute();
        };
        let input_hash = xxhash_rust::xxh3::xxh3_128(bytes);
        let mut key_buf = Vec::with_capacity(64);
        key_buf.extend_from_slice(b"pie.walk.repack.v1\0");
        key_buf.extend_from_slice(format!("{:?}", spec.layout).as_bytes());
        key_buf.push(0);
        key_buf.extend_from_slice(&spec.source_rows.to_le_bytes());
        key_buf.extend_from_slice(&spec.source_cols.to_le_bytes());
        key_buf.extend_from_slice(&spec.target_rows.to_le_bytes());
        key_buf.extend_from_slice(&spec.target_cols.to_le_bytes());
        key_buf.extend_from_slice(&input_hash.to_le_bytes());
        let key = crate::blobs::BlobKey::of(&key_buf);
        let (out, hit) = store.get_or_build(key, compute)?;
        if hit {
            self.blob_stats.cache_hits += 1;
            self.blob_stats.cached_bytes_read = self
                .blob_stats
                .cached_bytes_read
                .saturating_add(out.len() as u64);
        } else {
            self.blob_stats.cache_misses += 1;
            self.blob_stats.cached_bytes_written = self
                .blob_stats
                .cached_bytes_written
                .saturating_add(out.len() as u64);
        }
        Ok(out)
    }

    /// A Scale, Bias or Unary transform, ready to land its values: what it
    /// reads (`bytes`, its source's or first input's), what it lands them
    /// as, and what it does to each.
    fn elementwise<'b>(
        &self,
        kind: TileMapKind,
        source: Option<&SourceExtent>,
        inputs: &[BufferId],
        output: Option<BufferId>,
        bytes: &'b [u8],
        transform: &TransformSpec,
    ) -> Result<Landing<'b>, Error> {
        let what = match kind {
            TileMapKind::Scale => "Scale",
            TileMapKind::Bias => "Bias",
            TileMapKind::Unary => "Unary",
            other => return Err(invalid(format!("{other:?} is no elementwise transform"))),
        };
        let payload = || -> Result<DType, Error> {
            if let Some(source) = source {
                self.source_dtype(source.tensor_id)
            } else if let Some(input) = inputs.first() {
                self.buffer_dtype(*input)
            } else {
                Err(invalid(format!(
                    "host {what} requires a source or input buffer"
                )))
            }
        };
        if kind != TileMapKind::Unary && !transform.scale_blocks.is_empty() {
            let output = output
                .ok_or_else(|| invalid(format!("per-block {what} requires an output buffer")))?;
            let elements = match (kind, transform.from) {
                (TileMapKind::Bias, _) | (_, None) => Elements::plain(bytes, payload()?)?,
                (
                    TileMapKind::Scale,
                    Some(QuantScheme::Mxfp4E2M1E8M0 | QuantScheme::Nvfp4E2M1E4M3),
                ) => Elements::E2m1(bytes),
                (TileMapKind::Scale, Some(QuantScheme::Int4B8)) => Elements::Int4B8(bytes),
                (TileMapKind::Scale, Some(QuantScheme::Int8B128)) => Elements::Int8B128(bytes),
                (TileMapKind::Scale, Some(QuantScheme::Fp8E4M3 | QuantScheme::Fp8E4M3Tensor)) => {
                    Elements::E4m3(bytes)
                }
                (TileMapKind::Scale, Some(QuantScheme::MlxAffineU4)) => {
                    let total: i64 = self.buffer_shape(output)?.iter().product();
                    let total = usize::try_from(total)
                        .map_err(|_| invalid("per-block Scale output has a negative extent"))?;
                    let bits = match bytes.len() * 8 {
                        n if n == total * 4 => 4,
                        n if n == total * 8 => 8,
                        n if n == total * 6 => 6,
                        n if n == total * 5 => 5,
                        n if n == total * 3 => 3,
                        n if n == total * 2 => 2,
                        _ => {
                            return Err(invalid(format!(
                                "{} bytes of MLX affine codes fill {total} elements at \
                                 neither two, three, four, five, six nor eight bits",
                                bytes.len()
                            )));
                        }
                    };
                    Elements::Codes { bytes, bits }
                }
                (_, Some(other)) => {
                    return Err(invalid(format!(
                        "host {what} does not implement {other:?} elements"
                    )));
                }
            };
            return self
                .per_block(elements, inputs, output, transform, what, kind)
                .map(Landing::Values);
        }
        let dtype = payload()?;
        if let Some(UnaryOp::Rem(modulus)) = transform.unary {
            let signed = match dtype {
                DType::I64 | DType::I32 | DType::I16 | DType::I8 => Some(true),
                DType::U64 | DType::U32 | DType::U16 | DType::U8 => Some(false),
                _ => None,
            };
            if let Some(signed) = signed {
                return Ok(Landing::Rem {
                    bytes,
                    width: dtype.bytes_ceil() as usize,
                    signed,
                    modulus,
                });
            }
        }
        let op = match kind {
            TileMapKind::Scale => Op::Scale(f32::from_bits(transform.scale_factor_bits)),
            TileMapKind::Bias => Op::Bias(f32::from_bits(transform.bias_bits)),
            _ => Op::Unary(
                transform
                    .unary
                    .ok_or_else(|| invalid("a Unary transform names no function"))?,
            ),
        };
        Ok(Landing::Values(Elementwise {
            elements: Elements::plain(bytes, dtype)?,
            to: dtype,
            op,
        }))
    }

    /// Each element folded with the factor of its block (`transform`'s
    /// `scale_blocks` of the output's shape), the factors the last input.
    fn per_block<'b>(
        &self,
        elements: Elements<'b>,
        inputs: &[BufferId],
        output: BufferId,
        transform: &TransformSpec,
        what: &'static str,
        kind: TileMapKind,
    ) -> Result<Elementwise<'b>, Error> {
        let factors = *inputs
            .last()
            .ok_or_else(|| invalid(format!("per-block {what} has no factor operand")))?;
        let factor_bytes = self.buffer_bytes(factors)?;
        let factor_values = Elements::plain(&factor_bytes, self.buffer_dtype(factors)?)?;
        let mut factors = Vec::with_capacity(factor_values.len());
        factor_values.for_each(|factor| factors.push(factor));
        let shape = self.buffer_shape(output)?.to_vec();
        let blocks = transform.scale_blocks.clone();
        if shape.len() != blocks.len() {
            return Err(invalid(format!(
                "per-block {what} blocks {blocks:?} do not match output shape {shape:?}"
            )));
        }

        let mut counts = vec![0i64; shape.len()];
        let mut strides = vec![0i64; shape.len()];
        let mut running = 1i64;
        for axis in (0..shape.len()).rev() {
            let block = blocks[axis];
            if block <= 0 || shape[axis] % block != 0 {
                return Err(invalid(format!(
                    "per-block {what} block {block} does not divide axis {axis} of {shape:?}"
                )));
            }
            counts[axis] = shape[axis] / block;
            strides[axis] = running;
            running *= counts[axis];
        }
        let total: i64 = shape.iter().product();
        if elements.len() as i64 != total {
            return Err(invalid(format!(
                "per-block {what} has {} elements but shape {shape:?} needs {total}",
                elements.len()
            )));
        }
        if factors.len() as i64 != running {
            return Err(invalid(format!(
                "per-block {what} has {} factors but blocking {blocks:?} of {shape:?} \
                 needs {running}",
                factors.len()
            )));
        }
        Ok(Elementwise {
            elements,
            to: self.buffer_dtype(output)?,
            op: Op::PerBlock {
                factors,
                shape,
                blocks,
                strides,
                bias: kind == TileMapKind::Bias,
            },
        })
    }

    /// The input summed over the spec's axes, accumulated in f32 in the
    /// input's row-major order, each summed axis kept at extent 1.
    fn sum_bytes(
        &self,
        source: Option<&SourceExtent>,
        inputs: &[BufferId],
        bytes: &[u8],
        transform: &TransformSpec,
    ) -> Result<Vec<u8>, Error> {
        let dtype = if let Some(source) = source {
            self.source_dtype(source.tensor_id)?
        } else if let Some(input) = inputs.first() {
            self.buffer_dtype(*input)?
        } else {
            return Err(invalid("host Sum requires a source or input buffer"));
        };
        let spec = transform
            .sum
            .as_ref()
            .ok_or_else(|| invalid("a Sum transform names no axes"))?;
        let values = decode_values(bytes, dtype)?;
        encode_values(&summed(&values, spec)?, DType::F32)
    }

    fn coded_bytes(
        &self,
        from_source: bool,
        inputs: &[BufferId],
        bytes: &[u8],
        transform: &TransformSpec,
    ) -> Result<Vec<u8>, Error> {
        let spec = transform
            .coded
            .as_ref()
            .ok_or_else(|| invalid("a Coded transform names no code"))?;
        // The first plane is `bytes`, read from the checkpoint or from the
        // first input; the others are the inputs left.
        let beside = (inputs.iter().skip(usize::from(!from_source)))
            .map(|&plane| self.buffer_bytes(plane))
            .collect::<Result<Vec<_>, _>>()?;
        let held: Vec<&[u8]> = std::iter::once(bytes)
            .chain(beside.iter().map(AsRef::as_ref))
            .collect();
        if held.len() != spec.planes.len() {
            return Err(invalid(
                "a Coded transform reads other planes than it names",
            ));
        }
        let planes: Vec<Operand<'_>> = (spec.planes.iter().zip(held))
            .map(|(ty, bytes)| Operand { ty, bytes })
            .collect();
        spec.code.read(&planes, &spec.to)
    }

    fn cast_bytes(
        &self,
        source: Option<&SourceExtent>,
        input: Option<BufferId>,
        output: Option<BufferId>,
        bytes: &[u8],
        transform: &TransformSpec,
    ) -> Result<Vec<u8>, Error> {
        let output = output.ok_or_else(|| invalid("host Cast requires an output buffer"))?;
        let from = if let Some(input) = input {
            self.buffer_dtype(input)?
        } else if let Some(source) = source {
            self.source_dtype(source.tensor_id)?
        } else {
            return Err(invalid("host Cast requires a source or input buffer"));
        };
        let to = self.buffer_dtype(output)?;
        if from == to {
            return Ok(bytes.to_vec());
        }
        if from == DType::E4m3
            && let Some(source) = source
            && transform.metadata_source.is_some()
        {
            return self.fp8_block_cast(source, transform, output, bytes, to);
        }
        // An e4m3 plane with no block factors beside it is widened code for
        // code; a scale stored once for the whole plane (modelopt's per-tensor
        // FP8) is the contract's own per-block Scale over the result.
        if from == DType::E4m3 && matches!(to, DType::Bf16 | DType::F16 | DType::F32) {
            let elements = Elements::E4m3(bytes);
            let mut out = vec![0u8; elements.len() * to.bytes_ceil() as usize];
            elements.map_into(to, &mut out, |v| v)?;
            return Ok(out);
        }
        cast_elements(bytes, from, to)
    }

    /// A block-scaled FP8 source read at a wider float: each code times its
    /// block's factor, rounded to bf16 as an encode of it reads it.
    fn fp8_block_cast(
        &self,
        source: &SourceExtent,
        transform: &TransformSpec,
        output: BufferId,
        bytes: &[u8],
        to: DType,
    ) -> Result<Vec<u8>, Error> {
        let shape = self.buffer_shape(output)?.to_vec();
        let Some((rows, cols)) = crate::types::rectangle(&shape) else {
            return Err(invalid(format!(
                "host Cast of a block-scaled FP8 source reads a [rows, cols] rectangle, \
                 and {shape:?} is none"
            )));
        };
        let (rows, cols) = (checked_usize_i64(rows)?, checked_usize_i64(cols)?);
        if bytes.len() != rows * cols {
            return Err(invalid(format!(
                "host Cast read {} bytes for a [{rows}, {cols}] FP8 plane",
                bytes.len()
            )));
        }
        let width = match to {
            DType::Bf16 | DType::F16 => 2,
            DType::F32 => 4,
            other => {
                return Err(invalid(format!(
                    "host Cast widens block-scaled FP8 to a float, not {other:?}"
                )));
            }
        };
        let blocks = self.fp8_blocks(source, transform, rows, cols)?;
        let operand = EncodeOperand::BlockScaledFp8 {
            bytes,
            blocks: &blocks,
            ahead: 0,
        };
        let mut out = vec![0u8; rows * cols * width];
        let mut buf = vec![0.0f32; cols];
        for (row, dst) in out.chunks_exact_mut(cols * width).enumerate() {
            operand.row(row, cols, &mut buf)?;
            for (value, le) in buf.iter().zip(dst.chunks_exact_mut(width)) {
                match to {
                    DType::Bf16 => {
                        le.copy_from_slice(&bf16::from_f32(*value).to_bits().to_le_bytes())
                    }
                    DType::F16 => {
                        le.copy_from_slice(&half::f16::from_f32(*value).to_bits().to_le_bytes());
                    }
                    _ => le.copy_from_slice(&value.to_le_bytes()),
                }
            }
        }
        Ok(out)
    }

    fn decode_bytes(
        &self,
        output: Option<BufferId>,
        bytes: &[u8],
        transform: &TransformSpec,
    ) -> Result<Vec<u8>, Error> {
        let scheme = transform
            .from
            .ok_or_else(|| invalid("host Decode names no source scheme"))?;
        let Some((elements, block_bytes)) = scheme.block_layout() else {
            return Err(invalid(format!(
                "host Decode implements the blocked GGUF schemes, not {scheme:?}"
            )));
        };
        let (elements, block_bytes) = (elements as usize, block_bytes as usize);
        let output = output.ok_or_else(|| invalid("host Decode requires an output buffer"))?;
        let dtype = self.buffer_dtype(output)?;
        if dtype != DType::Bf16 {
            return Err(invalid(format!(
                "GGUF {scheme:?} decodes to its logical BF16, not {dtype:?}"
            )));
        }
        if !bytes.len().is_multiple_of(block_bytes) {
            return Err(invalid(format!(
                "host Decode read {} bytes, not whole {block_bytes}-byte {scheme:?} blocks",
                bytes.len()
            )));
        }
        let out_bytes = elements * 2;
        Ok(par_blocks(
            bytes,
            block_bytes,
            out_bytes,
            |source: &[u8], chunk: &mut [u8]| {
                let mut values = vec![0.0f32; elements];
                for (block, out) in source
                    .chunks_exact(block_bytes)
                    .zip(chunk.chunks_exact_mut(out_bytes))
                {
                    decode_gguf_block_into(scheme, block, &mut values);
                    for (value, le) in values.iter().zip(out.as_chunks_mut::<2>().0.iter_mut()) {
                        le.copy_from_slice(&bf16::from_f32(*value).to_bits().to_le_bytes());
                    }
                }
            },
        ))
    }

    /// Encodes a weight a range of rows at a time, each range at most
    /// `max_tile_bytes` of its input (0: all of it): read, encoded over the
    /// host's threads and written before the next is read, so neither the
    /// input nor its codes are held beside the weight's own buffer.
    fn encode(
        &mut self,
        source: Option<&SourceExtent>,
        inputs: &[BufferId],
        outputs: &[BufferId],
        transform: &TransformSpec,
        max_tile_bytes: u64,
    ) -> Result<(), Error> {
        let Some(scheme) = transform.to else {
            return Err(invalid("host Encode names no target scheme"));
        };
        let Some((&payload, beside)) = outputs.split_first() else {
            return Err(invalid("host Encode has no output buffer"));
        };
        let shape = self.buffer_shape(payload)?.to_vec();
        let Some((rows, cols)) = crate::types::rectangle(&shape) else {
            return Err(invalid(format!(
                "host Encode scales a [rows, cols] rectangle, and {shape:?} has \
                 no axis left over to hold one scale per row"
            )));
        };
        let (rows, cols) = (checked_usize_i64(rows)?, checked_usize_i64(cols)?);
        let codec = self.row_codec(scheme, payload, beside, cols)?;
        for (&buffer, row) in outputs
            .iter()
            .zip(std::iter::once(codec.codes).chain(codec.beside.iter().copied()))
        {
            let (_, _, held) = self.resolve(buffer, 0, usize::MAX)?;
            if held != rows * row {
                return Err(invalid(format!(
                    "host Encode to {scheme:?} writes {} bytes, and its buffer holds {held}",
                    rows * row
                )));
            }
        }

        let (dtype, held) = match (source, inputs.first()) {
            (Some(source), _) => (
                self.source_dtype(source.tensor_id)?,
                extent_bytes(&source.stride)?,
            ),
            (None, Some(&input)) => (
                self.buffer_dtype(input)?,
                self.resolve(input, 0, usize::MAX)?.2,
            ),
            (None, None) => {
                return Err(invalid("host Encode requires a source or input buffer"));
            }
        };
        let row_bytes = cols * dtype.bytes_ceil() as usize;
        if held != rows * row_bytes {
            return Err(invalid(format!(
                "host Encode read {held} bytes for a [{rows}, {cols}] {dtype:?} weight"
            )));
        }
        // A block-scaled FP8 source is read out through its factors.
        let blocks = match source {
            Some(source) if dtype == DType::E4m3 => {
                Some(self.fp8_blocks(source, transform, rows, cols)?)
            }
            _ => None,
        };
        if codec.narrows
            && blocks.is_none()
            && !matches!(dtype, DType::Bf16 | DType::F16 | DType::F32)
        {
            return Err(invalid(format!(
                "host Encode reads BF16 (or F16/F32 narrowed to it, or \
                 block-scaled F8E4M3 of a checkpoint), not {dtype:?}"
            )));
        }

        // A source whose rows do not lie apart is read whole.
        let whole = max_tile_bytes == 0
            || source.is_some_and(|source| run_of(&source.stride, 0, row_bytes).is_none());
        let per = if whole {
            rows.max(1)
        } else {
            (usize::try_from(max_tile_bytes).unwrap_or(usize::MAX) / row_bytes.max(1))
                .clamp(1, rows.max(1))
        };
        let laid = codec.beside.iter().sum::<usize>();
        let mut codes = vec![0u8; per * codec.codes];
        let mut scales = vec![0u8; per * laid];
        for first in (0..rows).step_by(per) {
            let count = per.min(rows - first);
            let codes = &mut codes[..count * codec.codes];
            let scales = &mut scales[..count * laid];
            {
                let (at, len) = (first * row_bytes, count * row_bytes);
                let bytes: Cow<'_, [u8]> = match (source, inputs.first()) {
                    (Some(source), _) if whole => Cow::Owned(self.read_extent(source)?),
                    (Some(source), _) => {
                        let stride = run_of(&source.stride, at, len)
                            .ok_or_else(|| invalid("an Encode's rows do not lie apart"))?;
                        Cow::Owned(self.read_extent(&SourceExtent {
                            stride,
                            ..source.clone()
                        })?)
                    }
                    (None, Some(&input)) => self.buffer_range(input, at, len)?,
                    (None, None) => {
                        return Err(invalid("host Encode requires a source or input buffer"));
                    }
                };
                let bytes = &*bytes;
                let operand = match &blocks {
                    Some(blocks) => EncodeOperand::BlockScaledFp8 {
                        bytes,
                        blocks,
                        ahead: first,
                    },
                    None if codec.narrows => EncodeOperand::Widened { bytes, dtype },
                    None => EncodeOperand::Exact { bytes, dtype },
                };
                encode_rows(
                    count,
                    cols,
                    codec.codes,
                    laid,
                    codes,
                    scales,
                    &|row, buf, out, scale| {
                        operand.row(row, cols, buf)?;
                        (codec.encode)(buf, out, scale)
                    },
                )?;
            }
            self.write_buffer(payload, first * codec.codes, codes)?;
            let mut at = 0;
            for (&buffer, &width) in beside.iter().zip(&codec.beside) {
                let plane: Vec<u8> = scales
                    .chunks_exact(laid)
                    .flat_map(|row| &row[at..at + width])
                    .copied()
                    .collect();
                self.write_buffer(buffer, first * width, &plane)?;
                at += width;
            }
        }
        Ok(())
    }

    /// How `scheme` codes a row of `cols` values into `payload` and the
    /// planes `beside` it.
    fn row_codec(
        &self,
        scheme: QuantScheme,
        payload: BufferId,
        beside: &[BufferId],
        cols: usize,
    ) -> Result<RowCodec, Error> {
        let shape = self.buffer_shape(payload)?;
        let lead = &shape[..shape.len() - 1];
        let planes = |n: usize| {
            if beside.len() == n {
                return Ok(());
            }
            Err(invalid(format!(
                "host Encode to {scheme:?} writes {} outputs, and this instruction has {}",
                n + 1,
                beside.len() + 1
            )))
        };
        // The scales a scheme groups `group` columns under, and their count.
        let grouped = |group: usize| {
            if cols == 0 || !cols.is_multiple_of(group) {
                return Err(invalid(format!(
                    "host Encode to {scheme:?}: cols must be a multiple of {group}, got {cols}"
                )));
            }
            let groups = cols / group;
            let want = crate::types::grouped_shape(lead, groups as i64);
            let held = self.buffer_shape(beside[0])?;
            if held != want {
                return Err(invalid(format!(
                    "host Encode to {scheme:?}: its scales must be {want:?}, got {held:?}"
                )));
            }
            Ok(groups)
        };
        match scheme {
            #[cfg(not(feature = "import"))]
            QuantScheme::MlxAffineU4 => Err(Error::Unsupported(
                "quantizing to affine 4-bit codes is `ztensor import`'s; a `.zt` \
                 stores the codes"
                    .into(),
            )),
            #[cfg(feature = "import")]
            QuantScheme::MlxAffineU4 => {
                planes(2)?;
                let (bits, group) = match &self.plan.buffer(payload)?.ty.encoding {
                    Encoding::Quant(spec) => (u32::from(spec.bits_per_element), spec.group_size),
                    Encoding::Raw(_) => (4, scheme.default_group_size()),
                };
                if !matches!(bits, 2 | 4 | 8) {
                    return Err(invalid(format!(
                        "encoding to {scheme:?} at {bits} bits: the codec packs 2, 4 or 8"
                    )));
                }
                let group = usize::try_from(group).unwrap_or(0);
                if group == 0 || cols == 0 || !cols.is_multiple_of(group) {
                    return Err(invalid(format!(
                        "encoding to {scheme:?} groups {group} columns, which does not \
                         divide the {cols} of {shape:?}"
                    )));
                }
                let groups = cols / group;
                let code_bytes = group.div_ceil((32 / bits) as usize) * 4;
                Ok(RowCodec {
                    codes: groups * code_bytes,
                    beside: vec![groups * 2, groups * 2],
                    narrows: false,
                    encode: Box::new(move |values, codes, beside| {
                        let (scales, biases) = beside.split_at_mut(groups * 2);
                        let scales = scales.as_chunks_mut::<2>().0;
                        let biases = biases.as_chunks_mut::<2>().0;
                        for (((values, codes), scale), bias) in values
                            .chunks_exact(group)
                            .zip(codes.chunks_exact_mut(code_bytes))
                            .zip(scales)
                            .zip(biases)
                        {
                            let (s, b) = encode_mlx_affine_group(values, bits, codes);
                            *scale = bf16::from_f32(s).to_le_bytes();
                            *bias = bf16::from_f32(b).to_le_bytes();
                        }
                        Ok(())
                    }),
                })
            }
            QuantScheme::Nvfp4E2M1E4M3 => {
                use crate::codec::nvfp4::{GROUP, encode};
                planes(2)?;
                let groups = grouped(GROUP)?;
                // Its e4m3 scales, then the f32 tensor scale of each row.
                Ok(RowCodec {
                    codes: cols / 2,
                    beside: vec![groups, 4],
                    narrows: true,
                    encode: Box::new(move |values, codes, beside| {
                        let planes = encode(values, 1, cols)
                            .map_err(|_| invalid("host NVFP4 Encode could not encode a row"))?;
                        codes.copy_from_slice(&planes.codes);
                        beside[..groups].copy_from_slice(&planes.scales);
                        beside[groups..].copy_from_slice(&planes.tensor[0].to_le_bytes());
                        Ok(())
                    }),
                })
            }
            QuantScheme::Mxfp4E2M1E8M0 => {
                planes(1)?;
                Ok(RowCodec {
                    codes: cols / 2,
                    beside: vec![grouped(32)?],
                    narrows: true,
                    encode: Box::new(|values, codes, scales| {
                        let (groups, _) = values.as_chunks::<32>();
                        let (codes, _) = codes.as_chunks_mut::<16>();
                        for ((group, codes), scale) in groups.iter().zip(codes).zip(scales) {
                            *scale = encode_mxfp4_group(group, codes);
                        }
                        Ok(())
                    }),
                })
            }
            QuantScheme::Fp8E4M3 | QuantScheme::Int8Symmetric => {
                planes(1)?;
                let held = self.buffer_shape(beside[0])?;
                if held != lead {
                    return Err(invalid(format!(
                        "host per-channel Encode scale must be {lead:?}, got {held:?}"
                    )));
                }
                let int8 = scheme == QuantScheme::Int8Symmetric;
                let code_max = if int8 { 127.0f32 } else { 448.0 };
                Ok(RowCodec {
                    codes: cols,
                    beside: vec![4],
                    narrows: true,
                    encode: Box::new(move |values, codes, scale| {
                        let mut absmax = 0.0f32;
                        for &v in values {
                            let a = v.abs();
                            if a > absmax {
                                absmax = a;
                            }
                        }
                        let (recip, factor) = if absmax > 0.0 {
                            (code_max / absmax, absmax / code_max)
                        } else {
                            (1.0, 1.0)
                        };
                        scale.copy_from_slice(&factor.to_le_bytes());
                        if int8 {
                            for (value, out) in values.iter().zip(codes) {
                                let q = (value * recip).round_ties_even() as i32;
                                *out = q.clamp(-128, 127) as i8 as u8;
                            }
                        } else {
                            for (value, out) in values.iter().zip(codes) {
                                *out = f32_to_fp8_e4m3(value * recip);
                            }
                        }
                        Ok(())
                    }),
                })
            }
            other => Err(invalid(format!(
                "no encode kernel writes {other:?}, so the host executor \
                 does not either"
            ))),
        }
    }

    /// The factors a block-scaled FP8 `source` of `[rows, cols]` is read
    /// under.
    fn fp8_blocks(
        &self,
        source: &SourceExtent,
        transform: &TransformSpec,
        rows: usize,
        cols: usize,
    ) -> Result<Fp8Blocks, Error> {
        let Some(metadata_source) = transform.metadata_source else {
            return Err(invalid(
                "host Encode of an FP8 source needs the block-scale tensor its \
                 instruction names, and this instruction names none",
            ));
        };
        let weight = self
            .index
            .source(self.plan, source.tensor_id)
            .ok_or_else(|| invalid("FP8 Encode source is not in the plan"))?;
        let scale = self
            .index
            .source(self.plan, metadata_source)
            .ok_or_else(|| invalid("FP8 Encode scale tensor is not in the plan"))?;
        // A bank's leading axes count planes laid one under another, each
        // under factors of its own.
        let ([lead @ .., true_rows, true_cols], [over @ .., scale_rows, scale_cols]) =
            (weight.shape.as_slice(), scale.shape.as_slice())
        else {
            return Err(invalid(format!(
                "FP8 weight and scale must be 2-D or a bank of it, got {:?} and {:?}",
                weight.shape, scale.shape
            )));
        };
        if lead != over {
            return Err(invalid(format!(
                "FP8 bank {:?} and its scales {:?} count different planes",
                weight.shape, scale.shape
            )));
        }
        let planes = lead.iter().product::<i64>();
        let (true_rows, scale_rows) = (planes * true_rows, planes * scale_rows);
        // factors, or e8m0 exponents (a factor of 2^(e - 127) each)
        let (width, held) = match scale.encoding {
            Encoding::Raw(DType::F32) => (4u32, DType::F32),
            Encoding::Raw(DType::Bf16) => (2, DType::Bf16),
            // (a release may store its exponents as the bytes they are)
            Encoding::Raw(DType::E8m0 | DType::U8) => (1, DType::E8m0),
            _ => {
                return Err(invalid(format!(
                    "FP8 Encode scale '{}' must be F32 or BF16 factors or E8M0 exponents",
                    scale.name
                )));
            }
        };
        let (true_rows, true_cols) = (
            checked_usize_i64(true_rows)?,
            checked_usize_i64(*true_cols)?,
        );
        let (scale_rows, scale_cols) = (
            checked_usize_i64(scale_rows)?,
            checked_usize_i64(*scale_cols)?,
        );
        let stated = usize::try_from(transform.fp8_chunks).unwrap_or(usize::MAX);
        let chunks = match checked_usize_i64(planes)? {
            1 => stated,
            planes => planes.saturating_mul(stated.max(1)),
        };
        let grid = fp8_block_grid([true_rows, true_cols], [scale_rows, scale_cols], chunks)
            .map_err(|why| invalid(format!("FP8 source '{}' {why}", weight.name)))?;

        // A view's offset into the codes is carried in its file offset, its
        // stride's base, or both; one code is one byte.
        let base = source
            .file_offset
            .checked_sub(weight.file_offset)
            .and_then(|into| into.checked_add(source.stride.base_offset))
            .ok_or_else(|| invalid(format!("FP8 shard of '{}' starts before it", weight.name)))?;
        let base = checked_usize(base)?;
        let (first_row, first_col) = (base / true_cols, base % true_cols);
        if first_row + rows > true_rows || first_col + cols > true_cols {
            return Err(invalid(format!(
                "FP8 shard [{rows}, {cols}] at offset {base} reaches past the \
                 [{true_rows}, {true_cols}] codes of '{}'",
                weight.name
            )));
        }

        let factor_bytes = self.read_extent(&SourceExtent {
            file_id: scale.file_id,
            tensor_id: scale.id,
            file_offset: scale.file_offset,
            span_bytes: scale.span_bytes,
            stride: Extent {
                base_offset: 0,
                element_bytes: width,
                dims: vec![crate::extent::Dim {
                    count: (scale_rows * scale_cols) as i64,
                    src_stride: i64::from(width),
                    dst_stride: i64::from(width),
                }],
            },
            dtype: held,
        })?;
        let factors: Vec<f32> = match held {
            DType::F32 => (factor_bytes.as_chunks::<4>().0.iter())
                .map(|le| f32::from_le_bytes(*le))
                .collect(),
            DType::Bf16 => (factor_bytes.as_chunks::<2>().0.iter())
                .map(|le| f32::from_bits(u32::from(u16::from_le_bytes(*le)) << 16))
                .collect(),
            _ => factor_bytes.iter().map(|&e| exp2_e8m0(e)).collect(),
        };
        if factors.len() != scale_rows * scale_cols {
            return Err(invalid(format!(
                "FP8 factors '{}' hold {} values, not [{scale_rows}, {scale_cols}]",
                scale.name,
                factors.len()
            )));
        }
        Ok(Fp8Blocks {
            factors,
            scale_cols,
            grid,
            first_row,
            first_col,
        })
    }

    fn buffer_dtype(&self, id: BufferId) -> Result<DType, Error> {
        match &self.plan.buffer(id)?.ty.encoding {
            Encoding::Raw(dtype) => Ok(*dtype),
            Encoding::Quant(_) => Err(invalid("host Cast does not accept quantized buffers")),
        }
    }

    fn buffer_shape(&self, id: BufferId) -> Result<&[i64], Error> {
        Ok(self.plan.buffer(id)?.ty.shape.as_slice())
    }

    fn source_dtype(&self, id: crate::types::TensorId) -> Result<DType, Error> {
        let source = self
            .index
            .source(self.plan, id)
            .ok_or_else(|| invalid(format!("source tensor {} is missing", id.0)))?;
        match source.encoding {
            Encoding::Raw(dtype) => Ok(dtype),
            Encoding::Quant(_) => Err(invalid("host Cast does not accept quantized sources")),
        }
    }

    fn buffer_bytes(&self, id: BufferId) -> Result<Cow<'_, [u8]>, Error> {
        self.buffer_range(id, 0, usize::MAX)
    }

    /// `len` bytes of buffer `id` from `at` on (`usize::MAX`: the rest).
    fn buffer_range(&self, id: BufferId, at: usize, len: usize) -> Result<Cow<'_, [u8]>, Error> {
        let (root, offset, len) = self.resolve(id, at, len)?;
        match root {
            Root::Arena => self.arena.read(offset, len),
            Root::Owned(root) => match self.buffers.get(&root) {
                Some(BufferLoc::Owned(bytes)) => bytes
                    .get(offset..offset + len)
                    .map(Cow::Borrowed)
                    .ok_or_else(|| invalid("owned buffer range is out of bounds")),
                _ => Err(invalid("resolved owned buffer is missing")),
            },
        }
    }

    fn write_buffer(&mut self, id: BufferId, offset: usize, bytes: &[u8]) -> Result<(), Error> {
        let (root, base, _) = self.resolve(id, offset, bytes.len())?;
        let end = base
            .checked_add(bytes.len())
            .ok_or_else(|| invalid("buffer write range overflow"))?;
        match root {
            Root::Arena => {
                debug_assert!(end <= ArenaBacking::len(self.arena));
                self.arena.write(base, bytes)?;
            }
            Root::Owned(root) => match self.buffers.get_mut(&root) {
                Some(BufferLoc::Owned(dest)) => dest
                    .get_mut(base..end)
                    .ok_or_else(|| invalid("owned buffer write is out of bounds"))?
                    .copy_from_slice(bytes),
                _ => return Err(invalid("resolved owned buffer is missing")),
            },
        }
        Ok(())
    }

    fn resolve(
        &self,
        id: BufferId,
        extra_offset: usize,
        requested_len: usize,
    ) -> Result<(Root, usize, usize), Error> {
        let loc = self
            .buffers
            .get(&id)
            .ok_or_else(|| invalid(format!("buffer {} is not allocated", id.0)))?;
        match loc {
            BufferLoc::Arena { offset, len } => {
                resolve_range(Root::Arena, *offset, *len, extra_offset, requested_len)
            }
            BufferLoc::Owned(bytes) => {
                resolve_range(Root::Owned(id), 0, bytes.len(), extra_offset, requested_len)
            }
            BufferLoc::View { input, offset, len } => {
                let requested = if requested_len == usize::MAX {
                    len.saturating_sub(extra_offset)
                } else {
                    requested_len
                };
                if extra_offset > *len || requested > len.saturating_sub(extra_offset) {
                    return Err(invalid("view range is out of bounds"));
                }
                self.resolve(*input, offset + extra_offset, requested)
            }
        }
    }
}

fn resolve_range(
    root: Root,
    base: usize,
    available: usize,
    extra_offset: usize,
    requested_len: usize,
) -> Result<(Root, usize, usize), Error> {
    if extra_offset > available {
        return Err(invalid("buffer offset is out of bounds"));
    }
    let len = if requested_len == usize::MAX {
        available - extra_offset
    } else {
        requested_len
    };
    if len > available - extra_offset {
        return Err(invalid("buffer range is out of bounds"));
    }
    Ok((root, base + extra_offset, len))
}

fn permute(bytes: &[u8], gather: &GatherSpec) -> Result<Vec<u8>, Error> {
    let block = checked_usize(gather.block_bytes)?;
    let rows = checked_usize(gather.rows)?;
    let src_row = checked_usize(gather.src_row_bytes)?;
    let dst_row = checked_usize(gather.dst_row_bytes())?;
    let total = rows
        .checked_mul(dst_row)
        .ok_or_else(|| invalid("gather output size overflow"))?;
    if rows.saturating_mul(src_row) > bytes.len() {
        return Err(invalid(format!(
            "gather reads {} bytes of a {}-byte source",
            rows.saturating_mul(src_row),
            bytes.len()
        )));
    }
    let mut out = vec![0u8; total];
    for (at, index) in gather.indices.iter().enumerate() {
        let index = usize::try_from(*index)
            .map_err(|_| invalid(format!("gather index {index} is negative")))?;
        let src = index
            .checked_mul(block)
            .ok_or_else(|| invalid("gather source offset overflow"))?;
        if src + block > src_row {
            return Err(invalid(format!(
                "gather index {index} reads past the end of a {src_row}-byte row"
            )));
        }
        let dst = at * block;
        for row in 0..rows {
            let from = row * src_row + src;
            let to = row * dst_row + dst;
            out[to..to + block].copy_from_slice(&bytes[from..from + block]);
        }
    }
    Ok(out)
}

/// `len` of the bytes `extent` gathers, from `at` on: `None` where they are
/// not whole steps of its outermost dimension.
fn run_of(extent: &Extent, at: usize, len: usize) -> Option<Extent> {
    let (at, len) = (i64::try_from(at).ok()?, i64::try_from(len).ok()?);
    if extent.is_dense() {
        return Some(Extent {
            base_offset: extent.base_offset.checked_add(at as u64)?,
            ..Extent::byte_run(len as u64)
        });
    }
    let (outer, inner) = extent.dims.split_first()?;
    let step = (inner.iter()).try_fold(i64::from(extent.element_bytes), |bytes, dim| {
        bytes.checked_mul(dim.count)
    })?;
    if step <= 0 || at % step != 0 || len % step != 0 {
        return None;
    }
    let mut run = extent.clone();
    run.dims[0].count = len / step;
    run.base_offset =
        (run.base_offset).checked_add_signed((at / step).checked_mul(outer.src_stride)?)?;
    Some(run)
}

fn gather_strided(raw: Vec<u8>, extent: &Extent) -> Result<Vec<u8>, Error> {
    let shape = extent
        .dims
        .iter()
        .map(|dim| checked_usize_i64(dim.count))
        .collect::<Result<Vec<_>, _>>()?;
    let elements = shape.iter().try_fold(1usize, |n, dim| {
        n.checked_mul(*dim)
            .ok_or_else(|| invalid("extent element count overflow"))
    })?;
    let elem = extent.element_bytes as usize;
    let total = elements.saturating_mul(elem);

    let mut run = elem;
    let mut outer = extent.dims.len();
    while outer > 0 {
        let dim = &extent.dims[outer - 1];
        if dim.src_stride != run as i64 {
            break;
        }
        match run.checked_mul(checked_usize_i64(dim.count)?) {
            Some(next) => run = next,
            None => return Err(invalid("extent run length overflow")),
        }
        outer -= 1;
    }
    if outer == 0 {
        if raw.len() < total {
            return Err(invalid("source extent is out of bounds"));
        }
        let mut raw = raw;
        raw.truncate(total);
        return Ok(raw);
    }

    let mut out = vec![0u8; total];
    let mut coord = vec![0usize; outer];
    let mut dst = 0usize;
    while dst < total {
        let src = extent_offset(&coord, &extent.dims[..outer], true)?;
        out.get_mut(dst..dst + run)
            .ok_or_else(|| invalid("compact extent range overflow"))?
            .copy_from_slice(
                raw.get(src..src + run)
                    .ok_or_else(|| invalid("source extent is out of bounds"))?,
            );
        dst += run;
        for axis in (0..outer).rev() {
            coord[axis] += 1;
            if coord[axis] < shape[axis] {
                break;
            }
            coord[axis] = 0;
        }
    }
    Ok(out)
}

fn require_same_byte_count(source: &Extent, dest: &Extent) -> Result<(), Error> {
    let bytes = |extent: &Extent| -> Option<i64> {
        extent
            .dims
            .iter()
            .try_fold(i64::from(extent.element_bytes), |acc, dim| {
                acc.checked_mul(dim.count)
            })
    };
    let (source_bytes, dest_bytes) = (bytes(source), bytes(dest));
    if source_bytes.is_none() || source_bytes != dest_bytes {
        return Err(invalid(format!(
            "source extent spans {source_bytes:?} bytes but the destination spans \
             {dest_bytes:?}"
        )));
    }
    Ok(())
}

fn require_cast_output_fits(produced: usize, dest: &Extent) -> Result<(), Error> {
    let wanted = dest
        .dims
        .iter()
        .try_fold(i64::from(dest.element_bytes), |acc, dim| {
            acc.checked_mul(dim.count)
        });
    if wanted != i64::try_from(produced).ok() {
        return Err(invalid(format!(
            "the cast produced {produced} bytes and the destination holds {wanted:?}"
        )));
    }
    Ok(())
}

fn extent_offset(index: &[usize], dims: &[crate::plan::Dim], source: bool) -> Result<usize, Error> {
    index
        .iter()
        .zip(dims)
        .try_fold(0usize, |offset, (index, dim)| {
            let stride = if source {
                checked_usize_i64(dim.src_stride)?
            } else {
                checked_usize_i64(dim.dst_stride)?
            };
            offset
                .checked_add(
                    index
                        .checked_mul(stride)
                        .ok_or_else(|| invalid("extent index overflow"))?,
                )
                .ok_or_else(|| invalid("extent offset overflow"))
        })
}

fn extent_bytes(extent: &Extent) -> Result<usize, Error> {
    let elements = extent.dims.iter().try_fold(1usize, |n, dim| {
        n.checked_mul(checked_usize_i64(dim.count)?)
            .ok_or_else(|| invalid("extent byte count overflow"))
    })?;
    elements
        .checked_mul(extent.element_bytes as usize)
        .ok_or_else(|| invalid("extent byte count overflow"))
}

pub(crate) fn physical_source_bytes(extent: &Extent) -> Result<u64, Error> {
    physical_bytes(extent, true)
}

fn physical_bytes(extent: &Extent, source: bool) -> Result<u64, Error> {
    let mut end = 0u64;
    for dim in &extent.dims {
        if dim.count == 0 {
            return Ok(0);
        }
        let count =
            u64::try_from(dim.count - 1).map_err(|_| invalid("negative extent dimension"))?;
        let stride = u64::try_from(if source {
            dim.src_stride
        } else {
            dim.dst_stride
        })
        .map_err(|_| invalid("negative extent stride"))?;
        end = end
            .checked_add(
                count
                    .checked_mul(stride)
                    .ok_or_else(|| invalid("extent range overflow"))?,
            )
            .ok_or_else(|| invalid("extent range overflow"))?;
    }
    end.checked_add(u64::from(extent.element_bytes))
        .ok_or_else(|| invalid("extent range overflow"))
}

fn checked_usize(value: u64) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| invalid("value does not fit usize"))
}

fn checked_usize_i64(value: i64) -> Result<usize, Error> {
    usize::try_from(value).map_err(|_| invalid("negative or oversized extent value"))
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Contract(message.into())
}

/// `values` (row-major, of `spec.shape`) summed over `spec.axes`, in f32.
fn summed(values: &[f64], spec: &crate::plan::SumSpec) -> Result<Vec<f64>, Error> {
    let shape: Vec<usize> = spec
        .shape
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| invalid("a Sum's shape has a negative extent")))
        .collect::<Result<_, _>>()?;
    if shape.iter().product::<usize>() != values.len() {
        return Err(invalid(format!(
            "a Sum over {:?} reads {} elements",
            spec.shape,
            values.len()
        )));
    }
    let mut out_shape = shape.clone();
    for &axis in &spec.axes {
        *out_shape
            .get_mut(axis as usize)
            .ok_or_else(|| invalid(format!("a Sum over axis {axis} of {:?}", spec.shape)))? = 1;
    }
    let mut sums = vec![0f32; out_shape.iter().product()];
    let mut index = vec![0usize; shape.len()];
    for &value in values {
        let mut at = 0;
        for (d, &i) in index.iter().enumerate() {
            at = at * out_shape[d] + if out_shape[d] == 1 { 0 } else { i };
        }
        sums[at] += value as f32;
        for d in (0..shape.len()).rev() {
            index[d] += 1;
            if index[d] < shape[d] {
                break;
            }
            index[d] = 0;
        }
    }
    Ok(sums.into_iter().map(f64::from).collect())
}
