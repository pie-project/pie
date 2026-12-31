//! Orthogonal weight layout: `TensorRecipe` resolves `(tensor, Split, Layout)`
//! against a `.zt` mmap into either zero-copy strided mmap slices (`0` extra
//! bytes) or a deterministic on-arrival transform cached in
//! `<cache_dir>/blobs/<xxh3>` ([`crate::blobs::BlobStore`]).

use std::borrow::Cow;

use crate::blobs::{BlobKey, BlobStore};
use crate::error::Error;
use crate::types::{TILED_BAND, TILED_STEP};

/// Physical memory layout requested by a kernel or stored in a `.zt` artifact
/// (mirrors `poem_ir::LayoutReq` without creating a circular crate dependency).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Natural contiguous row-major `[N, K]`.
    Natural,
    /// Column-major / transposed `[K, N]` (e.g., XLA TPU GEMM weights).
    ColMajor,
    /// Matrix-core tiled U4g64 layout (`TILED_BAND = 16`, `TILED_STEP = 64`).
    U4g64Tiled,
}

impl Layout {
    const fn tag(self) -> u8 {
        match self {
            Layout::Natural => 0,
            Layout::ColMajor => 1,
            Layout::U4g64Tiled => 2,
        }
    }
}

/// Tensor-parallel or slice cut requested from a logical 2-D `[rows, cols]` weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Split {
    /// Whole unsharded tensor.
    Whole,
    /// Evenly split along rows (`axis 0`) across `world` TP ranks.
    Rows { rank: u32, world: u32 },
    /// Evenly split along columns (`axis 1`) across `world` TP ranks.
    Cols { rank: u32, world: u32 },
    /// Explicit row slice `[start .. start + count]`.
    RowRange { start: u64, count: u64 },
    /// Explicit column slice `[start .. start + count]`.
    ColRange { start: u64, count: u64 },
}

impl Split {
    /// Resolves this split into `(row_start, row_count, col_start, col_count)`.
    pub fn resolve(self, rows: u64, cols: u64) -> Result<(u64, u64, u64, u64), Error> {
        match self {
            Split::Whole => Ok((0, rows, 0, cols)),
            Split::Rows { rank, world } => {
                if world == 0 || rank >= world {
                    return Err(Error::Contract(format!(
                        "invalid row split rank={rank} world={world}"
                    )));
                }
                let world_u64 = u64::from(world);
                if !rows.is_multiple_of(world_u64) {
                    return Err(Error::Contract(format!(
                        "row count {rows} is not divisible by tp={world}"
                    )));
                }
                let count = rows / world_u64;
                Ok((u64::from(rank) * count, count, 0, cols))
            }
            Split::Cols { rank, world } => {
                if world == 0 || rank >= world {
                    return Err(Error::Contract(format!(
                        "invalid col split rank={rank} world={world}"
                    )));
                }
                let world_u64 = u64::from(world);
                if !cols.is_multiple_of(world_u64) {
                    return Err(Error::Contract(format!(
                        "col count {cols} is not divisible by tp={world}"
                    )));
                }
                let count = cols / world_u64;
                Ok((0, rows, u64::from(rank) * count, count))
            }
            Split::RowRange { start, count } => {
                if start.saturating_add(count) > rows {
                    return Err(Error::Contract(format!(
                        "row range {start}..{} exceeds rows={rows}",
                        start.saturating_add(count)
                    )));
                }
                Ok((start, count, 0, cols))
            }
            Split::ColRange { start, count } => {
                if start.saturating_add(count) > cols {
                    return Err(Error::Contract(format!(
                        "col range {start}..{} exceeds cols={cols}",
                        start.saturating_add(count)
                    )));
                }
                Ok((0, rows, start, count))
            }
        }
    }
}

/// On-disk descriptor for a tensor plane inside a `.zt` mmap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceTensorDesc {
    /// Logical tensor name.
    pub name: String,
    /// Logical `[rows, cols]` dimensions stored on disk.
    pub shape: [u64; 2],
    /// Bits per logical element (e.g. `4` for `U4g64`/`U4g64tiled`, `8` for `E4m3`, `16` for `Bf16`).
    pub elem_bits: u32,
    /// Physical layout currently stored in the `.zt` blob.
    pub stored_layout: Layout,
    /// Byte offset inside the backing `.zt` mmap.
    pub file_offset: u64,
    /// Exact byte length of this tensor plane inside the `.zt` mmap.
    pub byte_len: u64,
    /// Content digest of the source artifact / tensor (used to key `<cache_dir>/blobs/<xxh3>`).
    pub source_digest: u128,
}

impl SourceTensorDesc {
    /// Expected byte length for a tensor with these dimensions, bit width, and layout.
    #[must_use]
    pub fn expected_bytes(&self) -> u64 {
        let [rows, cols] = self.shape;
        match self.stored_layout {
            Layout::U4g64Tiled => {
                let padded_rows = rows.div_ceil(u64::from(TILED_BAND)) * u64::from(TILED_BAND);
                padded_rows.saturating_mul(cols) / 2
            }
            Layout::Natural | Layout::ColMajor => {
                rows.saturating_mul(cols)
                    .saturating_mul(u64::from(self.elem_bits))
                    / 8
            }
        }
    }
}

/// One contiguous byte slice inside a `.zt` mmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceSpan {
    pub offset: u64,
    pub len: u64,
}

/// Deterministic layout transform run on arrival when zero-copy slicing cannot
/// satisfy `(Split, Layout)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformKind {
    /// Slice columns of a row-major tensor (or sub-byte unaligned columns).
    SliceNatural {
        rows: u64,
        cols: u64,
        row_start: u64,
        row_count: u64,
        col_start: u64,
        col_count: u64,
        elem_bits: u32,
    },
    /// Transpose a row-major `[row_count, col_count]` slice into column-major `[col_count, row_count]`.
    TransposeToColMajor {
        rows: u64,
        cols: u64,
        row_start: u64,
        row_count: u64,
        col_start: u64,
        col_count: u64,
        elem_bytes: usize,
    },
    /// Pack a row-major `U4g64` slice into `U4g64Tiled` (`TILED_BAND=16, TILED_STEP=64`).
    PackU4g64Tiled {
        rows: u64,
        cols: u64,
        row_start: u64,
        row_count: u64,
        col_start: u64,
        col_count: u64,
    },
    /// Untile a `U4g64Tiled` source into a row-major `Natural` `U4g64` slice.
    UntileU4g64ToNatural {
        rows: u64,
        cols: u64,
        row_start: u64,
        row_count: u64,
        col_start: u64,
        col_count: u64,
    },
    /// Untile an unaligned TP cut of `U4g64Tiled` and re-pack into valid `TILED_BAND`-aligned `U4g64Tiled`.
    RetileU4g64Unaligned {
        rows: u64,
        cols: u64,
        row_start: u64,
        row_count: u64,
        col_start: u64,
        col_count: u64,
    },
}

/// Compiled `TensorRecipe` plan: either zero-copy strided mmap slices or a
/// cached on-arrival layout transform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecipePlan {
    /// Zero-copy fast path: directly references strided byte slices inside the
    /// `.zt` mmap with `0` extra bytes allocated or cached.
    ZeroCopy {
        slices: Vec<SliceSpan>,
        total_bytes: u64,
        out_shape: [u64; 2],
        out_layout: Layout,
    },
    /// On-arrival transform path, cached in `<cache_dir>/blobs/<xxh3>`.
    Transform {
        kind: TransformKind,
        source_span: SliceSpan,
        out_shape: [u64; 2],
        out_layout: Layout,
        cache_key: BlobKey,
    },
}

impl RecipePlan {
    /// Whether this recipe executes zero-copy directly out of the `.zt` mmap.
    #[must_use]
    pub const fn is_zero_copy(&self) -> bool {
        matches!(self, RecipePlan::ZeroCopy { .. })
    }

    /// Extra transform bytes required (`0` for zero-copy recipes).
    #[must_use]
    pub fn extra_bytes(&self) -> u64 {
        match self {
            RecipePlan::ZeroCopy { .. } => 0,
            RecipePlan::Transform {
                out_shape,
                out_layout,
                kind,
                ..
            } => {
                let elem_bits: u64 = match kind {
                    TransformKind::SliceNatural { elem_bits, .. } => u64::from(*elem_bits),
                    TransformKind::TransposeToColMajor { elem_bytes, .. } => {
                        (*elem_bytes as u64) * 8
                    }
                    TransformKind::PackU4g64Tiled { .. }
                    | TransformKind::UntileU4g64ToNatural { .. }
                    | TransformKind::RetileU4g64Unaligned { .. } => 4,
                };
                match out_layout {
                    Layout::U4g64Tiled => {
                        let padded =
                            out_shape[0].div_ceil(u64::from(TILED_BAND)) * u64::from(TILED_BAND);
                        padded * out_shape[1] / 2
                    }
                    Layout::Natural | Layout::ColMajor => {
                        out_shape[0] * out_shape[1] * elem_bits / 8
                    }
                }
            }
        }
    }
}

/// Materialized weight view returned by [`TensorRecipe::materialize`].
#[derive(Debug)]
pub enum Materialized<'a> {
    /// Zero-copy borrowed slices directly inside the `.zt` mmap (`extra_bytes == 0`).
    ZeroCopy {
        slices: Vec<&'a [u8]>,
        total_bytes: usize,
    },
    /// Transformed bytes (either freshly computed or loaded from `<cache_dir>/blobs/<xxh3>`).
    Transformed {
        bytes: Vec<u8>,
        cache_hit: bool,
        cache_key: BlobKey,
    },
}

impl<'a> Materialized<'a> {
    /// Extra host/cache bytes allocated (`0` for zero-copy).
    #[must_use]
    pub fn extra_bytes(&self) -> usize {
        match self {
            Materialized::ZeroCopy { .. } => 0,
            Materialized::Transformed { bytes, .. } => bytes.len(),
        }
    }

    /// Whether the bytes were served from `<cache_dir>/blobs/<xxh3>`.
    #[must_use]
    pub const fn cache_hit(&self) -> bool {
        match self {
            Materialized::ZeroCopy { .. } => false,
            Materialized::Transformed { cache_hit, .. } => *cache_hit,
        }
    }

    /// Whether this view is zero-copy over the `.zt` mmap.
    #[must_use]
    pub const fn is_zero_copy(&self) -> bool {
        matches!(self, Materialized::ZeroCopy { .. })
    }

    /// Total logical payload length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Materialized::ZeroCopy { total_bytes, .. } => *total_bytes,
            Materialized::Transformed { bytes, .. } => bytes.len(),
        }
    }

    /// Whether this view is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Copies the materialized bytes (whether 1 slice, strided slices, or
    /// transformed buffer) into a single contiguous destination buffer (e.g.
    /// staged H2D DMA buffer).
    pub fn copy_into(&self, dst: &mut [u8]) -> Result<(), Error> {
        if dst.len() != self.len() {
            return Err(Error::Contract(format!(
                "destination buffer is {} bytes, recipe yields {} bytes",
                dst.len(),
                self.len()
            )));
        }
        match self {
            Materialized::ZeroCopy { slices, .. } => {
                let mut at = 0usize;
                for slice in slices {
                    dst[at..at + slice.len()].copy_from_slice(slice);
                    at += slice.len();
                }
            }
            Materialized::Transformed { bytes, .. } => {
                dst.copy_from_slice(bytes);
            }
        }
        Ok(())
    }

    /// Returns a contiguous slice view (borrowing zero-copy when backed by a
    /// single mmap slice or transformed buffer; gathering only for multi-slice
    /// strided views).
    #[must_use]
    pub fn as_contiguous(&self) -> Cow<'a, [u8]> {
        match self {
            Materialized::ZeroCopy { slices, .. } if slices.len() == 1 => Cow::Borrowed(slices[0]),
            Materialized::ZeroCopy {
                slices,
                total_bytes,
            } => {
                let mut out = Vec::with_capacity(*total_bytes);
                for s in slices {
                    out.extend_from_slice(s);
                }
                Cow::Owned(out)
            }
            Materialized::Transformed { bytes, .. } => Cow::Owned(bytes.clone()),
        }
    }
}

/// Planner and executor for orthogonal weight loading (Poem 3.0 Axiom 2.2).
pub struct TensorRecipe;

impl TensorRecipe {
    /// Plans how to materialize `(desc, split, req)` from a `.zt` mmap.
    pub fn plan(desc: &SourceTensorDesc, split: Split, req: Layout) -> Result<RecipePlan, Error> {
        let [rows, cols] = desc.shape;
        let (r0, rn, c0, cn) = split.resolve(rows, cols)?;
        let source_span = SliceSpan {
            offset: desc.file_offset,
            len: desc.byte_len,
        };
        let key = blob_key(desc, (r0, rn, c0, cn), req);

        match (desc.stored_layout, req) {
            // 1. Natural -> Natural: zero-copy contiguous (rows) or strided (byte-aligned cols).
            (Layout::Natural, Layout::Natural) => {
                let bits = u64::from(desc.elem_bits);
                if (cols * bits).is_multiple_of(8)
                    && (c0 * bits).is_multiple_of(8)
                    && (cn * bits).is_multiple_of(8)
                {
                    let row_bytes = cols * bits / 8;
                    let col_off = c0 * bits / 8;
                    let col_bytes = cn * bits / 8;
                    if c0 == 0 && cn == cols {
                        let span = SliceSpan {
                            offset: desc.file_offset + r0 * row_bytes,
                            len: rn * row_bytes,
                        };
                        return Ok(RecipePlan::ZeroCopy {
                            slices: vec![span],
                            total_bytes: span.len,
                            out_shape: [rn, cn],
                            out_layout: Layout::Natural,
                        });
                    }
                    let mut slices = Vec::with_capacity(rn as usize);
                    for r in r0..r0 + rn {
                        slices.push(SliceSpan {
                            offset: desc.file_offset + r * row_bytes + col_off,
                            len: col_bytes,
                        });
                    }
                    return Ok(RecipePlan::ZeroCopy {
                        slices,
                        total_bytes: rn * col_bytes,
                        out_shape: [rn, cn],
                        out_layout: Layout::Natural,
                    });
                }
                Ok(RecipePlan::Transform {
                    kind: TransformKind::SliceNatural {
                        rows,
                        cols,
                        row_start: r0,
                        row_count: rn,
                        col_start: c0,
                        col_count: cn,
                        elem_bits: desc.elem_bits,
                    },
                    source_span,
                    out_shape: [rn, cn],
                    out_layout: Layout::Natural,
                    cache_key: key,
                })
            }

            // 2. U4g64Tiled -> U4g64Tiled:
            //    - Whole or TILED_BAND-aligned row cut -> 1 contiguous zero-copy slice!
            //    - TILED_STEP-aligned col cut -> strided zero-copy slices (one per band)!
            //    - Unaligned TP cut -> untile + slice + re-pack via BlobStore!
            (Layout::U4g64Tiled, Layout::U4g64Tiled) => {
                if desc.elem_bits != 4 {
                    return Err(Error::Contract(format!(
                        "{}: U4g64Tiled requires elem_bits=4, got {}",
                        desc.name, desc.elem_bits
                    )));
                }
                let band = u64::from(TILED_BAND);
                let step = u64::from(TILED_STEP);
                if !cols.is_multiple_of(step) {
                    return Err(Error::Contract(format!(
                        "{}: U4g64Tiled source cols={cols} is not a multiple of TILED_STEP={step}",
                        desc.name
                    )));
                }
                let quads_per_band = cols / step;
                let quad_bytes: u64 = 512; // 32 lanes * 4 words * 4 bytes
                let band_bytes = quads_per_band * quad_bytes;
                let row_aligned =
                    r0.is_multiple_of(band) && (rn.is_multiple_of(band) || r0 + rn == rows);
                let col_aligned = c0.is_multiple_of(step) && cn.is_multiple_of(step);

                if row_aligned && col_aligned {
                    let b_start = r0 / band;
                    let b_count = rn.div_ceil(band);
                    if c0 == 0 && cn == cols {
                        let span = SliceSpan {
                            offset: desc.file_offset + b_start * band_bytes,
                            len: b_count * band_bytes,
                        };
                        return Ok(RecipePlan::ZeroCopy {
                            slices: vec![span],
                            total_bytes: span.len,
                            out_shape: [rn, cn],
                            out_layout: Layout::U4g64Tiled,
                        });
                    }
                    let q_start = c0 / step;
                    let q_count = cn / step;
                    let q_bytes = q_count * quad_bytes;
                    let mut slices = Vec::with_capacity(b_count as usize);
                    for b in b_start..b_start + b_count {
                        slices.push(SliceSpan {
                            offset: desc.file_offset + b * band_bytes + q_start * quad_bytes,
                            len: q_bytes,
                        });
                    }
                    return Ok(RecipePlan::ZeroCopy {
                        slices,
                        total_bytes: b_count * q_bytes,
                        out_shape: [rn, cn],
                        out_layout: Layout::U4g64Tiled,
                    });
                }

                // Unaligned TP cut of a tiled checkpoint: transform + cache.
                Ok(RecipePlan::Transform {
                    kind: TransformKind::RetileU4g64Unaligned {
                        rows,
                        cols,
                        row_start: r0,
                        row_count: rn,
                        col_start: c0,
                        col_count: cn,
                    },
                    source_span,
                    out_shape: [rn, cn],
                    out_layout: Layout::U4g64Tiled,
                    cache_key: key,
                })
            }

            // 3. Natural -> ColMajor: transpose [rn, cn] -> [cn, rn], cached in BlobStore.
            (Layout::Natural, Layout::ColMajor) => {
                if !desc.elem_bits.is_multiple_of(8) || desc.elem_bits == 0 {
                    return Err(Error::Contract(format!(
                        "{}: ColMajor transpose requires byte-sized elements, got {} bits",
                        desc.name, desc.elem_bits
                    )));
                }
                Ok(RecipePlan::Transform {
                    kind: TransformKind::TransposeToColMajor {
                        rows,
                        cols,
                        row_start: r0,
                        row_count: rn,
                        col_start: c0,
                        col_count: cn,
                        elem_bytes: (desc.elem_bits / 8) as usize,
                    },
                    source_span,
                    out_shape: [cn, rn],
                    out_layout: Layout::ColMajor,
                    cache_key: key,
                })
            }

            // 4. ColMajor -> ColMajor: zero-copy when whole or col-split.
            (Layout::ColMajor, Layout::ColMajor) => {
                if !desc.elem_bits.is_multiple_of(8) || desc.elem_bits == 0 {
                    return Err(Error::Contract(format!(
                        "{}: ColMajor requires byte-sized elements, got {} bits",
                        desc.name, desc.elem_bits
                    )));
                }
                let elem_bytes = u64::from(desc.elem_bits / 8);
                let col_stride = rows * elem_bytes;
                if r0 == 0 && rn == rows {
                    let span = SliceSpan {
                        offset: desc.file_offset + c0 * col_stride,
                        len: cn * col_stride,
                    };
                    return Ok(RecipePlan::ZeroCopy {
                        slices: vec![span],
                        total_bytes: span.len,
                        out_shape: [cn, rn],
                        out_layout: Layout::ColMajor,
                    });
                }
                let mut slices = Vec::with_capacity(cn as usize);
                for c in c0..c0 + cn {
                    slices.push(SliceSpan {
                        offset: desc.file_offset + c * col_stride + r0 * elem_bytes,
                        len: rn * elem_bytes,
                    });
                }
                Ok(RecipePlan::ZeroCopy {
                    slices,
                    total_bytes: cn * rn * elem_bytes,
                    out_shape: [cn, rn],
                    out_layout: Layout::ColMajor,
                })
            }

            // 5. Natural -> U4g64Tiled: on-arrival pack + cache.
            (Layout::Natural, Layout::U4g64Tiled) => {
                if desc.elem_bits != 4 {
                    return Err(Error::Contract(format!(
                        "{}: U4g64Tiled requires elem_bits=4, got {}",
                        desc.name, desc.elem_bits
                    )));
                }
                Ok(RecipePlan::Transform {
                    kind: TransformKind::PackU4g64Tiled {
                        rows,
                        cols,
                        row_start: r0,
                        row_count: rn,
                        col_start: c0,
                        col_count: cn,
                    },
                    source_span,
                    out_shape: [rn, cn],
                    out_layout: Layout::U4g64Tiled,
                    cache_key: key,
                })
            }

            // 6. U4g64Tiled -> Natural: on-arrival untile + cache (e.g., XLA/CPU/Metal).
            (Layout::U4g64Tiled, Layout::Natural) => {
                if desc.elem_bits != 4 {
                    return Err(Error::Contract(format!(
                        "{}: U4g64Tiled requires elem_bits=4, got {}",
                        desc.name, desc.elem_bits
                    )));
                }
                Ok(RecipePlan::Transform {
                    kind: TransformKind::UntileU4g64ToNatural {
                        rows,
                        cols,
                        row_start: r0,
                        row_count: rn,
                        col_start: c0,
                        col_count: cn,
                    },
                    source_span,
                    out_shape: [rn, cn],
                    out_layout: Layout::Natural,
                    cache_key: key,
                })
            }

            (from, to) => Err(Error::Unsupported(format!(
                "{}: unsupported layout transition {from:?} -> {to:?}",
                desc.name
            ))),
        }
    }

    /// Materializes `plan` against `mmap` (the `.zt` backing bytes) and an
    /// optional [`BlobStore`] (`<cache_dir>/blobs/<xxh3>`).
    pub fn materialize<'a>(
        plan: &RecipePlan,
        mmap: &'a [u8],
        blobs: Option<&BlobStore>,
    ) -> Result<Materialized<'a>, Error> {
        match plan {
            RecipePlan::ZeroCopy {
                slices,
                total_bytes,
                ..
            } => {
                let mut out = Vec::with_capacity(slices.len());
                for span in slices {
                    let start = usize::try_from(span.offset).map_err(|_| {
                        Error::Contract(format!("slice offset {} overflows usize", span.offset))
                    })?;
                    let len = usize::try_from(span.len).map_err(|_| {
                        Error::Contract(format!("slice len {} overflows usize", span.len))
                    })?;
                    let end = start.checked_add(len).ok_or_else(|| {
                        Error::Contract("slice range overflows usize".to_string())
                    })?;
                    let bytes = mmap.get(start..end).ok_or_else(|| {
                        Error::Contract(format!(
                            "zero-copy slice {start}..{end} out of bounds for {}-byte mmap",
                            mmap.len()
                        ))
                    })?;
                    out.push(bytes);
                }
                Ok(Materialized::ZeroCopy {
                    slices: out,
                    total_bytes: usize::try_from(*total_bytes).unwrap_or(usize::MAX),
                })
            }
            RecipePlan::Transform {
                kind,
                source_span,
                cache_key,
                ..
            } => {
                let build = || -> Result<Vec<u8>, Error> {
                    let start = usize::try_from(source_span.offset).map_err(|_| {
                        Error::Contract("source offset overflows usize".to_string())
                    })?;
                    let len = usize::try_from(source_span.len)
                        .map_err(|_| Error::Contract("source len overflows usize".to_string()))?;
                    let src = mmap.get(start..start + len).ok_or_else(|| {
                        Error::Contract(format!(
                            "source span {start}..{} out of bounds for {}-byte mmap",
                            start + len,
                            mmap.len()
                        ))
                    })?;
                    run_transform(*kind, src)
                };
                match blobs {
                    Some(store) => {
                        let (bytes, cache_hit) = store.get_or_build(*cache_key, build)?;
                        Ok(Materialized::Transformed {
                            bytes,
                            cache_hit,
                            cache_key: *cache_key,
                        })
                    }
                    None => Ok(Materialized::Transformed {
                        bytes: build()?,
                        cache_hit: false,
                        cache_key: *cache_key,
                    }),
                }
            }
        }
    }
}

fn blob_key(desc: &SourceTensorDesc, cut: (u64, u64, u64, u64), req: Layout) -> BlobKey {
    let mut buf = Vec::with_capacity(desc.name.len() + 80);
    buf.extend_from_slice(b"pie.recipe.v1\0");
    buf.extend_from_slice(&desc.source_digest.to_le_bytes());
    buf.extend_from_slice(desc.name.as_bytes());
    buf.push(0);
    buf.extend_from_slice(&desc.shape[0].to_le_bytes());
    buf.extend_from_slice(&desc.shape[1].to_le_bytes());
    buf.extend_from_slice(&desc.elem_bits.to_le_bytes());
    buf.push(desc.stored_layout.tag());
    buf.push(req.tag());
    buf.extend_from_slice(&cut.0.to_le_bytes());
    buf.extend_from_slice(&cut.1.to_le_bytes());
    buf.extend_from_slice(&cut.2.to_le_bytes());
    buf.extend_from_slice(&cut.3.to_le_bytes());
    BlobKey::of(&buf)
}

fn run_transform(kind: TransformKind, src: &[u8]) -> Result<Vec<u8>, Error> {
    match kind {
        TransformKind::SliceNatural {
            cols,
            row_start,
            row_count,
            col_start,
            col_count,
            elem_bits,
            ..
        } => slice_natural(
            src,
            cols as usize,
            row_start as usize,
            row_count as usize,
            col_start as usize,
            col_count as usize,
            elem_bits as usize,
        ),
        TransformKind::TransposeToColMajor {
            cols,
            row_start,
            row_count,
            col_start,
            col_count,
            elem_bytes,
            ..
        } => {
            if row_start == 0 && col_start == 0 && col_count == cols {
                let len = (row_count as usize) * (cols as usize) * elem_bytes;
                if src.len() < len {
                    return Err(Error::Contract(format!(
                        "transpose source is {} bytes, need {len}",
                        src.len()
                    )));
                }
                Ok(transpose_elems(
                    &src[..len],
                    row_count as usize,
                    cols as usize,
                    elem_bytes,
                ))
            } else {
                let sliced = slice_natural(
                    src,
                    cols as usize,
                    row_start as usize,
                    row_count as usize,
                    col_start as usize,
                    col_count as usize,
                    elem_bytes * 8,
                )?;
                Ok(transpose_elems(
                    &sliced,
                    row_count as usize,
                    col_count as usize,
                    elem_bytes,
                ))
            }
        }
        TransformKind::PackU4g64Tiled {
            cols,
            row_start,
            row_count,
            col_start,
            col_count,
            ..
        } => {
            let sliced = if row_start == 0 && col_start == 0 && col_count == cols {
                Cow::Borrowed(src)
            } else {
                Cow::Owned(slice_natural(
                    src,
                    cols as usize,
                    row_start as usize,
                    row_count as usize,
                    col_start as usize,
                    col_count as usize,
                    4,
                )?)
            };
            pack_u4g64_tiled(&sliced, row_count as usize, col_count as usize)
        }
        TransformKind::UntileU4g64ToNatural {
            rows,
            cols,
            row_start,
            row_count,
            col_start,
            col_count,
        } => {
            let natural = untile_u4g64(src, rows as usize, cols as usize)?;
            if row_start == 0 && row_count == rows && col_start == 0 && col_count == cols {
                Ok(natural)
            } else {
                slice_natural(
                    &natural,
                    cols as usize,
                    row_start as usize,
                    row_count as usize,
                    col_start as usize,
                    col_count as usize,
                    4,
                )
            }
        }
        TransformKind::RetileU4g64Unaligned {
            rows,
            cols,
            row_start,
            row_count,
            col_start,
            col_count,
        } => {
            let natural = untile_u4g64(src, rows as usize, cols as usize)?;
            let sliced = slice_natural(
                &natural,
                cols as usize,
                row_start as usize,
                row_count as usize,
                col_start as usize,
                col_count as usize,
                4,
            )?;
            pack_u4g64_tiled(&sliced, row_count as usize, col_count as usize)
        }
    }
}

fn slice_natural(
    src: &[u8],
    src_cols: usize,
    row_start: usize,
    row_count: usize,
    col_start: usize,
    col_count: usize,
    elem_bits: usize,
) -> Result<Vec<u8>, Error> {
    if elem_bits == 4 {
        if !src_cols.is_multiple_of(2) || !col_count.is_multiple_of(2) {
            return Err(Error::Contract(format!(
                "4-bit slice requires even cols (src_cols={src_cols}, col_count={col_count})"
            )));
        }
        let src_row_bytes = src_cols / 2;
        let dst_row_bytes = col_count / 2;
        let mut out = vec![0u8; row_count * dst_row_bytes];
        if col_start.is_multiple_of(2) {
            let c_byte = col_start / 2;
            for r in 0..row_count {
                let s0 = (row_start + r) * src_row_bytes + c_byte;
                let d0 = r * dst_row_bytes;
                out[d0..d0 + dst_row_bytes].copy_from_slice(&src[s0..s0 + dst_row_bytes]);
            }
        } else {
            // Odd nibble boundary: shift nibbles.
            for r in 0..row_count {
                let src_row =
                    &src[(row_start + r) * src_row_bytes..(row_start + r + 1) * src_row_bytes];
                let dst_row = &mut out[r * dst_row_bytes..(r + 1) * dst_row_bytes];
                for c in 0..col_count {
                    let sc = col_start + c;
                    let sb = src_row[sc / 2];
                    let nib = if sc.is_multiple_of(2) {
                        sb & 0xF
                    } else {
                        sb >> 4
                    };
                    if c.is_multiple_of(2) {
                        dst_row[c / 2] |= nib;
                    } else {
                        dst_row[c / 2] |= nib << 4;
                    }
                }
            }
        }
        return Ok(out);
    }
    if !elem_bits.is_multiple_of(8) || elem_bits == 0 {
        return Err(Error::Contract(format!(
            "unsupported element bit width {elem_bits} in slice_natural"
        )));
    }
    let e = elem_bits / 8;
    let src_row_bytes = src_cols * e;
    let dst_row_bytes = col_count * e;
    let mut out = vec![0u8; row_count * dst_row_bytes];
    for r in 0..row_count {
        let s0 = (row_start + r) * src_row_bytes + col_start * e;
        let d0 = r * dst_row_bytes;
        out[d0..d0 + dst_row_bytes].copy_from_slice(&src[s0..s0 + dst_row_bytes]);
    }
    Ok(out)
}

/// Canonical blocked multi-threaded `[rows, cols]` -> `[cols, rows]` transpose
/// for `elem_bytes`-wide elements (bitwise identical to `RepackLayout::Transposed`
/// and XLA TPU `ColMajor` weight landing).
#[must_use]
#[allow(
    clippy::disallowed_methods,
    reason = "available_parallelism is Err on wasm32, so one thread: the serial branch returns before the scope"
)]
pub fn transpose_elems(bytes: &[u8], rows: usize, cols: usize, elem_bytes: usize) -> Vec<u8> {
    if rows == 0 || cols == 0 || elem_bytes == 0 {
        return Vec::new();
    }
    const B: usize = 64;
    let mut dst = vec![0u8; rows * cols * elem_bytes];
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(16);
    if rows * cols < 4096 || threads <= 1 {
        for r in 0..rows {
            for c in 0..cols {
                let from = (r * cols + c) * elem_bytes;
                let to = (c * rows + r) * elem_bytes;
                dst[to..to + elem_bytes].copy_from_slice(&bytes[from..from + elem_bytes]);
            }
        }
        return dst;
    }
    let per = cols.div_ceil(threads).div_ceil(B) * B;
    std::thread::scope(|scope| {
        for (t, out) in dst
            .chunks_mut((elem_bytes * per * rows).max(elem_bytes))
            .enumerate()
        {
            scope.spawn(move || {
                let c0 = t * per;
                let c1 = (c0 + per).min(cols);
                for rb in (0..rows).step_by(B) {
                    for cb in (c0..c1).step_by(B) {
                        for c in cb..(cb + B).min(c1) {
                            let o = &mut out
                                [elem_bytes * (c - c0) * rows..elem_bytes * (c - c0 + 1) * rows];
                            for r in rb..(rb + B).min(rows) {
                                let at = elem_bytes * (r * cols + c);
                                o[elem_bytes * r..elem_bytes * r + elem_bytes]
                                    .copy_from_slice(&bytes[at..at + elem_bytes]);
                            }
                        }
                    }
                }
            });
        }
    });
    dst
}

/// The bytes of a repack one thread is worth starting for.
const BAND_SHARE: usize = 256 << 10;

/// The threads a repack of `bytes` lands on: the host's cores (a container's
/// quota, where it states one) but two, left to what reads and uploads beside
/// it, and no more than there are [`BAND_SHARE`]s.
fn repack_workers(bytes: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .saturating_sub(2)
        .min(bytes / BAND_SHARE)
        .max(1)
}

/// Lays `out`, bands of `band_bytes` each, by `lay(band, its bytes)`: each band
/// is laid from the source alone, so `workers` threads take a run of them each
/// and `out` is what one would lay.
#[allow(
    clippy::disallowed_methods,
    reason = "available_parallelism is Err on wasm32, so one worker: the serial branch returns before the scope"
)]
fn lay_bands(
    out: &mut [u8],
    band_bytes: usize,
    workers: usize,
    lay: impl Fn(usize, &mut [u8]) + Sync,
) {
    if out.is_empty() || band_bytes == 0 {
        return;
    }
    let bands = out.len().div_ceil(band_bytes);
    if workers <= 1 || bands <= 1 {
        for (band, slot) in out.chunks_mut(band_bytes).enumerate() {
            lay(band, slot);
        }
        return;
    }
    let per = bands.div_ceil(workers);
    let lay = &lay;
    std::thread::scope(|scope| {
        for (run, slots) in out.chunks_mut(per * band_bytes).enumerate() {
            scope.spawn(move || {
                for (at, slot) in slots.chunks_mut(band_bytes).enumerate() {
                    lay(run * per + at, slot);
                }
            });
        }
    });
}

/// Packs an affine u4 weight's two-byte factors (scales or biases), row-major
/// `[rows, groups]`, as [`pack_u4g64_tiled`]'s kernel reads them beside its
/// codes, into `target_rows` rows (whole bands): a band's groups in turn, each
/// the factor of the band's every row. Bitwise-identical to
/// `RepackLayout::TiledAffineFactor`.
pub fn pack_tiled_factor(
    bytes: &[u8],
    rows: usize,
    groups: usize,
    target_rows: usize,
) -> Result<Vec<u8>, Error> {
    let mut out = vec![0u8; target_rows * groups * FACTOR];
    let workers = repack_workers(out.len());
    pack_tiled_factor_into(&mut out, bytes, rows, groups, workers)?;
    Ok(out)
}

/// The bytes of one factor.
const FACTOR: usize = 2;

fn pack_tiled_factor_into(
    out: &mut [u8],
    bytes: &[u8],
    rows: usize,
    groups: usize,
    workers: usize,
) -> Result<(), Error> {
    if bytes.len() < rows * groups * FACTOR {
        return Err(Error::Contract(format!(
            "TiledAffineFactor Repack reads {rows} rows of {groups} two-byte factors from a \
             {}-byte operand",
            bytes.len()
        )));
    }
    let band = TILED_BAND as usize;
    lay_bands(out, band * groups * FACTOR, workers, |b, out| {
        for (at, slot) in out.as_chunks_mut::<FACTOR>().0.iter_mut().enumerate() {
            let row = b * band + at % band;
            if row < rows {
                let from = (row * groups + at / band) * FACTOR;
                slot.copy_from_slice(&bytes[from..from + FACTOR]);
            }
        }
    });
    Ok(())
}

/// Packs row-major 4-bit `U4g64` `[rows, cols]` into matrix-core `U4g64Tiled`
/// (`TILED_BAND = 16`, `TILED_STEP = 64`), bitwise-identical to
/// `RepackLayout::TiledAffineU4Weight`.
pub fn pack_u4g64_tiled(bytes: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, Error> {
    let target_rows = rows.next_multiple_of(TILED_BAND as usize);
    let mut out = vec![0u8; target_rows * (cols / 2)];
    let workers = repack_workers(out.len());
    pack_u4g64_tiled_into(&mut out, bytes, rows, cols, workers)?;
    Ok(out)
}

fn pack_u4g64_tiled_into(
    out: &mut [u8],
    bytes: &[u8],
    rows: usize,
    cols: usize,
    workers: usize,
) -> Result<(), Error> {
    let band = TILED_BAND as usize;
    let step = TILED_STEP as usize;
    let quad = step / band;
    if !cols.is_multiple_of(step) {
        return Err(Error::Contract(format!(
            "pack_u4g64_tiled requires cols ({cols}) to be a multiple of TILED_STEP ({step})"
        )));
    }
    let row_bytes = cols / 2;
    if bytes.len() < rows * row_bytes {
        return Err(Error::Contract(format!(
            "pack_u4g64_tiled needs {} bytes for [{rows}, {cols}], got {}",
            rows * row_bytes,
            bytes.len()
        )));
    }
    let quads = cols / band / quad;
    lay_bands(out, band * row_bytes, workers, |b, out| {
        let mut words = out.as_chunks_mut::<4>().0.iter_mut();
        for kq in 0..quads {
            for lane in 0..32usize {
                for (word, slot) in (0..quad).zip(&mut words) {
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
                    *slot = res.to_le_bytes();
                }
            }
        }
    });
    Ok(())
}

/// Exact inverse of [`pack_u4g64_tiled`]: untiles `U4g64Tiled` back to
/// contiguous row-major `U4g64` `[rows, cols]`.
pub fn untile_u4g64(tiled: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, Error> {
    let band = TILED_BAND as usize;
    let step = TILED_STEP as usize;
    let quad = step / band;
    if !cols.is_multiple_of(step) {
        return Err(Error::Contract(format!(
            "untile_u4g64 requires cols ({cols}) to be a multiple of TILED_STEP ({step})"
        )));
    }
    let target_rows = rows.div_ceil(band) * band;
    let row_bytes = cols / 2;
    let expected = target_rows * row_bytes;
    if tiled.len() < expected {
        return Err(Error::Contract(format!(
            "untile_u4g64 needs {expected} bytes for [{rows}, {cols}], got {}",
            tiled.len()
        )));
    }
    let bands = target_rows / band;
    let k_tiles = cols / band;
    let quads = k_tiles / quad;
    let mut out = vec![0u8; rows * row_bytes];
    let mut at = 0usize;
    for b in 0..bands {
        for kq in 0..quads {
            for lane in 0..32usize {
                for word in 0..quad {
                    let kt = kq * quad + word;
                    let col_of = lane / 4;
                    let k_base = kt * band + 2 * (lane % 4);
                    let res = u32::from_le_bytes(
                        tiled[at * 4..at * 4 + 4]
                            .try_into()
                            .expect("4-byte tiled word"),
                    );
                    at += 1;
                    for s in 0..4usize {
                        let col = b * band + col_of + usize::from(s >= 2) * 8;
                        if col >= rows {
                            continue;
                        }
                        let k_off = usize::from(s % 2 == 1) * 8;
                        for h in 0..2usize {
                            let kk = k_base + k_off + h;
                            let code = ((res >> (4 * (s + 4 * h))) & 0xF) as u8;
                            let idx = col * row_bytes + kk / 2;
                            if kk.is_multiple_of(2) {
                                out[idx] = (out[idx] & 0xF0) | code;
                            } else {
                                out[idx] = (out[idx] & 0x0F) | (code << 4);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_u4_natural(rows: usize, cols: usize) -> Vec<u8> {
        let row_bytes = cols / 2;
        (0..rows * row_bytes)
            .map(|i| ((i * 37 + 13) % 251) as u8)
            .collect()
    }

    /// The planes of one u4g64 weight, its codes and its factors, of rows that
    /// end inside a band: the bytes one thread lays, whatever the threads, and
    /// the bytes the layout has always had (each hash is of the plane a boot
    /// packed before its bands were shared out).
    #[test]
    fn a_plane_of_each_kind_packs_to_the_same_bytes_on_any_threads() {
        let (rows, cols) = (200usize, 1024usize);
        let whole = rows.next_multiple_of(TILED_BAND as usize);
        let codes = synthetic_u4_natural(rows, cols);
        let factors = synthetic_u4_natural(rows, cols / 64 * FACTOR * 2);
        let laid = |workers: usize| {
            let mut w = vec![0u8; whole * cols / 2];
            pack_u4g64_tiled_into(&mut w, &codes, rows, cols, workers).expect("codes");
            let mut f = vec![0u8; whole * (cols / 64) * FACTOR];
            pack_tiled_factor_into(&mut f, &factors, rows, cols / 64, workers).expect("factors");
            (w, f)
        };
        let one = laid(1);
        assert_eq!(
            xxhash_rust::xxh3::xxh3_128(&one.0),
            0x39a8f568df3a0be0dbd26cb09149f8e3
        );
        assert_eq!(
            xxhash_rust::xxh3::xxh3_128(&one.1),
            0xd0b2dea3f4203cbbcfdf83298aba1409
        );
        for workers in [2, 3, 5, 13, 64] {
            assert!(laid(workers) == one, "{workers} threads lay other bytes");
        }
        assert_eq!(pack_u4g64_tiled(&codes, rows, cols).expect("codes"), one.0);
        assert_eq!(
            pack_tiled_factor(&factors, rows, cols / 64, whole).expect("factors"),
            one.1
        );
    }

    /// M7 Gate 1: `tp=1/2/4` cuts (both row-split and col-split) of a tiled
    /// `.zt` checkpoint load zero-copy (`extra_bytes == 0`) and are bitwise-
    /// identical to slicing the logical tensor and packing via today's path.
    #[test]
    fn tiled_tp_1_2_4_cuts_are_zero_copy_and_bitwise_identical() {
        let rows = 64usize; // divisible by 4 * TILED_BAND (64)
        let cols = 256usize; // divisible by 4 * TILED_STEP (256)
        let natural = synthetic_u4_natural(rows, cols);
        let tiled = pack_u4g64_tiled(&natural, rows, cols).expect("pack full tiled");
        assert_eq!(untile_u4g64(&tiled, rows, cols).expect("untile"), natural);

        // Embed inside a fake .zt mmap at a non-zero offset.
        let prefix = 128usize;
        let mut mmap = vec![0xAAu8; prefix];
        mmap.extend_from_slice(&tiled);
        mmap.extend_from_slice(&[0xBBu8; 64]);

        let desc = SourceTensorDesc {
            name: "layers.0.mlp.up.weight".into(),
            shape: [rows as u64, cols as u64],
            elem_bits: 4,
            stored_layout: Layout::U4g64Tiled,
            file_offset: prefix as u64,
            byte_len: tiled.len() as u64,
            source_digest: 0xDEAD_BEEF_CAFE_BABE,
        };

        for tp in [1u32, 2, 4] {
            for rank in 0..tp {
                // Row-split TP
                let plan_r =
                    TensorRecipe::plan(&desc, Split::Rows { rank, world: tp }, Layout::U4g64Tiled)
                        .expect("plan row split");
                assert!(
                    plan_r.is_zero_copy(),
                    "row tp={tp} rank={rank} must be zero-copy"
                );
                assert_eq!(plan_r.extra_bytes(), 0);
                let mat_r = TensorRecipe::materialize(&plan_r, &mmap, None).expect("materialize");
                assert!(mat_r.is_zero_copy());
                assert_eq!(mat_r.extra_bytes(), 0);

                // Bitwise-identical to slicing logical natural rows and packing fresh
                let r_per = rows / tp as usize;
                let r_slice =
                    slice_natural(&natural, cols, rank as usize * r_per, r_per, 0, cols, 4)
                        .expect("slice natural rows");
                let expected_r = pack_u4g64_tiled(&r_slice, r_per, cols).expect("pack row slice");
                assert_eq!(mat_r.as_contiguous().as_ref(), expected_r.as_slice());

                // Col-split TP (strided zero-copy slices per band!)
                let plan_c =
                    TensorRecipe::plan(&desc, Split::Cols { rank, world: tp }, Layout::U4g64Tiled)
                        .expect("plan col split");
                assert!(
                    plan_c.is_zero_copy(),
                    "col tp={tp} rank={rank} must be zero-copy"
                );
                assert_eq!(plan_c.extra_bytes(), 0);
                let mat_c = TensorRecipe::materialize(&plan_c, &mmap, None).expect("materialize");
                assert!(mat_c.is_zero_copy());
                assert_eq!(mat_c.extra_bytes(), 0);

                let c_per = cols / tp as usize;
                let c_slice =
                    slice_natural(&natural, cols, 0, rows, rank as usize * c_per, c_per, 4)
                        .expect("slice natural cols");
                let expected_c = pack_u4g64_tiled(&c_slice, rows, c_per).expect("pack col slice");
                assert_eq!(mat_c.as_contiguous().as_ref(), expected_c.as_slice());
            }
        }
    }
}
