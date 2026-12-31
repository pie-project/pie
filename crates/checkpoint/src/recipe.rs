//! Weight planes laid as an engine's kernels read them: 4-bit codes and their
//! factors in a matrix core's tiles, and a plane transposed, which a
//! [`BlobStore`] keeps for the next load.

use crate::blobs::{BlobKey, BlobStore};
use crate::error::Error;
use crate::types::{TILED_BAND, TILED_STEP};

/// The plane `name`, `bytes` of `[rows, cols]` elements of `elem_bytes`, as
/// `[cols, rows]`: read from `blobs` where an earlier load left it there, else
/// transposed and left there. Whether it was read.
pub fn transposed(
    name: &str,
    [rows, cols]: [u64; 2],
    elem_bytes: usize,
    bytes: &[u8],
    blobs: Option<&BlobStore>,
) -> Result<(Vec<u8>, bool), Error> {
    let build = || {
        let (rows, cols) = (rows as usize, cols as usize);
        let len = rows * cols * elem_bytes;
        let plane = bytes.get(..len).ok_or_else(|| {
            Error::Contract(format!(
                "{name}: transpose source is {} bytes, need {len}",
                bytes.len()
            ))
        })?;
        Ok(transpose_elems(plane, rows, cols, elem_bytes))
    };
    let Some(blobs) = blobs else {
        return Ok((build()?, false));
    };
    let mut key = b"pie.recipe.v1\0".to_vec();
    key.extend_from_slice(&BlobKey::of(bytes).0.to_le_bytes());
    key.extend_from_slice(name.as_bytes());
    key.push(0);
    key.extend_from_slice(&rows.to_le_bytes());
    key.extend_from_slice(&cols.to_le_bytes());
    key.extend_from_slice(&(elem_bytes as u32 * 8).to_le_bytes());
    // Rows first to columns first, and the cut of it: all of it.
    key.extend_from_slice(&[0, 1]);
    for at in [0, rows, 0, cols] {
        key.extend_from_slice(&at.to_le_bytes());
    }
    blobs.get_or_build(BlobKey::of(&key), build)
}

/// Canonical blocked multi-threaded `[rows, cols]` -> `[cols, rows]` transpose
/// for `elem_bytes`-wide elements (`RepackLayout::Transposed`).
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
}
