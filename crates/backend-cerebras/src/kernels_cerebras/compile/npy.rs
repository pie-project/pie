//! A `.npy` file read in slices (`pread`, no mapping): little-endian `u2`
//! and `f4` arrays in C order, as the prep writes them; and the u32 arrays the
//! build writes ([`u32_bytes`]).

use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

/// `read_exact_at` on Windows, whose `FileExt::seek_read` may return short:
/// the loop fills the whole buffer.
#[cfg(windows)]
trait FileExt {
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()>;
}

#[cfg(windows)]
impl FileExt for File {
    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        use std::os::windows::fs::FileExt as _;
        while !buf.is_empty() {
            match self.seek_read(buf, offset)? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                n => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
            }
        }
        Ok(())
    }
}

type R<T> = std::result::Result<T, String>;

pub struct Npy {
    file: File,
    name: String,
    pub shape: Vec<usize>,
    /// Bytes an element: 2 (`<u2`) or 4 (`<f4`, `<u4`).
    pub elem: usize,
    data: u64,
}

impl Npy {
    pub fn open(path: &Path) -> R<Npy> {
        let name = path.display().to_string();
        let file = File::open(path).map_err(|e| format!("{name}: {e}"))?;
        let mut head = [0u8; 10];
        file.read_exact_at(&mut head, 0)
            .map_err(|e| format!("{name}: {e}"))?;
        if &head[..6] != b"\x93NUMPY" {
            return Err(format!("{name}: not a .npy file"));
        }
        let (hlen, at) = if head[6] == 1 {
            (u16::from_le_bytes([head[8], head[9]]) as usize, 10u64)
        } else {
            let mut b = [0u8; 4];
            file.read_exact_at(&mut b, 8)
                .map_err(|e| format!("{name}: {e}"))?;
            (u32::from_le_bytes(b) as usize, 12u64)
        };
        let mut h = vec![0u8; hlen];
        file.read_exact_at(&mut h, at)
            .map_err(|e| format!("{name}: {e}"))?;
        let h = String::from_utf8_lossy(&h).to_string();
        let descr = field(&h, "descr").ok_or_else(|| format!("{name}: no descr"))?;
        let elem = match descr.trim_matches(|c| c == '\'' || c == '"') {
            "<u2" | "<i2" => 2,
            "<f4" | "<u4" | "<i4" => 4,
            d => return Err(format!("{name}: dtype {d}")),
        };
        if h.contains("'fortran_order': True") {
            return Err(format!("{name}: fortran order"));
        }
        let s = h
            .find("'shape':")
            .ok_or_else(|| format!("{name}: no shape"))?;
        let rest = &h[s..];
        let (a, b) = (rest.find('(').unwrap(), rest.find(')').unwrap());
        let shape = rest[a + 1..b]
            .split(',')
            .filter(|t| !t.trim().is_empty())
            .map(|t| {
                t.trim()
                    .parse::<usize>()
                    .map_err(|e| format!("{name}: {e}"))
            })
            .collect::<R<Vec<_>>>()?;
        Ok(Npy {
            file,
            name,
            shape,
            elem,
            data: at + hlen as u64,
        })
    }

    /// Elements `at .. at + n` (flat C order), one a word (a 16-bit element
    /// zero-extended, a 32-bit one as its bits).
    pub fn words(&self, at: usize, n: usize, out: &mut Vec<u32>) -> R<()> {
        let mut b = vec![0u8; n * self.elem];
        self.file
            .read_exact_at(&mut b, self.data + (at * self.elem) as u64)
            .map_err(|e| format!("{}: {e}", self.name))?;
        if self.elem == 2 {
            out.extend(
                b.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c) as u32),
            );
        } else {
            out.extend(b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)));
        }
        Ok(())
    }

    /// The data's first byte in the file (past the header).
    pub fn data_offset(&self) -> u64 {
        self.data
    }

    /// Elements an index of axis 0.
    pub fn stride0(&self) -> usize {
        self.shape[1..].iter().product()
    }

    /// The `[i0][r0..r1][c0..c1][..]` block of a 3- or 4-D array as words, C order (`i0`: the
    /// leading index of a 4-D array; `None` for a 3-D one).
    pub fn block(
        &self,
        lead: Option<usize>,
        rows: (usize, usize),
        cols: (usize, usize),
    ) -> R<Vec<u32>> {
        let sh = if lead.is_some() {
            &self.shape[1..]
        } else {
            &self.shape[..]
        };
        let inner: usize = sh[2..].iter().product();
        let base = lead.map_or(0, |i| i * self.stride0());
        let mut out = Vec::with_capacity((rows.1 - rows.0) * (cols.1 - cols.0) * inner);
        for r in rows.0..rows.1 {
            self.words(
                base + (r * sh[1] + cols.0) * inner,
                (cols.1 - cols.0) * inner,
                &mut out,
            )?;
        }
        Ok(out)
    }
}

fn field(h: &str, key: &str) -> Option<String> {
    let at = h.find(&format!("'{key}':"))?;
    let rest = h[at + key.len() + 3..].trim_start();
    let end = rest.find(',')?;
    Some(rest[..end].trim().to_string())
}

/// A little-endian u32 npy's header for `shape` (version 1.0, padded to 64 bytes).
fn u32_header(shape: &[usize]) -> Vec<u8> {
    let dims = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let mut h = format!("{{'descr': '<u4', 'fortran_order': False, 'shape': ({dims},), }}");
    let total = 10 + h.len() + 1;
    h.push_str(&" ".repeat(total.next_multiple_of(64) - total));
    h.push('\n');
    let mut b = Vec::with_capacity(10 + h.len());
    b.extend_from_slice(b"\x93NUMPY\x01\x00");
    b.extend_from_slice(&(h.len() as u16).to_le_bytes());
    b.extend_from_slice(h.as_bytes());
    b
}

/// A little-endian u32 npy of `shape` (version 1.0 header, padded to 64 bytes).
pub fn u32_bytes(shape: &[usize], data: &[u32]) -> Vec<u8> {
    let mut b = u32_header(shape);
    b.reserve(data.len() * 4);
    for w in data {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

/// Writes a u32 npy of `shape` to `path` from `parts` in order, as [`u32_bytes`] lays it,
/// through a buffer (a stream's statics run to gigabytes: never whole in memory).
pub fn write_u32_parts<'a>(
    path: &Path,
    shape: &[usize],
    parts: impl IntoIterator<Item = &'a [u32]>,
) -> R<()> {
    use std::io::Write;
    let at = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = std::io::BufWriter::with_capacity(1 << 20, File::create(path).map_err(at)?);
    f.write_all(&u32_header(shape)).map_err(at)?;
    let mut buf: Vec<u8> = Vec::new();
    for p in parts {
        buf.clear();
        buf.extend(p.iter().flat_map(|w| w.to_le_bytes()));
        f.write_all(&buf).map_err(at)?;
    }
    f.flush().map_err(at)
}

/// A little-endian f32 npy of `shape`, as [`u32_bytes`] lays it.
#[must_use]
pub fn f32_bytes(shape: &[usize], data: &[f32]) -> Vec<u8> {
    let mut b = u32_bytes(shape, &data.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    if let Some(at) = b.windows(4).position(|w| w == b"<u4'") {
        b[at..at + 3].copy_from_slice(b"<f4");
    }
    b
}

/// Writes [`u32_bytes`] to `path`.
pub fn write_u32(path: &Path, shape: &[usize], data: &[u32]) -> R<()> {
    write_u32_parts(path, shape, data.chunks(1 << 18))
}

/// Writes [`f32_bytes`] to `path`.
pub fn write_f32(path: &Path, shape: &[usize], data: &[f32]) -> R<()> {
    std::fs::write(path, f32_bytes(shape, data)).map_err(|e| format!("{}: {e}", path.display()))
}

/// A little-endian f32 or i32 npy's shape and values (an i32's as f32).
pub fn read_f32_or_i32(path: &Path) -> R<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(format!("{}: not an npy", path.display()));
    }
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    let h = std::str::from_utf8(&b[10..10 + hl]).map_err(|e| e.to_string())?;
    let (lo, hi) = (h.find('(').unwrap_or(0), h.find(')').unwrap_or(0));
    let shape: Vec<usize> = h[lo + 1..hi]
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let ints = h.contains("<i4");
    let v = b[10 + hl..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| {
            if ints {
                i32::from_le_bytes(w) as f32
            } else {
                f32::from_le_bytes(w)
            }
        })
        .collect();
    Ok((shape, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A written u32 npy reads back through `Npy` (header and data by offset),
    /// on every platform the crate builds for.
    #[test]
    fn u32_npy_reads_back_by_offset() {
        let data: Vec<u32> = (0..24).map(|i| i * 7 + 1).collect();
        let path = std::env::temp_dir().join(format!("npy-roundtrip-{}.npy", std::process::id()));
        std::fs::write(&path, u32_bytes(&[2, 3, 4], &data)).unwrap();
        let npy = Npy::open(&path).unwrap();
        assert_eq!(npy.shape, vec![2, 3, 4]);
        let mut out = Vec::new();
        npy.words(5, 10, &mut out).unwrap();
        assert_eq!(out, data[5..15]);
        let _ = std::fs::remove_file(&path);
    }

    /// A u32 npy written from parts is the bytes [`u32_bytes`] lays out for the whole.
    #[test]
    fn u32_npy_from_parts_is_the_whole() {
        let data: Vec<u32> = (0..1000)
            .map(|i: u32| i.wrapping_mul(2_654_435_761u32.wrapping_mul(i)))
            .collect();
        let path = std::env::temp_dir().join(format!("npy-parts-{}.npy", std::process::id()));
        write_u32_parts(
            &path,
            &[125, 8],
            [&data[..3], &data[3..3], &data[3..640], &data[640..]],
        )
        .unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), u32_bytes(&[125, 8], &data));
        write_u32(&path, &[1000], &data).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), u32_bytes(&[1000], &data));
        let _ = std::fs::remove_file(&path);
    }
}
