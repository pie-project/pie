use half::{bf16, f16};

use crate::error::Error;
use crate::types::DType;

use super::fp8::{f32_to_fp8_e4m3, fp8_e4m3_f64, fp8_e4m3_to_f32};
use super::invalid;

pub fn decode_values(bytes: &[u8], dtype: DType) -> Result<Vec<f64>, Error> {
    if dtype.elem().is_none() {
        return Err(invalid(
            "host Cast does not implement a quantization term: a block decodes \
             through its own scheme, not element by element",
        ));
    }
    let width = dtype.bytes_ceil() as usize;
    if !bytes.len().is_multiple_of(width) {
        return Err(invalid("cast input byte count is not element-aligned"));
    }
    bytes
        .chunks_exact(width)
        .map(|chunk| {
            Ok(match dtype {
                DType::F32 => f32::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::F16 => {
                    f16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32() as f64
                }
                DType::Bf16 => {
                    bf16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32() as f64
                }
                DType::I32 => i32::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::I16 => i16::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::I8 => i8::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::U32 => u32::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::U16 => u16::from_le_bytes(chunk.try_into().unwrap()) as f64,
                DType::U8 | DType::Bool => chunk[0] as f64,
                DType::E8m0 => (chunk[0] as f64 - 127.0).exp2(),
                DType::E4m3 => fp8_e4m3_f64(chunk[0]),
                DType::E5m2 => {
                    return Err(invalid("host Cast does not implement E5M2"));
                }
                // (an id a torch release keeps at 64 bits, read where an f64
                // holds it exactly)
                DType::I64 => {
                    let wide = i64::from_le_bytes(chunk.try_into().unwrap());
                    if wide.unsigned_abs() > 1 << f64::MANTISSA_DIGITS {
                        return Err(invalid(format!("the i64 {wide} has no exact f64")));
                    }
                    wide as f64
                }
                DType::U64 => {
                    return Err(invalid(
                        "host Cast does not implement unsigned 64-bit integers",
                    ));
                }
                DType::E2m1
                | DType::Mxfp4
                | DType::U4g64
                | DType::U4g32
                | DType::I4g32
                | DType::I8g32
                | DType::U4g64tiled
                | DType::U2g32
                | DType::U2g64
                | DType::Nvfp4
                | DType::U2g16k
                | DType::I3g16k
                | DType::U4g32k
                | DType::U5g32k
                | DType::I6g16k
                | DType::E4m3row
                | DType::E4m3tile128
                | DType::E4m3g128
                | DType::E4m3tensor
                | DType::Fp8b128
                | DType::Fp8b32
                | DType::Mxfp8
                | DType::KvU4
                | DType::U2g128
                | DType::Ptq1_0 => {
                    return Err(invalid("host Cast does not implement the sub-byte codes"));
                }
                DType::U8g64 | DType::U8g32 => {
                    return Err(invalid(
                        "host Cast does not implement affine codes: an U8g64 byte means \
                         nothing without its group's scale and offset",
                    ));
                }
            })
        })
        .collect()
}

pub fn encode_values(values: &[f64], dtype: DType) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(values.len() * dtype.bytes_ceil() as usize);
    for &value in values {
        match dtype {
            DType::F32 => out.extend_from_slice(&(value as f32).to_le_bytes()),
            DType::F16 => {
                out.extend_from_slice(&f16::from_f32(value as f32).to_bits().to_le_bytes())
            }
            DType::Bf16 => {
                out.extend_from_slice(&bf16::from_f32(value as f32).to_bits().to_le_bytes())
            }
            DType::I32 => out.extend_from_slice(&(value as i32).to_le_bytes()),
            DType::I16 => out.extend_from_slice(&(value as i16).to_le_bytes()),
            DType::I8 => out.push(value as i8 as u8),
            DType::U32 => out.extend_from_slice(&(value as u32).to_le_bytes()),
            DType::U16 => out.extend_from_slice(&(value as u16).to_le_bytes()),
            DType::U8 => out.push(value as u8),
            DType::Bool => out.push(u8::from(value != 0.0)),
            DType::E8m0 => {
                return Err(invalid("host Cast does not encode to E8M0"));
            }
            DType::E4m3 => out.push(f32_to_fp8_e4m3(value as f32)),
            DType::E5m2 => {
                return Err(invalid("host Cast does not implement E5M2"));
            }
            DType::E2m1
            | DType::Mxfp4
            | DType::U4g64
            | DType::U4g32
            | DType::I4g32
            | DType::I8g32
            | DType::U4g64tiled
            | DType::U2g32
            | DType::U2g64
            | DType::Nvfp4
            | DType::U2g16k
            | DType::I3g16k
            | DType::U4g32k
            | DType::U5g32k
            | DType::I6g16k
            | DType::E4m3row
            | DType::E4m3tile128
            | DType::E4m3g128
            | DType::E4m3tensor
            | DType::Fp8b128
            | DType::Fp8b32
            | DType::Mxfp8
            | DType::KvU4
            | DType::U2g128
            | DType::Ptq1_0 => {
                return Err(invalid("host Cast does not implement the sub-byte codes"));
            }
            DType::U8g64 | DType::U8g32 => {
                return Err(invalid(
                    "host Cast does not encode to affine codes: choosing an U8g64 byte \
                     is a quantization, which picks the group's scale and offset too",
                ));
            }
            DType::I64 | DType::U64 => {
                return Err(invalid("host Cast does not implement 64-bit integers"));
            }
        }
    }
    Ok(out)
}

#[allow(
    clippy::disallowed_methods,
    reason = "available_parallelism is Err on wasm32, so one worker: the serial branch returns before the scope; off wasm32 (the host build poem-compiler's build script needs) threads are the host's"
)]
pub fn cast_elements(bytes: &[u8], from: DType, to: DType) -> Result<Vec<u8>, Error> {
    let in_width = from.bytes_ceil() as usize;
    let out_width = to.bytes_ceil() as usize;
    if in_width == 0 || !bytes.len().is_multiple_of(in_width) {
        return Err(invalid("cast input byte count is not element-aligned"));
    }
    let elements = bytes.len() / in_width;
    let mut out = vec![0u8; elements * out_width];
    let workers = if bytes.len() < (1 << 20) || elements == 0 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .min(elements)
    };
    if workers <= 1 {
        return cast_chunk(bytes, &mut out, from, to).map(|()| out);
    }
    let per_worker = elements.div_ceil(workers);
    let failure = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut out_rest = &mut out[..];
        let mut start = 0usize;
        while start < elements {
            let count = per_worker.min(elements - start);
            let (chunk, rest) = std::mem::take(&mut out_rest).split_at_mut(count * out_width);
            out_rest = rest;
            let source = &bytes[start * in_width..(start + count) * in_width];
            handles.push(scope.spawn(move || cast_chunk(source, chunk, from, to)));
            start += count;
        }
        handles
            .into_iter()
            .filter_map(|handle| handle.join().ok()?.err())
            .next()
    });
    match failure {
        Some(error) => Err(error),
        None => Ok(out),
    }
}

fn cast_chunk(src: &[u8], dst: &mut [u8], from: DType, to: DType) -> Result<(), Error> {
    use DType::{Bf16, F16, F32};
    match (from, to) {
        (F32, Bf16) => map_elements(src, dst, |v: [u8; 4]| {
            bf16::from_f32(f32::from_le_bytes(v))
                .to_bits()
                .to_le_bytes()
        }),
        (F32, F16) => map_elements(src, dst, |v: [u8; 4]| {
            f16::from_f32(f32::from_le_bytes(v)).to_bits().to_le_bytes()
        }),
        (F16, Bf16) => map_elements(src, dst, |v: [u8; 2]| {
            bf16::from_f32(f16::from_bits(u16::from_le_bytes(v)).to_f32())
                .to_bits()
                .to_le_bytes()
        }),
        (Bf16, F16) => map_elements(src, dst, |v: [u8; 2]| {
            f16::from_f32(bf16::from_bits(u16::from_le_bytes(v)).to_f32())
                .to_bits()
                .to_le_bytes()
        }),
        (F16, F32) => map_elements(src, dst, |v: [u8; 2]| {
            f16::from_bits(u16::from_le_bytes(v)).to_f32().to_le_bytes()
        }),
        (Bf16, F32) => map_elements(src, dst, |v: [u8; 2]| {
            bf16::from_bits(u16::from_le_bytes(v))
                .to_f32()
                .to_le_bytes()
        }),
        // ids a release keeps at i32 (an n-gram memory's token table), read at
        // the i64 the program states
        (DType::I32, DType::I64) => map_elements(src, dst, |v: [u8; 4]| {
            i64::from(i32::from_le_bytes(v)).to_le_bytes()
        }),
        // ids a torch release keeps at i64 (a voice's token codes), read at
        // the i32 the program states: each must fit
        (DType::I64, DType::I32) => {
            if src.len() / 8 * 4 != dst.len() {
                return Err(invalid("cast chunk widths do not match its buffers"));
            }
            for (input, output) in src
                .as_chunks::<8>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<4>().0)
            {
                let wide = i64::from_le_bytes(*input);
                let narrow = i32::try_from(wide)
                    .map_err(|_| invalid(format!("the i64 {wide} does not fit an i32")))?;
                *output = narrow.to_le_bytes();
            }
            Ok(())
        }
        _ => {
            let values = decode_values(src, from)?;
            let bytes = encode_values(&values, to)?;
            // an i64 id lands only where the width it is cast to holds it
            // exactly (an f32 to 2^24, a bf16 to 256); an id past that is
            // read at an i32
            if from == DType::I64 {
                let back = decode_values(&bytes, to)?;
                if let Some((wide, _)) = values.iter().zip(&back).find(|(a, b)| a != b) {
                    return Err(invalid(format!(
                        "the i64 {wide} has no exact {to:?}; read it at an i32"
                    )));
                }
            }
            if bytes.len() != dst.len() {
                return Err(invalid(format!(
                    "cast produced {} bytes for a {}-byte chunk",
                    bytes.len(),
                    dst.len()
                )));
            }
            dst.copy_from_slice(&bytes);
            Ok(())
        }
    }
}

fn map_elements<const IN: usize, const OUT: usize>(
    src: &[u8],
    dst: &mut [u8],
    convert: impl Fn([u8; IN]) -> [u8; OUT],
) -> Result<(), Error> {
    if !src.len().is_multiple_of(IN) || src.len() / IN * OUT != dst.len() {
        return Err(invalid("cast chunk widths do not match its buffers"));
    }
    let (inputs, _) = src.as_chunks::<IN>();
    let (outputs, _) = dst.as_chunks_mut::<OUT>();
    for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
        *output = convert(*input);
    }
    Ok(())
}

/// How one element of `dtype` reads at f32: its width in bytes, and the
/// value [`decode_values`] reads from those bytes, rounded to f32 once (as
/// every host transform rounds it before it computes).
/// Reads one element's bytes as an f32.
pub type Decode = fn(&[u8]) -> f32;

/// Writes an f32 as one element's bytes.
pub type Encode = fn(f32, &mut [u8]);

pub fn element_decoder(dtype: DType) -> Result<(usize, Decode), Error> {
    fn le<const N: usize>(bytes: &[u8]) -> [u8; N] {
        bytes[..N].try_into().unwrap()
    }
    let decode: Decode = match dtype {
        DType::F32 => |b| f32::from_le_bytes(le(b)),
        DType::F16 => |b| f16::from_bits(u16::from_le_bytes(le(b))).to_f32(),
        DType::Bf16 => |b| bf16::from_bits(u16::from_le_bytes(le(b))).to_f32(),
        DType::I32 => |b| i32::from_le_bytes(le(b)) as f32,
        DType::I16 => |b| f32::from(i16::from_le_bytes(le(b))),
        DType::I8 => |b| f32::from(i8::from_le_bytes(le(b))),
        DType::U32 => |b| u32::from_le_bytes(le(b)) as f32,
        DType::U16 => |b| f32::from(u16::from_le_bytes(le(b))),
        DType::U8 | DType::Bool => |b| f32::from(b[0]),
        DType::E8m0 => |b| (f64::from(b[0]) - 127.0).exp2() as f32,
        DType::E4m3 => |b| fp8_e4m3_to_f32(b[0]),
        other => {
            // what `decode_values` refuses, refused as it refuses it
            return Err(
                decode_values(&vec![0; other.bytes_ceil().max(1) as usize], other)
                    .err()
                    .unwrap_or_else(|| invalid(format!("host transforms do not read {other:?}"))),
            );
        }
    };
    Ok((dtype.bytes_ceil() as usize, decode))
}

/// How an f32 lands as one element of `dtype`: its width in bytes, and the
/// bytes [`encode_values`] writes for it.
pub fn element_encoder(dtype: DType) -> Result<(usize, Encode), Error> {
    let encode: Encode = match dtype {
        DType::F32 => |v, out| out.copy_from_slice(&v.to_le_bytes()),
        DType::F16 => |v, out| out.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes()),
        DType::Bf16 => |v, out| out.copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes()),
        DType::I32 => |v, out| out.copy_from_slice(&(v as i32).to_le_bytes()),
        DType::I16 => |v, out| out.copy_from_slice(&(v as i16).to_le_bytes()),
        DType::I8 => |v, out| out[0] = v as i8 as u8,
        DType::U32 => |v, out| out.copy_from_slice(&(v as u32).to_le_bytes()),
        DType::U16 => |v, out| out.copy_from_slice(&(v as u16).to_le_bytes()),
        DType::U8 => |v, out| out[0] = v as u8,
        DType::Bool => |v, out| out[0] = u8::from(v != 0.0),
        DType::E4m3 => |v, out| out[0] = f32_to_fp8_e4m3(v),
        other => {
            return Err(encode_values(&[0.0], other)
                .err()
                .unwrap_or_else(|| invalid(format!("host transforms do not write {other:?}"))));
        }
    };
    Ok((dtype.bytes_ceil() as usize, encode))
}

/// The values a host transform reads, one at a time at f32, never all of
/// them at once: elements of a plain dtype, or the codes of a quantized
/// payload (each as its scheme's decode reads it, before its scales).
#[derive(Clone, Copy)]
pub enum Elements<'a> {
    Plain {
        bytes: &'a [u8],
        width: usize,
        decode: Decode,
    },
    /// e2m1 codes, two a byte, the low nibble first (MXFP4's and NVFP4's).
    E2m1(&'a [u8]),
    /// Signed 4-bit codes offset by eight, two a byte, the low nibble first.
    Int4B8(&'a [u8]),
    /// Signed 8-bit codes offset by 128, one a byte.
    Int8B128(&'a [u8]),
    /// e4m3 codes, one a byte.
    E4m3(&'a [u8]),
    /// Unsigned codes of `bits` each, one little-endian bit stream.
    Codes { bytes: &'a [u8], bits: u32 },
}

impl<'a> Elements<'a> {
    pub fn plain(bytes: &'a [u8], dtype: DType) -> Result<Self, Error> {
        let (width, decode) = element_decoder(dtype)?;
        if width == 0 || !bytes.len().is_multiple_of(width) {
            return Err(invalid("cast input byte count is not element-aligned"));
        }
        Ok(Self::Plain {
            bytes,
            width,
            decode,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        match *self {
            Self::Plain { bytes, width, .. } => bytes.len() / width,
            Self::E2m1(bytes) | Self::Int4B8(bytes) => bytes.len() * 2,
            Self::Int8B128(bytes) | Self::E4m3(bytes) => bytes.len(),
            Self::Codes { bytes, bits } => bytes.len() * 8 / bits as usize,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Hands `each` every value in order.
    pub fn for_each(self, mut each: impl FnMut(f32)) {
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        match self {
            Self::Plain {
                bytes,
                width,
                decode,
            } => bytes.chunks_exact(width).for_each(|b| each(decode(b))),
            Self::E2m1(bytes) => {
                for byte in bytes {
                    each(E2M1[(byte & 0xF) as usize]);
                    each(E2M1[(byte >> 4) as usize]);
                }
            }
            Self::Int4B8(bytes) => {
                for byte in bytes {
                    each(f32::from((byte & 0xF) as i8 - 8));
                    each(f32::from((byte >> 4) as i8 - 8));
                }
            }
            Self::Int8B128(bytes) => {
                for &byte in bytes {
                    each(f32::from(byte) - 128.0);
                }
            }
            Self::E4m3(bytes) => {
                for &byte in bytes {
                    each(super::fp8::fp8_e4m3_f64(byte) as f32);
                }
            }
            Self::Codes { bytes, bits } => {
                let mask = (1u32 << bits) - 1;
                for at in 0..self.len() {
                    let bit = at * bits as usize;
                    let (byte, shift) = (bit / 8, bit % 8);
                    let word = u32::from(bytes[byte])
                        | bytes.get(byte + 1).map_or(0, |&b| u32::from(b) << 8);
                    each(((word >> shift) & mask) as f32);
                }
            }
        }
    }

    /// Each value through `map`, landed as `dtype` into `out` (exactly
    /// their count of elements of it).
    pub fn map_into(
        self,
        dtype: DType,
        out: &mut [u8],
        mut map: impl FnMut(f32) -> f32,
    ) -> Result<(), Error> {
        let (width, encode) = element_encoder(dtype)?;
        if out.len() != self.len() * width {
            return Err(invalid(format!(
                "{} elements land in {} bytes, not the {} of their {dtype:?} output",
                self.len(),
                self.len() * width,
                out.len()
            )));
        }
        let mut slots = out.chunks_exact_mut(width);
        self.for_each(|value| {
            if let Some(slot) = slots.next() {
                encode(map(value), slot);
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(elements: Elements<'_>) -> Vec<f32> {
        let mut out = Vec::new();
        elements.for_each(|v| out.push(v));
        assert_eq!(out.len(), elements.len());
        out
    }

    #[test]
    fn packed_codes_read_low_bits_first() {
        // e2m1 and offset int4: the low nibble, then the high; offset int8
        assert_eq!(values(Elements::E2m1(&[0x91])), [0.5, -0.5]);
        assert_eq!(values(Elements::Int4B8(&[0x0F])), [7.0, -8.0]);
        assert_eq!(values(Elements::Int8B128(&[0xFF, 0x00])), [127.0, -128.0]);
        // MLX's 2, 4 and 8-bit codes, and its 6-bit stream, four to three bytes
        assert_eq!(
            values(Elements::Codes {
                bytes: &[0b1110_0100],
                bits: 2
            }),
            [0.0, 1.0, 2.0, 3.0]
        );
        assert_eq!(
            values(Elements::Codes {
                bytes: &[0x21],
                bits: 4
            }),
            [1.0, 2.0]
        );
        assert_eq!(
            values(Elements::Codes {
                bytes: &[7, 200],
                bits: 8
            }),
            [7.0, 200.0]
        );
        let word: u32 = 1 | 2 << 6 | 62 << 12 | 63 << 18;
        let bytes = &word.to_le_bytes()[..3];
        assert_eq!(
            values(Elements::Codes { bytes, bits: 6 }),
            [1.0, 2.0, 62.0, 63.0]
        );
    }

    #[test]
    fn e4m3_codes_cast_through_f32_and_back() {
        // every finite code, both signs
        let codes: Vec<u8> = (0..=0x7Eu8).chain(0x80..=0xFE).collect();
        let wide = cast_elements(&codes, DType::E4m3, DType::F32).unwrap();
        let back = cast_elements(&wide, DType::F32, DType::E4m3).unwrap();
        assert_eq!(back, codes);
        // past the largest finite value, saturated
        let over = cast_elements(&1000.0f32.to_le_bytes(), DType::F32, DType::E4m3).unwrap();
        assert_eq!(over, [0x7E]);
    }

    #[test]
    fn a_plain_element_reads_and_lands_as_the_wide_path_does() {
        for dtype in [
            DType::F32,
            DType::F16,
            DType::Bf16,
            DType::I32,
            DType::U16,
            DType::I8,
            DType::U8,
            DType::E8m0,
        ] {
            let width = dtype.bytes_ceil() as usize;
            let bytes: Vec<u8> = (0..64 * width).map(|i| (i * 37 + 11) as u8).collect();
            let wide = decode_values(&bytes, dtype).unwrap();
            let narrow = values(Elements::plain(&bytes, dtype).unwrap());
            for (w, n) in wide.iter().zip(&narrow) {
                assert_eq!((*w as f32).to_bits(), n.to_bits(), "{dtype:?}");
            }
            for to in [DType::F32, DType::F16, DType::Bf16, DType::I32, DType::U8] {
                let want = encode_values(
                    &narrow.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                    to,
                )
                .unwrap();
                let mut got = vec![0u8; want.len()];
                Elements::plain(&bytes, dtype)
                    .unwrap()
                    .map_into(to, &mut got, |v| v)
                    .unwrap();
                assert_eq!(got, want, "{dtype:?} as {to:?}");
            }
        }
    }
}
