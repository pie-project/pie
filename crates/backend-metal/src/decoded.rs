use std::collections::BTreeSet;

use poem_ir::{Attn, Def, Operation, Trace};

pub(crate) fn absorbed_weights(trace: &Trace) -> BTreeSet<usize> {
    let mut rows = BTreeSet::new();
    for node in &trace.nodes {
        let kv_b = match &node.op {
            Operation::Attn(Attn::MlaAbsorbQ { kv_b, .. })
            | Operation::Attn(Attn::MlaAbsorbOut { kv_b, .. }) => *kv_b,
            _ => continue,
        };
        if let Some(Def::Weight(w)) = trace.values.get(kv_b.0 as usize).map(|v| &v.def) {
            rows.insert(*w as usize);
        }
    }
    rows
}

pub(crate) fn lane_axis_weights(trace: &Trace) -> BTreeSet<usize> {
    let f32_rows = |value: poem_ir::ValueId| {
        matches!(
            trace.values.get(value.0 as usize).map(|v| &v.ty),
            Some(poem_ir::Ty::Tensor {
                dtype: poem_ir::Dtype::F32,
                ..
            })
        )
    };
    let mut rows = BTreeSet::new();
    for node in &trace.nodes {
        for (act, w, _) in crate::legs::matmuls(&node.op) {
            if !f32_rows(act) {
                continue;
            }
            if let Some(Def::Weight(index)) = trace.values.get(w.0 as usize).map(|v| &v.def) {
                rows.insert(*index as usize);
            }
        }
    }
    rows
}

pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(crate) fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

pub(crate) fn decode_affine(
    codes: &[u8],
    scales: &[u8],
    biases: Option<&[u8]>,
    n: usize,
    k: usize,
    group: usize,
    bits: usize,
) -> Result<Vec<u8>, String> {
    if !matches!(bits, 2 | 4 | 8) {
        return Err(format!("{bits}-bit codes: this decoder unpacks 2, 4 and 8"));
    }
    if group == 0 || !k.is_multiple_of(group) {
        return Err(format!(
            "a {k}-wide row is not a whole number of {group}-code groups"
        ));
    }
    let per_byte = 8 / bits;
    if !k.is_multiple_of(per_byte) {
        return Err(format!(
            "a {k}-wide row does not pack into whole bytes at {bits} bits"
        ));
    }
    let row_bytes = k / per_byte;
    let groups = k / group;
    if codes.len() < n * row_bytes {
        return Err(format!(
            "codes plane holds {} bytes, {} needed",
            codes.len(),
            n * row_bytes
        ));
    }
    if scales.len() < n * groups * 2 || biases.is_some_and(|b| b.len() < n * groups * 2) {
        return Err(format!(
            "scale/bias planes shorter than {n} x {groups} bf16"
        ));
    }
    let mask = ((1u16 << bits) - 1) as u8;
    let mut out = vec![0u8; n * k * 2];
    for row in 0..n {
        let codes = &codes[row * row_bytes..(row + 1) * row_bytes];
        for g in 0..groups {
            let at = (row * groups + g) * 2;
            let scale = bf16_to_f32(u16::from_le_bytes([scales[at], scales[at + 1]]));
            let bias = biases.map_or(0.0, |b| bf16_to_f32(u16::from_le_bytes([b[at], b[at + 1]])));
            for i in 0..group {
                let col = g * group + i;
                let byte = codes[col / per_byte];
                let code = (byte >> ((col % per_byte) * bits)) & mask;
                let value = f32::from(code) * scale + bias;
                let o = (row * k + col) * 2;
                out[o..o + 2].copy_from_slice(&f32_to_bf16(value).to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// `n` rows by `k` columns of block codes (`format`) as bf16, each code under
/// its block's scale and, NVFP4's, its row's tensor scale (`gains`).
pub(crate) fn decode_block(
    format: crate::kernels_metal::BankFormat,
    codes: &[u8],
    scales: &[u8],
    gains: Option<&[u8]>,
    n: usize,
    k: usize,
) -> Result<Vec<u8>, String> {
    use crate::kernels_metal::BankFormat;
    use checkpoint::codec::{fp8::fp8_e4m3_to_f32, mxfp4, mxfp8, nvfp4};
    let word = |plane: &[u8], at: usize| {
        let bytes = [0, 1, 2, 3].map(|byte| plane.get(at * 4 + byte).copied());
        let [Some(a), Some(b), Some(c), Some(d)] = bytes else {
            return None;
        };
        Some(f32::from_le_bytes([a, b, c, d]))
    };
    let short = || format!("its planes hold less than {n} rows of {k} {format:?} codes");
    // e4m3 codes, each under the factor `factor` reads for its block.
    let blocks = |rows: usize, columns: usize, factor: &dyn Fn(usize) -> Option<f32>| {
        let across = k.div_ceil(columns);
        (0..n * k)
            .map(|at| {
                let block = at / k / rows * across + at % k / columns;
                Some(fp8_e4m3_to_f32(*codes.get(at)?) * factor(block)?)
            })
            .collect::<Option<Vec<f32>>>()
            .ok_or_else(short)
    };
    let exponent = |at: usize| scales.get(at).map(|&code| mxfp8::e8m0_scale(code));
    let said = |why: checkpoint::error::Error| why.to_string();
    let values = match format {
        BankFormat::Mxfp4 => mxfp4::decode(codes, scales).map_err(said)?,
        BankFormat::Nvfp4 => {
            let gains = (0..n)
                .map(|row| word(gains?, row))
                .collect::<Option<Vec<_>>>();
            nvfp4::decode(codes, scales, &gains.ok_or_else(short)?, n, k).map_err(said)?
        }
        BankFormat::Mxfp8 => blocks(1, 32, &exponent)?,
        BankFormat::Fp8b32 => blocks(32, 32, &exponent)?,
        BankFormat::Fp8b128 => blocks(128, 128, &exponent)?,
        BankFormat::RowFp8 => blocks(1, 128, &|at| word(scales, at))?,
        BankFormat::TileFp8 => blocks(128, 128, &|at| word(scales, at))?,
        BankFormat::Affine => return Err("affine codes are no block's".to_owned()),
    };
    Ok(values
        .into_iter()
        .flat_map(|value| f32_to_bf16(value).to_le_bytes())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf(v: f32) -> [u8; 2] {
        f32_to_bf16(v).to_le_bytes()
    }

    #[test]
    fn decoded_every_case() {
        eight_bit_codes_are_bytes();
        sub_byte_codes_unpack_least_significant_first();
        bf16_round_trips();
    }

    fn eight_bit_codes_are_bytes() {
        let codes = [1u8, 2, 3, 4];
        let scales = bf(0.5);
        let biases = bf(-1.0);
        let out = decode_affine(&codes, &scales, Some(&biases), 1, 4, 4, 8).unwrap();
        let got: Vec<f32> = out
            .chunks(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(got, vec![-0.5, 0.0, 0.5, 1.0]);
    }

    fn sub_byte_codes_unpack_least_significant_first() {
        let out = decode_affine(&[0xBA], &bf(1.0), None, 1, 2, 2, 4).unwrap();
        let got: Vec<f32> = out
            .chunks(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(got, vec![10.0, 11.0]);
        let out = decode_affine(&[0b1110_0100], &bf(2.0), Some(&bf(1.0)), 1, 4, 4, 2).unwrap();
        let got: Vec<f32> = out
            .chunks(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(got, vec![1.0, 3.0, 5.0, 7.0]);
    }

    fn bf16_round_trips() {
        for v in [0.0f32, 1.0, -2.5, 3.0e-3, 1.0e30] {
            assert_eq!(bf16_to_f32(f32_to_bf16(v)), bf16_to_f32(f32_to_bf16(v)));
            assert!((bf16_to_f32(f32_to_bf16(v)) - v).abs() <= v.abs() / 128.0);
        }
    }
}
