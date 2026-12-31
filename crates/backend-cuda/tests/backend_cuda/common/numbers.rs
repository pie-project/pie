//! The numbers a test draws, and the bytes a kernel reads them as.

/// The seeded walk a fixture's values are drawn by.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn seeded(seed: u64) -> Lcg {
        Lcg(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    pub fn bits(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// In `[-0.5, 0.5)`.
    pub fn unit(&mut self) -> f32 {
        ((self.bits() >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }

    /// In `[-1, 1)`.
    pub fn wide(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / 8_388_608.0 - 1.0
    }

    /// A four-bit code.
    pub fn code(&mut self) -> u8 {
        ((self.bits() >> 33) & 0xF) as u8
    }
}

/// `value` rounded to the nearest bf16, ties to even.
pub fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding) >> 16) as u16
}

pub fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// `value` rounded to the nearest bf16, held as the f32 it is.
pub fn bf16(value: f32) -> f32 {
    bf16_value(bf16_bits(value))
}

/// `value` rounded to the nearest f16, held as the f32 it is.
pub fn f16(value: f32) -> f32 {
    half::f16::from_f32(value).to_f32()
}

pub fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    (values.iter())
        .flat_map(|&v| bf16_bits(v).to_le_bytes())
        .collect()
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn bf16s(bytes: &[u8]) -> Vec<f32> {
    let halves = bytes.as_chunks::<2>().0.iter();
    halves.map(|&b| bf16_value(u16::from_le_bytes(b))).collect()
}

pub fn f32s(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|&b| f32::from_le_bytes(b)).collect()
}

pub fn i32s(bytes: &[u8]) -> Vec<i32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|&b| i32::from_le_bytes(b)).collect()
}

/// The angle between two rows, as its cosine.
#[cfg(feature = "cuda")]
pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}
