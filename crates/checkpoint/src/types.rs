use serde::{Deserialize, Serialize};

use crate::term::gguf_name;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BufferId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FileId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InstrId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Axis(pub u8);

pub use dtype::Dtype as DType;

#[must_use]
pub fn is_block_scaled(dtype: DType) -> bool {
    matches!(dtype, DType::E4m3 | DType::E5m2)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CheckpointFormat {
    Safetensors,
    Gguf,
    Unknown,
    Zt,
    Npz,
    Pt,
    Hdf5,
    Onnx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendKind {
    Cuda,
    Metal,
    Vulkan,
    Wgpu,
    Xla,
    Cerebras,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuantScheme {
    None,
    Fp8E4M3,
    Fp8E5M2,
    Int8Symmetric,
    Int8Asymmetric,
    AwqInt4,
    GptqInt4,
    Mxfp4E2M1E8M0,
    MlxAffineU4,
    GgufQ4_0,
    GgufQ2K,
    GgufQ3K,
    GgufQ4K,
    GgufQ5_0,
    GgufQ5K,
    GgufQ8_0,
    Int4B8,
    /// Int4B8's 8-bit sibling: offset-binary byte codes `c` (`w = s·(c − 128)`)
    /// under one f16 gain a group, no offset plane.
    Int8B128,
    GgufQ6K,
    GgufQ4_1,
    GgufQ5_1,
    GgufIq4Nl,
    GgufIq4Xs,
    GgufMxfp4,
    GgufIq2Xxs,
    GgufIq2Xs,
    GgufIq2S,
    GgufIq3Xxs,
    GgufIq3S,
    /// Prism-private ternary block (`g128_t3_f16_n`, ggml type 143): 128 trits
    /// per block, one inline fp16 scale, no separate scales/biases plane. Served
    /// natively (decode-in-dot) rather than decoded-then-re-encoded.
    Ptq1_0,
    /// ggml's ternary block (`tq1_0`, ggml type 34): 256 trits per block under
    /// one inline fp16 scale. Its halves are PTQ1_0 blocks of the same scale,
    /// so it lands as PTQ1_0 by a transcode that keeps every weight.
    GgufTq1_0,
    /// NVFP4 as modelopt stores it: e2m1 codes under one e4m3 scale per 16,
    /// those under the f32 tensor scale of their row (`.global_scales`).
    Nvfp4E2M1E4M3,
    /// e4m3 codes under one f32 scale for the whole tensor (modelopt's
    /// per-tensor FP8).
    Fp8E4M3Tensor,
}

/// A block of one scheme landed as the blocks of another holding the same
/// weights: `in_bytes` read, `out_bytes` written by `block`.
#[derive(Clone, Copy)]
pub struct Transcode {
    pub in_bytes: usize,
    pub out_bytes: usize,
    pub block: fn(&[u8], &mut [u8]),
}

/// A block of one scheme landed as the codes of another and their factors:
/// `in_bytes` read, `code_bytes` codes and, for each of its `groups` groups of
/// codes, `factors` 16-bit factors (a gain, or a scale and a zero point)
/// written by `block`, each factor's groups in a run.
#[derive(Clone, Copy)]
pub struct Split {
    pub in_bytes: usize,
    pub code_bytes: usize,
    pub groups: usize,
    pub factors: usize,
    pub block: fn(&[u8], &mut [u8], &mut [[u8; 2]]),
}

impl QuantScheme {
    pub fn default_bits(self) -> u8 {
        match self {
            Self::Fp8E4M3Tensor => 8,
            Self::AwqInt4
            | Self::GptqInt4
            | Self::Mxfp4E2M1E8M0
            | Self::MlxAffineU4
            | Self::GgufQ4_0
            | Self::GgufQ4_1
            | Self::GgufQ4K
            | Self::GgufIq4Nl
            | Self::GgufIq4Xs
            | Self::GgufMxfp4
            | Self::Nvfp4E2M1E4M3
            | Self::Int4B8 => 4,
            Self::GgufQ2K | Self::GgufIq2Xxs | Self::GgufIq2Xs | Self::GgufIq2S => 2,
            // Ternary is ~1.6 bpw; the block rounds it to 2 for the bits field.
            Self::Ptq1_0 | Self::GgufTq1_0 => 2,
            Self::GgufQ3K | Self::GgufIq3Xxs | Self::GgufIq3S => 3,
            Self::GgufQ5_0 | Self::GgufQ5_1 | Self::GgufQ5K => 5,
            Self::GgufQ6K => 6,
            Self::Fp8E4M3
            | Self::Fp8E5M2
            | Self::Int8Symmetric
            | Self::Int8Asymmetric
            | Self::GgufQ8_0
            | Self::Int8B128
            | Self::None => 8,
        }
    }

    pub fn block_layout(self) -> Option<(u64, u64)> {
        let row = ztensor::vocab::gguf::row_of(gguf_name(self)?)?;
        Some((row.elems_per_block, row.block_bytes))
    }

    #[must_use]
    pub fn is_self_contained(self) -> bool {
        gguf_name(self).is_some()
    }

    /// Whether an import writes codes of `self` from a wide weight: the
    /// schemes the encoder quantizes to.
    #[must_use]
    pub fn encodes(self) -> bool {
        matches!(
            self,
            QuantScheme::MlxAffineU4
                | QuantScheme::Nvfp4E2M1E4M3
                | QuantScheme::Mxfp4E2M1E8M0
                | QuantScheme::Fp8E4M3
                | QuantScheme::Int8Symmetric
        )
    }

    /// Whether a block of `self` lands as `to` with every weight kept, its
    /// bytes rearranged rather than quantized again.
    #[must_use]
    pub fn transcodes_to(self, to: QuantScheme) -> bool {
        self.transcode_to(to).is_some()
    }

    /// How a block of `self` lands as `to` with every weight kept, where it
    /// does: the one place each transcoded pair is named.
    #[must_use]
    pub fn transcode_to(self, to: QuantScheme) -> Option<Transcode> {
        match (self, to) {
            (Self::GgufTq1_0, Self::Ptq1_0) => Some(Transcode {
                in_bytes: crate::codec::tq1_0::BLOCK_BYTES,
                out_bytes: 2 * crate::codec::ptq1_0::BLOCK_BYTES,
                block: crate::codec::tq1_0::transcode_to_ptq1_0,
            }),
            _ => None,
        }
    }

    /// How a block of `self` lands as the codes of `to` and their factors,
    /// every code kept: the one place each split pair is named. An affine
    /// `to` is 4 bits in groups of 32 ([`QuantSpec::splits_to`]).
    #[must_use]
    pub fn split_to(self, to: QuantScheme) -> Option<Split> {
        match (self, to) {
            (Self::GgufQ4_0, Self::Int4B8) => Some(Split {
                in_bytes: crate::codec::gguf_split::Q4_0_BYTES,
                code_bytes: crate::codec::gguf_split::GROUP / 2,
                groups: 1,
                factors: 1,
                block: crate::codec::gguf_split::q4_0,
            }),
            (Self::GgufQ4_1, Self::MlxAffineU4) => Some(Split {
                in_bytes: crate::codec::gguf_split::Q4_1_BYTES,
                code_bytes: crate::codec::gguf_split::GROUP / 2,
                groups: 1,
                factors: 2,
                block: crate::codec::gguf_split::q4_1,
            }),
            (Self::GgufQ4K, Self::MlxAffineU4) => Some(Split {
                in_bytes: crate::codec::gguf_split::Q4_K_BYTES,
                code_bytes: 8 * crate::codec::gguf_split::GROUP / 2,
                groups: 8,
                factors: 2,
                block: crate::codec::gguf_split::q4_k,
            }),
            (Self::GgufQ8_0, Self::Int8B128) => Some(Split {
                in_bytes: crate::codec::gguf_split::Q8_0_BYTES,
                code_bytes: crate::codec::gguf_split::GROUP,
                groups: 1,
                factors: 1,
                block: crate::codec::gguf_split::q8_0,
            }),
            _ => None,
        }
    }

    pub fn default_group_size(self) -> u32 {
        match self {
            Self::AwqInt4
            | Self::GptqInt4
            | Self::Mxfp4E2M1E8M0
            | Self::Int4B8
            | Self::Int8B128 => 32,
            Self::MlxAffineU4 => 64,
            Self::GgufQ4_0
            | Self::GgufQ4_1
            | Self::GgufQ4K
            | Self::GgufQ5_0
            | Self::GgufQ5_1
            | Self::GgufQ5K
            | Self::GgufIq4Nl
            | Self::GgufIq4Xs
            | Self::GgufMxfp4 => 32,
            Self::GgufQ2K | Self::GgufQ3K | Self::GgufQ6K | Self::Nvfp4E2M1E4M3 => 16,
            Self::Ptq1_0 => 128,
            Self::GgufTq1_0 => 256,
            Self::GgufIq2Xxs
            | Self::GgufIq2Xs
            | Self::GgufIq2S
            | Self::GgufIq3Xxs
            | Self::GgufIq3S => 32,
            Self::Fp8E4M3
            | Self::Fp8E4M3Tensor
            | Self::Fp8E5M2
            | Self::Int8Symmetric
            | Self::Int8Asymmetric
            | Self::GgufQ8_0
            | Self::None => 1,
        }
    }
}

pub use dtype::{TILED_BAND, TILED_STEP};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RepackLayout {
    MarlinMxfp4Weight,
    MarlinMxfp4Scale,
    TiledAffineU4Weight,
    TiledAffineFactor,
    /// AWQ's `qweight`: `[rows, cols / 8]` 32-bit words, each eight
    /// neighbours along its row in the nibble order 0, 2, 4, 6, 1, 3, 5, 7,
    /// landed transposed as `[cols, rows]` 4-bit codes, two a byte, the low
    /// nibble first.
    AwqU4Codes,
    /// AWQ's `qzeros`, its words as `qweight`'s, landed transposed as
    /// `[cols, rows]` bytes, one zero a byte.
    AwqU4Zeros,
    /// GPTQ's `qweight`: `[rows / 8, cols]` 32-bit words, each eight
    /// neighbours down its column, the low nibble first, landed transposed as
    /// `[cols, rows]` 4-bit codes, two a byte.
    GptqU4Codes,
    /// GPTQ's `qzeros`: `[rows, cols / 8]` words, each eight neighbours along
    /// its row, the low nibble first, landed transposed as `[cols, rows]`
    /// bytes.
    GptqU4Zeros,
    /// `[rows, cols]` landed as `[cols, rows]`, element by element.
    Transposed,
    /// `[batch, rows, cols]` planes of `from` (f32, bf16 or f16) resized
    /// to `[batch, target_rows, target_cols]` f32 as torch's
    /// `F.interpolate(mode="bicubic", align_corners=False)` resizes them
    /// ([`crate::bicubic`]), the values read at f32; `antialias`, as
    /// with `antialias=True`.
    Bicubic {
        from: DType,
        antialias: bool,
    },
}

impl RepackLayout {
    /// The rectangle a transposing layout reads its `[a, b]` operand as,
    /// codes counted one by one; `None` for a layout that keeps its rows.
    #[must_use]
    pub fn transposes(self, a: i64, b: i64) -> Option<(i64, i64)> {
        match self {
            Self::AwqU4Codes | Self::AwqU4Zeros | Self::GptqU4Zeros => Some((a, b * 8)),
            Self::GptqU4Codes => Some((a * 8, b)),
            Self::Transposed => Some((a, b)),
            Self::MarlinMxfp4Weight
            | Self::MarlinMxfp4Scale
            | Self::TiledAffineU4Weight
            | Self::TiledAffineFactor
            | Self::Bicubic { .. } => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RepackSpec {
    pub layout: RepackLayout,
    pub batch: u32,
    pub source_rows: u32,
    pub target_rows: u32,
    pub source_cols: u32,
    pub target_cols: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantSpec {
    pub scheme: QuantScheme,
    pub logical_dtype: DType,
    pub bits_per_element: u8,
    pub group_size: u32,
    pub channel_axis: Option<Axis>,
}

impl QuantSpec {
    pub fn normalized(mut self) -> Self {
        if self.bits_per_element == 0 {
            self.bits_per_element = self.scheme.default_bits();
        }
        if self.group_size == 0 {
            self.group_size = self.scheme.default_group_size();
        }
        self
    }

    pub fn dense_element_bytes(&self) -> Option<u64> {
        if self.scheme.is_self_contained() {
            return None;
        }
        let bits = self.normalized_bits();
        if bits.is_multiple_of(8) {
            Some(u64::from(bits / 8))
        } else {
            None
        }
    }

    pub fn block_layout(&self) -> Option<(u64, u64)> {
        self.scheme.block_layout()
    }

    /// Whether a block of `self` lands as the codes of `to` and their
    /// factors, as they are, rather than quantized again.
    #[must_use]
    pub fn splits_to(&self, to: &QuantSpec) -> bool {
        self.scheme.split_to(to.scheme).is_some()
            && self.normalized_bits() == to.normalized_bits()
            && to.normalized_group_size() == crate::codec::gguf_split::GROUP as u32
    }

    /// Whether `to` holds the affine codes of `self` as they are, each in
    /// more bits, under the same scale and bias a group: every weight kept.
    #[must_use]
    pub fn widens_to(&self, to: &QuantSpec) -> bool {
        self.scheme == QuantScheme::MlxAffineU4
            && to.scheme == QuantScheme::MlxAffineU4
            && self.normalized_group_size() == to.normalized_group_size()
            && self.normalized_group_size().is_multiple_of(8)
            && self.normalized_bits() < to.normalized_bits()
            && matches!(to.normalized_bits(), 4 | 8)
    }

    pub fn normalized_bits(&self) -> u8 {
        if self.bits_per_element == 0 {
            self.scheme.default_bits()
        } else {
            self.bits_per_element
        }
    }

    pub fn normalized_group_size(&self) -> u32 {
        if self.group_size == 0 {
            self.scheme.default_group_size()
        } else {
            self.group_size
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Encoding {
    Raw(DType),
    Quant(QuantSpec),
}

impl Encoding {
    pub fn dtype(&self) -> DType {
        match self {
            Encoding::Raw(dtype) => *dtype,
            Encoding::Quant(spec) => spec.logical_dtype,
        }
    }
}

pub fn normalize_encoding(encoding: &Encoding) -> Encoding {
    match encoding {
        Encoding::Raw(dtype) => Encoding::Raw(*dtype),
        Encoding::Quant(spec) => Encoding::Quant(spec.clone().normalized()),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Visibility {
    #[default]
    Public,
    Internal,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDecl {
    pub id: TensorId,
    pub name: String,
    pub shape: Vec<i64>,
    pub encoding: Encoding,
    pub alignment: u32,
    #[serde(default, skip_serializing_if = "Visibility::is_public")]
    pub visibility: Visibility,
}

impl Visibility {
    pub fn is_public(&self) -> bool {
        matches!(self, Visibility::Public)
    }
}

impl TensorDecl {
    pub fn dtype(&self) -> DType {
        self.encoding.dtype()
    }
}

#[must_use]
pub fn rectangle(shape: &[i64]) -> Option<(i64, i64)> {
    let (&cols, lead) = shape.split_last()?;
    if lead.is_empty() {
        return None;
    }
    let rows = lead
        .iter()
        .try_fold(1i64, |acc, dim| acc.checked_mul(*dim))?;
    Some((rows, cols))
}

#[must_use]
pub fn grouped_shape(lead: &[i64], groups: i64) -> Vec<i64> {
    let mut shape = lead.to_vec();
    shape.push(groups);
    shape
}

pub fn tensor_nbytes(shape: &[i64], element_bytes: u64) -> Option<u64> {
    tensor_elements(shape)?.checked_mul(element_bytes)
}

pub fn tensor_elements(shape: &[i64]) -> Option<u64> {
    let mut elements = 1u64;
    for dim in shape {
        let dim = u64::try_from(*dim).ok()?;
        elements = elements.checked_mul(dim)?;
    }
    Some(elements)
}

pub fn encoding_dense_element_bytes(encoding: &Encoding) -> Option<u64> {
    match encoding {
        Encoding::Raw(dtype) => Some(dtype.bytes_ceil()),
        Encoding::Quant(spec) => spec.dense_element_bytes(),
    }
}

pub fn encoding_nbytes(shape: &[i64], encoding: &Encoding) -> Option<u64> {
    match encoding {
        Encoding::Raw(dtype) => tensor_nbytes(shape, dtype.bytes_ceil()),
        Encoding::Quant(spec) => {
            let spec = spec.clone().normalized();
            if let Some((block_elements, block_bytes)) = spec.block_layout() {
                let elements = tensor_elements(shape)?;
                return elements.div_ceil(block_elements).checked_mul(block_bytes);
            }
            if let Some(element_bytes) = spec.dense_element_bytes() {
                return tensor_nbytes(shape, element_bytes);
            }
            let elements = tensor_elements(shape)?;
            let bits = elements.checked_mul(u64::from(spec.bits_per_element))?;
            Some(bits.div_ceil(8))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantGranularity {
    PerChannel,
    PerGroup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScaleForm {
    RawE8M0,
    F32Factors,
    Bf16AffineFactors,
    /// One e4m3 scale per group under its row's f32 tensor scale; the
    /// attachment's second companion (`zero_point_tensor`) is the plane of
    /// tensor scales, one per row.
    E4m3TensorScaled,
    /// One f32 scale for the whole tensor, a scalar plane.
    F32Tensor,
    /// One f16 gain per group of offset-binary codes, no offset plane
    /// (`w = s·(c − 2^(bits−1))`).
    F16Gains,
}
