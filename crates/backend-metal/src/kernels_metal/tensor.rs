use dtype::Dtype;

use crate::kernels_metal::encode::ArgValue;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub buf: u32,

    pub rows: u32,

    pub width: u32,

    pub dtype: Dtype,
}

impl Tensor {
    #[must_use]
    pub const fn new(buf: u32, rows: u32, width: u32, dtype: Dtype) -> Self {
        Self {
            buf,
            rows,
            width,
            dtype,
        }
    }

    #[must_use]
    pub const fn arg(self) -> ArgValue {
        ArgValue::Buffer(self.buf)
    }

    #[must_use]
    pub const fn arg_mut(self) -> ArgValue {
        ArgValue::BufferMut(self.buf)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaggedTensor {
    pub data: Tensor,

    pub indptr: Tensor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPool {
    pub keys: Tensor,

    pub values: Tensor,

    pub page_indices: Tensor,

    pub page_indptr: Tensor,

    pub page_size: i32,

    pub seq_stride: u64,

    pub head_stride: u64,

    /// Whether attention reads this pool through the 8-bit kernels: the
    /// load's `kernel.sdpa.kv_q8`.
    pub q8: bool,

    /// Bytes from one page to the next, keys then values
    /// (`kernels/prim/kv_page.h`). Each plane's tensor is bound at its rows
    /// of page 0 (a layer's offset into a page is the binding's offset).
    pub page_stride: [u64; 2],
}

/// The plane offset every paged kernel takes after the page strides: always
/// 0, since a pool binds each plane at its offset into a page
/// (`setBuffer:offset:`). A runtime offset applied inside the kernels cost
/// paged decode attention ~1.4% of a gemma-4-e4b decode token (M1 Max).
pub const PLANE_AT_BINDING: u64 = 0;

impl KvPool {
    /// The page stride of a plane that is its own run of `page_size`-row
    /// pages, each row `plane.width` wide (a packed 4-bit row is a block of
    /// `head_dim / 2 + 2` bytes a head).
    #[must_use]
    pub fn dense_page_stride(plane: Tensor, page_size: i32, head_dim: u64) -> u64 {
        let width = u64::from(plane.width);
        let row = match plane.dtype {
            Dtype::KvU4 if head_dim != 0 => width / head_dim * (head_dim / 2 + 2),
            dtype => width * dtype.bits() / 8,
        };
        row * u64::from(page_size.unsigned_abs())
    }

    /// This pool with each plane its own run of `page_size`-row pages from
    /// the plane's origin: the layout every pool had before page strides.
    #[must_use]
    pub fn paged_densely(self) -> Self {
        Self {
            page_stride: [
                Self::dense_page_stride(self.keys, self.page_size, self.head_stride),
                Self::dense_page_stride(self.values, self.page_size, self.head_stride),
            ],
            ..self
        }
    }

    /// The four arguments every paged kernel takes last: each plane's page
    /// stride, then each plane's offset ([`PLANE_AT_BINDING`]).
    #[must_use]
    pub fn page_args(&self) -> [ArgValue; 4] {
        [
            ArgValue::Usize(self.page_stride[0]),
            ArgValue::Usize(self.page_stride[1]),
            ArgValue::Usize(PLANE_AT_BINDING),
            ArgValue::Usize(PLANE_AT_BINDING),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentPool {
    pub state: Tensor,

    /// A chunk id per piece of each lane's record: `[lanes, pieces]`.
    pub slots: Tensor,

    pub conv_state: Tensor,

    pub new_conv_state: Tensor,

    /// The bank's segment table, a [`StateMap`]'s [`StateMap::words`] in
    /// u64; every state kernel addresses the bank through it.
    pub segments: Tensor,
}

/// How a fixed state bank is laid out over its segments
/// (`kernels/prim/state_map.h`): a record's ids name a slot each, a slot
/// sits in a chunk, a chunk in a segment, and every count is in elements of
/// the bank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateMap {
    /// Elements from one slot of a chunk to the next.
    pub slot_stride: u64,
    /// Slots one chunk holds.
    pub chunk_slots: u32,
    /// Elements from one chunk of a segment to the next.
    pub chunk_stride: u64,
    /// Chunks one segment holds.
    pub seg_chunks: u32,
    /// Atoms (heads, channels or frames) one piece of a record holds.
    pub piece_atoms: u32,
    /// Pieces one record is cut into.
    pub pieces: u32,
    /// Each segment's first element in its own buffer, from the bank's
    /// place there: the first segment is the bank's own buffer, one past it
    /// lies in a buffer a kernel reaches through that buffer's address
    /// (`state_map.h`'s `pie_state_bank`).
    pub bases: Vec<u64>,
}

/// The word a kernel divides by `d` with (`pie_div` in
/// `kernels/prim/state_map.h`): a multiply-high and two shifts in place of
/// a division (the round-up method; exact for every `u32` dividend). Low 32
/// bits the multiplier, then the two shifts a byte each.
#[must_use]
pub fn divisor_word(d: u32) -> u64 {
    let d = d.max(1);
    // ceil(log2(d)), 0 for 1.
    let l = 32 - (d - 1).leading_zeros();
    let m = ((((1u64 << l) - u64::from(d)) << 32) / u64::from(d)) as u32 as u64 + 1;
    let (sh1, sh2) = (l.min(1), l.saturating_sub(1));
    (m & 0xffff_ffff) | (u64::from(sh1) << 32) | (u64::from(sh2) << 40)
}

impl StateMap {
    /// Ulongs before the segment bases.
    pub const HEAD: usize = 9;

    /// The layout every bank had before segments: slot `id` at
    /// `id * stride`, one piece a record, one segment.
    #[must_use]
    pub fn whole(stride: u64) -> Self {
        Self {
            slot_stride: stride,
            chunk_slots: 1,
            chunk_stride: stride,
            seg_chunks: u32::MAX,
            piece_atoms: u32::MAX,
            pieces: 1,
            bases: vec![0],
        }
    }

    /// The table a kernel reads.
    #[must_use]
    pub fn words(&self) -> Vec<u64> {
        let mut words = vec![
            self.slot_stride,
            u64::from(self.chunk_slots),
            self.chunk_stride,
            u64::from(self.seg_chunks),
            u64::from(self.piece_atoms),
            u64::from(self.pieces),
            divisor_word(self.chunk_slots),
            divisor_word(self.seg_chunks),
            divisor_word(self.piece_atoms),
        ];
        words.extend_from_slice(&self.bases);
        words
    }

    /// The table's bytes, little-endian as the device reads them.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        self.words().iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// The first element of the slot `id` names in its segment's buffer,
    /// as the kernels find it ([`StateMap::segment`] names the buffer).
    #[must_use]
    pub fn slot(&self, id: u32) -> u64 {
        let chunk = id / self.chunk_slots;
        let seg = (chunk / self.seg_chunks) as usize;
        self.bases[seg]
            + u64::from(chunk % self.seg_chunks) * self.chunk_stride
            + u64::from(id % self.chunk_slots) * self.slot_stride
    }

    /// The segment, a buffer of the pool, the slot `id` names lies in.
    #[must_use]
    pub fn segment(&self, id: u32) -> usize {
        (id / self.chunk_slots / self.seg_chunks) as usize
    }

    /// The first element of atom `atom` (atoms outermost, `atom_elems`
    /// each) of the record whose piece ids are `ids`.
    #[must_use]
    pub fn atom(&self, ids: &[u32], atom: u32, atom_elems: u64) -> u64 {
        self.slot(ids[(atom / self.piece_atoms) as usize])
            + u64::from(atom % self.piece_atoms) * atom_elems
    }

    /// Whether this is [`StateMap::whole`]'s layout, which needs no piece
    /// table of its own.
    #[must_use]
    pub fn is_whole(&self) -> bool {
        *self == Self::whole(self.slot_stride)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bank {
    pub codes: Tensor,

    pub mpp_codes: Option<Tensor>,

    pub scales: Tensor,

    pub biases: Option<Tensor>,

    /// An NVFP4 bank's tensor scales: one f32 a row of codes, under every
    /// e4m3 scale of that row (a bank's experts keep their own). `None` for
    /// every other bank.
    pub gains: Option<Tensor>,

    pub group: u32,

    pub bits: u32,

    /// The row stride of `codes` in columns: `codes.width` for a whole bank,
    /// more for a view over the leading columns of a wider one. Scales and
    /// biases follow it at `ld / group` per row.
    pub ld: u32,
}

/// How a quantized bank's codes read: each format's code, block and scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankFormat {
    /// Unsigned codes times a bf16 scale plus a bf16 zero point a group.
    Affine,
    /// OCP MXFP4: e2m1 codes, two a byte, under an e8m0 exponent a 32.
    Mxfp4,
    /// NVFP4: e2m1 codes, two a byte, under an e4m3 scale a 16, each scale
    /// under its row's f32 tensor scale ([`Bank::gains`]).
    Nvfp4,
    /// OCP MXFP8: e4m3 codes, one a byte, under an e8m0 exponent a 32.
    Mxfp8,
    /// Block FP8: e4m3 codes, one a byte, under one f32 factor a tile of 128
    /// rows by 128 codes.
    TileFp8,
    /// E4m3 codes under one f32 factor a 128 along each row.
    RowFp8,
    /// E4m3 codes under one e8m0 exponent a tile of 128 rows by 128 codes.
    Fp8b128,
    /// E4m3 codes under one e8m0 exponent a tile of 32 rows by 32 codes.
    Fp8b32,
}

impl BankFormat {
    /// The number the block kernels know this format by (`linear/fp_codes.h`);
    /// `None` of affine codes, which their group and width tell apart.
    #[must_use]
    pub const fn block(self) -> Option<u32> {
        match self {
            Self::Affine => None,
            Self::Mxfp4 => Some(1),
            Self::Nvfp4 => Some(2),
            Self::Mxfp8 => Some(3),
            Self::TileFp8 => Some(4),
            Self::RowFp8 => Some(7),
            Self::Fp8b128 => Some(8),
            Self::Fp8b32 => Some(9),
        }
    }
}

impl Bank {
    #[must_use]
    pub const fn affine(&self) -> bool {
        self.biases.is_some()
    }

    /// The format of this bank's codes, by its planes: zero points make it
    /// affine, tensor scales NVFP4; e8m0 exponents a 32 make it MXFP4 at four
    /// bits and MXFP8 at eight, or FP8 in square blocks where a row of them covers
    /// several of the codes'; f32 factors a 128 make it block FP8, or row FP8 where
    /// each row has its own. `None` for a bank of no format a kernel reads.
    #[must_use]
    pub fn format(&self) -> Option<BankFormat> {
        let exponents = matches!(self.scales.dtype, Dtype::E8m0 | Dtype::U8);
        // (a routed bank's planes may lie an expert a row: as wide as its codes)
        let own = self.scales.rows == self.codes.rows
            && self.scales.width == self.codes.width.div_ceil(self.group.max(1));
        match (self.biases, self.gains, self.group, self.bits) {
            (Some(_), None, _, _) => Some(BankFormat::Affine),
            (None, Some(_), 16, 4) if self.scales.dtype == Dtype::E4m3 => Some(BankFormat::Nvfp4),
            (None, None, 32, 4) if exponents => Some(BankFormat::Mxfp4),
            (None, None, 32, 8) if exponents && own => Some(BankFormat::Mxfp8),
            (None, None, 32, 8) if exponents => Some(BankFormat::Fp8b32),
            (None, None, 128, 8) if exponents => Some(BankFormat::Fp8b128),
            (None, None, 128, 8) if self.scales.dtype == Dtype::F32 => Some(match own {
                true => BankFormat::RowFp8,
                false => BankFormat::TileFp8,
            }),
            _ => None,
        }
    }
}
