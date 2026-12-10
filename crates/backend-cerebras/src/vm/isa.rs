//! The VM's instructions: `[op | sub << 8 | dtype << 16, d, a, b, c, imm]`, `d` the register
//! written, `a`, `b`, `c` the registers read, a register of one lane broadcast to the others.

/// One instruction.
pub type Instr = [u32; 6];

/// A register's or a bank slot's element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Ty {
    F32 = 0,
    /// f32 rounded to bf16 on every store.
    Bf16 = 1,
    Bool = 2,
    I32 = 3,
    U32 = 4,
}

impl Ty {
    #[must_use]
    pub fn of(dtype: eta_ir::Dtype) -> Option<Ty> {
        Some(match dtype {
            eta_ir::Dtype::F32 => Ty::F32,
            eta_ir::Dtype::Bf16 => Ty::Bf16,
            eta_ir::Dtype::Bool => Ty::Bool,
            eta_ir::Dtype::I32 => Ty::I32,
            eta_ir::Dtype::U32 => Ty::U32,
            _ => return None,
        })
    }

    #[must_use]
    pub fn float(self) -> bool {
        matches!(self, Ty::F32 | Ty::Bf16)
    }

    fn from_bits(bits: u32) -> Ty {
        match bits {
            0 => Ty::F32,
            1 => Ty::Bf16,
            2 => Ty::Bool,
            3 => Ty::I32,
            _ => Ty::U32,
        }
    }
}

/// The opcodes.
pub mod op {
    /// `d` = bank slot `imm`.
    pub const LOAD: u8 = 1;
    /// bank slot `imm` = `a`.
    pub const STORE: u8 = 2;
    /// `d` = the 32 bits `imm`, as `d`'s type.
    pub const CONST: u8 = 3;
    /// `d` = sub(`a`): [`super::map`].
    pub const MAP: u8 = 4;
    /// `d` = `a` sub `b`: [`super::bin`].
    pub const BIN: u8 = 5;
    /// `d` = `a` sub `b`, a bool: [`super::cmp`].
    pub const CMP: u8 = 6;
    /// `d` = `a` and / or `b`; not `a`: [`super::logic`].
    pub const LOGIC: u8 = 7;
    /// `d` = `a` ? `b` : `c`.
    pub const SEL: u8 = 8;
    /// `d` = sub over `a`'s lanes, one lane: [`super::red`].
    pub const RED: u8 = 9;
    /// `d` = the lanes of `a` sub keeps, `b` its payload: [`super::piv`].
    pub const PIV: u8 = 10;
    /// `d` = argmax over `keep b ? a * c + gumbel(state imm) : -inf`.
    pub const GARG: u8 = 11;
    /// `d` = `a` with lane `b` plus `c`.
    pub const SCAT: u8 = 12;
    /// `d` = 0, 1, .. (`imm` lanes).
    pub const IOTA: u8 = 13;
    /// `d` = the running sub of each `imm`-lane row of `a`: [`super::scan`].
    pub const SCAN: u8 = 14;
    /// `d` = the `imm` largest of each `c`-lane row of `a` (`c` a count, no register), in
    /// descending order, ties by id: their values (sub 0) or ids (sub 1).
    pub const SORT: u8 = 15;
    /// `d` = `a`, `imm` rows by `lanes / imm`, transposed.
    pub const XPOSE: u8 = 16;
    /// `d` = `a` broadcast: `aux[imm]` dims, then per dim its stride in `d` and in `a` (0 where
    /// `a` repeats along it).
    pub const BCAST: u8 = 17;
    /// `d` = `a` (m by `imm`) times `b` (`imm` by n).
    pub const MATMUL: u8 = 18;
    /// `d` = `a` gathered at `b`: [`super::gath`], `imm` the lanes a row (an id out of range 0).
    pub const GATH: u8 = 19;
    /// `d` = `a` with lane `j` of each `imm`-lane row -inf where bit `j` of the words `b` is 0.
    pub const MASKW: u8 = 20;
    /// `d` = per position in `a`, `imm` keys: [`super::wmask`], `b` the window, `c` the sink
    /// (counts, no registers).
    pub const WMASK: u8 = 21;
    /// `d` = `imm` lanes of noise: [`super::rng`], keyed by the state `a` or, `ambient`, by
    /// stream `c` (a count).
    pub const RNG: u8 = 22;
}

pub mod scan {
    pub const SUM: u8 = 0;
    pub const PROD: u8 = 1;
}

pub mod gath {
    /// `imm`-lane rows of `a` at the row ids `b`.
    pub const ROWS: u8 = 0;
    /// Row `i` of `a`'s lane `b[i]`.
    pub const LANE: u8 = 1;
}

pub mod wmask {
    /// key <= position.
    pub const CAUSAL: u8 = 0;
    /// And key + window > position.
    pub const SLIDING: u8 = 1;
    /// And key < sink or key + window > position.
    pub const SINK: u8 = 2;
}

pub mod rng {
    pub const UNIFORM: u8 = 0;
    pub const GUMBEL: u8 = 1;
    pub const NORMAL: u8 = 2;
    /// Or'd in: by stream, not a state.
    pub const AMBIENT: u8 = 8;
}

pub mod map {
    pub const EXP: u8 = 0;
    pub const LOG: u8 = 1;
    pub const NEG: u8 = 2;
    /// To `d`'s type.
    pub const CAST: u8 = 3;
    pub const RECIP: u8 = 4;
    pub const SIN: u8 = 5;
    pub const COS: u8 = 6;
    pub const SQRT: u8 = 7;
    pub const RSQRT: u8 = 8;
    pub const ABS: u8 = 9;
    pub const SIGN: u8 = 10;
}

pub mod bin {
    pub const ADD: u8 = 0;
    pub const SUB: u8 = 1;
    pub const MUL: u8 = 2;
    pub const DIV: u8 = 3;
    pub const MAX: u8 = 4;
    pub const MIN: u8 = 5;
    pub const REM: u8 = 6;
}

pub mod cmp {
    pub const GT: u8 = 0;
    pub const GE: u8 = 1;
    pub const EQ: u8 = 2;
    pub const NE: u8 = 3;
    pub const LT: u8 = 4;
    pub const LE: u8 = 5;
}

pub mod logic {
    pub const AND: u8 = 0;
    pub const OR: u8 = 1;
    pub const NOT: u8 = 2;
}

pub mod red {
    pub const SUM: u8 = 0;
    pub const MAX: u8 = 1;
    pub const MIN: u8 = 2;
    pub const ARGMAX: u8 = 3;
}

pub mod piv {
    /// The `b` largest, ties kept.
    pub const RANK: u8 = 0;
    /// The largest whose exclusive mass is under `b`.
    pub const MASS: u8 = 1;
    /// Those at least `b`.
    pub const PROB: u8 = 2;
    /// [`MASS`] over `a` normalized: the largest whose exclusive mass is under `b` times the
    /// row's sum (lowering's for a `MASS` of `a / sum(a)`, the sum and the quotient dropped).
    pub const RELMASS: u8 = 3;
}

pub mod scat {
    pub const ADD: u8 = 0;
    pub const SET: u8 = 1;
}

/// An instruction's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fields {
    pub op: u8,
    pub sub: u8,
    pub ty: Ty,
    pub d: u32,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub imm: u32,
}

impl Fields {
    #[must_use]
    pub fn encode(self) -> Instr {
        [
            u32::from(self.op) | u32::from(self.sub) << 8 | (self.ty as u32) << 16,
            self.d,
            self.a,
            self.b,
            self.c,
            self.imm,
        ]
    }

    #[must_use]
    pub fn decode(i: &Instr) -> Fields {
        Fields {
            op: (i[0] & 0xff) as u8,
            sub: (i[0] >> 8 & 0xff) as u8,
            ty: Ty::from_bits(i[0] >> 16 & 0xff),
            d: i[1],
            a: i[2],
            b: i[3],
            c: i[4],
            imm: i[5],
        }
    }
}

/// A register or a bank slot: its type and lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decl {
    pub ty: Ty,
    pub lanes: u32,
}

/// A bank slot: the channel it holds, as the program reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub channel: u32,
    pub decl: Decl,
}

/// A lowered pass: register 0 the logits row, the token the register `token` ends holding.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub regs: Vec<Decl>,
    pub bank: Vec<Slot>,
    pub code: Vec<Instr>,
    /// Words the code's shapes need (a broadcast's strides).
    pub aux: Vec<u32>,
    pub token: u32,
}
