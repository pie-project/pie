//! Features usable by this process on every core eligible to run the code.
//! The CPU decoding a checkpoint can be a different machine.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Target {
    X86_64 {
        avx2: bool,
        fma: bool,
        avx512f: bool,
        avx512bf16: bool,
    },
    Aarch64 {
        neon: bool,
        dot_product: bool,
        bf16: bool,
        sve_bits: Option<u32>,
    },
}
