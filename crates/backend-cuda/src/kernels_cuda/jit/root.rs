use core::fmt;

use crate::kernels_cuda::source::{self, DEVICE_HEADERS, Header};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Toolchain {
    pub major: u32,
    pub minor: u32,
}

impl Toolchain {
    pub const ANY: Self = Self { major: 0, minor: 0 };

    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    #[must_use]
    pub const fn is_any(self) -> bool {
        self.major == 0 && self.minor == 0
    }

    #[must_use]
    pub const fn met_by(self, have: Self) -> bool {
        have.major > self.major || (have.major == self.major && have.minor >= self.minor)
    }
}

impl fmt::Display for Toolchain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_any() {
            f.write_str("any")
        } else {
            write!(f, "{}.{}", self.major, self.minor)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Root {
    pub name: &'static str,
    pub text: &'static str,
    pub file: &'static str,
    pub options: &'static [&'static str],
    pub floor: Toolchain,
    /// Compiled for the device's arch-specific target (`sm_100a`), not the
    /// plain one: tcgen05, TMEM and the block-scaled MMAs exist only there,
    /// and a cubin built for it loads on that exact chip alone.
    pub specific: bool,
    /// Compiled for the arch-specific target where the chip has tcgen05
    /// (its instructions behind the target's feature macros), the plain one
    /// elsewhere.
    pub tcgen05_twin: bool,
}

const CONFIGURED: &[(&str, &[&str], Toolchain)] = &[
    (
        "attn/mla/decode_sm80.cu",
        &["--device-as-default-execution-space"],
        Toolchain::ANY,
    ),
    ("collective/all_reduce.cu", &[], Toolchain::ANY),
    (
        "attn/merge.cu",
        &["--device-as-default-execution-space"],
        Toolchain::ANY,
    ),
    (
        "attn/fa2.cu",
        &["--device-as-default-execution-space"],
        Toolchain::ANY,
    ),
    (
        "linear/moe/select_fp4_sm120.cu",
        &["--device-as-default-execution-space"],
        Toolchain::ANY,
    ),
];

/// The units compiled for the arch-specific target, each with the NVRTC
/// that first spells everything it asks of it (`.block16` is 12.9's).
const SPECIFIC: &[(&str, Toolchain)] = &[
    ("linear/gemm_sm100.cu", Toolchain::new(12, 9)),
    ("attn/prefill_sm100.cu", Toolchain::new(12, 9)),
    ("attn/compressed/prefill_sm100.cu", Toolchain::new(12, 9)),
    ("attn/index/logits_sm100.cu", Toolchain::new(12, 9)),
    ("attn/index/logits_fp4_sm100.cu", Toolchain::new(12, 9)),
    ("attn/mla/sparse_sm100.cu", Toolchain::new(12, 9)),
    ("ssm/gdn_chunk_sm100.cu", Toolchain::new(12, 9)),
    ("linear/moe/select_fp4_sm100.cu", Toolchain::new(12, 9)),
    ("linear/moe/route_sm100.cu", Toolchain::new(12, 9)),
    ("linear/moe/mega_sm100.cu", Toolchain::new(12, 9)),
    ("elemwise/hc_sm100.cu", Toolchain::new(12, 9)),
    ("linear/moe/select_sm90.cu", Toolchain::ANY),
    ("linear/moe/select_fp4_sm120.cu", Toolchain::new(12, 9)),
    ("linear/w8a16_sm90.cu", Toolchain::ANY),
    ("attn/mla/sparse_sm90.cu", Toolchain::ANY),
    ("attn/prefill_sm90.cu", Toolchain::ANY),
    ("linear/moe/select_fp8_sm120.cu", Toolchain::new(12, 9)),
];

/// The units compiled for the arch-specific target on a tcgen05 chip and the
/// plain one elsewhere: the per-route NVFP4 quant's e2m1 conversion.
const TCGEN05_TWIN: &[&str] = &["linear/act_quant.cu"];

const fn specific_for(file: &str) -> Option<Toolchain> {
    let mut i = 0;
    while i < SPECIFIC.len() {
        let (name, floor) = SPECIFIC[i];
        if source::str_eq(name, file) {
            return Some(floor);
        }
        i += 1;
    }
    None
}

const fn configured_for(file: &str) -> (&'static [&'static str], Toolchain) {
    let mut i = 0;
    while i < CONFIGURED.len() {
        let (name, options, floor) = CONFIGURED[i];
        if source::str_eq(name, file) {
            return (options, floor);
        }
        i += 1;
    }
    (&[], Toolchain::ANY)
}

impl Root {
    #[must_use]
    pub fn of(file: &'static str) -> Option<Self> {
        let text = source::text_of(file)?;
        let name = file
            .strip_suffix(".cuh")
            .or_else(|| file.strip_suffix(".cu"))?;
        let (options, floor) = configured_for(file);
        let (specific, floor) = specific_for(file).map_or((false, floor), |floor| (true, floor));
        let tcgen05_twin = TCGEN05_TWIN.contains(&file);
        Some(Self {
            name,
            text,
            file,
            options,
            floor,
            specific,
            tcgen05_twin,
        })
    }

    /// A unit the crate does not carry: source generated at run time (a
    /// synthesized row kernel, `crate::kernels_cuda::synth`), compiled for the plain
    /// target with the carried headers, and cached on disk like a carried
    /// one. `file` names it as a carried unit's path would (`synth/….cu`).
    #[must_use]
    pub fn generated(file: &'static str, text: &'static str) -> Self {
        Self {
            name: file.strip_suffix(".cu").unwrap_or(file),
            text,
            file,
            options: &[],
            floor: Toolchain::ANY,
            specific: false,
            tcgen05_twin: false,
        }
    }

    #[must_use]
    pub const fn arch_specific(mut self) -> Self {
        self.specific = true;
        self
    }

    /// The target this unit compiles for on a device whose plain target is
    /// `arch` (with tcgen05 where `tcgen05`): that one, or its arch-specific
    /// twin when the unit asks for it. `None` when the unit asks and the
    /// device has no twin.
    #[must_use]
    pub fn target(&self, arch: &str, tcgen05: bool) -> Option<String> {
        if self.specific || (self.tcgen05_twin && tcgen05) {
            specific_of(arch)
        } else {
            Some(arch.to_owned())
        }
    }

    #[must_use]
    pub fn header_set(&self) -> &'static [Header] {
        DEVICE_HEADERS
    }

    /// The disk cache's name for `instantiation` of this unit on `arch`:
    /// everything the compiled image depends on, the NVRTC that compiles
    /// it by its exact version (another NVRTC builds another image, so an
    /// upgrade compiles again, never reuses what the last one built).
    #[must_use]
    pub fn key(&self, instantiation: &str, arch: &str) -> String {
        format!(
            "jit/{}/{arch}/{FLOAT_CONTRACT}/{}/nvrtc>={}/nvrtc{}/r{:016x}/h{:016x}/i{:016x}",
            self.name,
            self.options.join(","),
            self.floor,
            compiler(),
            source::fnv1a64(self.text.as_bytes()),
            source::digest(self.header_set()),
            source::fnv1a64(instantiation.as_bytes()),
        )
    }
}

/// The NVRTC this process compiles with, by its exact version, read once;
/// `?` where it does not load (nothing is compiled then).
fn compiler() -> &'static str {
    static COMPILER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    COMPILER.get_or_init(|| {
        #[cfg(feature = "cuda")]
        if let Ok(version) = crate::kernels_cuda::jit::nvrtc::version() {
            return format!("{}.{}", version.major, version.minor);
        }
        "?".to_owned()
    })
}

pub(crate) const FLOAT_CONTRACT: &str = "fmad=false,prec-div=true,prec-sqrt=true";

/// The arch-specific twin of a plain `sm_XY` target, for the chips that
/// have one: Hopper's `sm_90a`, the datacenter Blackwells' `sm_100a` and
/// `sm_103a`, Thor's `sm_110a` and the consumer Blackwells' `sm_120a` and
/// `sm_121a`. An `a` cubin loads on that compute capability alone, so the
/// twin is never a neighbour's.
#[must_use]
pub fn specific_of(arch: &str) -> Option<String> {
    let digits = arch.strip_prefix("sm_")?;
    matches!(digits, "90" | "100" | "101" | "103" | "110" | "120" | "121")
        .then(|| format!("sm_{digits}a"))
}

/// What a device's arch-specific target admits, read off its plain target
/// and the NVRTC that would compile for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    /// `tcgen05.*` over TMEM with `kind::f16`, `f8f6f4`, `mxf8f6f4` and
    /// `mxf4nvf4`: the datacenter Blackwells (10.x) and Thor (11.0).
    pub tcgen05: bool,
    /// Warp-level `mma.sync` with `kind::mxf8f6f4`/`mxf4nvf4.block_scale`:
    /// the consumer Blackwells (12.x), which have no TMEM.
    pub warp_block_scale: bool,
}

impl Features {
    /// The first NVRTC to spell `.block16`/`.block32`. An older one admits
    /// nothing here, since no unit that asks would compile.
    pub const NVRTC: Toolchain = Toolchain::new(12, 9);

    #[must_use]
    pub fn of(arch: &str, nvrtc: Toolchain) -> Self {
        let twin = specific_of(arch).filter(|_| Self::NVRTC.met_by(nvrtc));
        let twin = twin.as_deref().unwrap_or("");
        Self {
            tcgen05: matches!(twin, "sm_100a" | "sm_101a" | "sm_103a" | "sm_110a"),
            warp_block_scale: matches!(twin, "sm_120a" | "sm_121a"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arch_specific_twin_is_named_for_its_own_chip_only() {
        assert_eq!(specific_of("sm_100").as_deref(), Some("sm_100a"));
        assert_eq!(specific_of("sm_103").as_deref(), Some("sm_103a"));
        assert_eq!(specific_of("sm_120").as_deref(), Some("sm_120a"));
        assert_eq!(specific_of("sm_90").as_deref(), Some("sm_90a"));
        for none in ["sm_80", "sm_89", "sm_100a", "compute_100", "sm_1x0"] {
            assert_eq!(specific_of(none), None, "{none} has no twin");
        }
    }

    #[test]
    fn tcgen05_is_the_datacenter_blackwells_and_warp_block_scale_the_consumer_ones() {
        let nvrtc = Toolchain::new(13, 0);
        let none = Features {
            tcgen05: false,
            warp_block_scale: false,
        };
        assert!(Features::of("sm_100", nvrtc).tcgen05);
        assert!(Features::of("sm_103", nvrtc).tcgen05);
        assert!(!Features::of("sm_100", nvrtc).warp_block_scale);
        assert!(!Features::of("sm_120", nvrtc).tcgen05);
        assert!(Features::of("sm_120", nvrtc).warp_block_scale);
        assert_eq!(Features::of("sm_90", nvrtc), none);
        assert_eq!(Features::of("sm_89", nvrtc), none);
        assert_eq!(
            Features::of("sm_100", Toolchain::new(12, 8)),
            none,
            "an NVRTC that cannot spell block16 admits none of it"
        );
    }

    #[test]
    fn an_arch_specific_unit_keys_apart_from_the_plain_one() {
        #[cfg(feature = "cuda")]
        if !crate::kernels_cuda::jit::nvrtc::nvrtc_is_here() {
            return;
        }
        let plain = Root::of("linear/gemv.cu").expect("a carried unit");
        let specific = plain.arch_specific();
        let a = plain.key("x", &plain.target("sm_100", true).expect("plain"));
        let b = specific.key("x", &specific.target("sm_100", true).expect("twin"));
        assert_ne!(a, b, "an sm_100a cubin must not answer for an sm_100 one");
        assert!(b.contains("/sm_100a/"), "{b}");
        assert_eq!(specific.target("sm_89", false), None);
    }

    /// A unit's cache name holds the exact NVRTC that compiles it, not only
    /// the floor it asks: an NVRTC upgrade compiles again.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_unit_keys_by_the_exact_nvrtc_that_compiles_it() {
        if !crate::kernels_cuda::jit::nvrtc::nvrtc_is_here() {
            return;
        }
        let unit = Root::of("linear/gemv.cu").expect("a carried unit");
        let key = unit.key("x", "sm_89");
        let nvrtc = crate::kernels_cuda::jit::nvrtc::version().expect("NVRTC loads");
        assert!(
            key.contains(&format!("/nvrtc{}.{}/", nvrtc.major, nvrtc.minor)),
            "{key}"
        );
    }
}
