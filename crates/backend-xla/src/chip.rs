//! The XLA profile registry, what a TPU of each device kind is, and
//! resolution of one load's profile by the device kind PJRT reports.

use std::path::Path;
use std::sync::LazyLock;

use profile::{Decision, Domain, Facts, Profile, Registry, Report, Shelf, Var};

/// Read from [`Tpu::of`] by device kind, since PJRT reports no sizes.
pub const FACTS: &[Var] = &[
    Var::fixed("generation", Domain::COUNT),
    Var::fixed("hbm_gib", Domain::COUNT),
    Var::fixed("vmem_mib", Domain::COUNT),
    Var::fixed("mxu", Domain::COUNT),
];

/// One TPU generation's sizes, per PJRT device: a chip, or on v7 one of
/// its two chiplets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tpu {
    /// 0 for a kind pie does not know, which no family file assumes.
    pub generation: u32,
    pub hbm_gib: u32,
    pub vmem_mib: u32,
    pub mxu: u32,
}

impl Tpu {
    /// What the defaults were measured on.
    pub const V6E: Tpu = Tpu {
        generation: 6,
        hbm_gib: 32,
        vmem_mib: 128,
        mxu: 256,
    };

    /// Ironwood ("TPU7x" to PJRT), one device per chiplet: half the chip's
    /// 192 GiB, and JAX's `tpu_info` VMEM and MXU figures.
    pub const V7: Tpu = Tpu {
        generation: 7,
        hbm_gib: 96,
        vmem_mib: 64,
        mxu: 256,
    };

    /// A kind pie does not know: no family applies, and the sizes are a
    /// v6e's.
    pub const UNKNOWN: Tpu = Tpu {
        generation: 0,
        ..Tpu::V6E
    };

    /// The TPU PJRT names `kind`. The v4 and v5p VMEM sizes are unmeasured
    /// public figures, taken low: a VMEM figure too large fails to compile,
    /// one too small only cuts blocks finer.
    #[must_use]
    pub fn of(kind: &str) -> Tpu {
        let k = kind.to_ascii_lowercase();
        let k = k.trim();
        if k.starts_with("tpu v6") {
            Tpu::V6E
        } else if k == "tpu7x" || k == "tpu7" {
            Tpu::V7
        } else if k.starts_with("tpu v5 lite") || k.starts_with("tpu v5e") {
            Tpu {
                generation: 5,
                hbm_gib: 16,
                vmem_mib: 128,
                mxu: 128,
            }
        } else if k.starts_with("tpu v5") {
            Tpu {
                generation: 5,
                hbm_gib: 95,
                vmem_mib: 64,
                mxu: 128,
            }
        } else if k.starts_with("tpu v4") {
            Tpu {
                generation: 4,
                hbm_gib: 32,
                vmem_mib: 16,
                mxu: 128,
            }
        } else {
            Tpu::UNKNOWN
        }
    }

    #[must_use]
    pub fn known(&self) -> bool {
        self.generation > 0
    }

    #[must_use]
    pub fn facts(&self) -> Facts {
        Facts::of(registry())
            .int("generation", i64::from(self.generation))
            .int("hbm_gib", i64::from(self.hbm_gib))
            .int("vmem_mib", i64::from(self.vmem_mib))
            .int("mxu", i64::from(self.mxu))
    }

    #[must_use]
    pub fn hbm_bytes(&self) -> u64 {
        u64::from(self.hbm_gib) << 30
    }

    #[must_use]
    pub fn vmem_bytes(&self) -> i64 {
        i64::from(self.vmem_mib) << 20
    }

    #[must_use]
    pub fn fp8_native(&self) -> bool {
        self.generation >= 7
    }

    /// Device memory a load leaves free past its weights and pool.
    #[must_use]
    pub fn headroom(&self) -> u64 {
        self.hbm_bytes() / 16
    }
}

/// Whether an mxfp4 bank lands pre-scaled to e5m2 (twice the bytes, an
/// in-dot decode saved: 0.45 against 0.8 ms on v6e) or as its e2m1 codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "layout.mxfp4_prescale", default = "fits", tune = search)]
pub enum Mxfp4Prescale {
    /// Pre-scaled where the weights still fit the device beside the pool.
    Fits,
    /// Always as codes: the bytes go to kv pages instead.
    Never,
}

/// Whether gemm-only weights land transposed `[K, N]`, which streams at the
/// HBM roofline on v6e where `[N, K]` reaches 1.2-1.4 TB/s
/// (`crate::weights::gemm_only`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "gather.gemm_transpose", flag, default = true, tune = search)]
pub struct GemmTranspose;

/// Whether gather-only sub-byte tables land folded, so a gather does not
/// relayout the whole table (`crate::weights::gather_only`; gpt-oss's
/// embedding: 1.75 ms a step as codes, 0.78 ms folded).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "gather.embed_fold", flag, default = true, tune = search)]
pub struct EmbedFold;

/// How far apart the canonical fire shapes sit, in percent: each row,
/// lane and page rung is this much of the one below (rounded up). 200 is
/// powers of two; fewer programs against less padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "engine.pad.growth", constant(set(150, 200)), default = 200, tune = search)]
pub struct PadGrowth(pub u32);

/// Rows past the fire limit a prefill fire may pad into.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "engine.pad.room", constant(range(0..=1024)), default = 128, tune = search)]
pub struct PadRoom(pub u32);

/// The least lane rung of the prefill class in a fire that decodes too, so
/// such fires vary by their decode rung and row rung alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "engine.pad.mixed_host_rung", constant(set(8, 16, 32)), default = 16, tune = search)]
pub struct MixedHostRung(pub u32);

/// The least page bound a fire's tables are laid out to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "engine.pad.page_floor", constant(set(4, 8, 16, 32, 64)), default = 16, tune = search)]
pub struct PageFloor(pub u32);

/// The least row rung of a fire that prefills, so a prompt's tail behind
/// its last whole page (where the runtime cuts a hybrid's prefill to keep
/// its state) runs one program whatever its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "engine.pad.prefill_floor", constant(set(1, 8, 16, 32, 64)), default = 16, tune = search)]
pub struct PrefillFloor(pub u32);

/// Row rungs between two rungs of the ladder from 512 rows up, at even
/// 128-row multiples: a 512-token prompt (with its template) runs a 640-row
/// fire, not a 1024-row one. 1 keeps the ladder as `growth` lays it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "engine.pad.row_steps", constant(set(1, 2, 4, 8)), default = 1, tune = search)]
pub struct PadRowSteps(pub u32);

/// The rung halfway between two from 16 up to this one (24 below 32, 48
/// below 64, ...): a decode of 17 to 24 lanes runs a 24-lane fire, not a
/// 32-lane one. 0 keeps the ladder as `growth` lays it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "engine.pad.half_rungs", constant(set(0, 32, 64, 128, 256, 512)), default = 0, tune = search)]
pub struct PadHalfRungs(pub u32);

static REGISTRY: LazyLock<Registry> = LazyLock::new(|| {
    let mut r = Registry::new("xla", FACTS, &["rows"]);
    crate::lower::stablehlo::tuning::register(&mut r);
    r.add::<Mxfp4Prescale>()
        .add::<GemmTranspose>()
        .add::<EmbedFold>()
        .add::<PadGrowth>()
        .add::<PadRoom>()
        .add::<MixedHostRung>()
        .add::<PageFloor>()
        .add::<PrefillFloor>()
        .add::<PadRowSteps>()
        .add::<PadHalfRungs>();
    poem_compiler::fuse::flags::register(&mut r, crate::specs());
    poem_compiler::costs::register(&mut r, 2);
    r
});

#[must_use]
pub fn registry() -> &'static Registry {
    &REGISTRY
}

/// XLA has no multiprocessor count: the compiler's default 132 stands in.
#[must_use]
pub fn compiler_profile(profile: &Profile) -> poem_compiler::DeviceProfile {
    poem_compiler::DeviceProfile::of(profile, 132, &[], &[])
}

/// The engine's settings one load runs under, read from its profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Engine {
    pub prescale: Mxfp4Prescale,
    pub gemm_transpose: bool,
    pub embed_fold: bool,
    pub pad: Pad,
}

/// How fires are padded to canonical shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pad {
    /// Percent each rung is of the one below.
    pub growth: u32,
    pub room: u32,
    pub mixed_host_rung: u32,
    pub page_floor: u32,
    /// The least rows a fire that prefills is padded to.
    pub prefill_floor: u32,
    /// Row rungs a step of the ladder holds from 512 rows up.
    pub row_steps: u32,
    /// `engine.pad.half_rungs`: the half rungs from 16 up to it.
    pub half_rungs: u32,
}

impl Pad {
    /// The rung after `r`: `growth` percent of it, rounded up, and one more
    /// at least.
    #[must_use]
    pub fn next(&self, r: u32) -> u32 {
        let up = (u64::from(r) * u64::from(self.growth)).div_ceil(100);
        u32::try_from(up)
            .unwrap_or(u32::MAX)
            .max(r.saturating_add(1))
    }

    /// The least rung at or above `n` (1 for 0): at growth 200, the power
    /// of two at or above it.
    #[must_use]
    pub fn rung(&self, n: u32) -> u32 {
        let mut r = 1;
        while r < n {
            r = self.next(r);
        }
        r
    }

    /// Every rung from 1 below `top`, then `top`; from 512 up, each step
    /// split into `row_steps` rungs of whole 128-row multiples.
    #[must_use]
    pub fn ladder(&self, top: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut r = 1;
        while r < top {
            out.push(r);
            let next = self.next(r);
            let half = r + (next - r) / 2;
            if r >= 16 && next <= self.half_rungs && half > r && half < top {
                out.push(half);
            }
            if r >= 512 && self.row_steps > 1 {
                for i in 1..self.row_steps {
                    let at = (r + (next - r) * i / self.row_steps).div_ceil(128) * 128;
                    if at > r && at < next && at < top && out.last() != Some(&at) {
                        out.push(at);
                    }
                }
            }
            r = next;
        }
        out.push(top);
        out
    }
}

impl Engine {
    #[must_use]
    pub fn of(profile: &Profile) -> Engine {
        let any = &profile::Anywhere;
        Engine {
            prescale: *profile.get::<Mxfp4Prescale>(),
            gemm_transpose: profile.on::<GemmTranspose>(any),
            embed_fold: profile.on::<EmbedFold>(any),
            pad: Pad {
                growth: profile.get::<PadGrowth>().0,
                room: profile.get::<PadRoom>().0,
                mixed_host_rung: profile.get::<MixedHostRung>().0,
                page_floor: profile.get::<PageFloor>().0,
                prefill_floor: profile.get::<PrefillFloor>().0,
                row_steps: profile.get::<PadRowSteps>().0,
                half_rungs: profile.get::<PadHalfRungs>().0,
            },
        }
    }
}

macro_rules! seeded {
    ($($file:literal),* $(,)?) => {
        /// The profiles checked in with pie, as `(file name, text)`.
        pub const SEEDED: &[(&str, &str)] = &[
            $(($file, include_str!(concat!("../profiles/", $file)))),*
        ];
    };
}

seeded!("v5e.toml", "v6e.toml", "v7.toml");

/// The host covers committed for TPUs (`profiles/<device>.covers.json`,
/// `pie tune export --engine xla`), each listed here: the runtime takes a
/// cover whose key matches where the home's own cache holds none
/// (`engine::Engine::committed_covers`).
pub const COVERS: &[&str] = &[];

pub static SHELF: Shelf = Shelf {
    backend: "xla",
    seeded: SEEDED,
    derived: None,
};

/// The profile a load on a device of `kind` runs under: its generation's
/// family file, then the user's file, over the defaults.
#[must_use]
pub fn resolve(kind: &str, profiles: Option<&Path>) -> (Profile, Report) {
    SHELF.resolve(registry(), kind, &Tpu::of(kind).facts(), profiles)
}

/// [`resolve`] with the stored measurements keyed (`crate::stored`): each
/// `[rates]` entry is taken from the user's file where its key matches this
/// plugin on this device, else from the device's committed measured
/// profile where its key matches, else left for the load to measure; each
/// is said once, by the layer and key that decided it.
#[must_use]
pub fn resolve_keyed(kind: &str, platform: &str, profiles: Option<&Path>) -> (Profile, Report) {
    let keys = crate::stored::Keys {
        on: crate::stored::measured_on(kind, platform),
    };
    let (profile, report) =
        SHELF.resolve_keyed(registry(), kind, &Tpu::of(kind).facts(), profiles, &keys);
    for line in &report.stored {
        tracing::info!("{line}");
    }
    (profile, report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_registry_holds_together() {
        assert_eq!(registry().check(), Vec::<String>::new());
    }

    #[test]
    fn the_checked_in_profiles_hold_together() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("profiles");
        SHELF
            .check(registry(), &dir)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}
