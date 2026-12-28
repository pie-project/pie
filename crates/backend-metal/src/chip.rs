//! The Metal profile registry, the checked-in profiles, and resolution for
//! one load. Kernel decisions are declared in `kernels-metal`.
#![allow(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use profile::{Decision, Domain, Facts, Profile, Registry, Report, Shelf, Var};

const FACTS: &[Var] = &[
    Var::fixed("family", Domain::COUNT),
    Var::fixed("cores", Domain::COUNT),
    Var::fixed("cores_from", Domain::Enum(&["registry", "model", "probe"])),
    Var::fixed("perf_cores", Domain::COUNT),
    Var::fixed("ane", Domain::Bool),
];

/// The recording axes a dynamic variable may name.
const AXES: &[&str] = &["rows"];

/// How the dense MLPs share work with the Neural Engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ane.mlp", default = "gpu", tune = engine)]
pub enum AneMlp {
    /// The GPU runs every unit.
    Gpu,
    /// The Neural Engine takes `percent` of the 512-wide units.
    #[requires("ane")]
    Share {
        #[constant(range(1..=99), default = 47)]
        percent: u32,
    },
    /// The Neural Engine takes a fixed count of units: what keeps it level
    /// with a GPU that reads prompts through MPP.
    #[requires("ane")]
    #[consistent_with("kernel.qmm = mpp")]
    Units {
        #[constant(range(1..=64), default = 8)]
        units: u32,
    },
}

/// How wide quantised projections share work with the Neural Engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ane.projections", default = "gpu", tune = engine)]
pub enum AneProjections {
    Gpu,
    /// The Neural Engine takes `percent` of each projection's columns.
    #[requires("ane")]
    Share {
        #[constant(range(1..=99), default = 47)]
        percent: u32,
    },
}

/// How dense weights are laid out when a load makes them resident.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "layout.weights", default = "plain", tune = engine)]
pub enum WeightsLayout {
    /// As the checkpoint stores them.
    Plain,
    /// Repacked once for the MPP matmul, which then reads the copy.
    #[consistent_with("kernel.qmm = mpp")]
    MppPacked,
}

/// The fewest prompt rows the Neural Engine takes: its programs hold a
/// procedure from 256 rows in steps of 128, so a raise only narrows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ane.min_rows", constant(set(256, 384, 512, 768, 1024)), default = 256, tune = engine)]
pub struct AneMinRows(pub u32);

/// The fewest columns a projection must land to be split with the Neural
/// Engine, in its 512-column units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(
    id = "kernel.ane.min_columns",
    constant(set(2048, 3072, 4096, 6144, 8192)),
    default = 4096,
    tune = engine
)]
pub struct AneMinColumns(pub u32);

/// Whether a load keeps the GPU's clocks up between fires with a spin on a queue of its own.
/// Where the device runs at its power limit while it serves, the spin's draw comes out of the
/// clocks the fires run at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "engine.keepalive", default = "spin", tune = engine)]
pub enum KeepAliveSpin {
    /// The spin runs while fires come.
    Spin,
    /// The device idles between fires.
    Idle,
}

/// The GPU cores the compiler prices at: the device's, stated or measured
/// as it opened (`device::CoresFrom::Probe`). A device that neither states
/// nor yields its cores is priced at one, which no Apple GPU has fewer than.
#[must_use]
pub fn pricing_cores(_profile: &Profile, cores: Option<u32>) -> u32 {
    cores.unwrap_or(1)
}

static REGISTRY: LazyLock<Registry> = LazyLock::new(|| {
    let mut r = Registry::new("metal", FACTS, AXES);
    crate::kernels_metal::tuning::register(&mut r);
    r.add::<AneMlp>()
        .add::<AneProjections>()
        .add::<WeightsLayout>()
        .add::<AneMinRows>()
        .add::<AneMinColumns>()
        .add::<KeepAliveSpin>();
    poem_compiler::fuse::flags::register(&mut r, crate::specs());
    // Metal forks no side streams: one queue serves every region.
    poem_compiler::costs::register(&mut r, 0);
    r
});

#[must_use]
pub fn registry() -> &'static Registry {
    &REGISTRY
}

macro_rules! seeded {
    ($($file:literal),* $(,)?) => {
        /// `(file name, text)`.
        pub const SEEDED: &[(&str, &str)] = &[
            $(($file, include_str!(concat!("../profiles/", $file)))),*
        ];
    };
}

seeded!(
    "apple7.toml",
    "apple8.toml",
    "apple9.toml",
    "apple7/apple-m1-max.toml",
    "apple9/apple-m4-pro.toml",
    "apple10.toml",
    "apple10/apple-m5-pro.toml",
    // Committed measured profiles (`pie tune export --engine metal`).
    "apple-m5-8-core.measured.toml",
    "apple-m5-max-40-core.measured.toml",
    "apple-m1-max-24-core.measured.toml",
);

/// The host covers committed for this backend's devices
/// (`profiles/<device>.covers.json`, `pie tune export --engine metal`),
/// each listed here: the runtime takes a cover whose key matches where the
/// home's own cache holds none (`engine::Engine::committed_covers`).
pub const COVERS: &[&str] = &[];

pub static SHELF: Shelf = Shelf {
    backend: "metal",
    seeded: SEEDED,
    derived: None,
};

#[must_use]
pub fn facts(family: u32, cores: Option<u32>, perf_cores: u32, ane: bool) -> Facts {
    let facts = Facts::of(registry())
        .int("family", i64::from(family))
        .int("perf_cores", i64::from(perf_cores))
        .flag("ane", ane);
    match cores {
        Some(cores) => facts.int("cores", i64::from(cores)),
        None => facts,
    }
}

/// The CPU's performance cores, or every physical core on a CPU without
/// performance levels; 0 where the system does not say.
#[must_use]
pub fn perf_cores() -> u32 {
    #[cfg(target_vendor = "apple")]
    {
        let read = |name: &std::ffi::CStr| {
            let mut value: i32 = 0;
            let mut len = std::mem::size_of::<i32>();
            // SAFETY: each name is an int sysctl; `len` states the out
            // buffer's size and the call writes at most that many bytes.
            let rc = unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    (&raw mut value).cast(),
                    &raw mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            (rc == 0).then(|| u32::try_from(value).unwrap_or(0))
        };
        match read(c"hw.perflevel0.physicalcpu") {
            Some(cores) => cores,
            None if read(c"hw.nperflevels").is_none() => read(c"hw.physicalcpu").unwrap_or(0),
            None => 0,
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        0
    }
}

#[must_use]
pub fn ane_loads() -> bool {
    #[cfg(target_vendor = "apple")]
    {
        crate::kernels_metal::ane::available().is_ok()
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        false
    }
}

/// The facts of the device `device` opened, with where its GPU core count
/// came from.
#[must_use]
pub fn measured(device: &crate::device::Context, perf_cores: u32) -> Facts {
    let measured = facts(device.family(), device.cores(), perf_cores, ane_loads());
    match device.cores_from() {
        Some(from) => measured.word("cores_from", from.word()),
        None => measured,
    }
}

/// `None` without a Metal 4 device.
#[must_use]
pub fn probe() -> Option<(String, Facts)> {
    let device = crate::device::Context::bind().ok()?;
    Some((device.name().to_string(), measured(&device, perf_cores())))
}

/// The GPU cores of this machine's device, where it states them.
#[must_use]
pub fn probed_cores() -> Option<u32> {
    probe().and_then(|(_, facts)| cores_of(&facts))
}

fn cores_of(facts: &Facts) -> Option<u32> {
    facts.get("cores").and_then(|n| u32::try_from(n).ok())
}

#[must_use]
pub fn resolve(device: &str, facts: &Facts, profiles: Option<&Path>) -> (Profile, Report) {
    SHELF.resolve(registry(), device, facts, profiles)
}

/// [`resolve`] with the stored measurements keyed: each `[rates]` entry and
/// dense curve is taken from the user's file where its key matches this
/// build on this device (`crate::stored`), else from the device's
/// committed measured profile where its key matches, else left for the
/// load to measure; each is said once, by the layer and key that decided it.
#[must_use]
pub fn resolve_keyed(device: &str, facts: &Facts, profiles: Option<&Path>) -> (Profile, Report) {
    let keys = crate::stored::Keys::of(device, cores_of(facts));
    let (profile, report) = SHELF.resolve_keyed(registry(), device, facts, profiles, &keys);
    for line in &report.stored {
        tracing::info!("{line}");
    }
    (profile, report)
}

/// Fill the chip rates a load skipped from a nearby measured device, for
/// this load alone. Keep the skipped keys and the chip's own stored keys.
pub(crate) fn borrow_rates(chip: Profile, facts: &Facts) -> Profile {
    let missing = chip.tuned().rates.missing(&crate::rates::KEYS);
    if missing.is_empty() {
        return chip;
    }
    let source = match (facts.get("family"), cores_of(facts)) {
        (Some(10..), Some(25..)) => "apple-m5-max-40-core.measured.toml",
        (Some(10..), _) => "apple-m5-8-core.measured.toml",
        _ => "apple-m1-max-24-core.measured.toml",
    };
    let Some((name, text)) = SEEDED.iter().find(|(name, _)| *name == source) else {
        return chip;
    };
    let Ok(file) = registry().parse(text, name, profile::Strict::Measured) else {
        return chip;
    };
    let mut borrowed = file.tuned.rates.only(&missing);
    let from = borrowed.measured_on.take();
    borrowed.measured_by = None;
    tracing::info!(
        "rates: borrowing missing chip rates from {} for this load",
        from.as_deref().unwrap_or(name)
    );
    let mut tuned = chip.tuned().clone();
    tuned.rates = borrowed.over(tuned.rates);
    chip.with_tuned(tuned)
}

#[must_use]
pub fn user_path(profiles: &Path, device: &str) -> PathBuf {
    SHELF.user_path(profiles, device)
}

pub fn tell_untuned(device: &str, report: &Report) {
    SHELF.tell_untuned(device, report);
}

/// The registry defaults with `overrides` (profile TOML after `api = 1`)
/// laid over them, on a mid-size chip: for tests. Panics on an override the
/// registry refuses.
#[must_use]
pub fn tuning(overrides: &str, wide_range: bool) -> crate::kernels_metal::Tuning {
    crate::kernels_metal::Tuning::new(registry().with_overrides(overrides), wide_range, Some(16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_registry_holds_together() {
        assert_eq!(registry().check(), Vec::<String>::new());
    }

    #[test]
    fn a_skip_load_borrows_only_missing_chip_rates() {
        use crate::rates::KEYS;

        for (family, cores, source) in [
            (9, 40, "apple-m1-max-24-core.measured.toml"),
            (10, 24, "apple-m5-8-core.measured.toml"),
            (10, 25, "apple-m5-max-40-core.measured.toml"),
        ] {
            let facts = facts(family, Some(cores), 10, false);
            let (chip, _) = resolve_keyed("Unknown GPU", &facts, None);
            let text = SEEDED.iter().find(|(name, _)| *name == source).unwrap().1;
            let mut expected = registry()
                .parse(text, source, profile::Strict::Measured)
                .unwrap()
                .tuned
                .rates
                .only(&KEYS);
            expected.measured_on = None;
            expected.measured_by = None;
            let mut own = chip.tuned().clone();
            own.skipped = KEYS.map(str::to_owned).to_vec();
            let loaded = borrow_rates(chip.with_tuned(own.clone()), &facts);
            assert_eq!(loaded.rates(), expected);
            assert_eq!(loaded.tuned().skipped, KEYS);

            own.rates.launch_ns = Some(12345);
            own.rates.hbm_gbps = Some(123.0);
            own.rates.measured_on = Some("Unknown GPU".into());
            own.skipped.retain(|key| !own.rates.states(key));
            expected = own.rates.clone().over(expected);
            let loaded = borrow_rates(chip.with_tuned(own.clone()), &facts);
            assert_eq!(loaded.rates(), expected);
            assert_eq!(loaded.tuned().skipped, own.skipped);
        }
    }

    #[test]
    fn the_checked_in_profiles_hold_together() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("profiles");
        SHELF
            .check(registry(), &dir)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    #[test]
    fn every_checked_in_profile_dumps_to_a_file_that_reads_back_strictly() {
        SHELF
            .check_dumps(registry())
            .unwrap_or_else(|e| panic!("{e}"));
    }

    #[test]
    fn a_checked_in_file_holds_only_what_differs_from_the_layer_below() {
        let defaults = registry().defaults();
        let parse = |name: &str| {
            let text = SEEDED.iter().find(|(n, _)| *n == name).unwrap().1;
            registry()
                .parse(text, name, profile::Strict::CheckedIn)
                .unwrap_or_else(|e| panic!("{e}"))
        };
        for (name, _) in SEEDED
            .iter()
            .filter(|(name, _)| !name.ends_with(profile::MEASURED_SUFFIX))
        {
            let family = name
                .split_once('/')
                .map(|(dir, _)| parse(&format!("{dir}.toml")));
            for (id, rungs) in &parse(name).entries {
                let below = match &family {
                    Some(family) => family.entries.get(id).cloned(),
                    None => None,
                }
                .or_else(|| {
                    defaults
                        .entries()
                        .find(|(spec, ..)| spec.id == *id)
                        .map(|(_, rungs, _)| rungs.to_vec())
                });
                assert_ne!(
                    below.as_ref(),
                    Some(rungs),
                    "{name}: {id} restates the layer below"
                );
            }
        }
    }

    #[test]
    fn a_device_no_file_names_runs_its_family_and_is_told_so() {
        let (profile, report) = resolve("Apple A17 Pro GPU", &facts(9, None, 10, true), None);
        assert_eq!(report.used, profile::Source::Seeded("apple9.toml".into()));
        assert!(report.untuned());
        assert_eq!(
            *profile.get::<AneMlp>(),
            AneMlp::Gpu,
            "the Neural Engine is off by default, a Neural Engine present"
        );
        let (profile, report) = resolve("Apple A17 Pro GPU", &facts(9, None, 10, false), None);
        assert!(report.rejected.is_empty(), "{report:?}");
        assert_eq!(*profile.get::<AneMlp>(), AneMlp::Gpu);
    }

    #[test]
    fn a_user_file_wins_and_a_broken_one_falls_back_whole() {
        let dir = std::env::temp_dir().join(format!("pie-chip-{}", std::process::id()));
        let path = user_path(&dir, "Apple M4 Max");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            &path,
            "api = 1\n[kernel]\nqmm = [{ use = \"tiled\", crossover_tg = 120 }, \"qmv\"]\n",
        )
        .unwrap();
        let (profile, report) = resolve("Apple M4 Max", &facts(9, Some(40), 10, true), Some(&dir));
        assert!(
            matches!(report.used, profile::Source::User(_)),
            "{report:?}"
        );
        assert_eq!(
            profile
                .ladder::<crate::kernels_metal::tuning::Qmm>()
                .values()
                .next(),
            Some(&crate::kernels_metal::tuning::Qmm::Tiled { crossover_tg: 120 })
        );

        std::fs::write(
            &path,
            "api = 1\n[kernel]\nqmm = [{ use = \"tiled\", crossover_tg = 0 }, \"qmv\"]\n",
        )
        .unwrap();
        let (profile, report) = resolve("Apple M4 Max", &facts(9, Some(40), 10, true), Some(&dir));
        assert_eq!(report.used, profile::Source::Seeded("apple9.toml".into()));
        assert_eq!(report.rejected.len(), 1, "{report:?}");
        assert_eq!(
            profile
                .ladder::<crate::kernels_metal::tuning::Qmm>()
                .values()
                .next(),
            Some(&crate::kernels_metal::tuning::Qmm::Register),
            "the Apple9 family file again"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
