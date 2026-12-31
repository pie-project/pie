//! The Vulkan registry and the profile one load resolves.

use std::path::Path;
use std::sync::LazyLock;

use crate::tuning::{AXES, FACTS};
use profile::{Facts, Profile, Registry, Report, Shelf};

static REGISTRY: LazyLock<Registry> = LazyLock::new(|| {
    let mut r = Registry::new("vulkan", FACTS, AXES);
    crate::tuning::register(&mut r);
    poem_compiler::fuse::flags::register(&mut r, crate::specs());
    // One queue serves every region.
    poem_compiler::costs::register(&mut r, 0);
    r
});

#[must_use]
pub fn registry() -> &'static Registry {
    &REGISTRY
}

macro_rules! seeded {
    ($($file:literal),* $(,)?) => {
        pub const SEEDED: &[(&str, &str)] = &[
            $(($file, include_str!(concat!("../profiles/", $file)))),*
        ];
    };
}

seeded!(
    "qualcomm.toml",
    "imagination.toml",
    "nvidia.toml",
    "nvidia/nvidia-l40s.toml",
    "nvidia/nvidia-rtx-pro-4500-blackwell.toml",
    // Committed measured profiles (`pie-tune export --engine vulkan`).
    "nvidia-rtx-pro-4500-blackwell.measured.toml",
    "adreno-tm-840.measured.toml",
    "nvidia-rtx-spark-n1x-6144-core-blackwell-rtx-gpu.measured.toml",
);

/// The host covers committed for this backend's devices
/// (`profiles/<device>.covers.json`, `pie-tune export --engine vulkan`),
/// each listed here: the runtime takes a cover whose key matches where the
/// home's own cache holds none (`engine::Engine::committed_covers`).
pub const COVERS: &[&str] = &[];

/// What a device no family file applies to runs.
pub const DERIVED: &str = include_str!("derived.toml");

pub static SHELF: Shelf = Shelf {
    backend: "vulkan",
    seeded: SEEDED,
    derived: Some(|_, _| DERIVED.to_string()),
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub name: String,
    pub vendor: &'static str,
    pub subgroup: u32,
    /// Multiprocessors or compute units, where an extension says.
    pub cores: Option<u32>,
    /// Cooperative matrices of halves, which the driver lists and the device
    /// multiplies as exactly as the kernels need (`backend_gpu::matrices`).
    pub coopmat: bool,
    /// Those of bf16, likewise.
    pub coopmat_bf16: bool,
    /// A discrete GPU, by its device type.
    pub discrete: bool,
}

impl Device {
    #[must_use]
    pub fn facts(&self) -> Facts {
        let facts = Facts::of(registry())
            .word("vendor", self.vendor)
            .int("subgroup", i64::from(self.subgroup))
            .flag("coopmat", self.coopmat)
            .flag("coopmat_bf16", self.coopmat_bf16)
            .flag("discrete", self.discrete);
        match self.cores {
            Some(cores) => facts.int("cores", i64::from(cores)),
            None => facts,
        }
    }
}

/// The vendor's family file, or the derived profile, then the user's file.
#[must_use]
pub fn resolve(device: &Device, profiles: Option<&Path>) -> (Profile, Report) {
    SHELF.resolve(registry(), &device.name, &device.facts(), profiles)
}

/// [`resolve`] for a load on the device `on` names (its vendor, device id
/// and driver): the measurements the user's file stores kept where their
/// keys match this build on this device, the rest dropped to be measured
/// again ([`profile::rates::Rates::sift`]), each said in the load log.
#[must_use]
pub fn resolve_stored(device: &Device, on: &str, profiles: Option<&Path>) -> (Profile, Report) {
    backend_gpu::stored::resolve(
        &SHELF,
        registry(),
        &device.name,
        &device.facts(),
        profiles,
        on,
        <crate::device::Api as backend_gpu::serve::Serve>::TARGET,
    )
}

#[must_use]
pub fn probe() -> Option<(String, Facts)> {
    probe_at(0)
}

/// What this build keys device `index`'s stored measurements by
/// (`profile::rates::Now`: its device and driver, each kernel's code): what a
/// committed entry is checked against before an export carries it.
#[must_use]
pub fn now_at(index: u32) -> Option<Box<dyn profile::rates::Now>> {
    measured_on_at(index).map(|on| {
        Box::new(backend_gpu::stored::Keys::new(
            on,
            backend_gpu::kernels_slang::Target::Spirv,
        )) as Box<dyn profile::rates::Now>
    })
}

/// The device and driver device `index`'s measurements are keyed as taken
/// on (`Context::measured_on`): what a home's host covers of it name.
#[must_use]
pub fn measured_on_at(index: u32) -> Option<String> {
    let boot = crate::api::DeviceBoot {
        device_index: index,
        ..crate::api::DeviceBoot::default()
    };
    let context = crate::device::Context::bind(&boot, engine::Allowance::WHOLE).ok()?;
    Some(context.measured_on())
}

/// [`probe`] of the device `index` names, in the order the engine numbers
/// them (`vulkan:<n>`).
#[must_use]
pub fn probe_at(index: u32) -> Option<(String, Facts)> {
    let boot = crate::api::DeviceBoot {
        device_index: index,
        ..crate::api::DeviceBoot::default()
    };
    let context = crate::device::Context::bind(&boot, engine::Allowance::WHOLE).ok()?;
    let device = context.chip();
    Some((device.name.clone(), device.facts()))
}

#[must_use]
pub fn resolve_facts(name: &str, facts: &Facts, profiles: Option<&Path>) -> (Profile, Report) {
    SHELF.resolve(registry(), name, facts, profiles)
}

#[cfg(test)]
mod tests {
    use crate::tuning::Tuning;
    use crate::tuning::{Limits, Qmm};

    use profile::Source;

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
        registry()
            .parse(DERIVED, "derived.toml", profile::Strict::CheckedIn)
            .unwrap_or_else(|e| panic!("{e}"));
    }

    fn device(vendor: &'static str, subgroup: u32, cores: Option<u32>, coopmat: bool) -> Device {
        Device {
            name: format!("a {vendor} GPU"),
            vendor,
            subgroup,
            cores,
            coopmat,
            coopmat_bf16: coopmat,
            discrete: matches!(vendor, "nvidia" | "amd"),
        }
    }

    fn tuning(d: &Device) -> Tuning {
        let cores = d.cores.unwrap_or(Limits::ASSUMED.cores);
        Tuning::new(
            resolve(d, None).0,
            Limits {
                cores,
                ..Limits::ASSUMED
            },
        )
    }

    #[test]
    fn a_device_runs_its_vendors_files_or_what_its_facts_derive() {
        let qualcomm = "qualcomm.toml";
        let imagination = "imagination.toml";
        let nvidia = "nvidia.toml";
        for (d, files) in [
            (device("nvidia", 32, Some(142), true), &[nvidia][..]),
            (device("amd", 64, Some(60), false), &[]),
            (device("intel", 16, None, false), &[]),
            (device("qualcomm", 32, None, true), &[]),
            (device("qualcomm", 64, None, false), &[qualcomm]),
            (device("qualcomm", 128, Some(6), false), &[qualcomm]),
            (device("qualcomm", 16, None, false), &[qualcomm]),
            (device("qualcomm", 32, None, false), &[qualcomm]),
            (device("imagination", 32, None, false), &[imagination]),
            (device("imagination", 64, None, false), &[imagination]),
            (device("imagination", 128, None, false), &[imagination]),
            (device("imagination", 16, Some(24), false), &[imagination]),
        ] {
            let (_, report) = resolve(&d, None);
            let want: Vec<Source> = if files.is_empty() {
                vec![Source::Derived]
            } else {
                files
                    .iter()
                    .map(|f| Source::Seeded((*f).to_string()))
                    .collect()
            };
            assert_eq!(report.layers, want, "{d:?}");
            assert!(report.rejected.is_empty(), "{d:?}: {report:?}");
            assert!(report.untuned());
        }
    }

    #[test]
    fn a_device_reporting_fewer_than_16_cores_is_split_by_what_it_reported() {
        assert_eq!(
            tuning(&device("nvidia", 32, Some(10), false)).sdpa_split_groups(),
            10
        );
    }

    /// An NVIDIA device reads one row (a lane's decode) by the one-row kernel
    /// at the banks it reads, and more rows, or a bank it does not read, by
    /// the vector kernel.
    #[test]
    fn an_nvidia_device_reads_one_row_by_the_one_row_kernel() {
        let first = |subgroup, rows, bits, group| {
            let (profile, _) = resolve(&device("nvidia", subgroup, Some(142), true), None);
            let t = Tuning::new(profile, Limits::ASSUMED);
            t.qmm(&t.qmm_at(rows, 4096, 4096, bits, group))[0]
        };
        let row = Qmm::OneRow { lanes: 32, rows: 1 };
        let vector = Qmm::Qmv { vecs: 2 };
        for (bits, group) in [(4, 32), (4, 64), (4, 128), (8, 32), (8, 64), (8, 128)] {
            assert_eq!(first(32, 1, bits, group), row, "{bits} bits, group {group}");
            assert_eq!(
                first(32, 2, bits, group),
                vector,
                "{bits} bits, group {group}"
            );
        }
        assert_eq!(first(32, 1, 2, 64), vector);
        assert_eq!(first(16, 1, 4, 64), vector);
    }

    #[test]
    fn a_user_file_that_picks_a_kernel_the_device_lacks_is_refused_whole() {
        let dir = std::env::temp_dir().join(format!("pie-vk-chip-{}", std::process::id()));
        let d = device("intel", 16, None, false);
        let path = SHELF.user_path(&dir, &d.name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            &path,
            "api = 1\n[target]\nassumes = { subgroup = 32 }\n[kernel]\nqmm = [\"one_row\", \"qmv\"]\n",
        )
        .unwrap();
        let (profile, report) = resolve(&d, Some(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(report.used, Source::Derived);
        assert!(
            report.rejected[0]
                .1
                .contains("it assumes subgroup = 32, and this device has 16"),
            "{:?}",
            report.rejected
        );
        let t = Tuning::new(profile, Limits::ASSUMED);
        assert!(!matches!(
            t.qmm(&t.qmm_at(1, 4096, 4096, 4, 64))[0],
            Qmm::OneRow { .. }
        ));
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod device_probe {
    #[test]
    fn the_probe_reads_the_device_it_names() {
        let bound = crate::device::Context::bind(
            &crate::api::DeviceBoot::default(),
            engine::Allowance::WHOLE,
        );
        let Ok(context) = bound else {
            eprintln!("not asked: {:?}", bound.err());
            return;
        };
        let device = context.chip();
        eprintln!("{device:?}");
        assert!(!device.name.is_empty());
        assert!(device.subgroup > 0);
    }
}
