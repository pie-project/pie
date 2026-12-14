//! Every chip of a family resolves to its family's base tuning, but where
//! its own profile states a measured value; the functions below are that
//! base table, frozen.

use backend_metal::chip::{self, AneMlp, AneProjections, WeightsLayout};
use backend_metal::kernels_metal::Tuning;
use backend_metal::kernels_metal::tuning::{GdnScan, Qmm, QmmAt, fill};
use profile::Source;

/// `(fp16 tiled from rows, crossover_tg, qmm_mpp, sdpa_mpp, gdn scan)`.
fn old(family: u32) -> (i64, u32, bool, bool, GdnScan) {
    let simd = GdnScan::Simd { rows: 4 };
    match family {
        10 => (5, 160, true, true, GdnScan::Staged { min_rows: 32 }),
        9 => (5, 96, false, false, simd),
        8 => (8, 160, false, true, simd),
        _ => (5, 160, false, false, simd),
    }
}

/// The family's routed tile choice, the 64-row tile on Apple10 from 32 pairs an expert on
/// (its tensor-op kernel skips a tile's padding).
fn old_tile(family: u32, pairs: u32, experts: u32) -> u32 {
    if experts == 0 || pairs < experts * 2 {
        return 1;
    }
    let per = pairs / experts;
    if per >= 32 && family == 10 {
        64
    } else if per >= 32 {
        32
    } else if per >= 1 {
        16
    } else {
        8
    }
}

/// The M4 Pro's measured routed tile: 16 rows wherever the family's choice
/// is wider (two simdgroups multiply a 16-row tile side by side).
fn m4_pro_tile(family: u32, pairs: u32, experts: u32) -> u32 {
    old_tile(family, pairs, experts).min(16)
}

/// The kernel the family's base tuning runs a dense matmul on.
fn old_qmm(family: u32, at: &QmmAt) -> Qmm {
    let (fp16_from, crossover_tg, mpp, ..) = old(family);
    if family == 10
        && (5..=8).contains(&at.rows)
        && at.bits == 4
        && at.group == 64
        && at.n % 64 == 0
    {
        return Qmm::Staged;
    }
    if family == 10
        && at.rows >= 64
        && at.bits == 4
        && at.group == 64
        && at.n % 64 == 0
        && at.k % 64 == 0
    {
        return Qmm::Nax;
    }
    if family == 9
        && (5..=8).contains(&at.rows)
        && at.bits == 4
        && at.group == 64
        && at.n % 64 == 0
        && at.k % 256 == 0
    {
        return Qmm::Register;
    }
    let bn = if at.rows <= 8 { 64 } else { 128 };
    if mpp
        && at.bits == 4
        && at.group == 64
        && at.rows >= 8
        && at.n % bn == 0
        && (at.rows > 16 || at.n >= 1024)
    {
        return Qmm::Mpp;
    }
    let from = match (at.bits, at.format) {
        (2, _) => 5,
        (_, "fp16") => fp16_from,
        _ => 12,
    };
    if at.rows >= from && at.k % 32 == 0 {
        return Qmm::Tiled { crossover_tg };
    }
    Qmm::Qmv {
        rows_max: 8,
        packs: 1,
        crossover_tg,
    }
}

/// Chips of each family by the newest `MTLGPUFamily::AppleN` they support,
/// every iPhone and iPad chip that runs Metal 4 among them, and the GPU
/// cores each says (iOS does not): none is named by a file but the M4 Pro.
const CHIPS: &[(u32, &str, Option<u32>)] = &[
    (7, "Apple M1", Some(8)),
    (7, "Apple M1 Ultra", Some(64)),
    (7, "Apple A14 GPU", None),
    (8, "Apple M2 Max", Some(38)),
    (8, "Apple A15 GPU", None),
    (8, "Apple A16 GPU", None),
    (9, "Apple M3", Some(10)),
    (9, "Apple M4 Max", Some(40)),
    (9, "Apple A17 Pro GPU", None),
    (9, "Apple A18 GPU", None),
    (9, "Apple A18 Pro GPU", None),
    (10, "Apple M5", Some(10)),
    (10, "Apple M5 Pro", Some(20)),
    (10, "Apple A19 GPU", None),
    (10, "Apple A19 Pro GPU", None),
];

/// What `DeviceTuning::of(family)` gave a chip with the Neural Engine, but
/// the split-K fill and the Neural Engine's MLP share, which `fill_tg` and
/// `mlp` stand in for.
fn assert_old_tuning(
    device: &str,
    family: u32,
    cores: Option<u32>,
    fill_tg: u32,
    mlp: Option<AneMlp>,
    projections: Option<AneProjections>,
    tile: fn(u32, u32, u32) -> u32,
) {
    let (profile, report) = chip::resolve(device, &chip::facts(family, cores, 10, true), None);
    assert_eq!(
        report.layers.first(),
        Some(&Source::Seeded(format!("apple{family}.toml"))),
        "{device}"
    );
    assert!(report.rejected.is_empty(), "{device}: {report:?}");
    let t = Tuning::new(profile.clone(), false, cores);
    let (_, _, mpp, sdpa_mpp, gdn_scan) = old(family);
    for rows in [1, 2, 4, 5, 7, 8, 9, 11, 12, 16, 17, 32, 512] {
        for (n, k) in [
            (512, 4096),
            (1000, 4096),
            (1024, 4096),
            (4096, 1000),
            (8192, 8192),
        ] {
            for (bits, group, format) in [
                (4, 64, "fp16"),
                (4, 64, "emulated"),
                (4, 32, "emulated"),
                (2, 64, "emulated"),
                (8, 64, "emulated"),
            ] {
                // No checked-in ladder reads `fill`.
                let at = QmmAt {
                    rows,
                    fill: cores.map(|cores| fill(rows as u32, n as u32, cores)),
                    n,
                    k,
                    bits,
                    group,
                    format,
                };
                assert_eq!(
                    t.qmm(&at).first(),
                    Some(&old_qmm(family, &at)),
                    "{device}: {at:?}"
                );
            }
        }
    }
    for experts in [1, 8, 64, 128, 256] {
        for pairs in [0, 1, 7, 8, 64, 255, 256, 2048, 4096, 8191, 8192, 65_536] {
            assert_eq!(
                t.moe_tile_rows(pairs, experts),
                tile(family, pairs, experts),
                "{device}: {pairs} pairs over {experts} experts"
            );
        }
    }
    assert!(
        t.fp16_gemm_format(4, 64) && !t.fp16_gemm_format(4, 32),
        "{device}"
    );
    assert_eq!(
        (t.qmm_mpp(), t.moe_mpp(), t.sdpa_mpp()),
        (mpp, mpp, sdpa_mpp),
        "{device}"
    );
    assert_eq!(t.qmm_splitk(), Some((fill_tg, 8)), "{device}");
    // Apple10 tiles a prompt wave's short prompts from 16 rows a request (`apple10.toml`).
    let tile_rows = if family == 10 { 16 } else { 32 };
    assert_eq!(t.sdpa_tile_rows_per_request(), tile_rows, "{device}");
    assert!(t.sdpa_mma() && !t.kv_q8(), "{device}");
    // A verify's routed MLP runs on the register expert tiles on Apple9, as Splash's does.
    assert_eq!(t.moe_register(), family == 9, "{device}");
    assert_eq!(t.gdn_scan(), gdn_scan, "{device}");
    // The Neural Engine is off by default on every family: only a user
    // profile turns it on.
    assert_eq!(
        *profile.get::<AneMlp>(),
        mlp.unwrap_or(AneMlp::Gpu),
        "{device}"
    );
    assert_eq!(
        *profile.get::<AneProjections>(),
        projections.unwrap_or(AneProjections::Gpu),
        "{device}"
    );
    assert_eq!(
        *profile.get::<WeightsLayout>(),
        WeightsLayout::Plain,
        "{device}"
    );
    assert_eq!(
        poem_compiler::DeviceProfile::of(&profile, chip::pricing_cores(&profile, cores), &[], &[]),
        poem_compiler::DeviceProfile {
            // A device that states no cores is measured as it opens
            // (`CoresFrom::Probe`); unmeasured, it prices at one.
            sms: cores.unwrap_or(1),
            side_streams: 0,
            ..poem_compiler::DeviceProfile::default()
        },
        "{device}"
    );
    assert_eq!(
        poem_compiler::fuse::flags::on(&profile, &backend_metal::catalog())
            .specs
            .into_iter()
            .map(|s| s.symbol)
            .collect::<Vec<_>>(),
        // A checked-in profile turns no fusion off.
        backend_metal::specs()
            .iter()
            .map(|s| s.symbol.clone())
            .collect::<Vec<_>>(),
        "{device}"
    );
}

#[test]
fn each_checked_in_profile_runs_its_familys_old_tuning() {
    let _device = crate::device_alone();
    for &(family, device, cores) in CHIPS {
        assert_old_tuning(device, family, cores, 512, None, None, old_tile);
    }
}

#[test]
fn the_m4_pro_runs_its_family_and_names_no_measured_decision() {
    let _device = crate::device_alone();
    assert_old_tuning("Apple M4 Pro", 9, Some(20), 896, None, None, m4_pro_tile);
    let (_, report) = chip::resolve("Apple M4 Pro", &chip::facts(9, Some(20), 10, true), None);
    // Its file states the values its tune picked, and names none
    // measured: no check model it was tuned with reads them.
    assert!(report.measured.is_empty(), "{:?}", report.measured);
}

#[test]
fn a_wide_range_model_leaves_the_fp16_format_on_any_chip() {
    let _device = crate::device_alone();
    let (profile, _) = chip::resolve("Apple M4 Max", &chip::facts(9, Some(40), 10, true), None);
    let wide = Tuning::new(profile, true, Some(40));
    assert!(!wide.fp16_gemm_format(4, 64));
    let at = |rows| QmmAt {
        rows,
        fill: Some(fill(rows as u32, 4096, 40)),
        n: 4096,
        k: 4096,
        bits: 4,
        group: 64,
        format: "emulated",
    };
    assert!(matches!(wide.qmm(&at(11))[0], Qmm::Qmv { .. }));
    assert!(matches!(wide.qmm(&at(12))[0], Qmm::Tiled { .. }));
}

#[test]
fn a_mac_whose_bridge_does_not_load_runs_its_family_on_the_gpu() {
    let _device = crate::device_alone();
    let (profile, report) =
        chip::resolve("Apple M5 Max", &chip::facts(10, Some(40), 10, false), None);
    assert_eq!(
        report.layers.first(),
        Some(&Source::Seeded("apple10.toml".into()))
    );
    assert!(report.rejected.is_empty(), "{report:?}");
    let t = Tuning::new(profile.clone(), false, Some(40));
    assert!(
        t.qmm_mpp() && t.sdpa_mpp(),
        "the family's GPU tuning stands"
    );
    assert_eq!(*profile.get::<AneMlp>(), AneMlp::Gpu);
    assert_eq!(*profile.get::<AneProjections>(), AneProjections::Gpu);
}

#[test]
fn a_device_file_applies_only_within_its_family() {
    let _device = crate::device_alone();
    let (profile, report) =
        chip::resolve("Apple M4 Pro", &chip::facts(10, Some(40), 10, true), None);
    assert_eq!(report.layers, [Source::Seeded("apple10.toml".into())]);
    assert_eq!(*profile.get::<AneMlp>(), AneMlp::Gpu);
    let (_, report) = chip::resolve("Apple M4 Pro", &chip::facts(11, Some(40), 10, true), None);
    assert_eq!(report.used, Source::Defaults, "no family applies");
}
