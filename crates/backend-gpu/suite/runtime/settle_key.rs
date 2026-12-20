//! A model's first boot, which times its curves and leaves its settle to
//! weigh behind serving, and its next, which reads them back, name the same
//! kernels and look the settle up by the same key: the second weighs
//! nothing. (A load that times its curves once named a decode's split walk
//! out on wgpu: the admitted decodes were dropped with the tuning the
//! curves rebuilt, and the key moved.) The first boot is ready without
//! settling and serves its fallback picks while the settle runs behind it.

use ::engine::Engine as _;

use super::outputs::{Outputs, loaded_boot, measure_behind};
use crate::backend;

fn profiles_at(tag: &str) -> std::path::PathBuf {
    let profiles = std::env::temp_dir().join(format!(
        "pie-{}-{tag}-profiles-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&profiles);
    profiles
}

#[test]
fn a_measured_boot_and_the_next_name_the_same_kernels_under_one_settle_key() {
    let profiles = profiles_at("settle-key");
    let boot = || backend::DeviceBoot {
        profiles: Some(profiles.clone()),
        ..crate::gpu::device_boot()
    };
    let read = |loaded: &mut super::outputs::Loaded| {
        let shell = loaded.engine.loaded_mut().expect("loaded");
        (
            shell.settle_keyed().expect("the settle's key was read"),
            shell.asked_kernels(),
            shell.settled().iter().any(|range| range.checked),
        )
    };
    let Some(mut first) = loaded_boot("settle-key", &Outputs, 4, boot()) else {
        return;
    };
    let (key, kernels, weighed_at_load) = read(&mut first);
    assert!(!weighed_at_load, "a boot weighs nothing before ready");
    assert!(
        first.engine.measures_behind(),
        "the settle is left behind serving"
    );
    let shell = first.engine.loaded_mut().expect("loaded");
    let rows: Vec<u32> = shell
        .settled()
        .iter()
        .map(|r| r.top)
        .chain([1, 2, 4])
        .collect();
    let served: Vec<_> = rows.iter().map(|&r| shell.dense_tactics_at(r)).collect();
    let built = shell.compiled();
    assert!(
        measure_behind(&mut first.engine) > 0,
        "the settle ran behind serving"
    );
    let shell = first.engine.loaded_mut().expect("loaded");
    assert_eq!(
        shell.compiled(),
        built,
        "a trial builds nothing: the load built what it weighs"
    );
    assert!(
        shell.settled().iter().any(|range| range.checked),
        "the settle weighed its ranges behind serving"
    );
    let after: Vec<_> = rows.iter().map(|&r| shell.dense_tactics_at(r)).collect();
    assert_eq!(
        after, served,
        "the settle behind serving changes nothing this load serves"
    );
    drop(first);
    let mut second =
        loaded_boot("settle-key", &Outputs, 4, boot()).expect("the device opened once");
    let (again, kernels_again, weighed_again) = read(&mut second);
    let pending = second.engine.measures_behind();
    drop(second);
    let _ = std::fs::remove_dir_all(&profiles);
    assert_eq!(
        kernels_again, kernels,
        "the boot that read its curves names what the boot that timed them named"
    );
    assert_eq!(again, key, "one settle key");
    assert!(
        !weighed_again,
        "the stored settle is taken: nothing weighed again"
    );
    assert!(
        !pending,
        "the next boot reads the stored settle: nothing left behind serving"
    );
}
