//! The tier a load on this device multiplies dense products at.

use backend_gpu::backend::Tactics as _;
use backend_gpu::kernels_slang::Tier;
use backend_vulkan::tuning::Tuning;

/// A device whose matrices cut their answers off is refused them, though its
/// driver lists them: bf16's refused, a load multiplies by halves; both
/// refused, by the plain tile. A 4-bit product takes the tile of halves only
/// where those are taken.
#[test]
fn matrices_that_cut_off_are_not_taken() {
    let taken = |cut: &[Tier]| {
        let gpu = crate::gpu::Gpu::booted(&backend_vulkan::api::DeviceBoot {
            cut_matrices: cut.to_vec(),
            ..crate::gpu::bare_boot()
        })?;
        let (profile, _) = backend_vulkan::chip::resolve(&gpu.device.chip(), None);
        let tuning = Tuning::new(profile, gpu.device.limits());
        let tier = <backend_vulkan::device::Api as backend_gpu::serve::Serve>::tier(&gpu.device);
        let coded = tuning.qmm(&tuning.qmm_at(128, 1024, 1024, 4, 64));
        Some((
            tuning.gemm(tier, 4096).tier,
            coded.contains(&backend_vulkan::tuning::Qmm::Coopmat),
        ))
    };
    let Some(whole) = taken(&[]) else {
        eprintln!("not asked: no device");
        return;
    };
    if whole != (Tier::Bf16Matrix, true) {
        eprintln!("not asked: the device's products take no matrices of both types");
        return;
    }
    assert_eq!(taken(&[Tier::Bf16Matrix]), Some((Tier::Coopmat, true)));
    let plain = taken(&[Tier::Bf16Matrix, Tier::Coopmat]);
    assert!(
        plain.is_some_and(|(dense, coded)| !dense.multiplies() && !coded),
        "{plain:?}"
    );
}
