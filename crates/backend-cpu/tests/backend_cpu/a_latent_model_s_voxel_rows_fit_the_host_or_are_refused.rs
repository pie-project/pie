//! A latent model (FLUX.2's denoiser and VAE read voxels) loads on the cpu
//! engine with a voxel ceiling fitted to the room its host leaves past the
//! weights; a room that holds no fire of its least voxel rung, or a ceiling
//! stated past the room, is refused by name at load.

use poem::{Dtype, Platform};

#[test]
fn a_latent_model_s_voxel_rows_fit_the_host_or_are_refused() {
    let trace = poem_compiler::catalog::trace_of(
        "flux2(size=klein_4b, double_blocks=1, single_blocks=1, te_vocab=64)",
        Dtype::Bf16,
        Dtype::Bf16,
        Platform::Cuda,
    );
    let weights: u64 = (trace.params.iter())
        .map(|param| param.shape.iter().product::<u64>() * 4)
        .sum();
    let fit = |room: u64, max_voxels: Option<u32>| {
        let mut budgets = engine::load::Budgets {
            max_context: 512,
            max_voxels,
            ..engine::load::Budgets::default()
        };
        let host = backend_cpu::HostRoom {
            device: engine::load::Allowance {
                budget: Some(weights + room),
            },
            weights_held: false,
        };
        backend_cpu::fit_budgets(&trace, &mut budgets, host).map(|()| budgets)
    };

    let fitted = fit(4 << 30, None)
        .unwrap_or_else(|why| panic!("4 GiB past the weights holds a fire: {why}"))
        .max_voxels
        .expect("the voxel ceiling is fitted");
    assert!(fitted > 0);

    let why = fit(1 << 20, None).expect_err("a MiB past the weights holds no fire");
    assert!(
        why.contains(&format!("`{}`'s weights", trace.name)) && why.contains("least voxel rung"),
        "the refusal names the model and its voxels: {why}"
    );

    // A ceiling no 4 GiB holds, not a multiple of `fitted`: what is fitted
    // follows the memory the host had free at that moment.
    let why = fit(4 << 30, Some(1 << 28)).expect_err("a ceiling past the room");
    assert!(why.contains("voxel rows as stated"), "{why}");
}
