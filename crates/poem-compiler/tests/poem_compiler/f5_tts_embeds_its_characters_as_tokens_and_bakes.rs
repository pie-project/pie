//! F5-TTS speaks through four readings in the release's order: the
//! schedule over rows, the text over a clip, the velocity over a clip of
//! the frames and then their rows, and the Vocos vocoder over a clip. Its
//! text embeds each frame's character as a token, laid over the clip
//! beside the f32 one of its spans (no character clip), and its plan bakes
//! with the units in that order.

use poem::Dtype;
use poem::star::Knobs;
use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{Def, InputAxis, Platform, RuntimeInput, Ty};

#[test]
fn f5_tts_embeds_its_characters_as_tokens_and_bakes() {
    let entry = "f5_tts(size=base)";
    let trace: poem_ir::Trace = crate::programs::program(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let voxel_inputs: Vec<_> = (trace.values.iter())
        .filter_map(|decl| match (&decl.def, &decl.ty) {
            (
                Def::Input(RuntimeInput::Guest {
                    id,
                    axis: InputAxis::Voxel,
                    ..
                }),
                Ty::Tensor { dtype, .. },
            ) => Some((trace.inputs[*id as usize].name.as_str(), *dtype)),
            _ => None,
        })
        .collect();
    assert!(
        voxel_inputs.contains(&("spans", Dtype::F32)),
        "{voxel_inputs:?}"
    );
    assert!(
        !voxel_inputs.iter().any(|(name, _)| *name == "chars"),
        "the characters are tokens, no clip: {voxel_inputs:?}"
    );
    assert!(
        voxel_inputs.contains(&("features", Dtype::F32)),
        "{voxel_inputs:?}"
    );

    let mut budget = Budget::new(8, 4096);
    budget.buckets = vec![256, 1024, 4096];
    let ladder = VoxelLadder::of(&trace, Some(8192), Some(8), 8).expect("it reads clips");
    let budgets = Budgets::of(budget).with_voxels(ladder);
    compile_axes(&trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|e| panic!("{entry}: {e}"));
}
