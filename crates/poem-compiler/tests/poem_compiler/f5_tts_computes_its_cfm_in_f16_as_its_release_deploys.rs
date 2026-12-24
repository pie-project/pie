//! F5-TTS's release casts its whole CFM to fp16 on CUDA (`load_checkpoint`
//! in `f5_tts/infer/utils_infer.py`), so the text embedder and the DiT hold
//! their weights in f16. The Vocos vocoder is its own model and stays f32.

use poem::Dtype;
use poem::star::Knobs;
use poem_ir::Platform;

#[test]
fn f5_tts_computes_its_cfm_in_f16_as_its_release_deploys() {
    let entry = "f5_tts(size=base)";
    let trace = crate::programs::program(entry)
        .trace(entry, Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let cfm: Vec<_> = (trace.params.iter())
        .filter(|p| !p.name.starts_with("vocoder."))
        .map(|p| (p.name.as_str(), p.dtype))
        .collect();
    assert!(
        cfm.iter().all(|(_, d)| *d != Dtype::Bf16),
        "nothing of the CFM computes in bf16: {cfm:?}"
    );
    for name in [
        "text.embed",
        "in_emb.proj.w",
        "dit.blocks.0.q.w",
        "dit.blocks.0.q.bias",
        "dit.blocks.0.ff2.w",
        "dit.proj_out.w",
    ] {
        assert!(cfm.contains(&(name, Dtype::F16)), "{name} is f16: {cfm:?}");
    }
}
