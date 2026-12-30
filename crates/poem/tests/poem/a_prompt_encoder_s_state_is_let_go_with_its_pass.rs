//! A model whose only state is its prompt encoders' says so
//! (`Facts::prompt_state`): a guest lets go of it with the pass that fills it,
//! so a load keeps room for a pass's prompts and no conversation. One whose
//! denoiser reads state back every step, or that writes text, does not.

use std::path::PathBuf;

use poem::Platform;
use poem::star::{Knobs, Program, Source};

#[test]
fn state_only_a_named_prompt_encoder_touches_is_the_prompt_s() {
    let source = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    for (file, args, prompts) in [
        ("flux", vec!["size=dev"], true),
        ("flux2", vec!["size=klein_9b"], true),
        ("flux3", vec!["size=klein"], true),
        ("sd35", vec!["size=medium"], true),
        ("sdxl", vec!["size=base_1p0"], true),
        ("z_image", vec!["size=turbo"], true),
        ("krea2", vec!["size=12b"], true),
        ("qwen_image", vec!["size=2p1"], true),
        // The denoiser stores its references once and reads them every step.
        ("qwen_image", vec!["size=2p1", "edit=true"], false),
        // The prompt's rows are the trunk's, which every step reads.
        ("hunyuan3_image", vec!["size=80b_a13b"], false),
        // A clip's frames, beside the prompt's rows.
        ("wan2", vec!["size=t2v_1p3b"], false),
        // Conversations, one of them recurrent.
        ("qwen3", vec!["size=0p6b"], false),
        ("qwen35", vec!["size=d0p8b"], false),
    ] {
        let args = poem::Args::parse(args.iter().copied()).unwrap();
        let program = Program::open_with_args(&source, &format!("{file}.poem"), &args)
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        let trace = program
            .trace("m", Platform::Cuda, &Knobs::default())
            .unwrap_or_else(|e| panic!("{file}: {e:#}"));
        assert_eq!(trace.facts.prompt_state, prompts, "{file}");
    }
}
