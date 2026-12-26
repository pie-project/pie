//! A pass whose rows no guest can cut ran past the row ladder, and was
//! refused at every size of device: FLUX.1's 1024 by 1024 picture beside its
//! text, SAM 2's and OWLv2's only size. A load that states one lays a rung of
//! its own for it; another keeps its rungs. Over a dry device.

use poem::{Dtype, Platform};

use crate::a_video_program_s_readings_fire::{Fired, fire, load};

#[test]
fn a_picture_at_its_default_size_fires() {
    let latents = [("reading", "denoise"), ("stream", "latents")];
    let context = [("reading", "denoise"), ("stream", "context")];
    let [vision, detect] = ["vision", "detect"].map(|reading| [("reading", reading)]);
    let flux: &[Fired<'_>] = &[(&context, 256, None), (&latents, 4096, Some([1, 128, 128]))];
    let cases: [(&str, &[Fired<'_>]); 3] = [
        ("flux(size=schnell)", flux),
        ("sam2(size=tiny)", &[(&vision, 4096, Some([1, 1024, 1024]))]),
        (
            "owl2(size=base_patch16)",
            &[(&detect, 3601, Some([1, 960, 960]))],
        ),
    ];
    for (name, lanes) in cases {
        let trace = trace(name);
        let mut shell = load(trace.clone());
        let pass = trace.facts.default_pass().unwrap();
        let rows: u32 = lanes.iter().map(|lane| lane.1).sum();
        let held = shell.fire_tokens();
        assert!(rows <= pass && pass <= held, "{name}: {rows} {pass} {held}");
        fire(&mut shell, &trace, lanes).unwrap_or_else(|why| panic!("{name}: {why}"));
    }
}

/// A clip of its release's own size and length, which a request naming
/// neither gets.
#[test]
fn a_clip_at_its_default_length_fires() {
    let [latents, context, audio, audio_context] = ["latents", "context", "audio", "audio_context"]
        .map(|stream| [("reading", "denoise"), ("stream", stream)]);
    let cases: [(&str, &[Fired<'_>]); 5] = [
        (
            "wan2(size=t2v_1p3b)",
            &[
                (&context, 512, None),
                (&latents, 32_760, Some([21, 60, 104])),
            ],
        ),
        (
            "wan2(size=ti2v_5b)",
            &[
                (&context, 512, None),
                (&latents, 27_280, Some([31, 44, 80])),
            ],
        ),
        (
            "hunyuan_video(size=13b)",
            &[
                (&context, 351, None),
                (&latents, 67_320, Some([33, 68, 120])),
            ],
        ),
        (
            "ltx2(size=2p5)",
            &[
                (&context, 1024, None),
                (&audio_context, 1024, None),
                (&latents, 6144, Some([16, 16, 24])),
                (&audio, 126, None),
            ],
        ),
        (
            "minimax_h3(size=fl2va)",
            &[
                (&context, 1, None),
                (&latents, 37_296, Some([37, 48, 84])),
                (&audio, 414, None),
            ],
        ),
    ];
    for (name, lanes) in cases {
        let mut trace = trace(name);
        // (a clip is cut to what a load seats, so its rung waits for a stated
        // room that holds it; a dry device states none: laid here as a must)
        assert!(trace.facts.default_pass() < trace.facts.fire_rows, "{name}");
        trace.facts.default_rows = None;
        let mut shell = load(trace.clone());
        let rows: u32 = lanes.iter().map(|lane| lane.1).sum();
        assert_eq!(trace.facts.fire_rows, Some(rows), "{name}");
        assert!(rows <= shell.fire_tokens(), "{name}");
        fire(&mut shell, &trace, lanes).unwrap_or_else(|why| panic!("{name}: {why}"));
    }
}

#[test]
fn a_program_of_no_such_pass_keeps_its_rungs() {
    for name in ["qwen3(size=0p6b)", "whisper(size=small)"] {
        let trace = trace(name);
        assert!(trace.facts.fire_rows.is_none_or(|rows| rows <= 2608));
        let shell = load(trace);
        assert_eq!(shell.fire_tokens(), 2608, "{name}");
        let rungs = &shell.staging_facts().rungs;
        assert_eq!(rungs.last().unwrap().0, 2608 + 128, "{name}: {rungs:?}");
    }
}

fn trace(name: &str) -> poem_ir::Trace {
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    let target = poem_compiler::catalog::target(name, deploy).unwrap();
    target.try_trace(Platform::Xla).unwrap()
}
