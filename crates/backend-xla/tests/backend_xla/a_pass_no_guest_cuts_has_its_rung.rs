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

#[test]
fn a_program_of_no_such_pass_keeps_its_rungs() {
    for name in ["qwen3(size=0p6b)", "wan2(size=t2v_1p3b)"] {
        let trace = trace(name);
        assert!(trace.facts.default_pass().is_none_or(|rows| rows <= 2608));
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
