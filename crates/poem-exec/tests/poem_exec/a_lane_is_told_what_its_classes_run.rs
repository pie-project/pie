use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{LaneClasses, RowAxis, Trace, Ty};

/// What a lane of `switches` reads, over every value of the runtime switches.
fn lane(
    trace: &Trace,
    classes: &LaneClasses,
    switches: &[(&str, &str)],
) -> (bool, bool, Vec<String>) {
    let landed: Vec<_> = trace
        .facts
        .requests()
        .into_iter()
        .filter(|request| request.switches().is_empty())
        .map(|request| {
            switches.iter().fold(request, |request, (name, value)| {
                request.switched(name, value)
            })
        })
        .filter_map(|request| classes.of(trace.facts.word(&request)))
        .collect();
    let mut outputs: Vec<String> = landed
        .iter()
        .flat_map(|class| class.outputs.iter().map(|decl| decl.name.clone()))
        .collect();
    outputs.sort();
    outputs.dedup();
    (
        landed.iter().any(|class| class.reads_kv),
        landed.iter().any(|class| class.embeds),
        outputs,
    )
}

fn classes_of(name: &str) -> (Trace, LaneClasses) {
    let trace = (poem_compiler::catalog::deployment(name).cloned())
        .or_else(|| poem_compiler::catalog::parse(name))
        .unwrap_or_else(|| panic!("no program serves `{name}`"))
        .trace(poem_ir::Platform::Cuda);
    let voxels = trace.values.iter().any(|decl| {
        matches!(&decl.ty, Ty::Tensor { shape, .. }
            if shape.first().and_then(|dim| dim.axis()) == Some(RowAxis::Voxels))
    });
    let mut budgets = Budgets::of(Budget::new(4, 1024));
    if voxels {
        budgets = budgets.with_voxels(VoxelLadder::new(4096, 4));
    }
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default())
        .unwrap_or_else(|why| panic!("`{name}` bakes: {why}"));
    let outputs = poem_exec::feeds::class_outputs(&trace, &compiled, 2048, 16)
        .unwrap_or_else(|why| panic!("`{name}` reads out: {why}"));
    let classes = poem_exec::feeds::lane_classes(&trace, &compiled, &outputs);
    (trace, classes)
}

type Told<'a> = (&'a [(&'a str, &'a str)], (bool, bool, &'a [&'a str]));

#[test]
fn a_lane_is_told_what_its_classes_run_every_case() {
    let rows: [(&str, &[Told]); 2] = [
        (
            "flux2(size=klein_4b)-bf16-kv-bf16",
            &[
                (&[("reading", "text")], (true, true, &["hidden"])),
                (
                    &[("reading", "denoise"), ("stream", "latents")],
                    (false, false, &["velocity"]),
                ),
                (
                    &[("reading", "denoise"), ("stream", "context")],
                    (false, false, &[]),
                ),
                (&[("reading", "vae.decode")], (false, false, &["pixels"])),
                (&[("reading", "vae.encode")], (false, false, &["pixels"])),
            ],
        ),
        (
            "hunyuan3_image(size=80b_a13b)-bf16-kv-bf16",
            &[
                (&[("reading", "text")], (true, true, &["logits"])),
                (
                    &[("reading", "denoise"), ("stream", "timestep")],
                    (true, true, &[]),
                ),
                (
                    &[("reading", "denoise"), ("stream", "latents")],
                    (true, true, &["velocity"]),
                ),
            ],
        ),
    ];
    for (name, lanes) in rows {
        let (trace, classes) = classes_of(name);
        for (switches, want) in lanes {
            let (kv, embeds, outputs) = lane(&trace, &classes, switches);
            assert_eq!(
                (
                    kv,
                    embeds,
                    outputs.iter().map(String::as_str).collect::<Vec<_>>()
                ),
                (want.0, want.1, want.2.to_vec()),
                "`{name}`, a lane of {switches:?}"
            );
        }
    }
}

/// A codec's set, which reads its windows alone, outlives any context, beside
/// a body or served by itself: it takes no page, and its window is one however
/// short a context is stated. A text is held to its context, though its every
/// layer slides.
#[test]
fn a_reading_of_windows_alone_outlives_the_context() {
    use poem::star::{Knobs, Program, Source};
    let read = |body: &str, codec: &str| {
        let program = format!(
            r#"def layer(window):
    s = struct(kv = state([tokens, 2, 2, 32], dtype.bf16))
    def forward(s, x):
        k, v = s.kv.append(x, x)
        return ops.attention(x, k, v, 32, 0.18, window = window)
    return module(s, forward)

def forward(s, inputs):
    switch("reading", ["body", "codec"])
    of = lambda name: inputs.on(fact.switch("reading", name))
    codec = s.embed(of("codec").positions())
    for layer in {codec}:
        codec = layer(codec)
    output("y", merge([s.body(s.embed(of("body").tokens())), codec]))

def model():
    s = struct(embed = embed(16, 64, dtype.bf16), body = layer({body}), codec = layer(40))
    return program(s, forward)
"#
        );
        let trace = Program::open(&Source::files([("m.poem", program)]).unwrap(), "m.poem")
            .and_then(|p| p.trace("m", poem_ir::Platform::Cuda, &Knobs::default()))
            .unwrap_or_else(|e| panic!("{e:#}"));
        let budgets = Budgets::of(Budget::new(4, 64));
        let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).unwrap();
        let mut classes = poem_exec::feeds::lane_classes(&trace, &compiled, &[]);
        poem_exec::feeds::pageless(&mut classes, &trace, &compiled, false);
        let pageless = ["body", "codec"].map(|reading| {
            let request = poem_ir::Request::new(1, false).switched("reading", reading);
            let word = trace.facts.word(&request);
            let class = classes.classes.iter().find(|c| c.words.contains(&word));
            class.expect("its class").pageless
        });
        let window = poem_exec::store::kv::sliding(&trace).expect("its widest");
        assert_eq!(window.tokens, 40);
        (window.outlives, pageless)
    };
    for body in ["None", "24"] {
        assert_eq!(read(body, "[s.codec]"), (true, [false, true]));
    }
    assert_eq!(read("None", "[s.body, s.codec]"), (false, [false, false]));
}
