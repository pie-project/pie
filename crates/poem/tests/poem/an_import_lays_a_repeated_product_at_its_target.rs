//! An import to a target lays the products a program repeats there, a drafter's
//! among them, and a routed expert's weight; a table, a head, a router, what
//! stands once, what joins a drafter to the trunk and an optional part stay at
//! the compute dtype.

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Precision};

const ENTRY: &str = r#"
def layer():
    s = struct(
        up = linear(64, 64),
        router = linear(64, 2),
        bank = expert_bank(2, 64, 64),
    )

    def forward(s, x):
        routes, weights = ops.linear.moe_route(s.router(x), 2, 1, routing.softmax())
        y = ops.linear.weighted_sum(ops.linear.indexed_matmul(x, s.bank, routes, 1), weights)
        return s.up(y)

    return module(s, forward)

def forward(s, inputs):
    x = s.inner(s.embed(inputs.tokens()))
    for l in s.layers + s.tower:
        x = l(x)
    fused = s.draft.join(x) + s.draft.token(s.embed(inputs.tokens()))
    output("logits", ops.linear.lm_head(s.draft.up(fused), s.head))

def model():
    return program(
        struct(
            embed = embed(64, 64),
            inner = linear(64, 64),
            layers = [layer(), layer()],
            tower = [linear(64, 64)],
            draft = struct(join = linear(64, 64), token = linear(64, 64), up = linear(64, 64)),
            head = linear(64, 64),
        ),
        forward,
        parts = {"vision": "tower", "mtp": "draft"},
        exclusive = [["mtp"]],
    )
"#;

#[test]
fn an_import_lays_a_repeated_product_at_its_target() {
    let source = Source::files([("m.poem", ENTRY)]).unwrap();
    let program = Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let laid = program.laid(Dtype::U4g64, &Knobs::default()).unwrap();
    let named: Vec<&str> = laid.keys().map(String::as_str).collect();
    assert_eq!(
        named,
        [
            "draft.up",
            "layers.0.bank",
            "layers.0.up",
            "layers.1.bank",
            "layers.1.up"
        ]
    );
    // What is stored already stays as it is.
    let mut knobs = Knobs::default();
    let kept = Precision::of(Dtype::U8g64);
    knobs.precisions.insert("layers.0.up".to_string(), kept);
    let laid = program.laid(Dtype::U4g64, &knobs).unwrap();
    assert_eq!(laid["layers.0.up"], kept);
}

/// The head SAM 2 scores its masks by, whose scores for one object lie nearer
/// than codes tell apart, is stored as a release does by an import to 4 bits,
/// beside an attention it codes.
#[test]
fn sam_2_s_score_head_is_stored_as_released() {
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let models = Source::dir(models);
    let program = Program::open(&models, "sam2.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let laid = program.laid(Dtype::U4g64, &Knobs::default()).unwrap();
    let coded = |path: &str| (laid.get(path)).is_some_and(|at| at.dtype == Dtype::U4g64);
    assert!(coded("mask_dec.final_t2i.q.w"), "{:?}", laid.keys());
    let head = program.named("mask_dec.iou_head.**");
    for layer in ["proj_in", "mid", "proj_out"] {
        let path = format!("mask_dec.iou_head.{layer}.w");
        assert!(head.contains(&path), "no `{path}` among {head:?}");
        assert!(!coded(&path), "`{path}` lies in codes");
    }
}

/// A stack an importer states by its weight is coded where its products weigh
/// over that in bf16; its embedding, its norms' gains and what stands once are
/// not, nor any of it at a float.
#[test]
fn a_stack_is_coded_where_it_weighs_over_what_its_importer_states() {
    const MODEL: &str = r#"
def forward(s, inputs):
    x = s.te.embed(inputs.tokens())
    for l in s.te.layers:
        x = (x.cast(dtype.f32) * l.gain.cast(dtype.f32)).cast(x.dtype)
        x = l.down(l.up(x))
    output("logits", ops.linear.lm_head(s.te.proj(x), s.head))

def layer():
    return struct(gain = weight([64]), up = linear(64, 8192), down = linear(8192, 64))

def model():
    te = struct(embed = embed(64, 64), layers = [layer() for _ in range(LAYERS)], proj = linear(64, 64))
    return program(struct(te = te, head = linear(64, 64)), forward)
"#;
    const IMPORTER: &str = r#"
def checkpoints(b, s, c):
    return []

def precisions(target, c):
    return {"te.**": (dtype.u8g64 if bits(target) < 8 else target, 1)}
"#;
    // A layer's products weigh 2 MiB in bf16: 512 of them, 1 GiB.
    for (layers, target, coded) in [
        (512, Dtype::U4g64, 0),
        (513, Dtype::U4g64, 2 * 513),
        (513, Dtype::Bf16, 0),
    ] {
        let model = MODEL.replace("LAYERS", &layers.to_string());
        // (an importer is found beside a directory of models alone)
        let root = tempfile::tempdir().unwrap();
        for (at, text) in [("models/m.poem", &*model), ("importers/m.poem", IMPORTER)] {
            let file = root.path().join(at);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, text).unwrap();
        }
        let source = Source::dir(root.path().join("models"));
        let program = Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"));
        let laid = program.laid(target, &Knobs::default()).unwrap();
        assert_eq!(
            laid.len(),
            coded,
            "{layers} at {target:?}: {:?}",
            laid.keys()
        );
        for (path, at) in &laid {
            assert!(path.ends_with(".up") || path.ends_with(".down"), "{path}");
            assert_eq!(at.dtype, Dtype::U8g64, "{path}");
        }
    }
}
