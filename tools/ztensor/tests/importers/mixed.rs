//! A release may store its layers in unlike codes: block FP8 in one, NVFP4 in
//! the next, its routed experts in MXFP4 under a path its importer keeps
//! wide. It deploys as `ztensor import` reads it: each weight in its own
//! codes, the FP8 products computing as the codes ask, the others plain.

use std::collections::BTreeMap;

use crate::common::Tensors;
use poem::Dtype;
use poem::star::{Program, Source};
use poem_ir::{Def, Linear, Operation, Platform};

const MODEL: &str = r#"
def named(word):
    return getattr(dtype, word) if word != None else None

def layer(at):
    s = struct(
        up = linear(128, 128, dtype = at),
        mlp = struct(router = linear(128, 2), bank = expert_bank(2, 128, 128)),
    )

    def forward(s, x):
        routes, weights = ops.linear.moe_route(s.mlp.router(x), 2, 1, routing.softmax())
        y = ops.linear.weighted_sum(ops.linear.indexed_matmul(x, s.mlp.bank, routes, 1), weights)
        return s.up(y)

    return module(s, forward)

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    for l in s.layers:
        x = l(x)
    output("logits", ops.linear.lm_head(x, s.head))

def model(dtype = None):
    at = named(dtype)
    return program(
        struct(embed = embed(128, 128), layers = [layer(at), layer(at)], head = linear(128, 128)),
        forward,
    )
"#;

const IMPORTER: &str = r#"
def read(b, s):
    b.reads_leaf(s.embed, "embed")
    b.reads_leaf(s.head, "head")
    for l, codes in enumerate([dtype.e4m3tile128, dtype.nvfp4]):
        at = "layers.{}.".format(l)
        b.reads_leaf(s.layers[l].up, at + "up", yields = codes)
        b.reads_leaf(s.layers[l].mlp.router, at + "router")
        b.reads_leaf(s.layers[l].mlp.bank, at + "bank", yields = dtype.mxfp4)

def checkpoints(b, s, c):
    return [checkpoint("hf", recognizes = lambda ckpt: has("layers.0.bank"), extra = read)]

def precisions(target, c):
    return {"layers.*.mlp.**": dtype.bf16}
"#;

#[test]
fn a_release_storing_its_layers_in_unlike_codes_deploys() {
    let dir = tempfile::tempdir().unwrap();
    for (of, text) in [("models", MODEL), ("importers", IMPORTER)] {
        std::fs::create_dir(dir.path().join(of)).unwrap();
        std::fs::write(dir.path().join(of).join("mixed.poem"), text).unwrap();
    }
    let mut tensors = Tensors::new("");
    for name in ["embed", "head", "layers.0.up", "layers.1.up"] {
        tensors.put(name, &[128, 128]);
    }
    for l in 0..2 {
        tensors.put(format!("layers.{l}.router"), &[2, 128]);
        tensors.put(format!("layers.{l}.bank"), &[2, 128, 128]);
    }
    let release = tensors.release();
    let src = checkpoint::file::snapshot::open(release.path()).expect("the release opens");
    let program = Program::open(&Source::dir(dir.path().join("models")), "mixed.poem")
        .unwrap_or_else(|why| panic!("{why:#}"));
    let served = runtime::catalog::Deployment::of_program(program, "mixed", &src, None, None, 1, 1)
        .unwrap_or_else(|why| panic!("{}", why.0));
    let held = &served.program().knobs.precisions;
    let at = |name: &str| held.get(name).map(|p| p.dtype);
    assert_eq!(at("layers.0.mlp.bank"), Some(Dtype::Mxfp4), "{held:?}");
    assert_eq!(at("layers.1.up"), Some(Dtype::Nvfp4), "{held:?}");

    let said = (served.program().program).computes_plain(&src, held);
    assert!(
        said.iter()
            .any(|line| line.contains("1 weights are stored in nvfp4")),
        "{said:?}"
    );

    let trace = served.trace(Platform::Cuda);
    let quantized: BTreeMap<&str, bool> = (trace.nodes.iter())
        .filter_map(|node| match &node.op {
            Operation::Linear(Linear::Matmul { w, quant, .. }) => {
                let Def::Weight(at) = trace.values[w.0 as usize].def else {
                    return None;
                };
                Some((trace.params[at as usize].name.as_str(), quant.is_some()))
            }
            _ => None,
        })
        .collect();
    assert!(quantized["layers.0.up"], "{quantized:?}");
    assert!(!quantized["layers.1.up"], "{quantized:?}");
}
