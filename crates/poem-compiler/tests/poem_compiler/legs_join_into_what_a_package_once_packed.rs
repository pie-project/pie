//! A model stating q, k and v apart (each with its bias) and a gate and an
//! up apart is, once its products of one activation are joined, the model
//! stating them packed: one product by the joined weight, its bias added
//! once, split after; one packed gated unit.

use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
use poem_ir::{RaggedMask, canon};

const VOCAB: u32 = 64;
const HIDDEN: u64 = 128;
const Q: u64 = 128;
const KV: u64 = 32;
const INTER: u64 = 256;

fn weight(name: &str, rows: u64) -> Weight {
    Weight::sym(name, [rows, HIDDEN], Dtype::Bf16)
}

fn bias(name: &str, rows: u64, heads: u64) -> Weight {
    Weight::sym(name, [rows], Dtype::Bf16)
        .columns()
        .heads([heads])
}

struct Apart {
    embed: Weight,
    q: Weight,
    k: Weight,
    v: Weight,
    q_bias: Weight,
    k_bias: Weight,
    v_bias: Weight,
    gate: Weight,
    up: Weight,
    head: Weight,
}

struct Packed {
    embed: Weight,
    qkv: Weight,
    qkv_bias: Weight,
    gate_up: Weight,
    head: Weight,
}

fn embed() -> Weight {
    Weight::sym("embed", [u64::from(VOCAB), HIDDEN], Dtype::Bf16)
}

fn head() -> Weight {
    Weight::sym("head", [u64::from(VOCAB), HIDDEN], Dtype::Bf16)
}

/// The three legs in one row, a key's and a value's columns each beside four
/// of a query's.
fn summed(q: &poem::Value, k: &poem::Value, v: &poem::Value) -> poem::Value {
    let beside = |x| ops::rows::spread(x, (Q / KV) as u32);
    ops::elemwise::add(&ops::elemwise::add(q, &beside(k)), &beside(v))
}

impl ForwardHybrid for Apart {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let q = ops::elemwise::add_bias(&self.q_bias, &ops::linear::matmul(&x, &self.q));
        let k = ops::elemwise::add_bias(&self.k_bias, &ops::linear::matmul(&x, &self.k));
        let v = ops::elemwise::add_bias(&self.v_bias, &ops::linear::matmul(&x, &self.v));
        let h = summed(&q, &k, &v);
        let gate = ops::linear::matmul(&h, &self.gate);
        let up = ops::linear::matmul(&h, &self.up);
        let f = ops::linear::glu(&gate, poem_ir::GluAct::Swiglu, None, Some(&up), None, None);
        let logits = ops::linear::lm_head(&f, &self.head);
        poem::output("logits", &logits, None);
    }
}

impl ForwardHybrid for Packed {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let qkv = ops::elemwise::add_bias(&self.qkv_bias, &ops::linear::matmul(&x, &self.qkv));
        let (q, k, v) = ops::gather::split_qkv(&qkv, Q as u32, KV as u32);
        let h = summed(&q, &k, &v);
        let packed = ops::linear::matmul(&h, &self.gate_up);
        let f = ops::linear::glu(
            &packed,
            poem_ir::GluAct::Swiglu,
            Some(INTER as u32),
            None,
            None,
            None,
        );
        let logits = ops::linear::lm_head(&f, &self.head);
        poem::output("logits", &logits, None);
    }
}

#[test]
fn legs_join_into_what_a_package_once_packed() {
    let apart = Apart {
        embed: embed(),
        q: weight("q", Q).columns().heads([4]),
        k: weight("k", KV).columns().heads([1]),
        v: weight("v", KV).columns().heads([1]),
        q_bias: bias("q_bias", Q, 4),
        k_bias: bias("k_bias", KV, 1),
        v_bias: bias("v_bias", KV, 1),
        gate: weight("gate", INTER).columns(),
        up: weight("up", INTER).columns(),
        head: head(),
    };
    let packed = Packed {
        embed: embed(),
        qkv: weight("qkv", Q + 2 * KV)
            .packed([Q, KV, KV])
            .heads([4, 1, 1]),
        qkv_bias: Weight::sym("qkv_bias", [Q + 2 * KV], Dtype::Bf16)
            .packed([Q, KV, KV])
            .heads([4, 1, 1]),
        gate_up: weight("gate_up", 2 * INTER).packed([INTER, INTER]),
        head: head(),
    };
    let joined = poem_compiler::pack::pack(trace_hybrid("micro", &apart, Platform::Cuda));
    let want = trace_hybrid("micro", &packed, Platform::Cuda);
    assert_eq!(canon::difference(&want, &joined), None);
    let joins = poem_compiler::pack::joins(&trace_hybrid("micro", &apart, Platform::Cuda));
    let names: Vec<&str> = joins.iter().map(|j| j.name.as_str()).collect();
    assert_eq!(names, ["qkv", "qkv_bias", "gate_up"]);
}

struct OneFormat {
    embed: Weight,
    gate: Weight,
    up: Weight,
    head: Weight,
}

impl ForwardHybrid for OneFormat {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let gate = ops::linear::matmul(&x, &self.gate);
        let up = ops::linear::matmul(&x, &self.up);
        let f = ops::linear::glu(&gate, poem_ir::GluAct::Swiglu, None, Some(&up), None, None);
        let logits = ops::linear::lm_head(&f, &self.head);
        poem::output("logits", &logits, None);
    }
}

/// The codes of block FP8 and MXFP8 are all raw e4m3: joined, cut across
/// two ranks and tiled, they state the format their legs do, and legs of two
/// formats stay apart, whatever their planes have in common.
#[test]
fn a_join_holds_the_format_its_legs_do() {
    let gated = |gate: Dtype, up: Dtype| {
        // Block FP8 of no f32 factors and MXFP8 are read against quantized
        // activations alone.
        let at = |dtype: Dtype| match dtype {
            Dtype::Fp8b128 | Dtype::Fp8b32 | Dtype::Mxfp8 => *poem::Precision::ACTED
                .iter()
                .find(|p| p.dtype == dtype)
                .unwrap(),
            _ => dtype.into(),
        };
        let leg = |name: &str, dtype| Weight::at(name, [INTER, HIDDEN], at(dtype)).columns();
        let model = OneFormat {
            embed: embed(),
            gate: leg("gate", gate),
            up: leg("up", up),
            head: Weight::sym("head", [u64::from(VOCAB), INTER], Dtype::Bf16),
        };
        trace_hybrid("micro", &model, Platform::Cuda)
    };
    let formats = [
        Dtype::E4m3tile128,
        Dtype::E4m3g128,
        Dtype::Fp8b128,
        Dtype::Fp8b32,
        Dtype::Mxfp8,
        Dtype::U4g64,
    ];
    for format in formats {
        let packed = poem_compiler::pack::pack(gated(format, format));
        for world in [1, 2] {
            let cut = poem_compiler::shard::shard(packed.clone(), world)
                .unwrap_or_else(|why| panic!("{format:?} across {world}: {why:?}"));
            let tiled = poem_compiler::tile::tile(cut);
            let joined = (tiled.params.iter())
                .find(|p| p.name == "gate_up")
                .unwrap_or_else(|| panic!("{format:?}: the legs join"));
            let held = match joined.weight_format() {
                Dtype::U4g64tiled => Dtype::U4g64,
                other => other,
            };
            assert_eq!(held, format, "across {world}");
        }
        for other in formats.into_iter().filter(|o| *o != format) {
            let packed = poem_compiler::pack::pack(gated(format, other));
            assert!(
                packed.params.iter().all(|p| p.name != "gate_up"),
                "{format:?} joins {other:?}"
            );
        }
    }
}

const EXPERTS: u64 = 8;
const TOP_K: u32 = 2;

struct Banks {
    embed: Weight,
    router: Weight,
    gate: Option<Weight>,
    up: Option<Weight>,
    gate_up: Option<Weight>,
    down: Weight,
    head: Weight,
}

impl ForwardHybrid for Banks {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        use ops::linear::{glu, indexed_matmul, matmul, moe_route, weighted_sum};
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let logits = matmul(&x, &self.router);
        let (routes, weights) = moe_route(
            &logits,
            EXPERTS as u32,
            TOP_K,
            poem_ir::RouteScore::Softmax,
            None,
            None,
            None,
            None,
            None,
        );
        let act = match (&self.gate, &self.up, &self.gate_up) {
            (Some(gate), Some(up), None) => {
                let gate = indexed_matmul(&x, gate, &routes, TOP_K, None);
                let up = indexed_matmul(&x, up, &routes, TOP_K, None);
                glu(&gate, poem_ir::GluAct::Swiglu, None, Some(&up), None, None)
            }
            (None, None, Some(gate_up)) => {
                let packed = indexed_matmul(&x, gate_up, &routes, TOP_K, None);
                glu(
                    &packed,
                    poem_ir::GluAct::Swiglu,
                    Some(INTER as u32),
                    None,
                    None,
                    None,
                )
            }
            _ => unreachable!("a micro states its banks one way"),
        };
        let routed = indexed_matmul(&act, &self.down, &routes, TOP_K, None);
        let y = weighted_sum(&routed, &weights);
        let logits = ops::linear::lm_head(&y, &self.head);
        poem::output("logits", &logits, None);
    }
}

/// A gate's bank and an up's selected over one route, apart, join into the
/// packed bank a package once stated.
#[test]
fn routed_legs_join_into_one_bank() {
    let bank = |name: &str, rows: u64| Weight::sym(name, [EXPERTS, rows, HIDDEN], Dtype::Bf16);
    let banks = |gate: Option<Weight>, up: Option<Weight>, gate_up: Option<Weight>| Banks {
        embed: embed(),
        router: Weight::sym("router", [EXPERTS, HIDDEN], Dtype::Bf16),
        gate,
        up,
        gate_up,
        down: Weight::sym("down", [EXPERTS, HIDDEN, INTER], Dtype::Bf16).bank([HIDDEN]),
        head: head(),
    };
    let apart = banks(
        Some(bank("gate", INTER).bank([INTER])),
        Some(bank("up", INTER).bank([INTER])),
        None,
    );
    let packed = banks(
        None,
        None,
        Some(bank("gate_up", 2 * INTER).bank([INTER, INTER])),
    );
    let joined = poem_compiler::pack::pack(trace_hybrid("moe", &apart, Platform::Cuda));
    let want = trace_hybrid("moe", &packed, Platform::Cuda);
    assert_eq!(canon::difference(&want, &joined), None);
    let joins = poem_compiler::pack::joins(&trace_hybrid("moe", &apart, Platform::Cuda));
    assert_eq!(joins.len(), 1);
    assert_eq!((joins[0].name.as_str(), joins[0].axis), ("gate_up", 1));
}

/// Two blocks, each attending its own rows and then one context both read.
struct Blocks {
    blocks: Vec<[Weight; 6]>,
}

impl ForwardHybrid for Blocks {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let context = ops::gather::embed(&inputs.tokens(), &embed(), VOCAB);
        let (perm, bounds) = (inputs.row_permutation(), inputs.group_indptr());
        let pack = |x: &poem::Value| ops::gather::pack_rows(x, &perm);
        let attend = |x: &poem::Value, read: &poem::Value, legs: &[Weight]| {
            let [q, k, v] = [(x, 0), (read, 1), (read, 2)]
                .map(|(from, leg)| pack(&ops::linear::matmul(from, &legs[leg])));
            let y = ops::attn::ragged(&q, &k, &v, &bounds, &bounds, 32, 0.125, RaggedMask::None)
                .expect("heads of one width");
            ops::elemwise::residual_add(&ops::gather::unpack_rows(&y, &perm), x)
        };
        let mut x = ops::elemwise::residual_add(&context, &context);
        for legs in &self.blocks {
            x = attend(&x, &x, &legs[..3]);
            x = attend(&x, &context, &legs[3..]);
        }
        poem::output("logits", &ops::linear::lm_head(&x, &head()), None);
    }
}

/// A block's q, k and v join, and its keys and values of a context, but not
/// two blocks' of one context: joined, they would all be held until the last
/// block had read its own.
#[test]
fn a_context_two_blocks_read_is_joined_in_each() {
    let blocks = (0..2)
        .map(|b| {
            ["q", "k", "v", "cross_q", "cross_k", "cross_v"].map(|leg| {
                let name = format!("blocks.{b}.{leg}");
                Weight::sym(name.as_str(), [HIDDEN, HIDDEN], Dtype::Bf16)
                    .columns()
                    .heads([4])
            })
        })
        .collect();
    let trace = trace_hybrid("blocks", &Blocks { blocks }, Platform::Cuda);
    let joins: Vec<Vec<String>> = (poem_compiler::pack::joins(&trace).into_iter())
        .map(|join| join.legs)
        .collect();
    let legs = |b: u32, of: &[&str]| -> Vec<String> {
        of.iter().map(|leg| format!("blocks.{b}.{leg}")).collect()
    };
    assert_eq!(
        joins,
        [
            legs(0, &["q", "k", "v"]),
            legs(0, &["cross_k", "cross_v"]),
            legs(1, &["q", "k", "v"]),
            legs(1, &["cross_k", "cross_v"]),
        ]
    );
}
