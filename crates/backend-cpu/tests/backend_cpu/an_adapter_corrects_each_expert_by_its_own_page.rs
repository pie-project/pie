//! An adapter of a routed bank corrects each routed row by its page for the
//! row's expert: a lane that carries one answers as the model whose experts
//! hold the corrections, each adapter its own, and a lane that carries none
//! as the model laid without a place for any, bit for bit.

use std::collections::BTreeMap;

use backend_cpu::Forward;
use backend_cpu::forward::{Output, Values};
use poem::star::{Knobs, Method, Program, Source};
use poem_compiler::testing;
use poem_ir::{Dtype, Platform, Request, Trace, Ty};

const HIDDEN: usize = 16;
const INTER: usize = 24;
const EXPERTS: usize = 6;
const RANK: usize = 3;
const TOKENS: [u32; 5] = [3, 17, 42, 9, 60];

/// The banks an adapter corrects: each one's rows an expert, and its columns.
const BANKS: [(&str, usize, usize); 3] = [
    ("gate", INTER, HIDDEN),
    ("up", INTER, HIDDEN),
    ("down", HIDDEN, INTER),
];

fn program() -> Program {
    let src = format!(
        r#"
s = struct(
    embed = embed(64, {HIDDEN}, dtype.bf16),
    router = linear({HIDDEN}, {EXPERTS}, dtype.bf16),
    gate = expert_bank({EXPERTS}, {INTER}, {HIDDEN}, dtype.bf16),
    up = expert_bank({EXPERTS}, {INTER}, {HIDDEN}, dtype.bf16),
    down = expert_bank({EXPERTS}, {HIDDEN}, {INTER}, dtype.bf16),
    head = linear({HIDDEN}, 64, dtype.bf16),
)

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    routes, weights = ops.linear.moe_route(s.router(x), {EXPERTS}, 2, routing.softmax())
    gate = ops.linear.indexed_matmul(x, s.gate, routes, 2)
    up = ops.linear.indexed_matmul(x, s.up, routes, 2)
    down = ops.linear.indexed_matmul(ops.elemwise.mul(ops.elemwise.silu(gate), up), s.down, routes, 2)
    output("logits", s.head(ops.elemwise.add(x, ops.linear.weighted_sum(down, weights))))

def model():
    return program(s, forward)
"#
    );
    let source = Source::files([("experts.poem", src.as_str())]).unwrap();
    Program::open(&source, "experts.poem").unwrap_or_else(|e| panic!("{e:#}"))
}

/// The program's trace with a place at each of `banks`, computing in f32.
fn laid(banks: &[(&str, usize, usize)]) -> Trace {
    laid_by(&program(), banks, None)
}

/// [`laid`] of `program`, corrected by `method` where that is not LoRA.
fn laid_by(program: &Program, banks: &[(&str, usize, usize)], method: Option<&Method>) -> Trace {
    let knobs = Knobs {
        adapters: (banks.iter())
            .map(|(path, ..)| ((*path).to_string(), RANK as u32))
            .collect(),
        methods: (banks.iter())
            .filter_map(|(path, ..)| Some(((*path).to_string(), method?.clone())))
            .collect(),
        ..Knobs::default()
    };
    let trace = (program.trace("experts", Platform::Cuda, &knobs)).expect("it traces");
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    let mut trace = poem_compiler::catalog::lowered(trace, &deploy).expect("it lowers");
    for decl in &mut trace.values {
        if let Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
    // A merged weight is no bf16 value: rounded, it would answer otherwise.
    for param in &mut trace.params {
        param.dtype = Dtype::F32;
    }
    for bank in &mut trace.banks {
        bank.dtype = Dtype::F32;
    }
    trace
}

fn values(name: &str, count: usize) -> Vec<f32> {
    let mut seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect()
}

fn adapter(tag: &str) -> BTreeMap<String, Vec<f32>> {
    let half = |bank: &str, role: &str, count| {
        let name = format!("{bank}.{role}");
        let own = values(&format!("{tag}:{name}"), count);
        (name, own)
    };
    (BANKS.into_iter())
        .flat_map(|(bank, rows, cols)| {
            [
                half(bank, "lora_a", EXPERTS * RANK * cols),
                half(bank, "lora_b", EXPERTS * rows * RANK),
            ]
        })
        .collect()
}

/// The model's own values, `adapter`'s corrections added to its experts.
fn merged(adapter: &BTreeMap<String, Vec<f32>>) -> impl Fn(&str, usize) -> Vec<f32> {
    move |name, count| {
        let mut own = values(name, count);
        let Some((bank, rows, cols)) = BANKS.into_iter().find(|(bank, ..)| *bank == name) else {
            return own;
        };
        let (a, b) = (
            &adapter[&format!("{bank}.lora_a")],
            &adapter[&format!("{bank}.lora_b")],
        );
        for (i, w) in own.iter_mut().enumerate() {
            let (expert, row, col) = (i / (rows * cols), i / cols % rows, i % cols);
            *w += (0..RANK)
                .map(|r| b[(expert * rows + row) * RANK + r] * a[(expert * RANK + r) * cols + col])
                .sum::<f32>();
        }
        own
    }
}

fn answer(
    trace: &Trace,
    held: &dyn Fn(&str, usize) -> Vec<f32>,
    adapters: &[BTreeMap<String, Vec<f32>>],
    lane: Option<usize>,
) -> Vec<f32> {
    let mut forward = Forward::new(trace.clone(), None, held).expect("it loads");
    for (slot, planes) in adapters.iter().enumerate() {
        forward.bind_adapter(slot, planes).expect("its planes bind");
    }
    let request = Request::new(TOKENS.len() as u32, false).adapted(lane.is_some());
    let routes = [lane.map_or(-1, |slot| slot as i32); TOKENS.len()];
    let outs = forward.step_adapted(&TOKENS, 0, trace.facts.word(&request), &routes);
    let logits = (outs.expect("it runs").into_iter()).find(|out| out.name == "logits");
    match logits {
        Some(Output {
            values: Values::F32(v),
            ..
        }) => v,
        _ => panic!("no f32 logits"),
    }
}

#[test]
fn an_adapter_corrects_each_expert_by_its_own_page() {
    let (plain, placed) = (laid(&[]), laid(&BANKS));
    let adapters = [adapter("first"), adapter("second")];
    let own = answer(&plain, &values, &[], None);
    assert_eq!(answer(&placed, &values, &adapters, None), own);
    for (slot, planes) in adapters.iter().enumerate() {
        let want = answer(&plain, &merged(planes), &[], None);
        let got = answer(&placed, &values, &adapters, Some(slot));
        assert!(
            testing::worst(&want, &own) > 1e-2,
            "adapter {slot} moves nothing"
        );
        let off = testing::worst(&want, &got);
        assert!(off < 1e-4, "adapter {slot}: {off} off its merged model");
    }
}

/// IA3 scales each expert's outputs by that expert's own numbers: the model
/// whose experts' rows are scaled answers the same.
#[test]
fn a_scale_reads_its_expert_s_row() {
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let ia3 = Method::open(&models, "ia3.poem").unwrap();
    let scale = |bank: &str, rows: usize| values(&format!("ia3:{bank}"), EXPERTS * rows);
    let planes = (BANKS.into_iter())
        .map(|(bank, rows, _)| (format!("{bank}.scale"), scale(bank, rows)))
        .collect();
    let merged = |name: &str, count: usize| {
        let mut own = values(name, count);
        if let Some((bank, rows, cols)) = BANKS.into_iter().find(|(bank, ..)| *bank == name) {
            let scale = scale(bank, rows);
            (own.iter_mut().enumerate()).for_each(|(i, w)| *w *= scale[i / cols]);
        }
        own
    };
    let placed = laid_by(&program(), &BANKS, Some(&ia3));
    let want = answer(&laid(&[]), &merged, &[], None);
    let got = answer(&placed, &values, &[planes], Some(0));
    let off = testing::worst(&want, &got);
    assert!(off < 1e-5, "{off} off its scaled model");
}

/// A method of one's own does what its file says, whatever that is: here a
/// gain on the answer and a correction that is not linear in the input, over
/// three banks. A model that writes the same out answers the same, and a lane
/// without an adapter as the model alone.
#[test]
fn a_method_of_one_s_own_does_what_its_file_says() {
    let model = |fields: &str, middle: &str| {
        let src = format!(
            r#"
s = struct(
    embed = embed(64, {HIDDEN}, dtype.bf16),
    up = linear({HIDDEN}, {INTER}, dtype.bf16),
    head = linear({INTER}, 64, dtype.bf16),{fields}
)

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    output("logits", s.head({middle}))

def model():
    return program(s, forward)
"#
        );
        let source = Source::files([("m.poem", src.as_str())]).unwrap();
        Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"))
    };
    let bent = "
def banks(in_dim, out_dim, rank):
    return struct(
        into = adapter_weight([rank, in_dim]),
        back = adapter_weight([out_dim, rank]),
        gain = adapter_weight([out_dim]),
    )

def forward(s, x, y):
    return y * s.gain + ops.linear.matmul(ops.elemwise.silu(ops.linear.matmul(x, s.into)), s.back)
";
    let source = Source::files([("lib/adapters/bent.poem", bent)]).unwrap();
    let bent = Method::of(&source, "bent.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let plain = model("", "s.up(x)");
    let written = model(
        &format!(
            "
    into = linear({HIDDEN}, {RANK}, dtype.bf16),
    back = linear({RANK}, {INTER}, dtype.bf16),
    gain = weight([{INTER}]),"
        ),
        "s.up(x) * s.gain + s.back(ops.elemwise.silu(s.into(x)))",
    );
    let place = [("up", INTER, HIDDEN)];
    let planes = [
        ("into", RANK * HIDDEN),
        ("back", INTER * RANK),
        ("gain", INTER),
    ]
    .map(|(bank, count)| (format!("up.{bank}"), values(bank, count)));
    let adapters = [BTreeMap::from(planes)];
    let placed = laid_by(&plain, &place, Some(&bent));
    let own = answer(&laid_by(&plain, &[], None), &values, &[], None);
    assert_eq!(answer(&placed, &values, &adapters, None), own);
    let want = answer(&laid_by(&written, &[], None), &values, &[], None);
    let got = answer(&placed, &values, &adapters, Some(0));
    assert!(testing::worst(&want, &own) > 1e-2, "it moves nothing");
    let off = testing::worst(&want, &got);
    assert!(off < 1e-5, "{off} off the model that writes it out");
}

/// A model that reads its embedding as its head too has the head corrected
/// and the embedding left: it answers as one whose own head holds the
/// embedding and the correction.
#[test]
fn a_tied_head_is_corrected_and_its_embedding_is_not() {
    let model = |field: &str, head: &str| {
        let src = format!(
            r#"
s = struct(
    embed = embed(64, {HIDDEN}, dtype.bf16),
    mid = linear({HIDDEN}, {HIDDEN}, dtype.bf16),{field}
)

def forward(s, inputs):
    x = ops.elemwise.silu(s.mid(s.embed(inputs.tokens()))).read()
    output("logits", ops.linear.lm_head(x, {head}))

def model():
    return program(s, forward)
"#
        );
        let source = Source::files([("m.poem", src.as_str())]).unwrap();
        Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"))
    };
    let tied = model("", "s.embed");
    let own = model(
        &format!("\n    head = linear({HIDDEN}, 64, dtype.bf16),"),
        "s.head",
    );
    let [a, b] = [("lora_a", RANK * HIDDEN), ("lora_b", 64 * RANK)]
        .map(|(role, count)| (format!("embed.lm_head.{role}"), values(role, count)));
    let merged = |name: &str, count: usize| match name {
        "head" => {
            let mut head = values("embed", count);
            for (i, w) in head.iter_mut().enumerate() {
                let (row, col) = (i / HIDDEN, i % HIDDEN);
                *w += (0..RANK)
                    .map(|r| b.1[row * RANK + r] * a.1[r * HIDDEN + col])
                    .sum::<f32>();
            }
            head
        }
        _ => values(name, count),
    };
    let place = [("embed.lm_head", 64, HIDDEN)];
    let plain = answer(&laid_by(&tied, &[], None), &values, &[], None);
    let want = answer(&laid_by(&own, &[], None), &merged, &[], None);
    let placed = laid_by(&tied, &place, None);
    let adapters = [BTreeMap::from([a.clone(), b.clone()])];
    assert_eq!(answer(&placed, &values, &adapters, None), plain);
    let got = answer(&placed, &values, &adapters, Some(0));
    assert!(testing::worst(&want, &plain) > 1e-2, "it moves nothing");
    let off = testing::worst(&want, &got);
    assert!(off < 1e-5, "{off} off the model with a head of its own");
}
