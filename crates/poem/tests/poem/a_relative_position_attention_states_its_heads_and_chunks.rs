//! `attn.rel_pos` records one node for every head, its heads read off its biases, its chunks
//! and its sinusoid base as stated, and refuses what it cannot read.

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
use poem_ir::{Attn, Chunks, Operation};

const HEADS: u64 = 4;
const HEAD_DIM: u64 = 32;
const C: u64 = HEADS * HEAD_DIM;

struct RelPos {
    chunk: Option<u32>,
    left: Option<u32>,
    bias: Dtype,
    heads: u64,
}

impl ForwardHybrid for RelPos {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Voxel, C as u32, None);
        let d = C / self.heads;
        let o = ops::attn::rel_pos(
            &x,
            &x,
            &x,
            &grid,
            &Weight::sym("rel_k", [C, C], Dtype::Bf16),
            &Weight::sym("bias_u", [self.heads, d], self.bias),
            &Weight::sym("bias_v", [self.heads, d], self.bias),
            0.125,
            self.chunk,
            self.left,
            None,
        )
        .unwrap();
        poem::output("o", &o, Some(&grid));
    }
}

fn node(m: &RelPos) -> Attn {
    let trace = trace_hybrid("rel-pos", m, Platform::Cuda);
    let mut found = trace.nodes.iter().filter_map(|n| match &n.op {
        Operation::Attn(a @ Attn::RelPos { .. }) => Some(a.clone()),
        _ => None,
    });
    let a = found.next().expect("a rel_pos node");
    assert!(found.next().is_none(), "one node for every head");
    a
}

fn refused(m: RelPos) -> String {
    let caught = std::panic::catch_unwind(|| {
        trace_hybrid("rel-pos", &m, Platform::Cuda);
    });
    match caught {
        Ok(()) => panic!("the attention was accepted"),
        Err(payload) => payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default(),
    }
}

#[test]
fn a_relative_position_attention_states_its_heads_and_chunks() {
    let whole = RelPos {
        chunk: None,
        left: None,
        bias: Dtype::F32,
        heads: HEADS,
    };
    let Attn::RelPos {
        heads,
        chunks,
        base,
        sm_scale,
        ..
    } = node(&whole)
    else {
        unreachable!()
    };
    assert_eq!((heads, chunks, base, sm_scale), (4, None, 10_000.0, 0.125));
    let chunked = RelPos {
        chunk: Some(4),
        left: Some(14),
        ..whole
    };
    let Attn::RelPos { chunks, .. } = node(&chunked) else {
        unreachable!()
    };
    assert_eq!(chunks, Some(Chunks { size: 4, left: 14 }));
    assert_eq!(
        Chunks::bounds(chunks, 100, 61),
        (4, 64),
        "chunk 15 reads chunks 1..=15"
    );
    assert_eq!(
        Chunks::bounds(chunks, 70, 69),
        (12, 70),
        "the last chunk ends with the clip"
    );
    assert_eq!(
        Chunks::bounds(chunks, 70, 5),
        (0, 8),
        "an early chunk reads from the first"
    );
    assert_eq!(Chunks::bounds(None, 70, 3), (0, 70));
}

#[test]
fn what_it_cannot_read_is_refused() {
    let base = || RelPos {
        chunk: None,
        left: None,
        bias: Dtype::F32,
        heads: HEADS,
    };
    let why = refused(RelPos {
        chunk: Some(4),
        ..base()
    });
    assert!(why.contains("both or neither"), "{why}");
    let why = refused(RelPos {
        bias: Dtype::Bf16,
        ..base()
    });
    assert!(why.contains("biases are f32"), "{why}");
    let why = refused(RelPos { heads: 3, ..base() });
    assert!(why.contains("heads"), "{why}");
}

/// As a `.poem` spells it: chunks by name, or left out for the whole clip.
#[test]
fn a_program_spells_it() {
    const ENTRY: &str = r#"
def forward(s, inputs):
    grid = inputs.grid()
    x = inputs.input("x", dtype.bf16, "voxel", 128)
    y = ops.attn.rel_pos(x, x, x, grid, s.rel_k, s.bias_u, s.bias_v, 0.125)
    y = ops.attn.rel_pos(y, y, y, grid, s.rel_k, s.bias_u, s.bias_v, 0.125, chunk = 4, left_chunks = 14)
    output("o", y, grid = grid)

def checkpoints(b, s):
    b.read(s.rel_k, "rel_k")
    b.read(s.bias_u, "bias_u")
    b.read(s.bias_v, "bias_v")

def model():
    return program(
    struct(
        rel_k = weight([128, 128], dtype.bf16),
        bias_u = weight([4, 32], dtype.f32),
        bias_v = weight([4, 32], dtype.f32),
    ),
    forward,
    checkpoints = checkpoints,
)
"#;
    let source = Source::files([("m.poem", ENTRY)]).expect("the source");
    let program = Program::open(&source, "m.poem").expect("the program opens");
    let trace = program
        .trace("m", Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let chunks: Vec<_> = (trace.nodes.iter())
        .filter_map(|n| match &n.op {
            Operation::Attn(Attn::RelPos { chunks, .. }) => Some(*chunks),
            _ => None,
        })
        .collect();
    assert_eq!(chunks, [None, Some(Chunks { size: 4, left: 14 })]);
}
