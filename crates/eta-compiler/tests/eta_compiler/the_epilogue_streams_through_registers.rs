use crate::msl_corpus::Served;
use eta_compiler::codegen::cuda::emit_fused_region;
use eta_compiler::plan::compile_bound;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::Stage;
use eta_ir::types::RngKind;
use eta_ir::types::{Dtype, Literal, Shape};

const ROWS: u32 = 256;
const VOCAB: u32 = 4096;

fn scalar_writer() -> ChannelDecl {
    ChannelDecl {
        shape: Shape::vector(1),
        dtype: ChanDType::Concrete(Dtype::F32),
        capacity: 1,
        host_role: HostRole::Writer,
        seeded: true,
    }
}

fn rows_out(dtype: Dtype) -> ChannelDecl {
    ChannelDecl {
        shape: Shape::vector(ROWS),
        dtype: ChanDType::Concrete(dtype),
        capacity: 2,
        host_role: HostRole::Reader,
        seeded: false,
    }
}

fn subject() -> TraceContainer {
    let ops = vec![
        Op::ChanRead(0),
        Op::Reshape {
            value: 0,
            shape: Shape::new(&[]).unwrap(),
        },
        Op::Output {
            index: 0,
            lane: 0,
            shape: Shape::matrix(ROWS, VOCAB),
            dtype: Dtype::F32,
        },
        Op::Div(2, 1),
        Op::ReduceMax(3),
        Op::Broadcast {
            value: 4,
            shape: Shape::matrix(ROWS, VOCAB),
        },
        Op::Sub(3, 5),
        Op::Exp(6),
        Op::ReduceSum(7),
        Op::Broadcast {
            value: 8,
            shape: Shape::matrix(ROWS, VOCAB),
        },
        Op::Div(7, 9),
        Op::Log(10),
        Op::Mul(10, 11),
        Op::ReduceSum(12),
        Op::Neg(13),
        Op::ReduceArgmax(3),
        Op::Rng {
            stream: 7,
            shape: Shape::matrix(ROWS, VOCAB),
            kind: RngKind::Gumbel,
        },
        Op::Add(3, 16),
        Op::ReduceArgmax(17),
        Op::Const(Literal::F32(0.1)),
        Op::Lt(14, 19),
        Op::ChanPut { chan: 1, value: 15 },
        Op::ChanPut { chan: 2, value: 18 },
        Op::ChanPut { chan: 3, value: 20 },
        Op::ChanPut { chan: 4, value: 14 },
    ];
    TraceContainer {
        names: vec!["logits".into()],
        channels: vec![
            scalar_writer(),
            rows_out(Dtype::I32),
            rows_out(Dtype::I32),
            rows_out(Dtype::Bool),
            rows_out(Dtype::F32),
        ],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops,
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

fn served() -> Served {
    Served::of(VOCAB)
}

#[test]
fn the_epilogue_streams_through_registers_every_case() {
    the_row_kinds_lie_in_constant_memory();
}

/// A row-parallel kernel reads which values its block narrows by value
/// index: a table in constant memory, never a kernel-local array (which a
/// compiler places in a thread's private memory once the program has many
/// values, and which a HIP kernel asks the runtime to grow at its first
/// launch, after the load).
fn the_row_kinds_lie_in_constant_memory() {
    let bound = served().bind(subject()).expect("the subject binds");
    let stages = compile_bound(&bound);
    let stage = stages.first().expect("one stage");
    let mut checked = 0;
    for (index, region) in stage.fused.regions.iter().enumerate() {
        if region.row_value.is_none() {
            continue;
        }
        let name = format!("k{index}");
        for emitted in [
            emit_fused_region(&name, stage, region).expect("cuda emits"),
            eta_compiler::codegen::hip::emit_region(&name, stage, region).expect("hip emits"),
        ] {
            let entry = emitted.find("__global__").expect("the entry point");
            assert!(
                emitted[..entry].contains("__constant__ m1_u8 ptir_rowkind["),
                "the row-kind table is not in constant memory"
            );
            assert!(
                !emitted[entry..].contains("m1_u8 ptir_rowkind["),
                "the row-kind table is a kernel-local array"
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no row-parallel region");
}
