use crate::msl_corpus::Served;
use eta_compiler::plan::{CompiledStage, compile_bound};
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::Stage;
use eta_ir::types::{Dtype, Literal, Shape};

const WIDTH: u32 = 16;

/// `read` readout rows gathered into a table of `table` rows, then masked and
/// added to.
fn gathered(read: u32, table: u32) -> TraceContainer {
    let shape = Shape::matrix(table, WIDTH);
    let ops = vec![
        Op::Iota { len: table },
        Op::Const(Literal::U32(read)),
        Op::Lt(0, 1),
        Op::Const(Literal::U32(0)),
        Op::Select {
            cond: 2,
            a: 0,
            b: 3,
        },
        Op::Output {
            index: 0,
            lane: 0,
            shape: Shape::matrix(read, WIDTH),
            dtype: Dtype::F32,
        },
        Op::Gather { src: 5, idx: 4 },
        Op::Cast {
            value: 2,
            dtype: Dtype::F32,
        },
        Op::Reshape {
            value: 7,
            shape: Shape::matrix(table, 1),
        },
        Op::Broadcast { value: 8, shape },
        Op::Mul(6, 9),
        Op::ChanTake(0),
        Op::Add(11, 10),
        Op::ChanPut { chan: 0, value: 12 },
    ];
    TraceContainer {
        names: vec!["logits".into()],
        channels: vec![ChannelDecl {
            shape,
            dtype: ChanDType::Concrete(Dtype::F32),
            capacity: 1,
            host_role: HostRole::None,
            seeded: true,
        }],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops,
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

fn stage(read: u32, table: u32) -> CompiledStage {
    let bound = Served::of(WIDTH)
        .bind(gathered(read, table))
        .expect("the subject binds");
    compile_bound(&bound).remove(0)
}

/// A gather's result has its index's rows, never its source's: no region
/// may walk one as the other, or the rows past the shorter are never
/// computed (or are written past the value).
#[test]
fn a_gathers_rows_are_its_own() {
    for (read, table) in [(3, 2000), (2000, 3)] {
        let stage = stage(read, table);
        assert!(
            stage.fused.regions.iter().all(|r| r.row_alias.is_none()),
            "{read} readout rows gathered into {table} are walked as one count"
        );
    }
}
