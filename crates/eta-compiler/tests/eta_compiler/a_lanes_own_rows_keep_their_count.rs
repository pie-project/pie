//! The rows a pass samples are one number: a read of a lane's own readout
//! rows takes it only where the pass samples no other lane's.

use eta_compiler::plan::{Dimension, SymbolicExtent, compile_bound};
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{Axis, EngineCaps, OutputDecl, Stage};
use eta_ir::types::{Dtype, Shape};

const WIDTH: u32 = 8;

/// The rows axis of each lane's read, lane `i` reading `rows[i]`, in a pass
/// that samples `sampled`.
fn axes(rows: &[u32], sampled: u32) -> Vec<Dimension> {
    let shape = |&rows: &u32| Shape::matrix(rows, WIDTH);
    let decl = OutputDecl {
        name: "hidden".to_string(),
        axis: Axis::Row,
        width: WIDTH,
        dtype: Dtype::F32,
        layers: 0,
        readout: true,
    };
    let reads = (0..).zip(rows).map(|(lane, rows)| Op::Output {
        index: 0,
        lane,
        shape: shape(rows),
        dtype: Dtype::F32,
    });
    let puts = (0..rows.len() as u32).map(|at| Op::ChanPut {
        chan: at,
        value: at,
    });
    let channel = |rows: &u32| ChannelDecl {
        shape: shape(rows),
        dtype: ChanDType::Concrete(Dtype::F32),
        capacity: 1,
        host_role: HostRole::Reader,
        seeded: false,
    };
    let bounds = ChannelDecl {
        shape: Shape::vector(sampled),
        dtype: ChanDType::Concrete(Dtype::U32),
        capacity: 1,
        host_role: HostRole::Writer,
        seeded: true,
    };
    let container = TraceContainer {
        names: vec!["hidden".to_string()],
        channels: rows.iter().map(channel).chain([bounds]).collect(),
        ports: vec![eta_ir::container::PortBinding {
            port: eta_ir::registry::Port::Readout,
            source: eta_ir::container::PortSource::Channel(rows.len() as u32),
        }],
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: reads.chain(puts).collect(),
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    };
    let lanes = vec![vec![decl]; rows.len()];
    let bound = eta_ir::validate::bind(container, lanes, EngineCaps::default()).expect("it binds");
    let types = &compile_bound(&bound)[0].normalized.value_types;
    types[..rows.len()].iter().map(|ty| ty.dims[0]).collect()
}

#[test]
fn a_lanes_own_rows_keep_their_count() {
    assert_eq!(
        axes(&[5], 5),
        [Dimension::Symbolic(SymbolicExtent::SampledRows)]
    );
    for rows in [[3, 5], [4, 4]] {
        assert_eq!(axes(&rows, 8), rows.map(Dimension::Static));
    }
    assert_eq!(axes(&[3], 8), [Dimension::Static(3)]);
}
