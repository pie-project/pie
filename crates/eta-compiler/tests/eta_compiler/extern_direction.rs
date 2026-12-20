use crate::msl_corpus::Served;
use eta_ir::container::{
    ChanDType, ChannelDecl, ExternDecl, ExternDir, HostRole, StageProgram, TraceContainer,
};
use eta_ir::op::Op;
use eta_ir::registry::Stage;
use eta_ir::types::{Dtype, Shape};
use eta_ir::validate::ValidateError;

#[test]
fn extern_direction_violations_rejected() {
    let mk = |dir: ExternDir, ops: Vec<Op>| TraceContainer {
        names: vec!["x".to_string()],
        channels: vec![
            ChannelDecl {
                shape: Shape::vector(1),
                dtype: ChanDType::Concrete(Dtype::F32),
                capacity: 1,
                host_role: HostRole::None,
                seeded: false,
            },
            ChannelDecl {
                shape: Shape::vector(1),
                dtype: ChanDType::Concrete(Dtype::F32),
                capacity: 1,
                host_role: HostRole::Reader,
                seeded: false,
            },
        ],
        ports: vec![],
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops,
        }],
        externs: vec![ExternDecl {
            name: 0,
            dir,
            chan: 0,
        }],
        inputs: Vec::new(),
    };
    let put_on_import = mk(
        ExternDir::Import,
        vec![
            Op::Const(eta_ir::types::Literal::F32(1.0)),
            Op::Broadcast {
                value: 0,
                shape: Shape::vector(1),
            },
            Op::ChanPut { chan: 0, value: 1 },
        ],
    );
    assert!(matches!(
        Served::of(32).bind(put_on_import),
        Err(ValidateError::ExternDirViolation { chan: 0, .. })
    ));
    let read_own_export = mk(
        ExternDir::Export,
        vec![Op::ChanTake(0), Op::ChanPut { chan: 1, value: 0 }],
    );
    assert!(matches!(
        Served::of(32).bind(read_own_export),
        Err(ValidateError::ExternDirViolation { chan: 0, .. })
    ));
}
