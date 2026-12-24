//! One program reading two lanes' own readout rows of an output, as many or
//! not, puts what each lane holds.

use backend_cuda::device::{Buffer, Context};
use backend_cuda::program::launch::INTRINSIC_STORAGE_F32;
use backend_cuda::program::session::Fired;
use engine::{ChannelId, ProgramRegistration};
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::compile_bound;
use eta_exec::Extents;
use eta_ir::container::{
    ChanDType, ChannelDecl, HostRole, PortBinding, PortSource, StageProgram, TraceContainer,
};
use eta_ir::op::Op;
use eta_ir::registry::{Axis, EngineCaps, GeometryClass, OutputDecl, Port, PortMask, Stage};
use eta_ir::types::{Dtype, Shape};

const WIDTH: u32 = 8;

/// What the fire puts of each lane, `held` the lanes' rows end to end.
fn read(context: &Context, rows: [u32; 2], held: &[f32]) -> [Vec<f32>; 2] {
    let total: u32 = rows.iter().sum();
    let channel = |rows| ChannelDecl {
        shape: Shape::matrix(rows, WIDTH),
        dtype: ChanDType::Concrete(Dtype::F32),
        capacity: 2,
        host_role: HostRole::Reader,
        seeded: false,
    };
    let read = |lane: u32| Op::Output {
        index: 0,
        lane,
        shape: Shape::matrix(rows[lane as usize], WIDTH),
        dtype: Dtype::F32,
    };
    let container = TraceContainer {
        names: vec!["hidden".to_string()],
        channels: rows.map(channel).to_vec(),
        ports: vec![PortBinding {
            port: Port::Readout,
            source: PortSource::Const {
                dtype: Dtype::U32,
                shape: Shape::vector(total),
                data: (0..total).flat_map(u32::to_le_bytes).collect(),
            },
        }],
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![
                read(0),
                read(1),
                Op::ChanPut { chan: 0, value: 0 },
                Op::ChanPut { chan: 1, value: 1 },
            ],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    };
    let decl = OutputDecl {
        name: "hidden".to_string(),
        axis: Axis::Row,
        width: WIDTH,
        dtype: Dtype::F32,
        layers: 0,
        readout: true,
    };
    let lanes = vec![vec![decl]; 2];
    let bound = eta_ir::validate::bind(container, lanes, EngineCaps::default())
        .expect("the epilogue binds");
    let stages = compile_bound(&bound);
    let backend = Backend::parse(backend_cuda::api::CODEGEN).expect("the engine's codegen backend");
    let registration = ProgramRegistration {
        program_hash: 0x2a11 + u64::from(rows[0]),
        emitted_kernels: emit_program(backend, &stages, &bound),
        emitter_version: backend.emitter_version(),
        region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(&stages),
        launch: eta_compiler::codegen::launch::build(&bound, &stages),
        ..Default::default()
    };
    let mut plane = crate::guest::alone_plane();
    let program = plane
        .register(context, &registration)
        .expect("the program compiles for the device");
    let instance = plane
        .bind(
            program,
            &[],
            Extents {
                row_count: 2,
                sampled_rows: total,
                ..Extents::default()
            },
            GeometryClass::Host,
            PortMask::NONE,
            false,
            &[None, None],
            &[ChannelId(1), ChannelId(2)],
            crate::guest::alone_slots(&plane, program),
            &crate::guest::alone_span,
            context.stream(),
        )
        .expect("the instance binds");
    let mut buffer = Buffer::zeroed(held.len() * 4).expect("the lanes' rows");
    let bytes: Vec<u8> = held.iter().flat_map(|x| x.to_le_bytes()).collect();
    buffer.write(0, &bytes).expect("the rows upload");
    for (lane, first) in [(0, 0), (1, rows[0])] {
        plane
            .bind_output(
                instance,
                "hidden",
                lane,
                buffer.ptr() + u64::from(first * WIDTH) * 4,
                INTRINSIC_STORAGE_F32,
                WIDTH,
                WIDTH,
                0,
                rows[lane as usize],
            )
            .expect("the lane's rows bind");
    }
    let fired = plane.fire(context, instance).expect("the fire runs");
    assert!(matches!(fired, Fired::Committed), "{rows:?}: {fired:?}");
    [0, 1].map(|at| {
        let instance = plane.instance_mut(instance).expect("the instance");
        let cell = instance.take(at).expect("a channel reads");
        let cell = cell.expect("the fire put a cell");
        let words = cell.as_chunks::<4>().0.iter();
        words.map(|c| f32::from_le_bytes(*c)).collect()
    })
}

#[test]
fn two_lanes_rows_read_as_each_alone() {
    if !crate::common::require_device() {
        return;
    }
    let context = Context::bind(0, None).expect("a CUDA context");
    for rows in [[3, 5], [4, 4]] {
        let held: Vec<f32> = (0..(rows[0] + rows[1]) * WIDTH).map(|i| i as f32).collect();
        let (first, second) = held.split_at((rows[0] * WIDTH) as usize);
        let got = read(&context, rows, &held);
        assert_eq!(got, [first.to_vec(), second.to_vec()], "{rows:?}");
    }
}
