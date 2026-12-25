//! A group of one program's instances wider than its pair's lanes flies in
//! several flights, one after another over the pair's one laid flight, and
//! each instance reads its own rows: three instances of a program whose
//! pair is laid for one lane, as a pair past one run of a guest's state is
//! (`PairRoom::within`: a clip's decode reading its tiles' pixels).

use backend_cuda::ProgramPlane;
use backend_cuda::device::{Buffer, Context};
use backend_cuda::program::launch::INTRINSIC_STORAGE_F32;
use backend_cuda::program::session::{Fired, Launched};
use engine::{ChannelId, ProgramRegistration};
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::compile_bound;
use eta_exec::Extents;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{Axis, EngineCaps, GeometryClass, OutputDecl, PortMask, Stage};
use eta_ir::types::{Dtype, Shape};

/// The rows an instance reads out, a value each: its row table is twice
/// its value's bytes, so no lane's tables fit beside its instance.
const ROWS: u32 = 4096;
const INSTANCES: u32 = 3;

/// The epilogue putting the `ROWS` rows of `pixels` it reads in its channel.
fn register(context: &Context, plane: &mut ProgramPlane) -> engine::ProgramId {
    let shape = Shape::matrix(ROWS, 1);
    let container = TraceContainer {
        names: vec!["pixels".to_string()],
        channels: vec![ChannelDecl {
            shape,
            dtype: ChanDType::Concrete(Dtype::F32),
            capacity: 2,
            host_role: HostRole::Reader,
            seeded: false,
        }],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![
                Op::Output {
                    index: 0,
                    lane: 0,
                    shape,
                    dtype: Dtype::F32,
                },
                Op::ChanPut { chan: 0, value: 0 },
            ],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    };
    let decl = OutputDecl {
        name: "pixels".to_string(),
        axis: Axis::Row,
        width: 1,
        dtype: Dtype::F32,
        layers: 0,
        readout: false,
    };
    let bound = eta_ir::validate::bind(container, vec![vec![decl]], EngineCaps::default())
        .expect("the epilogue binds");
    let stages = compile_bound(&bound);
    let backend = Backend::parse(backend_cuda::api::CODEGEN).expect("the engine's codegen backend");
    plane
        .register(
            context,
            &ProgramRegistration {
                program_hash: 0xf119,
                emitted_kernels: emit_program(backend, &stages, &bound),
                emitter_version: backend.emitter_version(),
                region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(
                    &stages,
                ),
                launch: eta_compiler::codegen::launch::build(&bound, &stages),
                ..Default::default()
            },
        )
        .expect("the program compiles for the device")
}

/// Instance `at`'s rows: distinct in every instance and row.
fn rows(at: u32) -> Vec<f32> {
    (0..ROWS)
        .map(|r| at as f32 * 100_000.0 + r as f32 * 0.5 - 3.0)
        .collect()
}

#[test]
fn a_group_past_its_pairs_lanes_flies_in_flights() {
    if !crate::common::require_device() {
        return;
    }
    let context = Context::bind(0, None).expect("a CUDA context");
    let mut plane = crate::guest::alone_plane();
    let program = register(&context, &mut plane);
    let extents = Extents {
        row_count: ROWS,
        sampled_rows: ROWS,
        query_len: ROWS,
        ..Extents::default()
    };
    // Laid for the flight's lanes where its tables fit the run; one past
    // it, for the one lane whose tables are past the instance's place.
    let wide = plane.pair_room(program, extents).expect("the pair's room");
    assert!(wide.lanes >= INSTANCES, "{wide:?}");
    plane.set_run_bytes(wide.bytes() - 1);
    let room = plane.pair_room(program, extents).expect("the pair's room");
    assert_eq!((room.lanes, room.flight), (1, wide.flight), "{room:?}");
    assert_eq!(
        plane.state_bytes(program, extents).expect("the state").2,
        room.bytes(),
        "the claim is the room laid"
    );

    let mut planes = Vec::new();
    let instances: Vec<engine::InstanceId> = (0..INSTANCES)
        .map(|at| {
            let instance = plane
                .bind(
                    program,
                    &[],
                    extents,
                    GeometryClass::Host,
                    PortMask::NONE,
                    false,
                    &[None],
                    &[ChannelId(1 + u64::from(at))],
                    crate::guest::alone_slots(&plane, program),
                    &crate::guest::alone_span,
                    context.stream(),
                )
                .expect("the instance binds");
            let mut buffer = Buffer::zeroed(ROWS as usize * 4).expect("an output plane");
            let bytes: Vec<u8> = rows(at).iter().flat_map(|x| x.to_le_bytes()).collect();
            buffer.write(0, &bytes).expect("the plane uploads");
            plane
                .bind_output(
                    instance,
                    "pixels",
                    0,
                    buffer.ptr(),
                    INTRINSIC_STORAGE_F32,
                    1,
                    1,
                    0,
                    ROWS,
                )
                .expect("the output binds");
            planes.push(buffer);
            instance
        })
        .collect();
    for &instance in &instances {
        let launched = plane
            .stage(instance, Stage::Epilogue)
            .expect("the epilogue stages");
        assert!(matches!(launched, Launched::Airborne), "{launched:?}");
    }
    plane.fly(&context).expect("the wave flies");
    plane.land(&context).expect("the wave lands");
    context.synchronize().expect("the device synchronizes");
    for (at, &instance) in instances.iter().enumerate() {
        let fired = plane
            .settle_launched(instance)
            .expect("the instance settles");
        assert!(matches!(fired, Fired::Committed), "{at}: {fired:?}");
        let cell = plane
            .instance_mut(instance)
            .expect("the instance")
            .take(0)
            .expect("its channel reads")
            .expect("its epilogue put a cell");
        let got: Vec<f32> = (cell.as_chunks::<4>().0.iter())
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            got,
            rows(at as u32),
            "instance {at} reads its own rows, flown a flight of one"
        );
    }
}
