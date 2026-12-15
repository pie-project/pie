//! An epilogue that reads one output a lane past `LANES_PER_REGION` lanes is
//! cut into regions of that many lanes, launched one after another, and
//! answers what one region does: each lane's row, put to its own channel,
//! bit for bit. One region of many lanes spills a kilobyte and more a
//! thread to local memory (an embedder's epilogue at 64 lanes, 3496 bytes,
//! past the 2048 a load reserves).

use backend_cuda::device::{Buffer, Context};
use backend_cuda::program::launch::INTRINSIC_STORAGE_F32;
use backend_cuda::program::session::{Fired, Launched};
use engine::{ChannelId, ProgramRegistration};
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::{LANES_PER_REGION, compile_bound};
use eta_exec::Extents;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, PortMask, Stage};
use eta_ir::types::{Dtype, Shape};
use eta_ir::validate::bind;

/// A row as wide as bge-small's embeddings.
const WIDTH: u32 = 384;

/// Each of `lanes` lanes' output row, put to the lane's channel.
fn epilogue(lanes: u32) -> TraceContainer {
    let channels = (0..lanes)
        .map(|_| ChannelDecl {
            shape: Shape::matrix(1, WIDTH),
            dtype: ChanDType::Concrete(Dtype::F32),
            capacity: 2,
            host_role: HostRole::Reader,
            seeded: false,
        })
        .collect();
    let ops = (0..lanes)
        .flat_map(|lane| {
            [
                Op::Output {
                    index: 0,
                    lane,
                    shape: Shape::matrix(1, WIDTH),
                    dtype: Dtype::F32,
                },
                Op::ChanPut {
                    chan: lane,
                    value: lane,
                },
            ]
        })
        .collect();
    TraceContainer {
        names: vec!["logits".into()],
        channels,
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops,
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// Lane `lane`'s row: distinct in every lane and element.
fn row(lane: u32) -> Vec<f32> {
    (0..WIDTH)
        .map(|j| lane as f32 * 1000.0 + j as f32 * 0.125 - 7.5)
        .collect()
}

#[test]
fn an_epilogue_past_a_regions_lanes_is_split_and_answers_the_same() {
    let cap = LANES_PER_REGION as u32;
    // At the cap one region; one lane past it and twice it, two.
    for (lanes, regions) in [(cap, 1), (cap + 1, 2), (2 * cap, 2)] {
        let bound = bind(
            epilogue(lanes),
            vec![vec![crate::bound::logits_decl(WIDTH)]; lanes as usize],
            crate::bound::caps(),
        )
        .expect("the epilogue binds");
        let stages = compile_bound(&bound);
        assert_eq!(
            stages[0].fused.regions.len(),
            regions,
            "{lanes} lanes' epilogue regions"
        );
        if !backend_cuda::device::present() {
            continue;
        }
        let context = Context::bind(0, None).expect("a CUDA context");
        let mut plane = crate::guest::alone_plane();
        let backend =
            Backend::parse(backend_cuda::api::CODEGEN).expect("the engine's codegen backend");
        let program = plane
            .register(
                &context,
                &ProgramRegistration {
                    program_hash: 0x5_1117 + u64::from(lanes),
                    emitted_kernels: emit_program(backend, &stages, &bound),
                    emitter_version: backend.emitter_version(),
                    region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(
                        &stages,
                    ),
                    launch: eta_compiler::codegen::launch::build(&bound, &stages),
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{lanes} lanes compile for the device: {e:?}"));
        let ids: Vec<ChannelId> = (1..=u64::from(lanes)).map(ChannelId).collect();
        let instance = plane
            .bind(
                program,
                &[],
                Extents {
                    row_count: 1,
                    sampled_rows: 1,
                    query_len: 1,
                    ..Extents::default()
                },
                GeometryClass::Host,
                PortMask::NONE,
                false,
                &vec![None; lanes as usize],
                &ids,
                crate::guest::alone_slots(&plane, program),
                &crate::guest::alone_span,
                context.stream(),
            )
            .expect("the instance binds");
        let mut planes = Vec::new();
        for lane in 0..lanes {
            let mut buffer = Buffer::zeroed(WIDTH as usize * 4).expect("an output plane");
            let bytes: Vec<u8> = row(lane).iter().flat_map(|x| x.to_le_bytes()).collect();
            buffer.write(0, &bytes).expect("the plane uploads");
            plane
                .bind_output(
                    instance,
                    "logits",
                    lane,
                    buffer.ptr(),
                    INTRINSIC_STORAGE_F32,
                    WIDTH,
                    WIDTH,
                    0,
                    1,
                )
                .expect("the lane's output binds");
            planes.push(buffer);
        }
        let launched = plane
            .stage(instance, Stage::Epilogue)
            .expect("the epilogue stages");
        assert!(
            matches!(launched, Launched::Airborne),
            "{lanes} lanes refused"
        );
        plane.fly(&context).expect("the wave flies");
        plane.land(&context).expect("the wave lands");
        context.synchronize().expect("the device synchronizes");
        let fired = plane
            .settle_launched(instance)
            .expect("the instance settles");
        assert!(
            matches!(fired, Fired::Committed),
            "{lanes} lanes: {fired:?}"
        );
        let session = plane.instance_mut(instance).expect("the instance");
        for lane in 0..lanes {
            let got = session
                .take(lane)
                .expect("a channel reads")
                .expect("the channel holds a cell");
            let want: Vec<u8> = row(lane).iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(got, want, "{lanes} lanes: lane {lane}'s row");
        }
        plane.close_instance(instance).expect("the instance closes");
        drop(planes);
    }
}
