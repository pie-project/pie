#![cfg(feature = "device")]
//! A fire reads a cell only where one was put, over rings several programs
//! are bound to: what the host put once every program reads until one takes
//! it, a put of a fire still airborne counts, and a program that finds none
//! is refused before it flies.

use std::sync::Arc;

use backend_cuda::device::{Buffer, Context};
use backend_cuda::program::Endpoint;
use backend_cuda::program::session::{Fired, Launched};
use engine::{ChannelId, InstanceId, ProgramRegistration};
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::compile_bound;
use eta_exec::Extents;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, Stage};
use eta_ir::types::{Dtype, Shape};

const CELL: u32 = 3;

/// Reads its first channel as `read` does and puts what it read to its second.
fn program(from: HostRole, read: Op, to: HostRole) -> TraceContainer {
    let decl = |host_role| ChannelDecl {
        shape: Shape::vector(CELL),
        dtype: ChanDType::Concrete(Dtype::U32),
        capacity: 2,
        host_role,
        seeded: false,
    };
    TraceContainer {
        channels: vec![decl(from), decl(to)],
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![read, Op::ChanPut { chan: 1, value: 0 }],
        }],
        ..TraceContainer::default()
    }
}

struct Rig {
    context: Context,
    plane: backend_cuda::ProgramPlane,
    ids: u64,
}

impl Rig {
    fn ring(&self, role: HostRole) -> Arc<Endpoint> {
        let stream = self.context.stream();
        let cells = (role == HostRole::None).then(|| {
            let room = Buffer::zeroed(Endpoint::cell_span(4 * CELL, 2) as usize).expect("cells");
            (Box::leak(Box::new(room)).ptr(), Vec::new())
        });
        Arc::new(Endpoint::open(role, 4 * CELL, 2, cells, stream, false).expect("the ring opens"))
    }

    fn bind(&mut self, program: TraceContainer, rings: [&Arc<Endpoint>; 2]) -> InstanceId {
        let bound = crate::bound::logits(program, 16).expect("the program binds");
        let stages = compile_bound(&bound);
        let backend = Backend::parse(backend_cuda::api::CODEGEN).expect("the engine's codegen");
        let registration = ProgramRegistration {
            program_hash: bound.hash,
            emitted_kernels: emit_program(backend, &stages, &bound),
            emitter_version: backend.emitter_version(),
            region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(&stages),
            launch: eta_compiler::codegen::launch::build(&bound, &stages),
            ..Default::default()
        };
        let program = (self.plane.register(&self.context, &registration)).expect("registers");
        self.ids += 2;
        let slots = crate::guest::alone_slots(&self.plane, program);
        self.plane
            .bind(
                program,
                &[],
                Extents::default(),
                GeometryClass::Host,
                eta_ir::registry::PortMask::NONE,
                false,
                &rings.map(|ring| Some(ring.clone())),
                &[ChannelId(self.ids), ChannelId(self.ids + 1)],
                slots,
                &crate::guest::alone_span,
                self.context.stream(),
            )
            .expect("an instance binds")
    }

    /// Stages `instance`'s fire and, where it is let fly, flies it: nothing
    /// is waited for.
    fn launch(&mut self, instance: InstanceId) -> Launched {
        let launched = self.plane.stage(instance, Stage::Epilogue).expect("stages");
        if matches!(launched, Launched::Airborne) {
            self.plane.fly(&self.context).expect("flies");
            self.plane.land(&self.context).expect("lands");
        }
        launched
    }

    fn settle(&mut self, instance: InstanceId) -> Fired {
        self.context.synchronize().expect("synchronizes");
        self.plane.settle_launched(instance).expect("settles")
    }

    fn put(&mut self, instance: InstanceId, wire: &[u8]) {
        let stream = self.context.stream();
        let session = self.plane.instance_mut(instance).expect("the instance");
        assert!(session.publish(0, wire, stream).expect("publishes"));
    }

    fn out(&mut self, instance: InstanceId) -> Option<Vec<u8>> {
        let session = self.plane.instance_mut(instance).expect("the instance");
        session.take(1).expect("reads")
    }
}

fn wire(first: u32) -> Vec<u8> {
    (first..first + CELL).flat_map(u32::to_le_bytes).collect()
}

fn rig() -> Rig {
    Rig {
        context: Context::bind(0, None).expect("a device context"),
        plane: crate::guest::alone_plane(),
        ids: 1,
    }
}

#[test]
fn a_cell_the_host_put_once_is_read_by_every_program_until_one_takes_it() {
    if !crate::common::require_device() {
        return;
    }
    let mut rig = rig();
    let shared = rig.ring(HostRole::Writer);
    let mut bind = |read| {
        let out = rig.ring(HostRole::Reader);
        rig.bind(
            program(HostRole::Writer, read, HostRole::Reader),
            [&shared, &out],
        )
    };
    let (first, second) = (bind(Op::ChanRead(0)), bind(Op::ChanRead(0)));
    let (taker, late) = (bind(Op::ChanTake(0)), bind(Op::ChanTake(0)));
    let empty = rig.launch(second);
    assert!(
        matches!(empty, Launched::Refused(Fired::Blocked(0))),
        "none put: {empty:?}"
    );

    rig.put(first, &wire(7));
    for instance in [first, second, second, taker] {
        assert!(matches!(rig.launch(instance), Launched::Airborne));
    }
    for instance in [first, second, second, taker] {
        assert!(
            matches!(rig.settle(instance), Fired::Committed),
            "{instance}"
        );
        assert_eq!(rig.out(instance), Some(wire(7)), "{instance}");
    }
    for instance in [late, second] {
        let gone = rig.launch(instance);
        assert!(
            matches!(gone, Launched::Refused(Fired::Blocked(0))),
            "taken: {gone:?}"
        );
    }
}

#[test]
fn a_put_still_airborne_counts_and_a_second_take_is_refused() {
    if !crate::common::require_device() {
        return;
    }
    let mut rig = rig();
    let (host, between, out) = (
        rig.ring(HostRole::Writer),
        rig.ring(HostRole::None),
        rig.ring(HostRole::Reader),
    );
    let putter = rig.bind(
        program(HostRole::Writer, Op::ChanTake(0), HostRole::None),
        [&host, &between],
    );
    let taker = rig.bind(
        program(HostRole::None, Op::ChanTake(0), HostRole::Reader),
        [&between, &out],
    );
    rig.put(putter, &wire(20));
    assert!(matches!(rig.launch(putter), Launched::Airborne));
    // Nothing is settled: the put is a prediction.
    assert!(matches!(rig.launch(taker), Launched::Airborne));
    let again = rig.launch(taker);
    assert!(
        matches!(again, Launched::Refused(Fired::Blocked(0))),
        "{again:?}"
    );
    assert!(matches!(rig.settle(putter), Fired::Committed));
    assert!(matches!(rig.settle(taker), Fired::Committed));
    assert_eq!(rig.out(taker), Some(wire(20)));
}

#[test]
fn two_programs_put_to_one_ring_the_host_takes_from() {
    if !crate::common::require_device() {
        return;
    }
    let mut rig = rig();
    let out = rig.ring(HostRole::Reader);
    let mut putter = |first| {
        let own = rig.ring(HostRole::Writer);
        let rings = [&own, &out];
        let instance = rig.bind(
            program(HostRole::Writer, Op::ChanTake(0), HostRole::Reader),
            rings,
        );
        rig.put(instance, &wire(first));
        instance
    };
    let (first, second, third) = (putter(1), putter(11), putter(21));
    for instance in [first, second] {
        assert!(matches!(rig.launch(instance), Launched::Airborne));
    }
    let full = rig.launch(third);
    for instance in [first, second] {
        assert!(
            matches!(rig.settle(instance), Fired::Committed),
            "{instance}"
        );
    }
    assert!(
        matches!(full, Launched::Refused(Fired::Blocked(1))),
        "two cells: {full:?}"
    );
    assert_eq!(rig.out(second), Some(wire(1)));
    assert_eq!(rig.out(first), Some(wire(11)));
}
