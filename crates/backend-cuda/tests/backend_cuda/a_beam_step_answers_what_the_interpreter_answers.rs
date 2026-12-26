//! The guest-program contract (`eta_compiler::contract`) on this engine: each
//! case's program registered, bound with its seeds, its logits seated as the
//! case states (one lane's seat, or a lane a row), fired, and every channel the host reads exactly what the interpreter puts there.

use backend_cuda::device::{Buffer, Context};
use backend_cuda::program::launch::INTRINSIC_STORAGE_F32;
use backend_cuda::program::session::Fired;
use engine::{ChannelId, ProgramRegistration};
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::contract::{Accuracy, Binding, Case, Seat, beam_stage, split_stage, table_stage};
use eta_compiler::plan::compile_bound;
use eta_exec::Extents;
use eta_ir::registry::GeometryClass;

/// What the device puts in each of `case`'s readers, its logits seated at
/// `seats`, or why the fire was refused.
fn fired(case: &Case, seats: &[Seat]) -> Result<Vec<Vec<u8>>, String> {
    fired_over(case, seats, &crate::guest::alone_span)
}

/// A guest item in a buffer of its own, every byte 0x7f: an f32 or bf16
/// cell of it reads 3.4e38, above any log-probability.
fn poisoned_span(_: backend_cuda::program::Item<'_>, bytes: u64) -> backend_cuda::Result<u64> {
    let mut buffer = Buffer::zeroed(bytes as usize)?;
    buffer.write(0, &vec![0x7f; bytes as usize])?;
    Ok(Box::leak(Box::new(buffer)).ptr())
}

/// [`fired`], the instance's items laid by `span`.
fn fired_over(
    case: &Case,
    seats: &[Seat],
    span: &dyn Fn(backend_cuda::program::Item<'_>, u64) -> backend_cuda::Result<u64>,
) -> Result<Vec<Vec<u8>>, String> {
    let context = Context::bind(0, None).expect("a device context");
    let stages = compile_bound(&case.bound);
    let backend = Backend::parse(backend_cuda::api::CODEGEN).expect("the engine's codegen");
    let registration = ProgramRegistration {
        program_hash: 0xbea0_0000 ^ u64::from(case.rows),
        emitted_kernels: emit_program(backend, &stages, &case.bound),
        emitter_version: backend.emitter_version(),
        region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(&stages),
        launch: eta_compiler::codegen::launch::build(&case.bound, &stages),
        ..Default::default()
    };
    let mut plane = crate::guest::alone_plane();
    let program = plane
        .register(&context, &registration)
        .expect("the program compiles for the device");
    let extents = Extents {
        row_count: case.rows,
        sampled_rows: case.rows,
        query_len: case.rows,
        ..Extents::default()
    };
    let count = case.bound.container.channels.len();
    let ids: Vec<ChannelId> = (1..=count as u64).map(ChannelId).collect();
    let instance = plane
        .bind(
            program,
            &case.wire_seeds(),
            extents,
            GeometryClass::Host,
            eta_ir::registry::PortMask::NONE,
            false,
            &vec![None; count],
            &ids,
            crate::guest::alone_slots(&plane, program),
            span,
            context.stream(),
        )
        .expect("the instance binds");
    let laid = case.buffer();
    let mut logits = Buffer::zeroed(laid.len() * 4).expect("a logits plane");
    let bytes: Vec<u8> = laid.iter().flat_map(|x| x.to_le_bytes()).collect();
    logits.write(0, &bytes).expect("the logits upload");
    for seat in seats {
        plane
            .bind_output(
                instance,
                "logits",
                seat.lane,
                logits.ptr() + seat.offset,
                INTRINSIC_STORAGE_F32,
                seat.width,
                seat.row_stride,
                seat.row_offset,
                match case.binding {
                    Binding::OneLane => case.rows,
                    Binding::LaneARow => 1,
                },
            )
            .expect("the logits bind");
    }
    let fired = plane
        .fire(&context, instance)
        .map_err(|why| why.to_string())?;
    assert!(
        matches!(fired, Fired::Committed),
        "{}: {fired:?}",
        case.name
    );
    let session = plane.instance_mut(instance).expect("the instance");
    Ok(case
        .readers
        .iter()
        .map(|&channel| {
            session
                .take(channel)
                .expect("a channel reads")
                .expect("the channel holds a cell")
        })
        .collect())
}

#[test]
fn a_beam_step_answers_what_the_interpreter_answers() {
    if !crate::common::require_device() {
        return;
    }
    for case in beam_stage() {
        let want = case.expected();
        let got = fired(&case, &case.seats()).unwrap_or_else(|why| panic!("{}: {why}", case.name));
        for ((channel, got), want) in case.readers.iter().zip(&got).zip(&want) {
            assert_eq!(got, want, "{}: channel {channel}", case.name);
        }
    }
    // Where an output's lanes are the program's rows, a seat no row reaches
    // is refused by name, not dropped: lane 3 is no row beside 0 and 1.
    let case = &beam_stage()[2];
    let mut seats = case.seats();
    seats.push(Seat {
        lane: 3,
        ..seats[0]
    });
    let refused = fired(case, &seats).expect_err("a seat past the rows is refused");
    assert!(refused.contains("bound at lane 3"), "{refused}");
}

/// The split cases (`contract::split_stage`): a one-row region over the
/// model's row run across the lane's blocks, at a width of whole stretches
/// and one with a ragged last stretch, answers what the interpreter answers.
/// The candidates' ids byte for byte and their values within rounding; the
/// instance's scratch filled with a value above every log-probability, so
/// an element a block left unwritten, or read before another block wrote
/// it, lands among the top.
#[test]
fn a_split_row_answers_what_the_interpreter_answers() {
    if !crate::common::require_device() {
        return;
    }
    // CUDA's `expf` and `logf` (Programming Guide, Table 13): 2 and 1 ulp.
    let cuda = Accuracy {
        exp_ulps: 2,
        log_ulps: 1,
    };
    for case in split_stage() {
        let want = case.expected();
        let got = fired_over(&case, &case.seats(), &poisoned_span)
            .unwrap_or_else(|why| panic!("{}: {why}", case.name));
        for ((&channel, got), want) in case.readers.iter().zip(&got).zip(&want) {
            case.agrees(channel, got, want, cuda, 1)
                .unwrap_or_else(|why| panic!("{why}"));
        }
    }
}

/// The table cases (`contract::table_stage`): the rows of a table a channel
/// holds, or a vector's view is, are the interpreter's byte for byte, the
/// scratch poisoned.
#[test]
fn a_tables_rows_answer_what_the_interpreter_answers() {
    if !crate::common::require_device() {
        return;
    }
    let mut wrong = Vec::new();
    for case in table_stage() {
        let got = fired_over(&case, &case.seats(), &poisoned_span)
            .unwrap_or_else(|why| panic!("{}: {why}", case.name));
        for ((channel, got), want) in case.readers.iter().zip(&got).zip(&case.expected()) {
            if got != want {
                wrong.push(format!("{}: channel {channel}", case.name));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
