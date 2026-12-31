use super::{
    Attach, CHUNK, ChannelId, Context, Extents, Fired, GUEST_CHUNKS, GeometryClass, Plane, Pools,
    PortMask, ProgramId, ProgramRegistration, session, slots_for,
};

use eta_compiler::codegen::metal::{StepKind, streamed_temporary_needs};
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::compile_bound_with;
use eta_dsl::prelude::*;
use eta_ir::registry::{Axis, EngineCaps, OutputDecl};
use eta_ir::validate::{BoundTrace, bind};

#[test]
fn greedy_verifiers_bind_below_the_nine_chunk_limit() {
    // The realistic case: a 248,320-token vocabulary's logits a row.
    const VOCAB: u32 = 248_320;
    // A Mac Studio's guest pool as Etude lays it: the bytes of a chunk,
    // and the most chunks one segment holds, which a guest's run may
    // not pass.
    const STUDIO_CHUNK: u64 = 7_347_200;
    const SEGMENT: u32 = 9;
    let Ok(context) = Context::bind() else {
        eprintln!("no device: skipping");
        return;
    };
    let pools = Pools::guests_over(&context, STUDIO_CHUNK, 3 * SEGMENT, SEGMENT)
        .expect("a Studio-sized pool");
    let mut plane = Plane::new();
    for read in [8, 24] {
        plane.set_flight(1, 1, read);
        let outputs = vec![vec![OutputDecl {
            name: "logits".into(),
            axis: Axis::Row,
            width: VOCAB,
            dtype: dtype::f32,
            layers: 0,
            readout: true,
        }]];
        let positions: Vec<_> = (0..read).collect();
        let ports = [
            (
                Port::EmbedTokens,
                Channel::seeded([read], dtype::i32),
                vec![1; read as usize],
            ),
            (
                Port::EmbedIndptr,
                Channel::seeded([2], dtype::u32),
                vec![0, read],
            ),
            (
                Port::Slots,
                Channel::seeded([read], dtype::u32),
                positions.clone(),
            ),
            (
                Port::Readout,
                Channel::seeded([read], dtype::u32),
                positions,
            ),
            (Port::Fold, Channel::seeded([1], dtype::u32), vec![0]),
        ];
        let out = Channel::new([read], dtype::i32);
        let mut builder = Builder::new(VOCAB, 256);
        builder.outputs(outputs.clone());
        for (port, channel, _) in &ports {
            builder.bind_port(*port, channel);
        }
        // Etude's temperature-zero verify epilogue.
        builder.stage(Stage::Epilogue, || {
            out.put(reshape(
                reduce_argmax(intrinsics::output(0, "logits")),
                [read],
            ));
        });
        let trace = builder.build().expect("the verifier traces");
        let seeds = ports
            .iter()
            .map(|(_, channel, seed)| {
                let id = trace
                    .channel_order()
                    .iter()
                    .position(|&gid| gid == channel.gid())
                    .expect("the seed channel is in the trace");
                (
                    id as u32,
                    seed.iter().flat_map(|word| word.to_le_bytes()).collect(),
                )
            })
            .collect::<Vec<_>>();
        let bound = bind(
            trace.container().clone(),
            outputs,
            EngineCaps {
                lora: true,
                attn_page_mask: true,
            },
        )
        .expect("the verifier validates");
        let program = register(&mut plane, &context, &bound);
        let extents = Extents {
            sampled_rows: read,
            ..Extents::default()
        };
        let state = plane
            .guest_state(&pools, program, &extents)
            .expect("the verifier fits nine chunks");
        eprintln!(
            "{read} readouts: {} chunks ({} scratch bytes)",
            state.run, state.scratch
        );
        let facts = plane.facts(program, &pools).expect("the verifier's facts");
        let ids: Vec<_> = (1..=bound.container.channels.len() as u64)
            .map(ChannelId)
            .collect();
        let (instance, rings) = slots_for(&pools, &facts, 0);
        let place = |first, bytes| {
            if bytes == 0 {
                engine::ScratchPlace::None
            } else {
                assert!(bytes <= u64::from(state.run) * STUDIO_CHUNK);
                engine::ScratchPlace::Chunks {
                    run: state.run,
                    pieces: vec![first],
                }
            }
        };
        let instance = plane
            .bind(
                &context,
                program,
                &seeds,
                extents,
                GeometryClass::Host,
                PortMask::NONE,
                &ids,
                session::Pooled {
                    pools: &pools,
                    chunks: None,
                    instance: &instance,
                    rings: &rings,
                },
                &place(SEGMENT, state.instance_bytes()),
                &place(2 * SEGMENT, state.per_pair),
                0,
            )
            .expect("the verifier binds");
        plane
            .close_instance(instance)
            .expect("the slots can be reused");
    }
}

fn register(plane: &mut Plane, context: &Context, bound: &BoundTrace) -> ProgramId {
    let backend = Backend::Metal;
    let stages = compile_bound_with(bound, backend.library_forms());
    plane
        .register(
            context,
            &ProgramRegistration {
                program_hash: bound.hash,
                emitted_kernels: emit_program(backend, &stages, bound),
                emitter_version: backend.emitter_version(),
                launch: eta_compiler::codegen::launch::build(bound, &stages),
                ..Default::default()
            },
        )
        .expect("the program registers")
}

#[test]
fn streamed_argmax_after_reshape_fits_and_reads_every_row() {
    check_reshaped_rows(8, StepKind::Argmax);
}

#[test]
fn streamed_sum_after_reshape_fits_and_reads_every_row() {
    check_reshaped_rows(1025, StepKind::Reduce);
}

fn check_reshaped_rows(width: u32, kind: StepKind) {
    use eta_compiler::plan::{LibraryOp::TopK, RegionKind::Library};
    use std::{collections::BTreeSet, sync::Arc};

    const ROWS: u32 = 128;
    const COPIES: u32 = 8;
    let Ok(context) = Context::bind() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let argmax = kind == StepKind::Argmax;
    let input = Channel::seeded([ROWS * width], dtype::f32);
    input.note_host_put();
    let output = Channel::new([ROWS], if argmax { dtype::i32 } else { dtype::f32 });
    let scores = Channel::new([ROWS, 2], dtype::f32).capacity(COPIES);
    let mut builder = Builder::new(width, 256);
    builder.stage(Stage::Epilogue, || {
        // Two leading dimensions keep the view and reduction in one region.
        let values = input.take();
        let rows = reshape(&values, [16, 8, width]);
        let result = if argmax {
            reduce_argmax(rows)
        } else {
            reduce_sum(rows)
        };
        output.put(reshape(result, [ROWS]));
        if argmax {
            let rows = reshape(values, [ROWS, width]);
            for scale in 2..COPIES + 2 {
                scores.put(top_k(&rows * scale as f32, 2).0);
            }
        }
    });
    let trace = builder.build().unwrap();
    let bound = bind(trace.container().clone(), vec![vec![]], Default::default()).unwrap();
    let mut plane = Plane::new();
    let id = register(&mut plane, &context, &bound);
    let compiled = &plane.program(id).unwrap().compiled;
    let region = compiled.stages[0]
        .regions
        .iter()
        .find(|region| region.steps.iter().any(|step| step.kind == kind))
        .expect("the streamed step compiles");
    let plan = &compiled.plans[0];
    if argmax {
        let topk = compiled.stages[0].regions.iter().filter(|region| {
            !region.steps.is_empty()
                && plan.fused[region.region_index as usize].kind == Library(TopK)
        });
        assert_eq!(topk.clone().count(), COPIES as usize);
        let modules: BTreeSet<_> = topk.map(|r| Arc::as_ptr(&r.module)).collect();
        assert_eq!(modules.len(), 1, "compiled streamed TopK modules");
    }
    let extents = Extents::default();
    let descs = eta_exec::describe_launched(plan, &extents, |_| true).unwrap();
    let steps = region.steps.iter().map(|step| (step.kind, step.input));
    let needs = streamed_temporary_needs(plan, region.region_index as usize, steps);
    let reserved = eta_exec::stage_temporaries(&descs, &needs).unwrap();
    let rows = u64::from(ROWS);
    // A dispatch of the sum folds two levels, leaving a word a row every
    // 32 * 32 elements; dispatches write two such planes in turn.
    let pitch = u64::from(width.div_ceil(32 * 32));
    // Argmax writes one candidate per row. Sum writes up to the last row of
    // plane two.
    let needed = if argmax {
        16 * rows
    } else {
        4 * 2 * rows * pitch
    };
    assert!(reserved >= needed, "{kind:?}: {reserved} < {needed} bytes");

    let pools = Pools::guests_over(&context, CHUNK, GUEST_CHUNKS, GUEST_CHUNKS).unwrap();
    let (instance, rings) = slots_for(&pools, &plane.facts(id, &pools).unwrap(), 0);
    let pooled = session::Pooled {
        pools: &pools,
        chunks: None,
        instance: &instance,
        rings: &rings,
    };
    let mut values = vec![0.0_f32; (ROWS * width) as usize];
    let mut expected = Vec::new();
    for row in 0..ROWS {
        let index = row % (width - 1);
        let peak = (row + 2) as f32;
        values[(row * width + index) as usize] = peak;
        values[((row + 1) * width - 1) as usize] = 1.0;
        let word = if argmax {
            index
        } else {
            (peak + 1.0).to_bits()
        };
        expected.extend(word.to_le_bytes());
    }
    let seeds = [(0, values.into_iter().flat_map(f32::to_le_bytes).collect())];
    let instance = plane
        .bind_placed(
            &context,
            id,
            &seeds,
            extents,
            GeometryClass::Host,
            PortMask::NONE,
            &[],
            pooled,
        )
        .unwrap();
    let fired = plane.fire(&context, instance, Attach::Epilogue).unwrap();
    assert_eq!(fired, Fired::Committed);
    let instance = plane.instance_mut(instance).unwrap();
    let actual = instance.take(1).unwrap();
    assert_eq!(actual.as_deref(), Some(expected.as_slice()));
    if argmax {
        let scale = (COPIES + 1) as f32;
        let expected: Vec<_> = (0..ROWS)
            .flat_map(|row| [(row + 2) as f32 * scale, scale])
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            instance.take(2).unwrap(),
            Some(expected),
            "final top-k scores"
        );
    }
}

/// A reduction split over the pass another node of its length opened (a
/// row scaled, its maximum, the row less that) keeps its partials in a
/// plane of the temporary area: the pass's step says it splits one, so the
/// area holds the plane.
#[test]
fn a_reduction_split_in_another_node_s_pass_has_its_plane() {
    const WIDTH: u32 = 262_144;
    let Ok(context) = Context::bind() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    let input = Channel::seeded([WIDTH], dtype::f32);
    input.note_host_put();
    let scores = Channel::new([2], dtype::f32);
    let mut builder = Builder::new(WIDTH, 256);
    builder.stage(Stage::Epilogue, || {
        let row = input.take() * 2.0f32;
        let largest = reduce_max(&row);
        scores.put(top_k(row - broadcast(largest, [WIDTH]), 2).0);
    });
    let trace = builder.build().unwrap();
    let bound = bind(trace.container().clone(), vec![vec![]], Default::default()).unwrap();
    let mut plane = Plane::new();
    let id = register(&mut plane, &context, &bound);
    let compiled = &plane.program(id).unwrap().compiled;
    let plan = &compiled.plans[0];
    let descs = eta_exec::describe_launched(plan, &Extents::default(), |_| true).unwrap();
    let region = compiled.stages[0]
        .regions
        .iter()
        .find(|region| {
            region
                .steps
                .iter()
                .any(|step| step.kind == StepKind::Partial)
        })
        .expect("the reduction's step says it splits one");
    let steps = region.steps.iter().map(|step| (step.kind, step.input));
    let needs = streamed_temporary_needs(plan, region.region_index as usize, steps);
    let reserved = eta_exec::stage_temporaries(&descs, &needs).unwrap();
    // A word a chunk of 32 elements.
    assert!(reserved >= u64::from(WIDTH / 32) * 4, "{reserved} bytes");
}

/// A prompt's scoring epilogue, as the compat inferlet writes it: each
/// row's log-softmax, the target's logprob and rank among the row, and the
/// row's likeliest tokens. Every `[rows, vocab]` value of it is read where
/// it lies (the logits the readout landed, and what is computed of them a
/// row's element at a time), so a pass takes scratch a row, not a row's
/// vocabulary: a long prompt's pass fits the segment its run lies in.
#[test]
fn a_scoring_epilogue_writes_no_plane_of_its_vocabulary() {
    // Vocabularies of 248,320 and 128,256, and a short and a long pass.
    for vocab in [248_320u32, 128_256] {
        for read in [40u32, 512] {
            let Some(scratch) = score_scratch(vocab, read) else {
                eprintln!("no device: skipping");
                return;
            };
            let plane = u64::from(read) * u64::from(vocab) * 4;
            assert!(
                scratch < plane,
                "{read} rows of {vocab}: {scratch} bytes of scratch, a plane is {plane}"
            );
            assert!(
                scratch <= crate::store::pool::SEGMENT_BYTES,
                "{read} rows of {vocab}: {scratch} bytes pass a segment"
            );
        }
    }
}

/// The scratch a lane takes for the compat inferlet's scoring epilogue of
/// `read` rows over `vocab`. `None` without a device.
fn score_scratch(vocab: u32, read: u32) -> Option<u64> {
    let context = Context::bind().ok()?;
    let outputs = vec![vec![OutputDecl {
        name: "logits".into(),
        axis: Axis::Row,
        width: vocab,
        dtype: dtype::f32,
        layers: 0,
        readout: true,
    }]];
    let readout = Channel::seeded([read], dtype::u32);
    let targets = Channel::seeded([read], dtype::i32);
    let chosen_out = Channel::new([read], dtype::f32);
    let rank_out = Channel::new([read], dtype::f32);
    let values = Channel::new([read, 20], dtype::f32);
    let ids = Channel::new([read, 20], dtype::i32);
    let mut builder = Builder::new(vocab, 256);
    builder.outputs(outputs.clone());
    builder.bind_port(Port::Readout, &readout);
    builder.stage(Stage::Epilogue, || {
        let len = read;
        let lp = log_softmax(reshape(intrinsics::output(0, "logits"), [len, vocab]));
        let chosen = scalar_gather(&lp, targets.take());
        let likelier = gt(&lp, broadcast(reshape(&chosen, [len, 1]), [len, vocab]));
        rank_out.put(reduce_sum(cast(&likelier, dtype::f32)) + 1.0f32);
        chosen_out.put(&chosen);
        let (top_values, top_ids) = top_k(&lp, 20);
        values.put(&top_values);
        ids.put(cast(&top_ids, dtype::i32));
    });
    let trace = builder.build().expect("the epilogue traces");
    let bound = bind(trace.container().clone(), outputs, EngineCaps::default()).unwrap();
    let mut plane = Plane::new();
    plane.set_flight(1, 1, read);
    let id = register(&mut plane, &context, &bound);
    let compiled = &plane.program(id).unwrap().compiled;
    let extents = Extents {
        sampled_rows: read,
        ..Extents::default()
    };
    Some(session::Session::scratch_for(compiled, &extents).expect("the pass is described"))
}

/// Columns written into a table by way of its transpose leave the others as
/// they were, where the table is a view of a vector: its rows are gathered as
/// rows, not the vector's elements.
#[test]
fn columns_written_through_a_transpose_keep_the_rest() {
    const WIDTH: u32 = 2048;
    const AT: u32 = 768;
    let Ok(context) = Context::bind() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    for rows in [1, 2, 33] {
        let table = Channel::seeded([rows * WIDTH], dtype::f32);
        let part = Channel::seeded([rows, WIDTH - AT], dtype::f32);
        table.note_host_put();
        part.note_host_put();
        let output = Channel::new([rows, WIDTH], dtype::f32);
        let mut builder = Builder::new(WIDTH, 256);
        builder.stage(Stage::Epilogue, || {
            let (base, part) = (reshape(table.take(), [rows, WIDTH]), part.take());
            let at = iota(rows);
            let strip = transpose(gather(&base, &at));
            let strip = scatter_set(strip, iota(WIDTH - AT) + AT, transpose(part));
            output.put(scatter_set(base, at, transpose(strip)));
        });
        let trace = builder.build().unwrap();
        let bound = bind(trace.container().clone(), vec![vec![]], Default::default()).unwrap();
        let mut plane = Plane::new();
        let id = register(&mut plane, &context, &bound);
        let pools = Pools::guests_over(&context, CHUNK, GUEST_CHUNKS, GUEST_CHUNKS).unwrap();
        let (instance, rings) = slots_for(&pools, &plane.facts(id, &pools).unwrap(), 0);
        let pooled = session::Pooled {
            pools: &pools,
            chunks: None,
            instance: &instance,
            rings: &rings,
        };
        let base = |i: u32| i as f32 + 1.0;
        let new = |i: u32| -(i as f32) - 1.0;
        let bytes = |n: u32, of: &dyn Fn(u32) -> f32| -> Vec<u8> {
            (0..n).flat_map(|i| of(i).to_le_bytes()).collect()
        };
        let seeds = [
            (0, bytes(rows * WIDTH, &base)),
            (1, bytes(rows * (WIDTH - AT), &new)),
        ];
        let instance = plane
            .bind_placed(
                &context,
                id,
                &seeds,
                Extents::default(),
                GeometryClass::Host,
                PortMask::NONE,
                &[],
                pooled,
            )
            .unwrap();
        let fired = plane.fire(&context, instance, Attach::Epilogue).unwrap();
        assert_eq!(fired, Fired::Committed);
        let actual = plane.instance_mut(instance).unwrap().take(2).unwrap();
        let expected = bytes(rows * WIDTH, &|i| match (i % WIDTH).checked_sub(AT) {
            Some(column) => new(i / WIDTH * (WIDTH - AT) + column),
            None => base(i),
        });
        assert!(
            actual.as_deref() == Some(expected.as_slice()),
            "{rows} rows"
        );
    }
}

/// A column spread along its rows is each row's own value, in either of two
/// loops of one pass that read it.
#[test]
fn a_column_is_spread_in_each_loop_that_reads_it() {
    const WIDTH: u32 = 48;
    let Ok(context) = Context::bind() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    for rows in [1, 2, 333] {
        let column = Channel::seeded([rows], dtype::f32);
        let table = Channel::seeded([rows, WIDTH], dtype::f32);
        column.note_host_put();
        table.note_host_put();
        let scaled = Channel::new([rows, WIDTH], dtype::f32);
        let moved = Channel::new([rows, WIDTH], dtype::f32);
        let mut builder = Builder::new(WIDTH, 256);
        builder.stage(Stage::Epilogue, || {
            let spread = broadcast(reshape(column.take(), [rows, 1]), [rows, WIDTH]);
            let table = table.take();
            scaled.put(&spread * &table);
            moved.put(&spread + &table);
        });
        let trace = builder.build().unwrap();
        let bound = bind(trace.container().clone(), vec![vec![]], Default::default()).unwrap();
        let mut plane = Plane::new();
        let id = register(&mut plane, &context, &bound);
        let pools = Pools::guests_over(&context, CHUNK, GUEST_CHUNKS, GUEST_CHUNKS).unwrap();
        let (instance, rings) = slots_for(&pools, &plane.facts(id, &pools).unwrap(), 0);
        let pooled = session::Pooled {
            pools: &pools,
            chunks: None,
            instance: &instance,
            rings: &rings,
        };
        let bytes = |n: u32, of: &dyn Fn(u32) -> f32| -> Vec<u8> {
            (0..n).flat_map(|i| of(i).to_le_bytes()).collect()
        };
        let own = |i: u32| (i / WIDTH + 1) as f32;
        let seeds = [
            (0, bytes(rows, &|i| i as f32 + 1.0)),
            (1, bytes(rows * WIDTH, &|i| i as f32)),
        ];
        let instance = plane
            .bind_placed(
                &context,
                id,
                &seeds,
                Extents::default(),
                GeometryClass::Host,
                PortMask::NONE,
                &[],
                pooled,
            )
            .unwrap();
        let fired = plane.fire(&context, instance, Attach::Epilogue).unwrap();
        assert_eq!(fired, Fired::Committed);
        let instance = plane.instance_mut(instance).unwrap();
        let mut takes = |chan, of: &dyn Fn(u32) -> f32| {
            instance.take(chan).unwrap() == Some(bytes(rows * WIDTH, of))
        };
        assert!(takes(2, &|i| own(i) * i as f32), "{rows} rows, scaled");
        assert!(takes(3, &|i| own(i) + i as f32), "{rows} rows, moved");
    }
}

/// A sort of any length, and a pick of more than the streamed form takes,
/// stand as the host's: the greater first, the lower index among equals, a
/// NaN last.
#[test]
fn a_sort_and_a_long_pick_order_as_the_host_does() {
    let Ok(context) = Context::bind() else {
        eprintln!("skipping: no Metal device");
        return;
    };
    // A pick of none sorts.
    for (rows, last, pick) in [
        (1, 7, 0),
        (1, 256, 0),
        (1, 5003, 0),
        (1, 262_144, 0),
        (3, 5003, 1500),
    ] {
        let kept = if pick == 0 { last } else { pick };
        let input = Channel::seeded([rows * last], dtype::f32);
        input.note_host_put();
        let values = Channel::new([rows * kept], dtype::f32);
        let indices = Channel::new([rows * kept], dtype::i32);
        let mut builder = Builder::new(last, 256);
        builder.stage(Stage::Epilogue, || {
            let (top, at) = if pick == 0 {
                sort_desc(input.take())
            } else {
                top_k(reshape(input.take(), [rows, last]), pick)
            };
            values.put(reshape(top, [rows * kept]));
            indices.put(reshape(cast(at, dtype::i32), [rows * kept]));
        });
        let trace = builder.build().unwrap();
        let bound = bind(trace.container().clone(), vec![vec![]], Default::default()).unwrap();
        let mut plane = Plane::new();
        let id = register(&mut plane, &context, &bound);
        let pools = Pools::guests_over(&context, CHUNK, GUEST_CHUNKS, GUEST_CHUNKS).unwrap();
        let (instance, rings) = slots_for(&pools, &plane.facts(id, &pools).unwrap(), 0);

        // Ties by the hundred, both zeros and a few NaNs.
        let mut x = 0x9e37_79b9_u32 ^ last;
        let given: Vec<f32> = (0..rows * last)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                match x % 61 {
                    0 => f32::NAN,
                    1 => -0.0,
                    n => (n as f32 - 30.0) * if x & 64 == 0 { 0.5 } else { 1e-3 },
                }
            })
            .collect();
        let (mut tops, mut ats) = (Vec::new(), Vec::new());
        for row in given.chunks(last as usize) {
            let mut order: Vec<usize> = (0..row.len()).collect();
            // (stable: the lower index stays first)
            order.sort_by(|&a, &b| {
                (row[a].is_nan().cmp(&row[b].is_nan())).then(
                    row[b]
                        .partial_cmp(&row[a])
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
            });
            for &at in &order[..kept as usize] {
                tops.extend(row[at].to_le_bytes());
                ats.extend((at as i32).to_le_bytes());
            }
        }

        let seeds = [(0, given.into_iter().flat_map(f32::to_le_bytes).collect())];
        let instance = plane
            .bind_placed(
                &context,
                id,
                &seeds,
                Extents::default(),
                GeometryClass::Host,
                PortMask::NONE,
                &[],
                session::Pooled {
                    pools: &pools,
                    chunks: None,
                    instance: &instance,
                    rings: &rings,
                },
            )
            .unwrap();
        let fired = plane.fire(&context, instance, Attach::Epilogue).unwrap();
        assert_eq!(fired, Fired::Committed);
        let instance = plane.instance_mut(instance).unwrap();
        let (top, at) = (instance.take(1).unwrap(), instance.take(2).unwrap());
        assert!(at == Some(ats), "indices of {kept} of {rows} x {last}");
        assert!(top == Some(tops), "values of {kept} of {rows} x {last}");
    }
}
