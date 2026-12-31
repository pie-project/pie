//! A capturing lane's score rows served end to end, against the CPU oracle
//! (`backend_cpu::Forward::at_context`): Qwen3's miniature loaded by the
//! shell, four lanes prefilled together and then decoded together, the
//! second and the fourth capturing scores (the first and the third not, so
//! the fire compacts its capturing lanes), the second reading pages too.
//! Each capturing lane's key row (`attn.scores`, a mass a key of the load's
//! context summed over the layers) and page row (`attn.scores.pages`) is the
//! oracle's for the same tokens. The rows lie in a reading
//! pair's score room in the pool (`guest::state`), not the arena: the span
//! lays nothing for them, a fire that captures takes no device byte past
//! what the load reserved, and a lane reading no scores reads none.

use backend_cpu::Forward;
use backend_cpu::forward::{Output, Values};
use poem::Request;
use poem_ir::Trace;

use crate::backend::{Lane, Seated, Shell};
use crate::model_logits::{DENSE, PAGE, fixture, load, seeded_bf16};
use backend_gpu::serve::DeviceCell;

const MODEL: &str = DENSE;
const KEYS: &str = "attn.scores";
const PAGES: &str = "attn.scores.pages";

fn word(trace: &Trace, rows: u32, captures: bool) -> u64 {
    trace
        .facts
        .word(&Request::new(rows, false).capturing_scores(captures))
}

/// The score room a pair reading `attn.scores` keeps (`Shell::score_room`),
/// laid as the runtime would: a run of whole chunks right under the span.
fn room(shell: &Shell) -> DeviceCell<crate::backend::Api> {
    let bytes = shell.score_room([(KEYS, 0u32)]);
    assert!(bytes > 0, "a read of `{KEYS}` keeps a score room");
    let pools = shell.pools();
    let layout = pools.layout();
    let run = u32::try_from(bytes.div_ceil(layout.chunk_bytes)).expect("a run of chunks");
    let first = layout.total_chunks - pools.span_chunks() - run;
    let (buffer, at) = pools
        .chunk_place(first)
        .expect("the room's chunks are committed");
    assert!(
        at / layout.chunk_bytes + u64::from(run) <= u64::from(layout.segment_chunks),
        "the room lies in one segment"
    );
    DeviceCell {
        buffer: buffer.clone(),
        at,
        bytes,
    }
}

/// A lane's capture: none, its key row, or its key and page rows.
#[derive(Clone, Copy, PartialEq)]
enum Reads {
    Nothing,
    Keys,
    Pages,
}

/// The lanes of `pattern`: their prompts, whether they capture and whether
/// they read pages.
fn lanes(pattern: &[Reads]) -> Vec<(Vec<u32>, bool, bool)> {
    let prompt = |n: u32, k: u32| (0..n).map(|at| (at * k + 3) % 256).collect::<Vec<_>>();
    let prompts = [
        prompt(23, 37),
        prompt(45, 53),
        prompt(9, 29),
        prompt(20, 61),
    ];
    pattern
        .iter()
        .zip(prompts)
        .map(|(&reads, prompt)| (prompt, reads != Reads::Nothing, reads == Reads::Pages))
        .collect()
}

/// The tokens each lane decodes after its prompt, the same for both.
const DECODE: [u32; 2] = [17, 101];

/// The oracle's key and page rows for `prompt` and then each of `DECODE`.
fn oracle(trace: &Trace, context: u32, prompt: &[u32]) -> Vec<[Vec<f32>; 2]> {
    let mut me = Forward::new(trace.clone(), None, &seeded_bf16)
        .unwrap_or_else(|why| panic!("the oracle loads {MODEL}: {why}"))
        .at_context(context, PAGE);
    let read = |outs: Vec<Output>| -> [Vec<f32>; 2] {
        [KEYS, PAGES].map(|name| match outs.iter().find(|out| out.name == name) {
            Some(Output {
                values: Values::F32(v),
                ..
            }) => v.clone(),
            _ => panic!("the oracle reads out no `{name}`"),
        })
    };
    let mut steps = vec![read(
        me.step(prompt, 0, word(trace, prompt.len() as u32, true))
            .expect("the oracle prefills"),
    )];
    for (at, token) in (prompt.len() as u32..).zip(DECODE) {
        steps.push(read(
            me.step(&[token], at, word(trace, 1, true))
                .expect("the oracle decodes"),
        ));
    }
    steps
}

/// How far `got` is from `want`: the root of the summed squared difference
/// over the root of `want`'s summed square.
fn apart(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "a row as wide as the oracle's");
    let diff: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    (diff / norm.max(f32::MIN_POSITIVE)).sqrt()
}

/// A pair's room moved (an evacuation) between two capturing
/// fires: the one after reads the rows where the room now lies, the
/// oracle's, each fire eager as the load stated, nothing recorded and none
/// walked unstated.
#[test]
fn a_capturing_fire_reads_its_room_where_it_moved() {
    use Reads::{Keys, Nothing, Pages};
    let (context, pattern) = (256, [Nothing, Pages, Nothing, Keys]);
    let fixture = fixture(MODEL, None);
    let trace = &fixture.trace;
    assert!(
        trace.nodes.iter().any(|node| matches!(
            node.op,
            poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture { .. })
        )),
        "{MODEL} captures scores"
    );
    let Some(mut shell) = load(&fixture, context) else {
        return;
    };
    let first = room(&shell);
    let mut room = first.clone();
    shell.record_bodies(None).expect("the load arms its bodies");
    shell.recorded_serving();
    shell.unkept_serving();
    shell.eager_serving();
    shell.serving = true;
    let lanes = lanes(&pattern);
    let n = lanes.len();
    let reads: Vec<Vec<String>> = lanes
        .iter()
        .map(|(_, captures, pages)| match (captures, pages) {
            (false, _) => Vec::new(),
            (true, false) => vec![KEYS.to_string()],
            (true, true) => vec![KEYS.to_string(), PAGES.to_string()],
        })
        .collect();
    let want: Vec<Option<Vec<[Vec<f32>; 2]>>> = lanes
        .iter()
        .map(|(prompt, captures, _)| captures.then(|| oracle(trace, context, prompt)))
        .collect();

    // The device's reservations by owner, but for the per-dispatch scalars
    // wgpu stages in a uniform arena every fire draws on (grown a chunk at a
    // time by the dispatches it binds, whatever they are): what a fire must
    // leave as it found it.
    let books = |shell: &crate::backend::Shell| {
        let ledger = backend_gpu::backend::Context::books(shell.device()).ledger();
        let uniforms: u64 = ledger
            .entries()
            .filter(|&(_, owner, _)| owner == "uniforms")
            .map(|(.., bytes)| bytes)
            .sum();
        let held: Vec<_> = ledger
            .entries()
            .filter(|&(_, owner, _)| owner != "uniforms")
            .map(|(class, owner, bytes)| (format!("{class:?}"), owner, bytes))
            .collect();
        (held, uniforms)
    };
    let mut held = vec![0u32; n];
    for step in 0..=DECODE.len() {
        if step == DECODE.len() {
            let layout = *shell.pools().layout();
            let chunk = layout.chunk_bytes;
            let run = first.bytes.div_ceil(chunk);
            // One room's run down: whole chunks in the same segment.
            assert!(
                first.at >= run * chunk,
                "a room's run lies below the first in its segment"
            );
            let to = DeviceCell {
                at: first.at - run * chunk,
                ..first.clone()
            };
            let mut frame = backend_gpu::backend::Context::frame(shell.device()).expect("a frame");
            backend_gpu::backend::Frame::copy(
                &mut frame,
                &first.buffer,
                first.at,
                &to.buffer,
                to.at,
                first.bytes,
            )
            .expect("the room's bytes move");
            backend_gpu::backend::Frame::commit(frame).expect("the move lands");
            room = to;
        }
        let tokens: Vec<Vec<u32>> = lanes
            .iter()
            .map(|(prompt, ..)| {
                if step == 0 {
                    prompt.clone()
                } else {
                    vec![DECODE[step - 1]]
                }
            })
            .collect();
        let seated: Vec<Seated<'_>> = (0..n)
            .map(|lane| Seated {
                held: Some(held[lane]),
                reads: &reads[lane],
                scores: lanes[lane].1.then_some(&room),
                ..Seated::of(Lane {
                    slot: lane as u32,
                    word: word(trace, tokens[lane].len() as u32, lanes[lane].1),
                    tokens: &tokens[lane],
                })
            })
            .collect();
        let (before, uniforms) = books(&shell);
        let outs = shell.fire_outputs(&seated).expect("the fire lands");
        let (after, grown) = books(&shell);
        eprintln!("context {context}, step {step}: the uniform arena {uniforms} -> {grown} bytes");
        assert_eq!(
            after, before,
            "context {context}, step {step}: a capturing fire takes no device byte past the load's"
        );
        for (lane, (_, _, pages)) in lanes.iter().enumerate() {
            let of = |name: &str| {
                outs.iter()
                    .find(|(at, read, _)| *at == lane as u32 && read == name)
                    .map(|(.., values)| values.clone())
            };
            let Some(want) = &want[lane] else {
                assert!(
                    of(KEYS).is_none() && of(PAGES).is_none(),
                    "lane {lane} reads no scores"
                );
                continue;
            };
            let [keys, page_rows] = &want[step];
            let got = of(KEYS).unwrap_or_else(|| panic!("lane {lane} reads its key row"));
            assert_eq!(
                got.len(),
                context as usize,
                "a key row is the load's context"
            );
            let off = apart(&got, keys);
            eprintln!("context {context}, step {step}, lane {lane}: keys {off:.2e} apart");
            assert!(
                off < 2e-2,
                "lane {lane}'s key row at step {step}: {off} apart"
            );
            // Every layer adds a mass of one.
            let layers = trace
                .nodes
                .iter()
                .filter(|node| {
                    matches!(
                        node.op,
                        poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture { .. })
                    )
                })
                .count() as f32;
            let mass: f32 = got.iter().sum();
            assert!(
                (mass - layers).abs() < 1e-2 * layers,
                "lane {lane}'s row holds {mass}, and {layers} layers add one each"
            );
            if *pages {
                let got = of(PAGES).unwrap_or_else(|| panic!("lane {lane} reads its page row"));
                assert_eq!(got.len(), context.div_ceil(PAGE) as usize);
                let off = apart(&got, page_rows);
                assert!(
                    off < 2e-2,
                    "lane {lane}'s page row at step {step}: {off} apart"
                );
            } else {
                assert!(of(PAGES).is_none(), "lane {lane} reads no pages");
            }
        }
        for lane in 0..n {
            held[lane] += tokens[lane].len() as u32;
        }
    }
    assert_eq!(
        shell.recorded_serving(),
        0,
        "a fire after ready recorded a body"
    );
    if <crate::backend::Api as backend_gpu::serve::Serve>::RECORDS {
        assert_eq!(
            shell.unkept_serving(),
            0,
            "a fire after ready walked with no armed body: the moved room is the fire's"
        );
        assert_eq!(
            shell.eager_serving(),
            DECODE.len() as u64 + 1,
            "a capturing fire runs eager, as the load stated, wherever its room lies"
        );
    }
}
