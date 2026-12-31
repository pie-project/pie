//! A class whose output is a row plane (every row a lane carries, as a
//! text encoder's hidden rows) reads out its rows whatever the readouts
//! ceiling: a fire of more lanes' rows than that ceiling, and one lane
//! whose rows alone pass it, are served and read back bit for bit. The
//! ceiling bounds readout planes (a head over the rows read out), which a
//! row plane is not; the runtime counts such a lane's rows against no
//! readouts, so a fire of them is bounded by its tokens alone. Beside a
//! lane of a readout plane (an encoder's rows beside a decoder's logits)
//! the row lanes' rows are still bounded by the tokens, the readout lane's
//! by the ceiling.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Weight, fact, ops};

use super::outputs::{VOCAB, WIDTH, contract_for, planes, write};
use crate::backend;

/// The miniature's table, every row a lane carries read out as a row
/// plane: no readout rows are gathered.
struct Hidden;

impl ForwardHybrid for Hidden {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        poem::output("hidden", &x, None);
    }
}

/// Two classes by `reading`: a `float` lane reads out every row of
/// `hidden` (a row plane), a `text` lane its readout rows of `logits` (a
/// readout plane).
struct Mixed;

impl ForwardHybrid for Mixed {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "float"]);
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let float = inputs.on(fact::switch_is("reading", "float"));
        poem::output(
            "hidden",
            &ops::gather::embed(&float.tokens(), &table, VOCAB),
            None,
        );
        let text = inputs.on(fact::switch_is("reading", "text"));
        let x = ops::gather::embed(&text.tokens(), &table, VOCAB);
        poem::output(
            "logits",
            &ops::gather::gather_rows(&x, &text.readout_rows()),
            None,
        );
    }
}

const LANES: u32 = 4;
const TOKENS: u32 = 64;

#[test]
fn a_row_plane_reads_out_every_row_past_the_readouts_ceiling() {
    served(&Hidden, "row-planes", |lanes| {
        // Four lanes of 12 rows (48, past the ceiling), then one lane of 40.
        lanes.push(
            (0..LANES)
                .map(|lane| {
                    (
                        "float",
                        (0..12).map(|k| (lane * 5 + k * 3) % VOCAB).collect(),
                    )
                })
                .collect(),
        );
        lanes.push(vec![(
            "float",
            (0..40).map(|k| (k * 7 + 1) % VOCAB).collect(),
        )]);
    });
}

/// Two row-plane lanes of 20 rows each (40, past the ceiling) beside a
/// readout lane and a row-plane lane naming two of its rows: the row lanes
/// read out every row, the readout lane its last row, the naming lane its
/// rows in the order it names them, each bit for bit.
#[test]
fn row_plane_lanes_past_the_ceiling_beside_a_readout_lane_each_read_out_theirs() {
    served(&Mixed, "row-planes-mixed", |lanes| {
        lanes.push(vec![
            ("float", (0..20).map(|k| (k * 3 + 2) % VOCAB).collect()),
            ("text", vec![4, 9, 13]),
            ("every", (0..20).map(|k| (k * 5 + 1) % VOCAB).collect()),
            ("named", (0..6).map(|k| (k * 7 + 3) % VOCAB).collect()),
        ]);
    });
}

/// `model` loaded with a readouts ceiling of 16 rows under fires of 64
/// tokens, and each fire `fires` names served: its lanes (`reading`,
/// tokens) each read back bit for bit, a `float` lane (an `every`
/// lane, which names them) every row of its tokens' table rows, a `text` lane its last, a `named` lane (a `float`
/// lane naming rows 5 and 1) those. Each fire twice at the seat its load laid,
/// then twice at one far too short for it: the seat grows, and what the fires
/// at the longer one recorded is not replayed into it.
fn served(
    model: &impl ForwardHybrid,
    tag: &str,
    fires: impl FnOnce(&mut Vec<Vec<(&'static str, Vec<u32>)>>),
) {
    let boot = crate::gpu::device_boot();
    if crate::gpu::bound(&boot).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-{tag}-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join(format!("{}-{tag}.zt", backend::NAME));
    let planes = planes();
    write(&path, &planes);
    let table = planes["embed"].1.clone();
    let trace = poem::trace_hybrid(tag, model, backend::PLATFORM);
    // A readouts ceiling of 16 rows (four lanes' readouts, its bucket),
    // under a fire of 64 tokens.
    let budget = poem_compiler::Budget {
        max_lanes: LANES,
        max_tokens: TOKENS,
        buckets: vec![16, 32, TOKENS],
        readouts_per_lane: poem_compiler::arena::readouts_per_lane(&trace),
        lane_readouts: poem_compiler::arena::lane_readouts(&trace),
    };
    let ceiling = poem_compiler::arena::readouts_ceiling(&budget);
    assert!(
        ceiling < 40,
        "a ceiling of {ceiling} rows under the fires here"
    );
    let mut engine = backend::Engine::new(crate::gpu::fires_stated(boot), contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: LANES,
                max_tokens: TOKENS,
                buckets: vec![16, 32, TOKENS],
                page_size: 16,
                max_context: TOKENS,
                slots: LANES,
                ..Budgets::default()
            },
            residency: Residency {
                device: crate::gpu::share(),
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .expect("a class of row planes loads, its walks within the readouts ceiling");

    let bits_of = |tokens: &[u32]| -> Vec<u32> {
        tokens
            .iter()
            .flat_map(|&token| {
                table[(token * WIDTH) as usize..][..WIDTH as usize]
                    .iter()
                    .map(|v| v.to_bits())
            })
            .collect()
    };
    let lane = |slot: u32, reading: &str, tokens: Vec<u32>| {
        let (reading, readout) = match reading {
            "named" => ("float", Readout::Rows(vec![5, 1])),
            // Every row by name, as the runtime states an encoder's pass.
            "every" => ("float", Readout::Rows((0..tokens.len() as u32).collect())),
            reading => (reading, Readout::Last),
        };
        Lane {
            slot,
            word: trace
                .facts
                .word(&Request::new(tokens.len() as u32, false).switched("reading", reading)),
            tokens,
            readout,
            kv_less: true,
            ..Lane::default()
        }
    };
    let mut named = Vec::new();
    fires(&mut named);
    let short = 4;
    let passes = [false, false, true, false];
    for (lanes, cut) in (named.iter()).flat_map(|lanes| passes.map(|cut| (lanes, cut))) {
        if cut {
            let shell = engine.loaded_mut().expect("loaded");
            shell.lay_readouts(short).expect("the short seats");
            assert!(shell.laid_readouts().iter().all(|&bytes| bytes < 64));
        }
        let what = format!(
            "lanes {:?}, a ceiling of {ceiling}, its seat cut {cut}",
            lanes
                .iter()
                .map(|(reading, tokens)| (*reading, tokens.len()))
                .collect::<Vec<_>>()
        );
        let step = Step {
            lanes: (0..)
                .zip(lanes)
                .map(|(slot, (reading, tokens))| lane(slot, reading, tokens.clone()))
                .collect(),
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
            .unwrap_or_else(|why| panic!("{what}: the fire is served: {why}"));
        engine
            .settle_frame(&mut ticket)
            .unwrap_or_else(|why| panic!("{what}: the fire settles: {why}"));
        let readouts = &ticket.steps[0].readouts;
        for (at, (reading, tokens)) in lanes.iter().enumerate() {
            let got: Vec<u32> = readouts[at].values.iter().map(|v| v.to_bits()).collect();
            let want = match *reading {
                "float" | "every" => bits_of(tokens),
                "named" => bits_of(&[tokens[5], tokens[1]]),
                _ => bits_of(&tokens[tokens.len() - 1..]),
            };
            assert_eq!(
                got, want,
                "{what}: lane {at} ({reading}) reads out its rows, bit for bit"
            );
        }
        let rows: usize = lanes.iter().map(|(_, tokens)| tokens.len()).sum();
        if cut && lanes.iter().all(|(reading, _)| *reading == "float") {
            let seats = engine.loaded_mut().expect("loaded").laid_readouts();
            let took = rows as u64 * u64::from(WIDTH) * 2;
            assert!(
                seats.iter().any(|&bytes| bytes >= took),
                "{what}: {seats:?} bytes for {took}"
            );
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
