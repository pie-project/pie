//! A class whose output is a row plane (every row a lane carries, as a
//! text encoder's hidden rows) reads out its rows whatever the readouts
//! ceiling: a fire of more lanes' rows than that ceiling, and one lane
//! whose rows alone pass it, are served and read back bit for bit. The
//! ceiling bounds readout planes (a head over the rows read out), which a
//! row plane is not; the runtime counts such a lane's rows against no
//! readouts, so a fire of them is bounded by its tokens alone.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Weight, ops};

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

const LANES: u32 = 4;
const TOKENS: u32 = 64;

#[test]
fn a_row_plane_reads_out_every_row_past_the_readouts_ceiling() {
    let boot = crate::gpu::device_boot();
    if crate::gpu::bound(&boot).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-row-planes-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join(format!("{}-row-planes.zt", backend::NAME));
    let planes = planes();
    write(&path, &planes);
    let table = planes["embed"].1.clone();
    let trace = poem::trace_hybrid("row-planes", &Hidden, backend::PLATFORM);
    // A readouts ceiling of 16 rows (four lanes' readouts, its bucket),
    // under a fire of 64 tokens.
    let budget = poem_compiler::Budget {
        max_lanes: LANES,
        max_tokens: TOKENS,
        buckets: vec![16, 32, TOKENS],
        readouts_per_lane: poem_compiler::arena::readouts_per_lane(&trace),
        lane_readouts: poem_compiler::arena::lane_readouts(&trace),
        max_adapters: 0,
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
        .expect("a class of row planes loads, its walk past the readouts ceiling");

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
    let lane = |slot: u32, tokens: Vec<u32>| Lane {
        slot,
        word: trace.facts.word(&Request::new(tokens.len() as u32, false)),
        tokens,
        readout: Readout::Last,
        kv_less: true,
        ..Lane::default()
    };
    // Four lanes of 12 rows (48, past the ceiling), then one lane of 40.
    let fires: [Vec<Vec<u32>>; 2] = [
        (0..LANES)
            .map(|lane| (0..12).map(|k| (lane * 5 + k * 3) % VOCAB).collect())
            .collect(),
        vec![(0..40).map(|k| (k * 7 + 1) % VOCAB).collect()],
    ];
    for tokens in fires {
        let what = format!(
            "{} lane(s) of {} rows, a ceiling of {ceiling}",
            tokens.len(),
            tokens[0].len()
        );
        let step = Step {
            lanes: (0..)
                .zip(&tokens)
                .map(|(slot, tokens)| lane(slot, tokens.clone()))
                .collect(),
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = engine
            .submit(&FrameSubmission::of(step))
            .unwrap_or_else(|why| panic!("{what}: the fire is served: {why}"));
        engine
            .settle_frame(&mut ticket)
            .unwrap_or_else(|why| panic!("{what}: the fire settles: {why}"));
        let readouts = &ticket.steps[0].readouts;
        for (at, tokens) in tokens.iter().enumerate() {
            let got: Vec<u32> = readouts[at].values.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got,
                bits_of(tokens),
                "{what}: lane {at} reads out every row it carries, bit for bit"
            );
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
