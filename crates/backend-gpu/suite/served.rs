//! The adapters a load serves: lanes of two of them and one of none share a
//! fire, and each answers what its own adapter makes of the model, computed
//! here. The first adapter is of the widest rank, which sizes the seats, the
//! second of a narrow one, and it corrects one of the two `linear`s the first
//! does.
//!
//! Every engine's suite holds this file beside `paired.rs`.

use std::collections::BTreeMap;

use engine::fire::{FrameSubmission, KvDelta, Lane, Readout, RsReset, Step};
use engine::{AdapterPlane, AdapterRegistration, Adapters, Engine};
use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform, Request, Trace};
use poem_compiler::testing::paired::{Brings, Keeps};

use crate::paired::{Rig, bf16, load, mixed, values};

const HIDDEN: usize = 64;
const VOCAB: usize = 96;
/// Each adapter's rank, and the one a seat holds: the widest.
const RANKS: [usize; 2] = [256, 4];
const SEAT: usize = RANKS[0];

const MODEL: &str = r#"
s = struct(
    embed = embed(96, 64, dtype.bf16),
    q = linear(64, 64, dtype.bf16),
    o = linear(64, 64, dtype.bf16),
    head = linear(64, 96, dtype.bf16),
)

def forward(s, inputs):
    x = s.o(s.q(s.embed(inputs.tokens())))
    output("logits", ops.linear.lm_head(x, s.head))

def model():
    return program(s, forward)
"#;

fn trace(platform: Platform) -> Trace {
    let knobs = Knobs {
        adapters: ["q", "o"]
            .map(|path| (path.to_string(), SEAT as u32))
            .into(),
        ..Knobs::default()
    };
    let source = Source::files([("served.poem", MODEL)]).expect("one file");
    Program::open(&source, "served.poem")
        .and_then(|program| program.trace("served", platform, &knobs))
        .unwrap_or_else(|why| panic!("{why:#}"))
}

/// The plane of `bank` in the adapter `id`, of values a bf16 holds, zeros past
/// its own rank; none where the adapter leaves its `linear` alone.
fn plane(bank: &poem_ir::BankDecl, id: usize) -> Option<Vec<f32>> {
    (id == 0 || bank.name.starts_with("q.")).then(|| {
        let of = |at: usize| match bank.name.ends_with(".lora_a") {
            true => at / HIDDEN,
            false => at % SEAT,
        };
        (0..bank.shape.iter().product::<u64>() as usize)
            .map(|at| match of(at) < RANKS[id] {
                true => (mixed(at as u32, 77 + id as u32) % 33) as f32 / 64.0 - 0.25,
                false => 0.0,
            })
            .collect()
    })
}

/// `w`, `[rows, x's length]`, times `x`.
fn product(w: &[f32], x: &[f32]) -> Vec<f32> {
    (w.chunks(x.len()))
        .map(|row| row.iter().zip(x).map(|(w, x)| w * x).sum())
        .collect()
}

/// The numbers a row is answered by: the model's planes, and each adapter's.
struct Host {
    weights: BTreeMap<String, Vec<f32>>,
    adapters: [BTreeMap<String, Vec<f32>>; 2],
}

impl Host {
    /// What a row of `token` answers under the adapter `id`.
    fn row(&self, token: u32, id: Option<u32>) -> Vec<f32> {
        let linear = |path: &str, x: &[f32]| {
            let mut y = product(&self.weights[path], x);
            let bank = |half: &str| self.adapters[id? as usize].get(&format!("{path}.lora_{half}"));
            if let (Some(a), Some(b)) = (bank("a"), bank("b")) {
                let more = product(b, &product(a, x));
                y.iter_mut().zip(more).for_each(|(y, more)| *y += more);
            }
            y
        };
        let x = &self.weights["embed"][token as usize * HIDDEN..][..HIDDEN];
        product(&self.weights["head"], &linear("o", &linear("q", x)))
    }
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    (a.iter().zip(b)).fold(0.0, |most, (a, b)| {
        if (a - b).is_nan() {
            f32::INFINITY
        } else {
            most.max((a - b).abs())
        }
    })
}

/// Serves both adapters every way the engine runs fires.
pub fn serve_all<R: Rig>() {
    let trace = trace(R::PLATFORM);
    let host = Host {
        weights: (trace.params.iter())
            .map(|param| (param.name.clone(), values(param)))
            .collect(),
        adapters: [0, 1].map(|id| {
            (trace.banks.iter())
                .filter_map(|bank| Some((bank.name.clone(), plane(bank, id)?)))
                .collect()
        }),
    };
    assert!(trace.banks.iter().all(|bank| bank.dtype == Dtype::Bf16));
    assert_eq!(host.adapters.each_ref().map(BTreeMap::len), [4, 2]);
    let served = |(id, planes): (u32, &BTreeMap<String, Vec<f32>>)| AdapterRegistration {
        id,
        planes: (planes.iter())
            .map(|(bank, values)| AdapterPlane {
                bank: bank.clone(),
                bytes: bf16(values),
            })
            .collect(),
    };
    let adapters = Adapters {
        served: (0u32..).zip(&host.adapters).map(served).collect(),
        brought: false,
    };
    // The rows of each lane and whose they are; the last fire's lie where the
    // others' lay, so a body kept for one serves the next.
    let fires: [&[(u32, Option<u32>)]; 4] = [
        &[(3, Some(1)), (5, None), (4, Some(0))],
        &[(4, Some(0)), (3, None), (5, Some(1))],
        &[(1, Some(0)), (1, Some(1)), (1, None)],
        &[(3, None), (5, Some(0)), (4, Some(1))],
    ];
    let mut wrong = Vec::new();
    for way in 0..R::WAYS {
        let of = (trace.clone(), vec![VOCAB as u32]);
        let keeps = (Brings::Tokens, Keeps::Nothing);
        let mut opened = load::<R>(of, keeps, adapters.clone(), way)
            .unwrap_or_else(|why| panic!("way {way}: {why}"));
        for (at, fire) in fires.iter().enumerate() {
            let lanes: Vec<Lane> = (fire.iter().zip(&opened.sets).zip(0u32..))
                .map(|((&(rows, adapter), set), lane)| {
                    let asked = Request::new(rows, false).adapted(adapter.is_some());
                    Lane {
                        slot: set.slot,
                        word: trace.facts.word(&asked),
                        tokens: (0..rows)
                            .map(|row| mixed(row, 10 * at as u32 + lane) % VOCAB as u32)
                            .collect(),
                        kv: KvDelta {
                            write_end: rows,
                            ..KvDelta::default()
                        },
                        readout: Readout::Rows((0..rows).collect()),
                        kv_less: true,
                        rs_reset: RsReset::Fresh,
                        adapter,
                        ..Lane::default()
                    }
                })
                .collect();
            let tokens: Vec<_> = lanes.iter().map(|lane| lane.tokens.clone()).collect();
            let step = Step {
                lanes,
                ..Step::default()
            };
            let mut ticket = (opened.engine)
                .submit(&FrameSubmission::of(step.rows(), step))
                .unwrap_or_else(|why| panic!("way {way}, fire {at}: {why}"));
            assert!(ticket.refused.is_empty(), "{:?}", ticket.refused);
            (opened.engine)
                .settle_frame(&mut ticket)
                .unwrap_or_else(|why| panic!("way {way}, fire {at}: {why}"));
            let ran = R::ran(&mut opened.engine, way);
            for ((&(rows, own), tokens), readout) in
                (fire.iter().zip(&tokens)).zip(&ticket.steps[0].readouts)
            {
                assert_eq!(readout.values.len(), rows as usize * VOCAB);
                for (row, got) in readout.values.chunks(VOCAB).enumerate() {
                    let want = host.row(tokens[row], own);
                    let off = worst(got, &want);
                    // Of any other lane's adapter, or none, it would be
                    // further by far.
                    for other in [None, Some(0), Some(1)] {
                        let apart = worst(&host.row(tokens[row], other), &want);
                        if other != own && 4.0 * off >= apart {
                            wrong.push(format!(
                                "way {way}, fire {at} ({ran:?}), row {row} of {own:?}: {off} \
                                 off, and {apart} from {other:?}"
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
