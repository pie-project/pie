//! A program of a wide text lane and a long pass of few columns, on a device
//! that binds the text at the pass's rows no more than half: the rungs past
//! the widest that lies whole are laid without the text's class. The pass
//! then runs whole, the text at the rows that rung holds, both together in a
//! step no wider than it, each bit for bit as a load of room for everything
//! runs them; a wider step with a lane of the text is refused by name.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step, TOP_RUNG};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::star::{Knobs, Program, Source};
use poem_ir::{Request, Trace};

use super::outputs::contract_for;
use crate::backend::{self, Seated};

/// The rows of the pass, which reads every one for each, and of the text.
const PASS: u32 = 512;
const TEXT: u32 = 48;
/// The most one reservation binds: the text's columns at 128 rows, not at
/// twice them.
const BINDING: u64 = 32 << 20;

const MODEL: &str = r#"
def forward(s, inputs):
    switch("reading", ["text", "pass", "prompt"])
    text = inputs.on(fact.switch("reading", "text"))
    x = ops.gather.reshape(text.tokens(most = 48).cast(dtype.f32) + 0.0, [1])
    wide = ops.elemwise.fill_width(x, 32768, 0.0) + x
    output("text", ops.gather.slice(wide * wide + wide, 0, 3) + x.pool("mean").expand_as(text))
    prompt = inputs.on(fact.switch("reading", "prompt"))
    x = ops.gather.reshape(prompt.tokens().cast(dtype.f32) + 0.0, [1])
    row = ((ops.elemwise.fill_width(x, 16, 0.0) + x) * 0.00390625).cast()
    k, v = s.kv.append(row, row)
    x = ops.gather.slice(ops.attention(row, k, v, 16, f32(0.25)).cast(dtype.f32), 0, 1)
    wide = ops.elemwise.fill_width(x, 32768, 0.0) + x
    output("logits", ops.gather.slice(wide * wide + wide, 0, 3).read())
    long = inputs.on(fact.switch("reading", "pass"))
    x = ops.gather.reshape(long.tokens(most = 512).cast(dtype.f32) + 0.0, [1])
    output("pass", x * 2.0 + x.pool("mean").expand_as(long))

def model():
    return program(struct(kv = state([tokens, 2, 1, 16])), forward)
"#;

struct Loaded {
    engine: backend::Engine,
    trace: Trace,
    rows: Vec<Option<u32>>,
}

/// The program loaded on a device that binds `binding` at most, or all it does.
fn loaded(binding: Option<u64>) -> Option<Loaded> {
    let boot = backend::DeviceBoot {
        max_buffer: binding,
        profiles: None,
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    if crate::gpu::bound(&boot).is_none() {
        eprintln!("not asked: no device");
        return None;
    }
    let source = Source::files([("parted.poem", MODEL.to_string())]).expect("the file is held");
    let trace = Program::open(&source, "parted.poem")
        .and_then(|it| it.trace("parted", backend::PLATFORM, &Knobs::default()))
        .expect("it traces");
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-parted-{}-{}",
        backend::NAME,
        binding.is_some(),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a directory");
    let path = dir.join("none.zt");
    let empty = ztensor::Writer::create(&path).expect("the file opens");
    empty.finish().expect("the file closes");
    let mut engine = backend::Engine::new(boot, contract_for);
    let caps = engine.load(LoadRequest {
        trace: trace.clone(),
        checkpoint: Checkpoint::Path(path),
        budgets: Budgets {
            max_lanes: 4,
            max_tokens: PASS,
            page_size: 16,
            max_context: PASS,
            slots: 4,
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
    });
    let _ = std::fs::remove_dir_all(&dir);
    let caps = caps.expect("it loads").caps;
    assert!(caps.limits.max_tokens >= PASS, "the pass has its rung");
    let rows = (caps.classes.classes.iter())
        .map(|class| class.fire_rows)
        .collect();
    Some(Loaded {
        engine,
        trace,
        rows,
    })
}

impl Loaded {
    /// The last row a prompt's fires read out, each of `ends` one's end.
    fn prompt(&mut self, ends: &[u32]) -> Result<Vec<f32>, String> {
        let tokens: Vec<u32> = (0..PASS).map(|at| (at * 91 + 7) % 251).collect();
        let shell = self.engine.shell_mut().expect("loaded");
        shell.open(0).map_err(|why| why.to_string())?;
        let (mut held, mut last) = (0, Vec::new());
        for &end in ends {
            let word = (self.trace.facts)
                .word(&Request::new(end - held, false).switched("reading", "prompt"));
            let read = shell.fire_seated(&[Seated {
                held: Some(held),
                ..Seated::of(backend::Lane {
                    slot: 0,
                    word,
                    tokens: &tokens[held as usize..end as usize],
                })
            }]);
            last = read.map_err(|why| why.to_string())?.remove(0);
            held = end;
        }
        Ok(last)
    }

    /// The rows each of `lanes` reads out, in one step: `(reading, rows)`.
    fn fire(&mut self, lanes: &[(&str, u32)]) -> Result<Vec<Vec<f32>>, String> {
        let lanes = (0u32..)
            .zip(lanes)
            .map(|(slot, &(reading, rows))| Lane {
                slot,
                word: (self.trace.facts)
                    .word(&Request::new(rows, false).switched("reading", reading)),
                tokens: (0..rows).map(|at| (at * 37 + slot * 5 + 3) % 251).collect(),
                readout: Readout::Rows((0..rows).collect()),
                kv_less: true,
                ..Lane::default()
            })
            .collect();
        let step = Step {
            lanes,
            ..Step::default()
        };
        let mut ticket = (self.engine)
            .submit(&FrameSubmission::of(TOP_RUNG, step))
            .map_err(|why| why.to_string())?;
        (self.engine)
            .settle_frame(&mut ticket)
            .map_err(|why| why.to_string())?;
        let read = ticket.steps[0].readouts.iter();
        Ok(read.map(|r| r.values.to_vec()).collect())
    }
}

#[test]
fn a_pass_past_the_rungs_that_lie_whole_runs_without_the_text_s_class() {
    let Some(mut roomy) = loaded(None) else {
        return;
    };
    assert!(roomy.rows.iter().all(Option::is_none), "it lies whole");
    let mut tight = loaded(Some(BINDING)).expect("the device opened once");
    let whole = (tight.rows.iter().flatten().copied().min()).expect("its rungs are parted");
    assert!((TEXT..PASS).contains(&whole), "{:?}", tight.rows);
    let held = tight.rows.iter().filter(|rows| rows.is_some()).count();
    assert_eq!(
        held,
        tight.rows.len() - 1,
        "all but the pass's class: {:?}",
        tight.rows
    );
    let steps: [&[(&str, u32)]; 5] = [
        &[("text", TEXT)],
        &[("pass", PASS)],
        &[("text", TEXT), ("pass", whole - TEXT)],
        &[("pass", whole + 1)],
        &[("text", TEXT)],
    ];
    for step in steps {
        let want = roomy.fire(step).expect("it runs");
        assert!(want.iter().flatten().any(|&v| v != 0.0));
        assert!(tight.fire(step).expect("it runs") == want, "{step:?}");
    }
    // A prompt never needs its rows in one pass, so its class takes no wide
    // rung either: longer than a fire of it holds, it goes in two.
    let long = whole + 40;
    let want = roomy.prompt(&[long]).expect("it runs whole");
    assert!(want.iter().any(|&v| v != 0.0));
    assert!(tight.prompt(&[whole, long]).expect("it runs in two") == want);
    let refused = tight.prompt(&[long]).expect_err("a prompt past its rungs");
    assert!(refused.contains("laid without"), "{refused}");
    let refused = tight
        .fire(&[("text", TEXT), ("pass", whole - TEXT + 1)])
        .expect_err("a text lane in a fire past its rungs");
    assert!(refused.contains("laid without"), "{refused}");
    // (and the load serves on)
    let step = &[("text", TEXT)];
    assert!(tight.fire(step) == roomy.fire(step));
}
