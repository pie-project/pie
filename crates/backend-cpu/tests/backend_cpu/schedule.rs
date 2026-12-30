//! A program's `schedule` reading, run on the host with no weights: the rows its lane reads out
//! for a step count and a latent's size, and the constants its entry states.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Source};
use poem_ir::{Platform, Request, ValueId};

/// The columns each row holds, at the least.
pub const WIDTH: usize = 64;

fn models() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The numbers `entry` (a program's spelling, `wan2(size=t2v_a14b)`) binds `key` to (`key = 0.5,`
/// or `key = [256, 4096],`), where it does: in its size's dimensions where it names one.
pub fn stated(entry: &str, key: &str) -> Option<Vec<f64>> {
    let (stem, size) = match entry.split_once("(size=") {
        Some((stem, size)) => (stem, size.strip_suffix(')')),
        None => (entry.strip_suffix(".poem").unwrap_or(entry), None),
    };
    let text =
        std::fs::read_to_string(models().join(format!("{stem}.poem"))).expect("the entry reads");
    let from = size.map_or(0, |size| {
        let opening = format!("\"{size}\": struct(");
        (text.lines())
            .position(|l| l.trim() == opening)
            .unwrap_or_else(|| panic!("`{stem}.poem` has no size `{size}`"))
    });
    // (a size's dimensions end at its struct's close)
    let mut within = text
        .lines()
        .skip(from)
        .take_while(|l| size.is_none() || *l != "    ),");
    let v = within.find_map(|l| {
        let (k, v) = l.trim().split_once('=')?;
        (k.trim() == key).then(|| v.trim().trim_end_matches(',').to_string())
    })?;
    Some(
        (v.trim_matches(|c| c == '[' || c == ']').split(','))
            .map(|x| x.trim().parse().expect("a number"))
            .collect(),
    )
}

pub struct Schedule {
    host: Forward,
    word: u64,
    outs: Vec<(String, ValueId)>,
}

impl Schedule {
    pub fn of(entry: &str) -> Schedule {
        let trace = poem_compiler::catalog::open_spelled(&Source::dir(models()), entry)
            .unwrap_or_else(|why| panic!("{entry}: {}", why.0))
            .trace(entry, Platform::Cerebras, &Knobs::default())
            .expect("the entry traces");
        let word = (trace.facts).word(&Request::new(1, false).switched("reading", "schedule"));
        let outs = (trace.outputs.iter())
            .map(|o| (o.name.clone(), o.value))
            .collect();
        Schedule {
            host: Forward::host(trace),
            word,
            outs,
        }
    }

    /// The row `name` for `steps` steps over a latent of `cells` cells.
    pub fn row(&mut self, name: &str, steps: u32, cells: u32) -> Vec<f32> {
        let named: Vec<ValueId> = (self.outs.iter())
            .filter(|(n, _)| n == name)
            .map(|&(_, v)| v)
            .collect();
        let [value] = named[..] else {
            panic!("the schedule reads out one `{name}`, not {named:?}");
        };
        let step = StreamStep {
            lanes: vec![StreamLane {
                word: self.word,
                rows: 1,
                clip: None,
            }],
            inputs: vec![
                ("steps", vec![steps as f32]),
                ("latent_cells", vec![cells as f32]),
            ],
            tokens: Vec::new(),
        };
        let mut got =
            (self.host.stream_values(&step, &[], &[value])).expect("the schedule runs on the host");
        got.retain(|c| c.value == value);
        match got.pop().map(|c| (c.rows, c.width, c.values)) {
            Some((1, WIDTH.., Values::F32(v))) => v,
            other => panic!("`{name}` is one f32 row of {WIDTH} or more, not {other:?}"),
        }
    }
}
