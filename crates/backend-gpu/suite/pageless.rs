//! A set whose reading reads no row of the kv list, a speech codec's stage
//! beside a body's, names none of its pages (`engine::Lane::pageless`): its
//! keys lie in its windows' rings alone. Fired so it answers what it does with
//! a page for every row, alone and beside a body that reads its own, whose
//! rows it leaves as they are; over again, a body kept of the first fires
//! serves the next. A set whose reading reads no window, a body's beside a
//! stage's, names no record (`LaneRecord::Null`): it answers what it does with
//! one, and so does the stage beside it.
//!
//! Every engine's suite holds this file beside `paired.rs`.

use engine::Engine;
use engine::chunk::{ShapeId, SlotKind};
use engine::fire::{
    FoldLen, FrameSubmission, KvDelta, Lane, LaneRecord, Lineage, Readout, RsReset, Step,
    WindowFold,
};
use poem::star::{Knobs, Program, Source};
use poem::{Platform, Request, Trace};
use poem_compiler::testing::paired::{Brings, Keeps};

use crate::paired::{BAR, Opened, Rig, load, mixed};

const VOCAB: usize = 96;

const MODEL: &str = r#"
def layer(window):
    s = struct(
        q = linear(64, 64, dtype.bf16),
        k = linear(64, 64, dtype.bf16),
        v = linear(64, 64, dtype.bf16),
        o = linear(64, 64, dtype.bf16),
        kv = state([tokens, 2, 2, 32], dtype.bf16),
    )

    def forward(s, x):
        q, k, v = s.q(x), s.k(x), s.v(x)
        k, v = s.kv.append(k, v)
        return s.o(ops.attention(q, k, v, 32, 0.18, window = window))

    return module(s, forward)

s = struct(
    embed = embed(96, 64, dtype.bf16),
    body = layer(BODY),
    near = layer(12),
    far = layer(FAR),
    both = [layer(12), layer(40)],
    head = linear(64, 96, dtype.bf16),
)

def forward(s, inputs):
    switch("reading", ["body", "near", "far", "both"])
    on = lambda name: inputs.on(fact.switch("reading", name))
    of = lambda name: s.embed(on(name).positions())
    both = of("both")
    for layer in s.both:
        both = layer(both)
    x = merge([s.body(s.embed(on("body").tokens())), s.near(of("near")), s.far(of("far")), both])
    output("logits", ops.linear.lm_head(x, s.head))

def model():
    return program(s, forward)
"#;

/// The windows of the body and of the far stage: this one's a fire's rows and
/// more, and more than the load's context holds; the body's none, or one too,
/// and no layer keeps its keys whole.
const WINDOWS: [(&str, &str); 3] = [("None", "40"), ("None", "150"), ("24", "40")];

fn trace(platform: Platform, (body, far): (&str, &str)) -> Trace {
    let model = MODEL.replace("BODY", body).replace("FAR", far);
    let source = Source::files([("pageless.poem", model)]).expect("one file");
    Program::open(&source, "pageless.poem")
        .and_then(|program| program.trace("pageless", platform, &Knobs::default()))
        .unwrap_or_else(|why| panic!("{why:#}"))
}

/// The rows of each fire: wider than a page and than the near window, none
/// than the far one, which they pass between them; and steps.
const FIRES: [u32; 9] = [20, 7, 1, 1, 20, 20, 5, 1, 1];

/// Fires of one lane past the room any engine stages the page tables of a fire
/// in, twice the rows its lanes hold at the load's context, and as many of
/// the last rows as its windows reach back over and more.
const LONG: [u32; 24] = [60; 24];
const LAST: [u32; 4] = [60; 4];

/// What a lane names of its set, as the runtime states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Names {
    /// Its pages, its record and its window.
    All,
    /// No page of the kv list, which its reading reads no row of.
    NoPage,
    /// No record and no window: its reading reads the kv list alone.
    NoRecord,
}

/// A lane: its set, its reading, and what it names.
type Named = (usize, &'static str, Names);

/// Fires `lanes`, each a set of its own, over `fires`, their tokens those from
/// `first` on: what each answers.
fn answers<E: Engine>(
    opened: &mut Opened<E>,
    list: Option<ShapeId>,
    (first, fires): (u32, &[u32]),
    lanes: &[Named],
) -> Result<Vec<Vec<f32>>, String> {
    let (mut held, mut out) = (0, vec![Vec::new(); lanes.len()]);
    for &rows in fires {
        let end = held + rows;
        let lane = |&(set, reading, names): &Named| {
            let set = &opened.sets[set];
            let request = Request::new(rows, false).switched("reading", reading);
            let ids: Vec<u32> = (held..end)
                .map(|at| mixed(first + at, reading.len() as u32) % VOCAB as u32)
                .collect();
            Lane {
                // (a stage reads no token ids, as a codec's do: its positions)
                positions: match reading {
                    "body" => Vec::new(),
                    _ => ids.clone(),
                },
                slot: set.slot,
                word: opened.trace.facts.word(&request),
                tokens: ids,
                pageless: names == Names::NoPage,
                kv: KvDelta {
                    held,
                    folded: held,
                    write_end: end,
                    ..KvDelta::default()
                },
                readout: Readout::Rows((0..rows).collect()),
                rs_reset: match held {
                    _ if names == Names::NoRecord => RsReset::default(),
                    0 => RsReset::Fresh,
                    _ => RsReset::Held,
                },
                tables: (set.lists.iter())
                    .filter(|(id, ..)| names != Names::NoRecord || Some(*id) == list)
                    .map(|(id, tokens, slots)| {
                        let pages = match names != Names::NoPage || Some(*id) != list {
                            true => end.div_ceil(*tokens) as usize,
                            false => 0,
                        };
                        (*id, slots[..pages].to_vec())
                    })
                    .collect(),
                record: match set.fixed.is_empty() {
                    _ if names == Names::NoRecord => LaneRecord::Null,
                    true => LaneRecord::Unstated,
                    false => LaneRecord::Pieces(set.fixed.clone()),
                },
                window: (opened.windowed)
                    .filter(|_| names != Names::NoRecord)
                    .map(|page| WindowFold {
                        base: end - end % page,
                        fold: FoldLen::Host(rows),
                        lineage: Lineage::Set,
                    }),
                ..Lane::default()
            }
        };
        let step = Step {
            lanes: lanes.iter().map(lane).collect(),
            ..Step::default()
        };
        let mut ticket = (opened.engine)
            .submit(&FrameSubmission::of(step.rows(), step))
            .map_err(|why| format!("rows {held}..{end} refused: {why}"))?;
        if !ticket.refused.is_empty() {
            return Err(format!("rows {held}..{end} refused: {:?}", ticket.refused));
        }
        (opened.engine)
            .settle_frame(&mut ticket)
            .map_err(|why| format!("rows {held}..{end} refused as they settle: {why}"))?;
        for (out, readout) in out.iter_mut().zip(&ticket.steps[0].readouts) {
            out.extend_from_slice(&readout.values);
        }
        held = end;
    }
    Ok(out)
}

fn apart(got: &[f32], want: &[f32]) -> bool {
    let most = want.iter().fold(0f32, |most, v| most.max(v.abs()));
    let far = |(a, b): (&f32, &f32)| (a - b).is_nan() || (a - b).abs() > most * BAR;
    got.len() != want.len() || got.iter().zip(want).any(far)
}

/// Fires each stage's set with its pages and without, every way the engine
/// runs fires.
pub fn fire_all<R: Rig>() {
    told_apart::<R>(&WINDOWS, |over| {
        let mut fire = |lanes: &[Named]| over((0, &FIRES), lanes);
        let body = fire(&[(0, "body", Names::All)]).remove(0);
        let mut told = Vec::new();
        for stage in ["near", "far", "both"] {
            let want = fire(&[(1, stage, Names::All)]).remove(0);
            for set in [2, 3] {
                let got = fire(&[(set, stage, Names::NoPage)]).remove(0);
                told.push((stage, "alone", got, want.clone()));
            }
            for sets in [(4, 5), (6, 7)] {
                let mut both =
                    fire(&[(sets.0, "body", Names::All), (sets.1, stage, Names::NoPage)]);
                told.push((stage, "beside a body", both.remove(1), want.clone()));
                told.push(("body", "beside a stage", both.remove(0), body.clone()));
            }
        }
        // Past any context it answers as a lane of its last rows alone.
        let from = LONG.iter().sum::<u32>() - LAST.iter().sum::<u32>();
        let end = |rows: &[f32]| rows[rows.len().saturating_sub(60 * VOCAB)..].to_vec();
        for stage in ["near", "far", "both"] {
            let long = over((0, &LONG), &[(2, stage, Names::NoPage)]).remove(0);
            let last = over((from, &LAST), &[(3, stage, Names::NoPage)]).remove(0);
            told.push((stage, "past the context", end(&long), end(&last)));
        }
        told
    });
}

/// Fires a body's set with its record and without, alone and beside each
/// stage, ahead of it and behind it, every way the engine runs fires.
pub fn fire_recordless<R: Rig>() {
    told_apart::<R>(&WINDOWS[..2], |over| {
        let mut fire = |lanes: &[Named]| over((0, &FIRES), lanes);
        let body = fire(&[(0, "body", Names::All)]).remove(0);
        let bare = |set| (set, "body", Names::NoRecord);
        let mut told: Vec<Told> = [1, 2]
            .map(|set| ("body", "alone", fire(&[bare(set)]).remove(0), body.clone()))
            .into();
        for stage in ["near", "far", "both"] {
            let want = fire(&[(3, stage, Names::All)]).remove(0);
            for sets in [(4, 5), (6, 7)] {
                let mut ahead = fire(&[bare(sets.0), (sets.1, stage, Names::All)]);
                told.push((stage, "behind a body", ahead.remove(1), want.clone()));
                told.push(("body", "ahead of a stage", ahead.remove(0), body.clone()));
                let mut behind = fire(&[(sets.1, stage, Names::All), bare(sets.0)]);
                told.push(("body", "behind a stage", behind.remove(1), body.clone()));
                told.push((stage, "ahead of a body", behind.remove(0), want.clone()));
            }
        }
        told
    });
}

/// A reading, how it was fired, what it answered and what it should.
type Told = (&'static str, &'static str, Vec<f32>, Vec<f32>);

/// Fires lanes over rows whose tokens are those from the first on.
type Over<'a> = dyn FnMut((u32, &[u32]), &[Named]) -> Vec<Vec<f32>> + 'a;

/// Runs `fires` every way the engine runs fires, and says what stood apart.
fn told_apart<R: Rig>(windows: &[(&str, &str)], fires: impl Fn(&mut Over<'_>) -> Vec<Told>) {
    let mut wrong = Vec::new();
    for (far, way) in windows
        .iter()
        .flat_map(|&far| (0..R::WAYS).map(move |way| (far, way)))
    {
        let trace = trace(R::PLATFORM, far);
        let of = (trace.clone(), vec![VOCAB as u32]);
        let mut opened = load::<R>(of, (Brings::Tokens, Keeps::Kv), Default::default(), way)
            .unwrap_or_else(|why| panic!("way {way}, {far:?}: {why}"));
        let list = (opened.facts.shapes.iter())
            .find(|shape| matches!(shape.kind, SlotKind::List { window: None, .. }))
            .map(|shape| shape.id);
        if opened.windowed.is_none() {
            wrong.push(format!("way {way}, {far:?}: its windows lie in no ring"));
            continue;
        }
        let mut fire = |rows: (u32, &[u32]), lanes: &[Named]| {
            answers(&mut opened, list, rows, lanes).unwrap_or_else(|why| {
                wrong.push(format!("way {way}, {far:?}, {lanes:?}: {why}"));
                vec![Vec::new(); lanes.len()]
            })
        };
        let told = fires(&mut fire);
        for (reading, how, got, want) in &told {
            if apart(got, want) {
                wrong.push(format!(
                    "way {way}, {far:?}: the rows of `{reading}`, {how}, stand apart"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
