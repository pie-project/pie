#![cfg(feature = "device")]
//! `gather.segment_pool`'s row for a lane is that lane's rows' pool whatever
//! order the fire's groups are seated in: a packing lays its lanes group by
//! group, so where a class seats two groups' lanes in turn (or two classes
//! seat the groups in different orders) a packed segment's place is not its
//! lane's seat, and the other lane may be another request's. Each fire answers what the same lanes, the same rows at the
//! same seats, answer with their groups in seat order, bit for bit.

use backend_cuda::{Lane, Seated};
use poem::{
    Dtype, ForwardHybrid, Input, Platform, Pooling, Request, StateRows, Value, fact, ops,
    trace_hybrid,
};
use poem_ir::InputAxis;

use crate::common::miniature;
use crate::common_dit::{LaneHandles, Rig, WIDTH, Weights, attach, lane};

/// A text row adds its lane's mean; an image row doubles, or trebles where
/// its lane is `given` its positions.
struct Pooled;

impl ForwardHybrid for Pooled {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["text", "image"]);
        inputs
            .recorder()
            .declare_switch("positions", &["computed", "given"]);
        let given = fact::switch_is("positions", "given");
        let text = fact::switch_is("stream", "text");
        let txt = inputs.on(text.clone());
        let x = inputs.input("latents", Dtype::Bf16, InputAxis::Row, WIDTH, None);
        let x_txt = x.on(text.clone());
        let pooled = ops::gather::segment_pool(
            &ops::gather::pack_rows(&x_txt, &txt.row_permutation()),
            &txt.lane_indptr(),
            Pooling::Mean,
        );
        let lanes = inputs.request_of_token().on(text.clone());
        let added = ops::elemwise::add(
            &ops::elemwise::cast(&x_txt, Dtype::F32),
            &ops::gather::gather_rows(&pooled, &lanes),
        );
        let x_img = x.on(!text);
        let out = Value::merge(vec![
            ops::elemwise::cast(&added, Dtype::Bf16),
            {
                let x = x_img.on(!given.clone());
                ops::elemwise::add(&x, &x)
            },
            {
                let x = x_img.on(given);
                ops::elemwise::add(&ops::elemwise::add(&x, &x), &x)
            },
        ]);
        poem::output("velocity", &out, None);
    }
}

/// `lane` of `[stream, positions]`.
fn lane_in(
    rig: &Rig,
    slot: u32,
    handles: &LaneHandles,
    [stream, positions]: [&str; 2],
    group: u32,
) -> engine::fire::Lane {
    let mut seated = lane(rig, slot, handles, stream, group);
    seated.word = rig.facts.word(
        &Request::new(handles.rows, false)
            .switched("stream", stream)
            .switched("positions", positions),
    );
    seated
}

fn differs(got: &[f32], want: &[f32]) -> bool {
    assert_eq!(got.len(), want.len(), "one answer each");
    got.iter()
        .zip(want)
        .any(|(a, b)| a.to_bits() != b.to_bits())
}

#[test]
fn a_lane_s_pool_is_its_own_whatever_order_its_groups_are_seated_in() {
    if !crate::common::require_device() {
        return;
    }
    let plan = trace_hybrid("pooled", &Pooled, Platform::Cuda);
    let weights = Weights::random(&plan, 7);
    let mut rig = Rig::load_plan(plan, &weights, 32, vec![32]);
    // Four text lanes and two image lanes, their rows and values their own.
    let made: Vec<_> = [3u32, 5, 2, 7, 4, 1]
        .into_iter()
        .enumerate()
        .map(|(i, rows)| {
            let values: Vec<f32> = (0..(rows * WIDTH) as usize)
                .map(|v| (1 << i) as f32 + (v % 13) as f32 / 8.0)
                .collect();
            (rig.lane(rows), values)
        })
        .collect();
    // `seats`: each lane's index in `made`, its group and whether it is given
    // its positions, as submitted; and whether the fire replayed a body.
    let mut answers = |seats: &[(usize, u32, bool)]| -> (Vec<Vec<f32>>, bool) {
        for &(at, ..) in seats {
            rig.publish(made[at].0.instance, 0, &made[at].1);
        }
        let lanes = (seats.iter().enumerate())
            .map(|(slot, &(at, group, given))| {
                let stream = if at < 4 { "text" } else { "image" };
                let positions = if given { "given" } else { "computed" };
                lane_in(&rig, slot as u32, &made[at].0, [stream, positions], group)
            })
            .collect();
        let attached = (seats.iter().enumerate())
            .map(|(i, &(at, ..))| attach(i as u32, &made[at].0))
            .collect();
        let hits = |rig: &Rig| rig.engine.shell().expect("loaded").body_stats().tally.hits;
        let before = hits(&rig);
        rig.fire(lanes, attached);
        let replayed = hits(&rig) > before;
        let got = (seats.iter())
            .map(|&(at, ..)| rig.take(made[at].0.instance, 3))
            .collect();
        (got, replayed)
    };
    let alone = [false, true].map(|given| -> Vec<Vec<f32>> {
        (0..6)
            .map(|at| answers(&[(at, 0, given)]).0.remove(0))
            .collect()
    });
    let mut wrong = Vec::new();
    let mut check = |what: String, seats: &[(usize, u32, bool)]| -> bool {
        let (got, replayed) = answers(seats);
        for (&(at, _, given), got) in seats.iter().zip(got) {
            if differs(&got, &alone[usize::from(given)][at]) {
                wrong.push(format!("{what}: lane {at}"));
            }
        }
        replayed
    };
    // One pass's groups, or passes' of a group each: the scheduler gives
    // each pass ids of its own, so a fire holds the two alike.
    for (what, seats) in [
        ("a group a lane", &[(0, 0), (1, 1), (2, 2), (3, 3)][..]),
        ("groups in seat order", &[(0, 0), (1, 0), (2, 1), (3, 1)]),
        ("groups in turn", &[(0, 0), (1, 1), (2, 0), (3, 1)]),
        (
            "groups in turn, reseated together",
            &[(0, 0), (2, 0), (1, 1), (3, 1)],
        ),
        (
            "the streams' groups in one order",
            &[(0, 0), (1, 1), (4, 0), (5, 1)],
        ),
        (
            "the streams' groups in two orders",
            &[(0, 0), (1, 1), (5, 1), (4, 0)],
        ),
        (
            "a pass of text, then one of both streams",
            &[(0, 0), (1, 1), (4, 1)],
        ),
        (
            "a pass of both streams, then one of text",
            &[(0, 0), (4, 0), (1, 1)],
        ),
    ] {
        let seats: Vec<_> = seats
            .iter()
            .map(|&(at, group)| (at, group, false))
            .collect();
        check(what.to_string(), &seats);
    }
    // Two passes of both streams, in classes of their own by another fact.
    for given in 0..16u32 {
        let given = |lane: u32| given >> lane & 1 == 1;
        check(
            format!("passes given {:?}", [0, 1, 2, 3].map(given)),
            &[
                (0, 0, given(0)),
                (4, 0, given(1)),
                (1, 1, given(2)),
                (5, 1, given(3)),
            ],
        );
    }
    // One composition, so one captured body, its groups each fire's own.
    let mut replays = 0;
    for groups in [
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [0, 1, 0, 1],
    ] {
        let seats = [0, 1, 2, 3].map(|at| (at, groups[at], false));
        replays += u32::from(check(format!("groups {groups:?} on one body"), &seats));
    }
    assert!(replays >= 2, "{replays} fires replayed a captured body");
    assert!(wrong.is_empty(), "not what each answers alone: {wrong:?}");
}

/// ESM-2 scales a lane's rows by the share of them its masks leave.
#[test]
fn an_esm2_lane_s_masked_share_is_its_own_where_groups_are_seated_in_turn() {
    if !crate::common::require_device() {
        return;
    }
    let trace = miniature::traced(
        "esm2.poem",
        "esm2(layers=2,size=t12_35m).poem",
        &[],
        poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16),
    );
    let (mut shell, _scratch) = miniature::load(&trace, "esm2-groups", 4);
    const MASK: u32 = 32;
    let texts: [Vec<u32>; 4] = [
        vec![0, 5, MASK, MASK, 9, 2],
        vec![0, 7, 8, 9, 10, 11, 12, 13, 2],
        vec![0, MASK, 6, 2],
        vec![0, 20, MASK, 19, 18, 17, MASK, 16, 15, 14, 2],
    ];
    // `seats`: each text's index and its group, as submitted.
    let mut answers = |seats: &[(usize, Option<u32>)]| -> Vec<Vec<f32>> {
        let lanes: Vec<Seated<'_>> = (seats.iter().enumerate())
            .map(|(slot, &(at, group))| Seated {
                group,
                kv_less: true,
                ..Seated::of(Lane {
                    slot: slot as u32,
                    word: trace
                        .facts
                        .word(&Request::new(texts[at].len() as u32, false)),
                    tokens: &texts[at],
                })
            })
            .collect();
        shell.fire_media(&lanes, &[], &[]).expect("the texts fire")
    };
    let own = answers(&[(0, None), (1, None), (2, None), (3, None)]);
    let together = answers(&[(0, Some(0)), (1, Some(0)), (2, Some(1)), (3, Some(1))]);
    let turned = answers(&[(0, Some(0)), (1, Some(1)), (2, Some(0)), (3, Some(1))]);
    miniature::finite(&own);
    let moved = |got: &[Vec<f32>]| -> Vec<usize> {
        (0..4).filter(|&at| differs(&got[at], &own[at])).collect()
    };
    let (together, turned) = (moved(&together), moved(&turned));
    assert!(
        together.is_empty() && turned.is_empty(),
        "lanes answering otherwise than ungrouped at the same seats: {together:?} with groups in \
         seat order, {turned:?} with groups in turn"
    );
}
