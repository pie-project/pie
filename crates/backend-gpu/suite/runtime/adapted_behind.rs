//! A lane with an adapter behind another class's rows, its first row at the
//! fire's second, its third and its seventeenth: it answers what it answers
//! alone, and the plain lane ahead of it too.

use backend_gpu::weights::AdapterPlane;
use poem::Request;

use crate::backend::{DeviceBoot, Lane, Seated, Shell};
use crate::model_logits::{CONTEXT, PAGE, corrected, load_on, seeded_bf16};

/// One fire of `(tokens, adapter)` a lane, each in a slot of its own from
/// `first` on: each lane's last row.
fn fire(
    shell: &mut Shell,
    trace: &poem::Trace,
    first: u32,
    lanes: &[(&[u32], Option<u32>)],
) -> Vec<Vec<f32>> {
    let seated: Vec<Seated<'_>> = (first..)
        .zip(lanes)
        .map(|(slot, &(tokens, adapter))| {
            let request = Request::new(tokens.len() as u32, false).adapted(adapter.is_some());
            Seated {
                held: Some(0),
                adapter,
                ..Seated::of(Lane {
                    slot,
                    word: trace.facts.word(&request),
                    tokens,
                })
            }
        })
        .collect();
    for lane in &seated {
        shell.open(lane.lane.slot).expect("a slot opens");
    }
    shell.fire_seated(&seated).expect("the fire lands")
}

/// The farthest `a` lies from `b`, of `b`'s span.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    let far = |x: &[f32], of: fn(f32, f32) -> f32| x.iter().copied().fold(x[0], of);
    let worst = (a.iter().zip(b)).fold(0.0f32, |worst, (a, b)| {
        let d = (a - b).abs();
        if d.is_nan() {
            f32::INFINITY
        } else {
            worst.max(d)
        }
    });
    worst / (far(b, f32::max) - far(b, f32::min))
}

#[test]
fn an_adapted_lane_behind_another_classs_rows_answers_as_alone() {
    // (its rates say nothing here)
    let device = DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    };
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let fixture = corrected();
    let residency = engine::load::Residency {
        adapters: engine::Adapters {
            brought: true,
            ..engine::Adapters::default()
        },
        ..engine::load::Residency::default()
    };
    let mut shell = load_on(
        &fixture,
        PAGE,
        CONTEXT,
        &device,
        residency,
        engine::runahead::Runahead::F1,
    )
    .expect("a device is bound");
    let banks: Vec<(String, u64)> = (shell.banks().iter())
        .map(|(name, _, slot)| (name.to_string(), *slot))
        .collect();
    assert!(!banks.is_empty(), "the program declares adapter banks");
    // Two adapters, so a row that reads another's says so.
    for id in [0, 1] {
        let planes: Vec<Vec<u8>> = (banks.iter())
            .map(|(name, slot)| {
                let values = seeded_bf16(&format!("{id}.{name}"), (slot / 2) as usize);
                (values.iter())
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect()
            })
            .collect();
        let planes: Vec<AdapterPlane<'_>> = (banks.iter().zip(&planes))
            .map(|((bank, _), bytes)| AdapterPlane { bank, bytes })
            .collect();
        shell
            .register_adapter(id, &planes)
            .expect("the planes fit their banks");
    }

    let trace = &fixture.trace;
    let said: Vec<u32> = (0..23).map(|at| (at * 37 + 11) % 256).collect();
    let other: Vec<u32> = (0..23).map(|at| (at * 53 + 5) % 256).collect();
    let adapted = &said[..7];
    let bare = fire(&mut shell, trace, 0, &[(adapted, None)]).swap_remove(0);
    let alone = [0, 1].map(|id| fire(&mut shell, trace, 0, &[(adapted, Some(id))]).swap_remove(0));
    for (what, other) in [("no adapter", &bare), ("the other adapter", &alone[1])] {
        let moved = apart(&alone[0], other);
        assert!(
            moved > 5e-2,
            "the adapter answers as {what} does: {moved} of the span"
        );
    }
    for ahead in [1usize, 2, 16] {
        let plain = fire(&mut shell, trace, 0, &[(&other[..ahead], None)]).swap_remove(0);
        let both = fire(
            &mut shell,
            trace,
            0,
            &[
                (&other[..ahead], None),
                (adapted, Some(0)),
                (adapted, Some(1)),
            ],
        );
        let want = [&plain, &alone[0], &alone[1]];
        for (lane, (got, want)) in both.iter().zip(want).enumerate() {
            let off = apart(got, want);
            assert!(
                off <= 1e-2,
                "lane {lane} behind {ahead} row(s) of another class answers {off} of its span \
                 off what it answers alone"
            );
        }
    }
}
