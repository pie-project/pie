//! On a device whose platform states a bound on one submission, no load runs
//! a submission past it: a load with no stored or committed measurement of
//! the model (a fresh profile directory) times what it lacks (the dense
//! curves at the model's planes, the settle; the roofline where no layer
//! states it) and every frame it waits on, measuring or serving, stays under
//! the bound by the device's timestamps (where the backend reads them). One
//! with no room to measure serves by the estimates, a prompt in whole fires.

use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use engine::{Allowance, Engine};

use super::outputs::contract_for;
use crate::backend;
use crate::model_logits::{DENSE, Fixture, fixture, serve_seats};

const MODEL: &str = DENSE;
const TOKENS: u32 = 256;

/// A profile directory no load has written, named for `tag`.
fn unwritten(tag: &str) -> std::path::PathBuf {
    let profiles = std::env::temp_dir().join(format!(
        "pie-{}-{tag}-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&profiles);
    profiles
}

/// `fixture` loaded on `boot` for four lanes, within `device`.
fn loaded(boot: backend::DeviceBoot, fixture: &Fixture, device: Allowance) -> backend::Engine {
    let mut engine = backend::Engine::new(boot, contract_for);
    engine
        .load(LoadRequest {
            trace: fixture.trace.clone(),
            checkpoint: Checkpoint::Path(fixture.container.clone()),
            budgets: Budgets {
                max_lanes: 4,
                max_tokens: TOKENS,
                buckets: vec![TOKENS],
                page_size: 16,
                max_context: 2 * TOKENS,
                context_from: Default::default(),
                slots: 4,
                max_patches: None,
                max_images: None,
                max_voxels: None,
                max_clips: None,
            },
            residency: Residency {
                device,
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .expect("the model loads");
    engine
}

/// The most rows a fire takes is no decode fire's where no rate weighs it:
/// a prompt is not read a few tokens at a time.
#[test]
fn a_load_with_no_room_to_measure_answers_a_prompt_in_whole_fires() {
    let boot = backend::DeviceBoot {
        profiles: Some(unwritten("unmeasured")),
        ..crate::gpu::bare_boot()
    };
    if crate::gpu::bound(&boot).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let _held = crate::gpu::share();
    let fixture = fixture(MODEL, None);
    let room = Allowance {
        budget: Some(1 << 30),
    };
    assert!(room.budget < Some(engine::rates::step_bytes()));
    let mut engine = loaded(boot, &fixture, room);
    let shell = engine.loaded_mut().expect("loaded");
    let rates = backend_gpu::backend::Tactics::profile(shell.tuning()).rates();
    if rates.complete(&backend_gpu::rates::KEYS) {
        eprintln!("not asked: a committed profile states this device's rates");
        return;
    }
    assert_eq!(shell.budget().max_tokens, TOKENS);
    serve_seats(shell, &fixture.trace, 1);
}

#[test]
fn a_load_with_no_measurement_under_a_stated_bound_runs_no_frame_past_it() {
    // Alone on the device: its fresh profile directory times the rates
    // against the bound, and another test's fires beside them would count
    // as its own (as settle_bound's).
    crate::gpu::sole();
    // Tight enough to bite (the warm-up cube's fires run 52 ms on an RTX PRO
    // 4500), save on wgpu, where the bandwidth's copy of 256 MiB, one fire
    // nothing cuts, is estimated at 34.2 ms there: 105 ms.
    let bound = std::time::Duration::from_millis(if backend::NAME == "wgpu" { 105 } else { 25 });
    let profiles = unwritten("bounded-measuring");
    let boot = backend::DeviceBoot {
        submit_bound: Some(bound),
        profiles: Some(profiles.clone()),
        ..crate::gpu::bare_boot()
    };
    if crate::gpu::bound(&boot).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let fixture = fixture(MODEL, None);
    backend::watch_frames(true);
    let mut engine = loaded(boot, &fixture, crate::gpu::share());
    super::outputs::measure_behind(&mut engine);
    let longest = backend::longest_frame_ns();
    backend::watch_frames(false);
    let shell = engine.loaded_mut().expect("loaded");
    assert!(
        shell.submit_bound().is_some(),
        "every serving step is held to the bound"
    );
    // (a device whose clock swings, or a host kept from it, may leave a rate
    // past the bound however small it is cut: the load serves by estimates)
    let measured = shell.settled().iter().any(|range| range.checked);
    let stored = std::fs::read_dir(&profiles).is_ok();
    let _ = std::fs::remove_dir_all(&profiles);
    assert!(stored || !measured, "what it measured is stored");
    if let Some(longest) = longest {
        assert!(longest > 0, "the device timed no frame");
        assert!(
            longest <= bound.as_nanos() as u64,
            "a frame ran {:.2} ms on the device, past the {:.0} ms bound",
            longest as f64 / 1e6,
            bound.as_secs_f64() * 1e3
        );
        eprintln!(
            "the longest frame the load waited on: {:.2} ms against a {:.0} ms bound; its settle \
             measured: {measured}",
            longest as f64 / 1e6,
            bound.as_secs_f64() * 1e3
        );
    }
}
