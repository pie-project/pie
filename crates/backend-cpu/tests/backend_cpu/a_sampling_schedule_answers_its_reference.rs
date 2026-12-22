//! The sampling schedules a diffusion model computes as a lane
//! (`models/lib/audio_schedules.poem`) answer their references' formulas: F5-TTS's
//! EPSS and sway times, VoxCPM's falling swayed times, S3Gen's cosine times
//! and the exponential sigmas (and their `atan` timesteps) of diffusers'
//! `CosineDPMSolverMultistepScheduler`; 0 past the schedule.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;
use std::f64::consts::PI;

/// The width of each schedule's row: Stable Audio's 256 (its releases
/// sample 100 to 200 steps), the others' 64.
fn width(name: &str) -> usize {
    if name == "exponential" { 256 } else { 64 }
}

const PROGRAM: &str = r#"
load("./lib/audio_schedules.poem", "cosine_times", "epss_sway_times", "exponential_sigmas", "falling_sway_times")

def model(which = "epss"):
    def forward(s, inputs):
        if which == "epss":
            epss_sway_times(inputs, 64)
        elif which == "falling":
            falling_sway_times(inputs, 64)
        elif which == "falling_bf16":
            falling_sway_times(inputs, 64, dtype.bf16)
        elif which == "cosine":
            cosine_times(inputs, 64)
        else:
            exponential_sigmas(inputs, 256, 0.3, 500.0)

    return program(struct(), forward)
"#;

fn source() -> Source {
    Source::files([
        ("schedules.poem", PROGRAM),
        (
            "lib/audio_schedules.poem",
            include_str!("../../../../models/lib/audio_schedules.poem"),
        ),
    ])
    .unwrap()
}

/// Each output of `name`'s lane, one row bound to `inputs`.
fn fire(source: &Source, name: &str, inputs: Vec<(&'static str, f32)>) -> Vec<(String, Vec<f32>)> {
    let args =
        poem::Args::parse([format!("which={name}").as_str()]).unwrap_or_else(|e| panic!("{e:#}"));
    let trace = Program::open_with_args(source, "schedules.poem", &args)
        .and_then(|p| p.trace(name, Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{name}: {e:#}"));
    let mut fwd = Forward::new(trace.clone(), None, &|_: &str, _: usize| Vec::new())
        .expect("the host forward builds");
    let outs = fwd
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: trace.facts.word(&poem_ir::Request::new(1, false)),
                rows: 1,
                clip: None,
            }],
            inputs: inputs.into_iter().map(|(k, v)| (k, vec![v])).collect(),
            tokens: vec![],
        })
        .expect("the lane runs");
    outs.iter()
        .map(|o| {
            let Values::F32(v) = &o.values else {
                panic!("{name}: float {}", o.name);
            };
            let width = width(name);
            assert_eq!(v.len(), width, "{name}: {} is one row of {width}", o.name);
            (o.name.clone(), v.clone())
        })
        .collect()
}

fn row<'a>(outs: &'a [(String, Vec<f32>)], name: &str) -> &'a [f32] {
    &outs.iter().find(|(n, _)| n == name).expect(name).1
}

/// `want` in its columns, 0 past them, each within `tol` of its size.
fn agrees(what: &str, got: &[f32], want: &[f64], tol: f64) {
    for (i, &g) in got.iter().enumerate() {
        let w = want.get(i).copied().unwrap_or(0.0);
        assert!(
            (f64::from(g) - w).abs() <= tol * w.abs().max(1.0),
            "{what}: column {i}: {g} against {w}"
        );
    }
}

fn sway(t: f64, coef: f64) -> f64 {
    t + coef * ((PI / 2.0 * t).cos() - 1.0 + t)
}

const EPSS: [(usize, &[u32]); 6] = [
    (5, &[0, 2, 4, 8, 16, 32]),
    (6, &[0, 2, 4, 6, 8, 16, 32]),
    (7, &[0, 2, 4, 6, 8, 16, 24, 32]),
    (10, &[0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32]),
    (12, &[0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32]),
    (
        16,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
    ),
];

#[test]
fn f5_tts_s_times_are_its_epss_and_sway() {
    let pkg = source();
    for (n, coef) in [
        (32usize, -1.0f64),
        (16, -1.0),
        (7, 0.0),
        (9, -1.0),
        (63, 0.5),
    ] {
        let outs = fire(
            &pkg,
            "epss",
            vec![("steps", n as f32), ("sway", coef as f32)],
        );
        let base: Vec<f64> = match EPSS.iter().find(|(k, _)| *k == n) {
            Some((_, marks)) => marks.iter().map(|&m| f64::from(m) / 32.0).collect(),
            None => (0..=n).map(|i| i as f64 / n as f64).collect(),
        };
        let want: Vec<f64> = base.iter().map(|&t| sway(t, coef)).collect();
        agrees(&format!("epss {n} steps"), row(&outs, "t"), &want, 2e-6);
    }
}

#[test]
fn voxcpm2_s_times_are_its_release_s_bf16_row() {
    // torch, bf16 throughout as `unified_cfm.py` lays them out at
    // `mu.dtype`: `t = linspace(1, 0, 11)`, then `t + 1.0 * (cos(pi / 2 *
    // t) - 1 + t)`. The f32 formula rounded once differs (0.957 at 1).
    let want = [
        1.0,
        0.953125,
        0.910_156_25,
        0.851_562_5,
        0.789_062_5,
        0.707_031_25,
        0.609375,
        0.492_187_5,
        0.349_609_38,
        0.188_476_56,
        0.0,
    ];
    let outs = fire(
        &source(),
        "falling_bf16",
        vec![("steps", 10.0), ("sway", 1.0)],
    );
    let got = row(&outs, "t");
    for (i, w) in want.iter().enumerate() {
        assert_eq!(got[i], *w, "column {i}: {got:?}");
    }
    assert!(got[11..].iter().all(|&t| t == 0.0));
}

#[test]
fn stable_audio_s_sigmas_are_exponential_and_its_timesteps_their_atan() {
    let pkg = source();
    let (lo, hi) = (0.3f64.ln(), 500f64.ln());
    for n in [200usize, 100, 8, 1] {
        let outs = fire(&pkg, "exponential", vec![("steps", n as f32)]);
        let sigmas: Vec<f64> = (0..n)
            .map(|i| {
                let ramp = if n == 1 {
                    1.0
                } else {
                    i as f64 / (n - 1) as f64
                };
                (hi - ramp * (hi - lo)).exp()
            })
            .collect();
        agrees(
            &format!("sigmas {n} steps"),
            row(&outs, "sigmas"),
            &sigmas,
            1e-5,
        );
        assert_eq!(row(&outs, "sigmas")[n], 0.0, "the final sigma is zero");
        let timesteps: Vec<f64> = sigmas.iter().map(|s| s.atan() * 2.0 / PI).collect();
        agrees(
            &format!("timesteps {n} steps"),
            row(&outs, "timesteps"),
            &timesteps,
            2e-6,
        );
    }
}
