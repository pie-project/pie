//! The device's rates on Vulkan ([`backend_gpu::rates::measure`]), every
//! frame timed by the device's two timestamps around it: what
//! `pie-tune vulkan --rates` states in the device's profile.

use backend_gpu::backend::Tactics as _;
use backend_gpu::error::Result;

use crate::device::{Api, Context, Frame};

/// The `[provenance]` entry a measurement of `device`'s rates writes beside
/// them (`engine::rates::provenance`): how Vulkan measured them.
#[must_use]
pub fn provenance(device: &str) -> (&'static str, String) {
    engine::rates::provenance(
        "vulkan",
        &format!(
            "{device}; the matmul through the profile's path, the device's timestamps around \
             each frame; operands: engine::rates' pattern; at {}",
            engine::rates::build_commit()
        ),
    )
}

/// How a rates frame is timed: by the device's two timestamps around it (a
/// spanned frame, none between its dispatches), and by the host's clock
/// around submit and wait. The host's swings a frame more than the kernels
/// weighed by it lie apart, and by as much as the host is kept from it.
fn timer(frame: Frame) -> Result<(Option<u64>, u64)> {
    let started = std::time::Instant::now();
    let span = frame.commit_spanned()?;
    Ok((
        span.filter(|&ns| ns > 0),
        started.elapsed().as_nanos() as u64,
    ))
}

/// The bound the platform states on one GPU submission
/// ([`backend_gpu::rates::stated_submit_bound`]).
pub use backend_gpu::rates::stated_submit_bound;

/// `tuning` with every roofline constant stated
/// (`engine::rates::rates_at_load`, every engine's rule): as its layers
/// state them where they state them all; else `device`'s own, measured
/// before the load is ready, each timed frame under `max_submit` where the
/// device states one, saved to the user's profile under `profiles`.
pub fn at_load(
    device: &Context,
    tuning: crate::tuning::Tuning,
    profiles: Option<&std::path::Path>,
    max_submit: Option<std::time::Duration>,
    measuring: engine::rates::Measuring,
) -> Result<crate::tuning::Tuning> {
    // What the profile states stands; a load times only what it lacks.
    let measured = device.chip();
    let save = profiles.map(|profiles| engine::rates::SaveTo {
        path: crate::chip::SHELF.user_path(profiles, &measured.name),
        provenance: provenance(&measured.name),
        registry: crate::chip::registry(),
    });
    let (chip, resident) = backend_gpu::rates::resolve_at_load(
        tuning.profile().clone(),
        save,
        device.left(),
        max_submit,
        measuring,
        || {
            use backend_gpu::backend::Tactics as _;
            let tier = <Api as backend_gpu::serve::Serve>::tier(device);
            let reference = tuning.gemm(tier, backend_gpu::submit::PROBE.0);
            backend_gpu::rates::quiet::<Api>(device, reference)
        },
        |max_submit, stated| measure(device, &tuning, max_submit, stated),
        || resident_for_skip(device, &tuning, max_submit),
    )?;
    device.hold_resident(resident);
    Ok(crate::tuning::Tuning::new(chip, device.limits()))
}

/// `[rates] resident_workgroups` timed where a load skips measuring and no
/// layer states it (`backend_gpu::rates::resident_for_skip`): the
/// workgroups, and the ms it took.
fn resident_for_skip(
    device: &Context,
    tuning: &crate::tuning::Tuning,
    max_submit: Option<std::time::Duration>,
) -> Result<(f64, u128)> {
    let tier = <Api as backend_gpu::serve::Serve>::tier(device);
    let (resident, _, ms) =
        backend_gpu::rates::resident_for_skip::<Api, _>(device, tuning, tier, &timer, max_submit)?;
    Ok((resident, ms))
}

/// The rates of `device` that `stated` lacks (every one where it states
/// none), under the tactics `tuning` picks.
pub fn measure(
    device: &Context,
    tuning: &crate::tuning::Tuning,
    max_submit: Option<std::time::Duration>,
    stated: &profile::rates::Rates,
) -> Result<engine::rates::Measured> {
    let tier = <Api as backend_gpu::serve::Serve>::tier(device);
    tracing::debug!(
        bound_ms = ?max_submit.map(|b| b.as_secs_f64() * 1e3),
        stated = ?stated_submit_bound().map(|b| b.as_secs_f64() * 1e3),
        "rates: measuring, each submission within the bound"
    );
    backend_gpu::rates::measure::<Api, _>(device, tuning, tier, &timer, max_submit, stated)
        .map(|measured| on(device, measured))
}

/// `measured` stated as measured on `device` (`backend_gpu::stored`).
fn on(device: &Context, mut measured: engine::rates::Measured) -> engine::rates::Measured {
    measured.rates.measured_on = Some(device.measured_on());
    measured
}

/// `rates` saved into the user's profile under `profiles` for this device
/// (`engine::rates::save_rates`), where a load names a profile directory.
pub fn save_rates(
    device: &Context,
    profiles: Option<&std::path::Path>,
    rates: &profile::rates::Rates,
) -> Result<()> {
    let Some(profiles) = profiles else {
        return Ok(());
    };
    let measured = device.chip();
    let save = engine::rates::SaveTo {
        path: crate::chip::SHELF.user_path(profiles, &measured.name),
        provenance: provenance(&measured.name),
        registry: crate::chip::registry(),
    };
    let rates = profile::rates::Rates {
        measured_on: Some(device.measured_on()),
        ..rates.clone()
    };
    engine::rates::save_rates(&save, &rates)
        .map(drop)
        .map_err(|why| backend_gpu::Fault::Device {
            call: "rates at load",
            why,
        })
}

/// `tuning` with each dense kernel's curve at each of the model's `shapes`
/// to `top_rows` (`backend_gpu::rates::shapes_at_load`), saved to the user's
/// profile under `profiles`, each timed frame under `max_submit` where the
/// device states one.
#[allow(clippy::too_many_arguments)]
pub fn shapes_at_load(
    device: &Context,
    tuning: crate::tuning::Tuning,
    profiles: Option<&std::path::Path>,
    max_submit: Option<std::time::Duration>,
    shapes: &[(u32, u32)],
    model_bytes: u64,
    top_rows: u32,
    measuring: engine::rates::Measuring,
) -> Result<crate::tuning::Tuning> {
    let tier = <Api as backend_gpu::serve::Serve>::tier(device);
    let measured = device.chip();
    let save = profiles.map(|profiles| engine::rates::SaveTo {
        path: crate::chip::SHELF.user_path(profiles, &measured.name),
        provenance: provenance(&measured.name),
        registry: crate::chip::registry(),
    });
    let chip = backend_gpu::rates::shapes_at_load::<Api, _>(
        device,
        &tuning,
        tier,
        &timer,
        max_submit,
        tuning.profile().clone(),
        save,
        &device.measured_on(),
        shapes,
        Some(model_bytes),
        top_rows,
        measuring,
    );
    Ok(crate::tuning::Tuning::new(chip?, device.limits()))
}

/// [`measure`], saying how the warm-up ended.
pub fn measure_saying(
    device: &Context,
    tuning: &crate::tuning::Tuning,
    say: &mut dyn FnMut(&str),
) -> Result<engine::rates::Measured> {
    let tier = <Api as backend_gpu::serve::Serve>::tier(device);
    tracing::debug!(
        bound_ms = ?stated_submit_bound().map(|b| b.as_secs_f64() * 1e3),
        "rates: measuring (pie-tune), each submission within the bound"
    );
    backend_gpu::rates::measure_saying::<Api, _>(
        device,
        tuning,
        tier,
        &timer,
        stated_submit_bound(),
        &profile::rates::Rates::default(),
        say,
    )
    .map(|measured| on(device, measured))
}

/// The bf16 matmul rate of `device` at `(m, n, k)`, under the tactic
/// `tuning` picks ([`backend_gpu::rates::gemm_rate`]).
pub fn gemm_rate(
    device: &Context,
    tuning: &crate::tuning::Tuning,
    mnk: (u32, u32, u32),
) -> Result<f64> {
    let tier = <Api as backend_gpu::serve::Serve>::tier(device);
    backend_gpu::rates::gemm_rate::<Api>(device, tuning.gemm(tier, mnk.0), &timer, mnk)
}

/// The attention rate of `device` at `shape`, through the kernel a served
/// fire takes there ([`backend_gpu::rates::attention_rate`]).
pub fn attention_rate(
    device: &Context,
    tuning: &crate::tuning::Tuning,
    shape: engine::rates::AttnShape,
    launch: f64,
) -> Result<f64> {
    let tier = <Api as backend_gpu::serve::Serve>::tier(device);
    backend_gpu::rates::attention_rate::<Api, _>(device, tuning, tier, &timer, shape, launch)
}
