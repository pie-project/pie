//! The rates steps under a bound on one submission, as a phone states one:
//! simulated here on whatever device the suite opens. No frame they submit
//! passes the bound on the device (its timestamps: a frame queued behind
//! others waits for them on the host, not on the device); each dense
//! kernel's curve at a model's planes stops before a fire that would, and
//! where and why each stopped is kept with it, so a load does not time it
//! again.

use backend_vulkan::device::{Api, Context, Frame};
use profile::rates::Rates;

/// The rows the kernels are timed to.
const TOP: u32 = 4096;

/// A bound tighter than one 512^3 matmul (a few microseconds on a desktop
/// GPU): no warm-up cube fits it, nor most points. The shapes' step still
/// lands: the clock unwarmed, each point admitted by its own estimate, each
/// curve that cannot go on stopped by the bound with the reason kept, and
/// the dense kernel still chosen (the profile's path's where nothing was
/// timed). A sizing never fails the load.
#[test]
fn a_bound_no_cube_fits_stops_the_curves_not_the_load() {
    // (it reads the device's clock)
    crate::gpu::sole();
    let Ok(device) = Context::bind(&crate::gpu::device_boot(), engine::Allowance::WHOLE) else {
        eprintln!("not asked: no device");
        return;
    };
    let tight = std::time::Duration::from_micros(10);
    let (chip, _) = backend_vulkan::chip::resolve(&device.chip(), None);
    let tuning = backend_vulkan::tuning::Tuning::new(chip, device.limits());
    let tier = <Api as backend_gpu::serve::Serve>::tier(&device);
    let timer = |frame: Frame| Ok((None, (frame.commit_timed()? * 1e9) as u64));
    let stated = Rates {
        launch_ns: Some(4000),
        hbm_gbps: Some(600.0),
        ..Rates::default()
    };
    let shapes = [(3072, 1024), (1024, 3072)];
    let kernels = backend_gpu::rates::dense_kernels(
        backend_gpu::kernels_slang::Target::Spirv,
        &tuning,
        tier,
        TOP,
    );
    let wanted = backend_gpu::rates::lacking(
        backend_gpu::kernels_slang::Target::Spirv,
        &kernels,
        &stated,
        &shapes,
        TOP,
    );
    let (curves, _) = backend_gpu::rates::measure_shapes::<Api, _>(
        &device,
        &tuning,
        tier,
        &timer,
        Some(tight),
        None,
        &stated,
        &wanted,
        None,
        TOP,
        &mut |line| eprintln!("{line}"),
    )
    .expect("a bound no cube fits stops curves, never the step");
    assert_eq!(curves.len(), wanted.len());
    let mut bound = 0;
    for c in &curves {
        let reach = c.curve.last().map_or(0, |&(rows, _)| rows);
        match c.stop {
            Some((at, why)) => {
                assert!(at > reach, "{c:?}");
                bound += usize::from(why == profile::curves::KernelCurve::BOUND);
            }
            None => assert_eq!(reach, TOP, "{c:?}"),
        }
    }
    assert!(
        bound > 0,
        "no curve stopped by a {tight:?} bound: {curves:?}"
    );
    let rates = Rates {
        kernel_curves: Some(curves),
        gemm_tflops_by_rows: Some(vec![(4096, vec![(256, 10.0), (8192, 30.0)])]),
        attn_tflops_by_keys: Some(vec![(512, 5.0), (8192, 10.0)]),
        elementwise_gbps: Some(600.0),
        scan_gelems: Some(100.0),
        ..stated
    };
    let planes: Vec<(u32, u32, u32, f64)> = shapes
        .iter()
        .map(|&(n, k)| (n, k, 28, f64::from(2 * n * k)))
        .collect();
    let rungs = [1, 16, 256, TOP];
    backend_gpu::dense::choose(
        backend_gpu::kernels_slang::Target::Spirv,
        &rungs,
        |rows| backend_gpu::backend::Tactics::gemm(&tuning, tier, rows),
        &rates,
        &planes,
        true,
        Some(TOP),
    )
    .expect("the dense kernel is chosen whatever the curves reached");
}

/// An output head (151936 x 1024) under a bound its whole fire's estimate
/// at a row passes (10 ms: grown from the probe's first, cold fire, the
/// head's 311 MB are estimated far past it), as on the Adreno, where every
/// head curve stopped at 1 row: its fires are timed on slices of its
/// columns the bound admits, their times carried to the whole plane, so
/// the head's curves hold points instead. The admission's worst ratio is
/// pinned (`measure_shapes`'s `worst`), so the slices admitted follow the
/// slicing, not the box's clock.
#[test]
fn a_head_past_the_bound_is_timed_on_slices_of_its_columns() {
    // (it reads the device's clock)
    crate::gpu::sole();
    let Ok(device) = Context::bind(&crate::gpu::device_boot(), engine::Allowance::WHOLE) else {
        eprintln!("not asked: no device");
        return;
    };
    let bound = std::time::Duration::from_millis(10);
    let (chip, _) = backend_vulkan::chip::resolve(&device.chip(), None);
    let tuning = backend_vulkan::tuning::Tuning::new(chip, device.limits());
    let tier = <Api as backend_gpu::serve::Serve>::tier(&device);
    let timer = |frame: Frame| Ok((None, (frame.commit_timed()? * 1e9) as u64));
    let stated = Rates {
        launch_ns: Some(4000),
        hbm_gbps: Some(600.0),
        ..Rates::default()
    };
    let top = 4;
    let shapes = [(151_936, 1024)];
    let kernels = backend_gpu::rates::dense_kernels(
        backend_gpu::kernels_slang::Target::Spirv,
        &tuning,
        tier,
        top,
    );
    let wanted = backend_gpu::rates::lacking(
        backend_gpu::kernels_slang::Target::Spirv,
        &kernels,
        &stated,
        &shapes,
        top,
    );
    let (curves, _) = backend_gpu::rates::measure_shapes::<Api, _>(
        &device,
        &tuning,
        tier,
        &timer,
        Some(bound),
        Some(1.0),
        &stated,
        &wanted,
        None,
        top,
        &mut |line| eprintln!("{line}"),
    )
    .expect("the head's step lands under the bound");
    let timed = curves
        .iter()
        .filter(|c| c.curve.first().is_some_and(|&(rows, _)| rows == 1));
    assert!(
        timed.count() > 0,
        "no head curve timed at one row: {curves:?}"
    );
}
