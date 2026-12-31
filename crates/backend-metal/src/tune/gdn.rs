//! `kernel.gdn.prompt = "measured"` at load: each of the model's
//! gated-delta head shapes has its two prompt scans timed once on the
//! device, the sequential and the chunked, each a [`KernelCurve`] of GPU ns
//! by rows a request ([`KernelCurve::GDN_SEQUENTIAL`],
//! [`KernelCurve::GDN_CHUNKED`]), kept under the profiles and read back by
//! later loads, as `kernel.dense`'s curves are. A curve stored or committed
//! under a matching key is taken as it is; a load times only what neither
//! states, and a process keeps what it timed, so every load of a shape on
//! the device picks the same form at the same rows.

use std::sync::Mutex;

use profile::Profile;
use profile::curves::KernelCurve;

use crate::device::Context;
use crate::kernels_metal::ssm::GDN_CHUNK_ROWS;
use crate::kernels_metal::tuning::{GdnCosts, GdnPrompt, GdnShape};

/// The curves this process timed, by device: what a later load in it
/// reads where no profiles directory kept them.
static TIMED: Mutex<Vec<(String, KernelCurve)>> = Mutex::new(Vec::new());

/// The rows each form is timed at: one chunk's, and the widest fire a
/// served load is asked ([`crate::FIRE`]).
fn rows() -> [u32; 2] {
    [GDN_CHUNK_ROWS, crate::FIRE.1]
}

/// The curve id of `form` at `shape`: `(kind, head width, v_heads,
/// k_heads)`.
fn id(form: GdnPrompt, (k_heads, v_heads, k_dim, _): GdnShape) -> (u32, u32, u32, u32) {
    let kind = match form {
        GdnPrompt::Chunked => KernelCurve::GDN_CHUNKED,
        _ => KernelCurve::GDN_SEQUENTIAL,
    };
    (kind, k_dim, v_heads, k_heads)
}

/// The costs `shape`'s two curves state ([`GdnCosts`]): each form's line
/// through its two points, the sequential's over rows and the chunked's
/// over chunks, in ms.
fn costs(sequential: &KernelCurve, chunked: &KernelCurve) -> Option<GdnCosts> {
    let points = |c: &KernelCurve, per: u32| -> Option<((f64, f64), (f64, f64))> {
        let (&(r0, t0), &(r1, t1)) = (c.curve.first()?, c.curve.last()?);
        (r1 > r0).then(|| {
            (
                (f64::from(r0.div_ceil(per)), t0 / 1e6),
                (f64::from(r1.div_ceil(per)), t1 / 1e6),
            )
        })
    };
    let (s0, s1) = points(sequential, 1)?;
    let (c0, c1) = points(chunked, GDN_CHUNK_ROWS)?;
    Some(GdnCosts {
        sequential: GdnCosts::line(s0, s1),
        chunked: GdnCosts::line(c0, c1),
    })
}

/// The model's gated-delta shapes the chunked scan runs (`shapes`), each
/// with the costs its curves state: stored, committed, timed earlier in
/// this process, or timed here (and stored under `profiles`). A shape whose
/// curves could not be had serves the sequential scan, said.
pub(crate) fn at_load(
    device: &Context,
    chip: &mut Profile,
    profiles: Option<&std::path::Path>,
    shapes: &[GdnShape],
    measuring: engine::rates::Measuring,
) -> Vec<(GdnShape, GdnCosts)> {
    let tuning = crate::kernels_metal::Tuning::new(chip.clone(), false, device.cores())
        .with_family(device.family());
    if tuning.gdn_prompt() != GdnPrompt::Measured {
        return Vec::new();
    }
    let name = device.name().to_string();
    let stated: Vec<KernelCurve> = chip.rates().kernel_curves.clone().unwrap_or_default();
    let top = rows()[1];
    let mut out = Vec::new();
    let mut fresh = Vec::new();
    let mut tuned = chip.tuned().clone();
    for &shape in shapes {
        if !crate::kernels_metal::ssm::gdn_chunk_runs(shape) {
            continue;
        }
        let mut found = |form: GdnPrompt| -> Option<KernelCurve> {
            let id = id(form, shape);
            if let Some(c) = stated.iter().find(|c| c.id() == id && c.serves(top)) {
                return Some(c.clone());
            }
            let timed = TIMED.lock().ok()?;
            if let Some((_, c)) = timed.iter().find(|(on, c)| *on == name && c.id() == id) {
                return Some(c.clone());
            }
            drop(timed);
            if measuring == engine::rates::Measuring::Skip {
                tracing::info!(
                    ?shape,
                    "kernel.gdn.prompt: skipped: nothing timed (`[engine] measure = false`) and \
                     no layer states this shape's curves; prompts take the sequential scan"
                );
                return None;
            }
            let mut curve = Vec::new();
            let mut files = Vec::new();
            for rows in rows() {
                match crate::rates::gdn_scan_seconds(device, &tuning, shape, form, rows) {
                    Ok((seconds, fired)) => {
                        curve.push((rows, seconds * 1e9));
                        files.extend(fired);
                    }
                    Err(why) => {
                        tracing::warn!(
                            ?shape,
                            why,
                            "kernel.gdn.prompt: not measured; prompts take the sequential scan"
                        );
                        return None;
                    }
                }
            }
            tracing::info!(?shape, ?form, ?curve, "kernel.gdn.prompt: timed (rows, ns)");
            let (kind, key, n, k) = id;
            let c = KernelCurve {
                kind,
                key,
                n,
                k,
                curve,
                stop: None,
                spread: Vec::new(),
                by: crate::stored::by(profile::rates::KERNEL_CURVES, &files),
            };
            if let Ok(mut timed) = TIMED.lock() {
                timed.push((name.clone(), c.clone()));
            }
            fresh.push(c.clone());
            Some(c)
        };
        let (sequential, chunked) = (found(GdnPrompt::Sequential), found(GdnPrompt::Chunked));
        let costed = sequential.zip(chunked).and_then(|(s, c)| costs(&s, &c));
        if let Some(costs) = costed {
            tracing::info!(
                ?shape,
                ?costs,
                "kernel.gdn.prompt: each prompt takes the scan these costs predict faster"
            );
            out.push((shape, costs));
        } else {
            tuned.skipped.push(format!("gdn prompt {shape:?}"));
        }
    }
    tracing::info!(
        "kernel.gdn.prompt: {} of the model's {} head shapes costed, {} curves timed now",
        out.len(),
        shapes.len(),
        fresh.len()
    );
    if let (Some(profiles), false) = (profiles, fresh.is_empty()) {
        let save = engine::rates::SaveTo {
            path: crate::chip::SHELF.user_path(profiles, &name),
            provenance: crate::rates::provenance(&name),
            registry: crate::chip::registry(),
        };
        let stored = profile::rates::Rates {
            kernel_curves: Some(fresh),
            measured_on: Some(crate::stored::measured_on(&name, device.cores())),
            ..profile::rates::Rates::default()
        };
        if let Err(why) = engine::rates::save_rates(&save, &stored) {
            tracing::warn!("{name}: kernel.gdn.prompt curves not stored: {why}");
        }
    }
    *chip = chip.with_tuned(tuned);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two points a form: the lines through them, the chunked one over its
    /// chunks.
    #[test]
    fn the_costs_are_the_lines_through_each_curves_points() {
        let curve = |kind, curve: Vec<(u32, f64)>| KernelCurve {
            kind,
            key: 128,
            n: 16,
            k: 16,
            curve,
            stop: None,
            spread: Vec::new(),
            by: profile::rates::MeasuredBy {
                method: 1,
                kernels: Vec::new(),
            },
        };
        let lines = costs(
            &curve(
                KernelCurve::GDN_SEQUENTIAL,
                vec![(32, 20_000.0), (10_240, 4_100_000.0)],
            ),
            &curve(
                KernelCurve::GDN_CHUNKED,
                vec![(32, 15_000.0), (10_240, 3_210_000.0)],
            ),
        )
        .expect("costs");
        assert_eq!(
            lines.sequential,
            GdnCosts::line((32.0, 0.02), (10_240.0, 4.1))
        );
        assert_eq!(lines.chunked, GdnCosts::line((1.0, 0.015), (320.0, 3.21)));
        assert!(
            costs(
                &curve(KernelCurve::GDN_SEQUENTIAL, vec![(32, 1.0)]),
                &curve(KernelCurve::GDN_CHUNKED, vec![(32, 1.0)])
            )
            .is_none()
        );
    }
}
