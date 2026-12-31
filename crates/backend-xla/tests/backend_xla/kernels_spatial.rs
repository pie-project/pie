//! The spatial family against host references transcribed from the CUDA
//! kernels (`kernels-cuda/kernels/conv/*.cu`). Every fire holds two clips
//! of different boxes and trailing rows no lane covers.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::lower::stablehlo::attn;
use backend_xla::lower::stablehlo::conv::{self, Conv3d};
use poem_ir::PadMode;

fn data(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40503));
            round_bf16(((h >> 8) % 2000) as f32 / 1000.0 - 1.0)
        })
        .collect()
}

type Clip = [i32; 4];

fn flat(clips: &[Clip]) -> Vec<i32> {
    clips.iter().flatten().copied().collect()
}

fn lane_of(clips: &[Clip], row: i32) -> Option<(usize, Clip)> {
    clips
        .iter()
        .enumerate()
        .find(|(_, c)| row >= c[3] && row < c[3] + c[0] * c[1] * c[2])
        .map(|(l, c)| (l, *c))
}

fn unravel(c: Clip, local: i32) -> (i32, i32, i32) {
    let w = local % c[2];
    let rest = local / c[2];
    (rest / c[1], rest % c[1], w)
}

fn ravel(c: Clip, t: i32, h: i32, w: i32) -> i32 {
    c[3] + (t * c[1] + h) * c[2] + w
}

/// The output table a conv rule gives (host `GridRule::apply`).
fn conv_boxes(conv: &Conv3d, clips: &[Clip]) -> Vec<Clip> {
    let mut off = 0;
    clips
        .iter()
        .map(|c| {
            let e = conv
                .out_extent([c[0] as u32, c[1] as u32, c[2] as u32])
                .unwrap_or([0; 3]);
            let b = [e[0] as i32, e[1] as i32, e[2] as i32, off];
            off += b[0] * b[1] * b[2];
            b
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn conv_ref(
    x: &[f32],
    clips: &[Clip],
    w: &[f32],
    bias: &[f32],
    conv: &Conv3d,
    cache: Option<&[f32]>,
    c_in: usize,
    c_out: usize,
    y_clips: &[Clip],
    y_rows: usize,
) -> Vec<f32> {
    let [kt, kh, kw] = conv.k.map(|v| v as i32);
    let [dt, dh, dw] = conv.dilation.map(|v| v as i32);
    let [st, sh, sw] = conv.stride.map(|v| v as i32);
    let [pt, ph, pw] = conv.pad.map(|v| v as i32);
    let [replicate, rep_h, rep_w] = conv.pad_mode.map(|m| m == PadMode::Replicate);
    let taps = (kt * kh * kw) as usize;
    let mut y = vec![0.0f32; y_rows * c_out];
    for m in 0..y_rows as i32 {
        let Some((l, og)) = lane_of(y_clips, m) else {
            continue;
        };
        let ig = clips[l];
        let (ot, oh, ow) = unravel(og, m - og[3]);
        let base: i32 = clips[..l].iter().map(|c| c[1] * c[2]).sum::<i32>() * pt;
        for n in 0..c_out {
            let mut acc = 0.0f64;
            for tap in 0..taps as i32 {
                let (it, ih, iw) = (tap / (kh * kw), (tap / kw) % kh, tap % kw);
                let (hi, wi) = (oh * sh - ph + ih * dh, ow * sw - pw + iw * dw);
                if (!rep_h && (hi < 0 || hi >= ig[1])) || (!rep_w && (wi < 0 || wi >= ig[2])) {
                    continue;
                }
                let (hi, wi) = (hi.clamp(0, ig[1] - 1), wi.clamp(0, ig[2] - 1));
                let mut ti = ot * st - pt + it * dt;
                let mut row: Option<&[f32]> = None;
                if ti < 0 {
                    if let (true, Some(cache)) = (conv.causal_t, cache) {
                        let r = (base + ((ti + pt) * ig[1] + hi) * ig[2] + wi) as usize;
                        row = Some(&cache[r * c_in..(r + 1) * c_in]);
                    } else if !replicate {
                        continue;
                    } else {
                        ti = 0;
                    }
                }
                if row.is_none() && ti >= ig[0] {
                    if conv.causal_t || !replicate {
                        continue;
                    }
                    ti = ig[0] - 1;
                }
                let row = row.unwrap_or_else(|| {
                    let r = ravel(ig, ti, hi, wi) as usize;
                    &x[r * c_in..(r + 1) * c_in]
                });
                if conv.depthwise {
                    acc += f64::from(row[n]) * f64::from(w[n * taps + tap as usize]);
                    continue;
                }
                for c in 0..c_in {
                    acc +=
                        f64::from(row[c]) * f64::from(w[n * taps * c_in + tap as usize * c_in + c]);
                }
            }
            y[m as usize * c_out + n] = round_bf16(acc as f32 + bias[n]);
        }
    }
    y
}

/// `cases` over two clips, by gather and by convolution, against the host's.
fn conv3d_answers(cases: &[Conv3d], c_in: usize, c_out: usize) {
    let clips: Vec<Clip> = vec![[3, 4, 5, 0], [2, 3, 2, 60]];
    let rows = 76u32;
    let x = data(rows as usize * c_in, 1);
    let bias = data(c_out, 3);
    let cache_rows = 2 * (20 + 6);
    let cache_host = data(cache_rows * c_in, 4);
    let mut b = Bench::new();
    let xt = b.bf16(rows, c_in as u32, &x);
    let gt = b.i32(2, 4, &flat(&clips));
    let bt = b.f32(1, c_out as u32, &bias);
    let ct = b.bf16(cache_rows as u32, c_in as u32, &cache_host);
    let mut runs = Vec::new();
    for (i, conv) in cases.iter().enumerate() {
        let taps = conv.taps() as usize;
        let read = if conv.depthwise { 1 } else { c_in };
        let w = data(c_out * taps * read, 10 + i as u32)
            .iter()
            .map(|v| round_bf16(v * 0.2))
            .collect::<Vec<_>>();
        let y_clips = conv_boxes(conv, &clips);
        let last = y_clips.last().unwrap();
        let y_rows = (last[3] + last[0] * last[1] * last[2] + 3) as usize;
        let wt = b.bf16(c_out as u32, (taps * read) as u32, &w);
        let yg = b.i32(2, 4, &flat(&y_clips));
        let y = b.bf16(y_rows as u32, c_out as u32, &vec![7.0; y_rows * c_out]);
        let yb = b.bf16(y_rows as u32, c_out as u32, &vec![7.0; y_rows * c_out]);
        let cache = conv.causal_t.then_some(ct);
        let want = conv_ref(
            &x,
            &clips,
            &w,
            &bias,
            conv,
            conv.causal_t.then_some(&cache_host[..]),
            c_in,
            c_out,
            &y_clips,
            y_rows,
        );
        runs.push((*conv, wt, yg, y, yb, cache, y_clips, want));
    }
    let host = |v: &[Clip]| -> Vec<[u32; 4]> { v.iter().map(|c| c.map(|n| n as u32)).collect() };
    if !b
        .run(|ctx| {
            for (conv, wt, yg, y, yb, cache, y_clips, _) in &runs {
                backend_xla::lower::lower(ctx, |l| {
                    let y_grid_v = l.read(*yg)?;
                    let grid_v = l.read(gt)?;
                    let x_v = l.read(xt)?;
                    let cache_v = l.read_opt(*cache)?;
                    let w_v = l.read(*wt)?;
                    let bias_v = l.read_opt(Some(bt))?;
                    let o_y = *y;
                    let v = conv::conv3d::conv3d(
                        l.f(),
                        x_v,
                        grid_v,
                        w_v,
                        bias_v,
                        *conv,
                        cache_v,
                        o_y.landing(),
                        y_grid_v,
                        [0, 0],
                    )?;
                    l.land(o_y, v)
                })?;
                backend_xla::lower::lower(ctx, |l| {
                    let w_v = l.read(*wt)?;
                    let x_v = l.read(xt)?;
                    let cache_v = l.read_opt(*cache)?;
                    let bias_v = l.read_opt(Some(bt))?;
                    let o_y = *yb;
                    let v = conv::conv3d::conv3d_boxed(
                        l.f(),
                        x_v,
                        &host(&clips),
                        w_v,
                        bias_v,
                        *conv,
                        cache_v,
                        o_y.landing(),
                        &host(y_clips),
                    )?;
                    l.land(o_y, v)
                })?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())
        .unwrap()
    {
        return;
    }
    for (i, (_, _, _, y, yb, _, _, want)) in runs.iter().enumerate() {
        eprintln!("case {i}");
        assert_close(&b.read_f32(*y), want, 2e-2, 1e-2);
        assert_close(&b.read_f32(*yb), want, 2e-2, 1e-2);
    }
}

#[test]
fn conv3d_answers_by_gather_and_by_convolution() {
    let cases = [
        Conv3d {
            k: [3, 3, 3],
            stride: [1, 2, 2],
            pad: [1, 1, 1],
            pad_back: [1, 1, 1],
            causal_t: false,
            pad_mode: [PadMode::Zero; 3],
            dilation: [1; 3],
            depthwise: false,
        },
        Conv3d {
            k: [3, 3, 3],
            stride: [1, 1, 1],
            pad: [2, 1, 1],
            pad_back: [2, 1, 1],
            causal_t: true,
            pad_mode: [PadMode::Replicate, PadMode::Zero, PadMode::Zero],
            dilation: [1; 3],
            depthwise: false,
        },
        // HunyuanVideo's causal downsample: every axis replicates.
        Conv3d {
            k: [3, 3, 3],
            stride: [2, 2, 2],
            pad: [2, 1, 1],
            pad_back: [0, 1, 1],
            causal_t: true,
            pad_mode: [PadMode::Replicate; 3],
            dilation: [1; 3],
            depthwise: false,
        },
        Conv3d {
            k: [3, 1, 3],
            stride: [2, 1, 1],
            pad: [1, 0, 1],
            pad_back: [1, 0, 1],
            causal_t: false,
            pad_mode: [PadMode::Replicate, PadMode::Zero, PadMode::Replicate],
            dilation: [1; 3],
            depthwise: false,
        },
    ];
    conv3d_answers(&cases, 8, 12);
}

/// Taps set apart, dense and a channel alone: in a
/// clip's frames behind a cache, and over an edge that repeats.
#[test]
fn a_conv_spreads_its_taps_and_convolves_a_channel_alone() {
    let cases = [
        Conv3d {
            k: [2, 3, 3],
            stride: [1, 1, 1],
            pad: [1, 2, 1],
            pad_back: [1, 2, 1],
            causal_t: false,
            pad_mode: [PadMode::Zero; 3],
            dilation: [2, 2, 1],
            depthwise: false,
        },
        Conv3d {
            k: [2, 1, 2],
            stride: [1, 1, 2],
            pad: [2, 0, 2],
            pad_back: [0, 0, 2],
            causal_t: true,
            pad_mode: [PadMode::Zero, PadMode::Zero, PadMode::Replicate],
            dilation: [2, 1, 4],
            depthwise: true,
        },
        Conv3d {
            k: [1, 3, 3],
            stride: [1, 2, 1],
            pad: [0, 1, 1],
            pad_back: [0, 1, 1],
            causal_t: false,
            pad_mode: [PadMode::Zero; 3],
            dilation: [1; 3],
            depthwise: true,
        },
    ];
    conv3d_answers(&cases, 12, 12);
}

/// Torch's `conv3d` over `F.pad(x, (2, 1, 1, 2, 1, 1), mode="reflect")` of a
/// `3x4x3` clip, taps `3x3x3`, one output channel (backend-cpu's
/// `a_reflect_padded_conv_answers_what_torch_answers`, the same numbers).
const REFLECT_EVERY: [f32; 60] = [
    -33.0, 18.0, -2.0, 17.0, -18.0, 13.0, -7.0, 12.0, -8.0, -2.0, 3.0, 7.0, 7.0, -7.0, -2.0, 2.0,
    -8.0, -2.0, 3.0, 7.0, -13.0, 13.0, -7.0, 7.0, -13.0, 8.0, -2.0, 7.0, -8.0, 3.0, -2.0, 7.0,
    -8.0, -2.0, 3.0, 7.0, -8.0, 3.0, -2.0, 7.0, -13.0, 13.0, -2.0, 2.0, -13.0, 13.0, -7.0, 7.0,
    -18.0, 8.0, -2.0, 12.0, -18.0, 8.0, -7.0, 17.0, -18.0, 8.0, -2.0, 12.0,
];
/// Torch's `conv3d` over `F.pad(x, (0, 1, 0, 2), mode="reflect")` of a `1x4x3`
/// clip, taps `1x3x3`.
const REFLECT_BACK: [f32; 8] = [1.0, 4.0, 1.0, -1.0, 6.0, -6.0, 1.0, -1.0];

#[test]
fn a_conv_reflecting_its_pads_answers_what_torch_answers_by_gather_and_by_convolution() {
    const C_IN: usize = 2;
    let cases = [
        (
            Conv3d {
                k: [3, 3, 3],
                stride: [1, 1, 1],
                pad: [1, 1, 2],
                pad_back: [1, 2, 1],
                causal_t: false,
                pad_mode: [PadMode::Reflect; 3],
                dilation: [1; 3],
                depthwise: false,
            },
            [3, 4, 3, 0],
            &REFLECT_EVERY[..],
        ),
        (
            Conv3d {
                k: [1, 3, 3],
                stride: [1, 1, 1],
                pad: [0, 0, 0],
                pad_back: [0, 2, 1],
                causal_t: false,
                pad_mode: [PadMode::Zero, PadMode::Reflect, PadMode::Reflect],
                dilation: [1; 3],
                depthwise: false,
            },
            [1, 4, 3, 0],
            &REFLECT_BACK[..],
        ),
    ];
    let mut b = Bench::new();
    let mut runs = Vec::new();
    for (conv, clip, want) in cases {
        let taps = conv.taps() as usize;
        let rows = (clip[0] * clip[1] * clip[2]) as usize;
        let x: Vec<f32> = (0..rows * C_IN).map(|n| (n % 5) as f32 - 2.0).collect();
        // `[C_out, taps, C_in]`, the tap of channel `i` weighing
        // `((2i + tap) % 3) - 1`.
        let w: Vec<f32> = (0..taps * C_IN)
            .map(|n| ((2 * (n % C_IN) + n / C_IN) % 3) as f32 - 1.0)
            .collect();
        let y_clips = conv_boxes(&conv, &[clip]);
        let y_rows = want.len() as u32;
        let xt = b.bf16(rows as u32, C_IN as u32, &x);
        let gt = b.i32(1, 4, &flat(&[clip]));
        let wt = b.bf16(1, (taps * C_IN) as u32, &w);
        let yg = b.i32(1, 4, &flat(&y_clips));
        let y = b.bf16(y_rows, 1, &vec![7.0; want.len()]);
        let yb = b.bf16(y_rows, 1, &vec![7.0; want.len()]);
        runs.push((conv, clip, xt, gt, wt, yg, y, yb, y_clips, want));
    }
    let host = |v: &[Clip]| -> Vec<[u32; 4]> { v.iter().map(|c| c.map(|n| n as u32)).collect() };
    if !b
        .run(|ctx| {
            for (conv, clip, xt, gt, wt, yg, y, yb, y_clips, _) in &runs {
                backend_xla::lower::lower(ctx, |l| {
                    let y_grid_v = l.read(*yg)?;
                    let grid_v = l.read(*gt)?;
                    let x_v = l.read(*xt)?;
                    let cache_v = l.read_opt(None)?;
                    let w_v = l.read(*wt)?;
                    let bias_v = l.read_opt(None)?;
                    let o_y = *y;
                    let v = conv::conv3d::conv3d(
                        l.f(),
                        x_v,
                        grid_v,
                        w_v,
                        bias_v,
                        *conv,
                        cache_v,
                        o_y.landing(),
                        y_grid_v,
                        [0, 0],
                    )?;
                    l.land(o_y, v)
                })?;
                backend_xla::lower::lower(ctx, |l| {
                    let w_v = l.read(*wt)?;
                    let x_v = l.read(*xt)?;
                    let cache_v = l.read_opt(None)?;
                    let bias_v = l.read_opt(None)?;
                    let o_y = *yb;
                    let v = conv::conv3d::conv3d_boxed(
                        l.f(),
                        x_v,
                        &host(&[*clip]),
                        w_v,
                        bias_v,
                        *conv,
                        cache_v,
                        o_y.landing(),
                        &host(y_clips),
                    )?;
                    l.land(o_y, v)
                })?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())
        .unwrap()
    {
        return;
    }
    for (i, (.., y, yb, _, want)) in runs.iter().enumerate() {
        eprintln!("case {i}");
        assert_close(&b.read_f32(*y), want, 2e-2, 1e-2);
        assert_close(&b.read_f32(*yb), want, 2e-2, 1e-2);
    }
}

/// A causal convolution over two clips a fire, each fire's frames read behind
/// the ones the fire before stored: the clips coded in two pieces answer as
/// they do whole, each cache in its own slot of a slab of eight rows a slot,
/// of one, and of one padded, and no other slot is written.
#[test]
fn a_stream_in_pieces_answers_as_its_clips_whole() {
    const C: usize = 4;
    const PLANE: usize = 6;
    const FRAMES: usize = 2;
    const SLOTS: usize = 5;
    let conv = Conv3d {
        k: [3, 1, 1],
        stride: [1; 3],
        pad: [2, 0, 0],
        pad_back: [0; 3],
        causal_t: true,
        pad_mode: [PadMode::Zero; 3],
        dilation: [1; 3],
        depthwise: false,
    };
    let held = FRAMES * PLANE * C;
    let w = data(C * 3 * C, 51);
    // Two clips of seven and five frames.
    let clips = [data(7 * PLANE * C, 52), data(5 * PLANE * C, 53)];
    let seats = [3usize, 1];
    let run = |pieces: [&[usize]; 2], per: usize, width: usize| -> Option<Vec<Vec<f32>>> {
        let stride = per * width;
        let mut slab = vec![9.0f32; SLOTS * stride];
        for seat in seats {
            slab[seat * stride..(seat + 1) * stride].fill(0.0);
        }
        let mut done = [0usize; 2];
        let mut outs = vec![Vec::new(), Vec::new()];
        for fire in 0..pieces[0].len() {
            let frames = [pieces[0][fire], pieces[1][fire]];
            let mut x = Vec::new();
            let mut boxes: Vec<Clip> = Vec::new();
            for (at, n) in frames.iter().enumerate() {
                boxes.push([*n as i32, 2, 3, (x.len() / C) as i32]);
                x.extend(&clips[at][done[at] * PLANE * C..(done[at] + n) * PLANE * C]);
            }
            let rows = x.len() / C;
            let mut b = Bench::new();
            let xt = b.bf16(rows as u32, C as u32, &x);
            let wt = b.bf16(C as u32, 3 * C as u32, &w);
            let grid = b.i32(2, 4, &flat(&boxes));
            let slots = b.i32(2, 1, &seats.map(|seat| seat as i32));
            let bank = b.bf16((SLOTS * per) as u32, width as u32, &slab);
            let cache = b.zeros(dtype::Dtype::Bf16, (rows * FRAMES) as u32, C as u32);
            let y = b.zeros(dtype::Dtype::Bf16, rows as u32, C as u32);
            let ran = b
                .run(|ctx| {
                    backend_xla::lower::lower(ctx, |l| {
                        let (xv, wv, g) = (l.read(xt)?, l.read(wt)?, l.read(grid)?);
                        let (s, bv) = (l.read(slots)?, l.read(bank)?);
                        let (per, frames) = (per as u32, FRAMES as u32);
                        let (to, at) = (cache.landing(), y.landing());
                        let kept = conv::cache::cache_gather(l.f(), bv, per, s, g, frames, to)?;
                        l.land(cache, kept)?;
                        let kept = l.read(cache)?;
                        let v = conv::conv3d::conv3d(
                            l.f(),
                            xv,
                            g,
                            wv,
                            None,
                            conv,
                            Some(kept),
                            at,
                            g,
                            [0, 0],
                        )?;
                        l.land(y, v)?;
                        let v =
                            conv::cache::cache_store(l.f(), xv, kept, s, g, frames, bv, per, 0)?;
                        l.land(bank, v)
                    })
                })
                .unwrap();
            if !ran {
                return None;
            }
            slab = b.read_f32(bank);
            let y = b.read_f32(y);
            for (at, n) in frames.iter().enumerate() {
                let first = boxes[at][3] as usize * C;
                outs[at].extend(&y[first..first + n * PLANE * C]);
                done[at] += n;
            }
        }
        for slot in (0..SLOTS).filter(|slot| !seats.contains(slot)) {
            let kept = &slab[slot * stride..(slot + 1) * stride];
            assert!(kept.iter().all(|v| *v == 9.0), "slot {slot} is no clip's");
        }
        Some(outs)
    };
    let Some(whole) = run([&[7], &[5]], 1, held) else {
        return;
    };
    for (per, width) in [(8, held / 8), (1, held), (1, held + 16)] {
        let pieces = run([&[1, 6], &[4, 1]], per, width).unwrap();
        for (got, want) in pieces.iter().zip(&whole) {
            assert_close(got, want, 0.0, 0.0);
        }
    }
}

/// A channel attends its group's within its clip, over each clip's own rows:
/// the host's answer, whichever order the clips lie in and whatever the rows
/// of none hold.
#[test]
fn a_channel_attends_its_group_within_its_clip() {
    let (c, d) = (12usize, 4usize);
    // (the last is a padding lane's, of no voxels)
    for clips in [
        [[1, 5, 7, 0], [2, 3, 3, 35], [0, 0, 0, 53]],
        [[2, 3, 3, 0], [1, 5, 7, 18], [0, 0, 0, 53]],
    ] {
        let rows = 56usize;
        let [q, k, v] = [11, 12, 13].map(|seed| data(rows * c, seed));
        let mut b = Bench::new();
        let [qt, kt, vt] = [&q, &k, &v].map(|x| b.bf16(rows as u32, c as u32, x));
        let grid = b.i32(clips.len() as u32, 4, &flat(&clips));
        let o = b.zeros(dtype::Dtype::Bf16, rows as u32, c as u32);
        if !b
            .run(|ctx| {
                backend_xla::lower::lower(ctx, |l| {
                    let (qv, kv, vv) = (l.read(qt)?, l.read(kt)?, l.read(vt)?);
                    let gv = l.read(grid)?;
                    let y =
                        attn::channel::attention(l.f(), qv, kv, vv, gv, d as u32, o.landing(), 0)?;
                    l.land(o, y)
                })
            })
            .unwrap()
        {
            return;
        }
        let mut want = vec![0.0f32; rows * c];
        for clip in clips {
            let n = (clip[0] * clip[1] * clip[2]) as usize;
            let held = clip[3] as usize..clip[3] as usize + n;
            for i in 0..c {
                let group = i / d * d;
                let scores: Vec<f64> = (0..d)
                    .map(|j| {
                        let dot: f64 = held
                            .clone()
                            .map(|r| f64::from(q[r * c + i]) * f64::from(k[r * c + group + j]))
                            .sum();
                        dot / (n as f64).sqrt()
                    })
                    .collect();
                let sum: f64 = scores.iter().map(|s| s.exp()).sum();
                for r in held.clone() {
                    let mixed: f64 = (0..d)
                        .map(|j| scores[j].exp() * f64::from(v[r * c + group + j]))
                        .sum();
                    want[r * c + i] = round_bf16((mixed / sum) as f32);
                }
            }
        }
        assert_close(&b.read_f32(o), &want, 1e-3, 8e-3);
    }
}

/// A row scores its clip's keys, or its chunks', by content and by distance:
/// the host's answer, over clips of either order, a row of no clip zero.
#[test]
fn a_row_scores_the_keys_of_its_clip_by_their_distance() {
    use attn::rel_pos::{Rel, attention};
    use poem_ir::Chunks;
    const BASE: f32 = 10_000.0;
    let (heads, d, scale) = (2usize, 6usize, 0.4f32);
    let c = heads * d;
    let rows = 56usize;
    let [q, k, v] = [31, 32, 33].map(|seed| data(rows * c, seed));
    let proj = data(c * c, 34);
    let [u, w] = [35, 36].map(|seed| data(c, seed));
    // `rel(r)`: the projection of the sinusoid of distance `r`.
    let rel = |r: i64| -> Vec<f64> {
        let wave: Vec<f64> = (0..c)
            .map(|i| {
                let angle = r as f64 / f64::from(BASE).powf((i / 2 * 2) as f64 / c as f64);
                if i % 2 == 0 { angle.sin() } else { angle.cos() }
            })
            .collect();
        (proj.chunks(c))
            .map(|row| row.iter().zip(&wave).map(|(a, b)| f64::from(*a) * b).sum())
            .collect()
    };
    for (clips, chunks) in [
        ([[35, 1, 1, 0], [18, 1, 1, 35], [0, 0, 0, 53]], None),
        (
            [[18, 1, 1, 0], [35, 1, 1, 18], [0, 0, 0, 53]],
            Some(Chunks { size: 4, left: 2 }),
        ),
    ] {
        let mut b = Bench::new();
        let [qt, kt, vt] = [&q, &k, &v].map(|x| b.bf16(rows as u32, c as u32, x));
        let pt = b.bf16(c as u32, c as u32, &proj);
        let [ut, wt] = [&u, &w].map(|x| b.f32(heads as u32, d as u32, x));
        let grid = b.i32(clips.len() as u32, 4, &flat(&clips));
        let o = b.zeros(dtype::Dtype::Bf16, rows as u32, c as u32);
        if !b
            .run(|ctx| {
                backend_xla::lower::lower(ctx, |l| {
                    let (qv, kv, vv) = (l.read(qt)?, l.read(kt)?, l.read(vt)?);
                    let gv = l.read(grid)?;
                    let rel = Rel {
                        proj: l.read(pt)?,
                        u: l.read(ut)?,
                        v: l.read(wt)?,
                        base: BASE,
                    };
                    let y = attention(
                        l.f(),
                        qv,
                        kv,
                        vv,
                        gv,
                        rel,
                        heads as u32,
                        scale,
                        chunks,
                        o.landing(),
                        0,
                    )?;
                    l.land(o, y)
                })
            })
            .unwrap()
        {
            return;
        }
        let mut want = vec![0.0f32; rows * c];
        for [n, .., off] in clips {
            for i in 0..n {
                let (first, last) = match chunks {
                    None => (0, n),
                    Some(Chunks { size, left }) => {
                        let (size, left) = (size as i32, left as i32);
                        (
                            (i / size - left).max(0) * size,
                            ((i / size + 1) * size).min(n),
                        )
                    }
                };
                let row = (off + i) as usize * c;
                for h in 0..heads {
                    let scores: Vec<f64> = (first..last)
                        .map(|j| {
                            let (key, far) = ((off + j) as usize * c, rel(i64::from(i - j)));
                            let sum: f64 = (h * d..(h + 1) * d)
                                .map(|x| {
                                    let q = f64::from(q[row + x]);
                                    (q + f64::from(u[x])) * f64::from(k[key + x])
                                        + (q + f64::from(w[x])) * far[x]
                                })
                                .sum();
                            (sum * f64::from(scale)).exp()
                        })
                        .collect();
                    let sum: f64 = scores.iter().sum();
                    for x in h * d..(h + 1) * d {
                        let mixed: f64 = (first..last)
                            .zip(&scores)
                            .map(|(j, s)| s * f64::from(v[(off + j) as usize * c + x]))
                            .sum();
                        want[row + x] = round_bf16((mixed / sum) as f32);
                    }
                }
            }
        }
        assert_close(&b.read_f32(o), &want, 1e-3, 8e-3);
    }
}

/// The same past one chunk of queries, as a clip of sound takes: fifteen
/// hundred rows of sixteen heads score in three, each with its own span of
/// the distances.
#[test]
fn a_long_clip_scores_its_distances_through_several_chunks() {
    use attn::rel_pos::{Rel, attention};
    const BASE: f32 = 10_000.0;
    let (heads, d, scale) = (16usize, 2usize, 0.5f32);
    let (c, rows, held) = (heads * d, 1500usize, 1490usize);
    // The scores of the whole clip take three times the 64 MiB a chunk holds.
    assert_eq!((rows * rows * heads * 4).div_ceil(64 << 20), 3);
    let [q, k, v] = [61, 62, 63].map(|seed| data(rows * c, seed));
    let proj = data(c * c, 64);
    let [u, w] = [65, 66].map(|seed| data(c, seed));
    // `far[r + held - 1]`: the projection of distance `r`'s sinusoid.
    let far: Vec<Vec<f64>> = (0..2 * held - 1)
        .map(|at| {
            let r = at as f64 - (held - 1) as f64;
            let wave = |i: usize| {
                let angle = r / f64::from(BASE).powf((i / 2 * 2) as f64 / c as f64);
                if i.is_multiple_of(2) {
                    angle.sin()
                } else {
                    angle.cos()
                }
            };
            (proj.chunks(c))
                .map(|row| (0..c).map(|i| f64::from(row[i]) * wave(i)).sum())
                .collect()
        })
        .collect();
    let mut b = Bench::new();
    let [qt, kt, vt] = [&q, &k, &v].map(|x| b.bf16(rows as u32, c as u32, x));
    let pt = b.bf16(c as u32, c as u32, &proj);
    let [ut, wt] = [&u, &w].map(|x| b.f32(heads as u32, d as u32, x));
    let grid = b.i32(1, 4, &[held as i32, 1, 1, 0]);
    let o = b.zeros(dtype::Dtype::Bf16, rows as u32, c as u32);
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let (qv, kv, vv) = (l.read(qt)?, l.read(kt)?, l.read(vt)?);
                let gv = l.read(grid)?;
                let rel = Rel {
                    proj: l.read(pt)?,
                    u: l.read(ut)?,
                    v: l.read(wt)?,
                    base: BASE,
                };
                let (heads, to) = (heads as u32, o.landing());
                let y = attention(l.f(), qv, kv, vv, gv, rel, heads, scale, None, to, 0)?;
                l.land(o, y)
            })
        })
        .unwrap()
    {
        return;
    }
    let mut want = vec![0.0f32; rows * c];
    for i in 0..held {
        for h in 0..heads {
            let cols = h * d..(h + 1) * d;
            let score = |j: usize| -> f64 {
                let far = &far[i + held - 1 - j];
                let sum: f64 = (cols.clone())
                    .map(|x| {
                        let q = f64::from(q[i * c + x]);
                        (q + f64::from(u[x])) * f64::from(k[j * c + x])
                            + (q + f64::from(w[x])) * far[x]
                    })
                    .sum();
                (sum * f64::from(scale)).exp()
            };
            let scores: Vec<f64> = (0..held).map(score).collect();
            let sum: f64 = scores.iter().sum();
            for x in cols.clone() {
                let mixed: f64 = (scores.iter().enumerate())
                    .map(|(j, s)| s * f64::from(v[j * c + x]))
                    .sum();
                want[i * c + x] = round_bf16((mixed / sum) as f32);
            }
        }
    }
    assert_close(&b.read_f32(o), &want, 1e-3, 8e-3);
}

/// Planes resized to a larger and a smaller extent, and one row to one, the
/// corners aligned and not: the host's bilinear answer, a row of no clip zero.
#[test]
fn a_plane_resized_answers_the_host_s_bilinear() {
    let clips: Vec<Clip> = vec![[2, 4, 5, 3], [1, 6, 3, 43], [1, 3, 1, 61]];
    let sized: Vec<Clip> = vec![[2, 7, 3, 0], [1, 1, 8, 42], [1, 5, 2, 50]];
    let (rows, y_rows, c) = (66usize, 63usize, 6usize);
    let x = data(rows * c, 21);
    let mut b = Bench::new();
    let xt = b.bf16(rows as u32, c as u32, &x);
    let (gt, yt) = (b.i32(3, 4, &flat(&clips)), b.i32(3, 4, &flat(&sized)));
    let outs = [true, false].map(|align| {
        let y = b.bf16(y_rows as u32, c as u32, &vec![7.0; y_rows * c]);
        (align, y)
    });
    if !b
        .run(|ctx| {
            for (align, y) in outs {
                backend_xla::lower::lower(ctx, |l| {
                    let (xv, gv, yv) = (l.read(xt)?, l.read(gt)?, l.read(yt)?);
                    let v = conv::resample::resize_bilinear(
                        l.f(),
                        xv,
                        gv,
                        align,
                        y.landing(),
                        yv,
                        [0, 0],
                    )?;
                    l.land(y, v)
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    let taps = |n_in: i32, n_out: i32, o: i32, align: bool| -> (i32, i32, f64) {
        let (n, m, at) = (f64::from(n_in), f64::from(n_out), f64::from(o));
        let src = match align {
            true if n_out > 1 => at * (n - 1.0) / (m - 1.0),
            true => 0.0,
            false => ((at + 0.5) * n / m - 0.5).max(0.0),
        };
        let lo = (src as i32).min(n_in - 1);
        (lo, (lo + 1).min(n_in - 1), src - f64::from(lo))
    };
    for (align, y) in outs {
        let mut want = vec![0.0f32; y_rows * c];
        for m in 0..y_rows as i32 {
            let Some((l, og)) = lane_of(&sized, m) else {
                continue;
            };
            let ig = clips[l];
            let (t, h, w) = unravel(og, m - og[3]);
            let (h0, h1, a) = taps(ig[1], og[1], h, align);
            let (w0, w1, by) = taps(ig[2], og[2], w, align);
            for col in 0..c {
                let at = |h, w| f64::from(x[ravel(ig, t, h, w) as usize * c + col]);
                let top = at(h0, w0) + (at(h0, w1) - at(h0, w0)) * by;
                let bottom = at(h1, w0) + (at(h1, w1) - at(h1, w0)) * by;
                want[m as usize * c + col] = round_bf16((top + (bottom - top) * a) as f32);
            }
        }
        assert_close(&b.read_f32(y), &want, 1e-3, 8e-3);
    }
}

/// Each block's largest value, a channel at a time, over a clip whose frames
/// are padded in front and one whose are whole: values below zero stay the
/// largest where a padded frame, or a row of no clip, holds none.
#[test]
fn a_block_keeps_each_channel_s_largest() {
    let clips: Vec<Clip> = vec![[3, 4, 6, 2], [2, 2, 3, 74]];
    let pooled: Vec<Clip> = vec![[2, 2, 2, 0], [1, 1, 1, 8]];
    let (rows, y_rows, c) = (90usize, 11usize, 5usize);
    let x: Vec<f32> = data(rows * c, 22).iter().map(|v| v - 3.0).collect();
    let x: Vec<f32> = x.into_iter().map(round_bf16).collect();
    let mut b = Bench::new();
    let xt = b.bf16(rows as u32, c as u32, &x);
    let (gt, yt) = (b.i32(2, 4, &flat(&clips)), b.i32(2, 4, &flat(&pooled)));
    let y = b.bf16(y_rows as u32, c as u32, &vec![7.0; y_rows * c]);
    let block = [2, 2, 3];
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                let (xv, gv, yv) = (l.read(xt)?, l.read(gt)?, l.read(yt)?);
                let v = conv::resample::max_down(l.f(), xv, gv, block, y.landing(), yv, [0, 0])?;
                l.land(y, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let mut want = vec![0.0f32; y_rows * c];
    for m in 0..y_rows as i32 {
        let Some((l, og)) = lane_of(&pooled, m) else {
            continue;
        };
        let ig = clips[l];
        let (t, h, w) = unravel(og, m - og[3]);
        let pad = (2 - ig[0] % 2) % 2;
        for col in 0..c {
            let held = (0..12).filter_map(|i| {
                let at = t * 2 + i / 6 - pad;
                (at >= 0).then(|| ravel(ig, at, h * 2 + i / 3 % 2, w * 3 + i % 3))
            });
            want[m as usize * c + col] = held
                .map(|row| x[row as usize * c + col])
                .fold(f32::NEG_INFINITY, f32::max);
        }
    }
    assert_close(&b.read_f32(y), &want, 0.0, 0.0);
}

/// Two clips cut into windows, the plane padded to whole ones, and laid back:
/// each window's rows and bound where the host writes them, the raster rows
/// again after. An axis of 0 is one window across it.
#[test]
fn a_plane_cut_into_windows_is_laid_back() {
    let clips: Vec<Clip> = vec![[2, 5, 7, 1], [1, 4, 3, 71]];
    let (rows, c) = (86usize, 4usize);
    let x = data(rows * c, 23);
    let mut b = Bench::new();
    let xt = b.bf16(rows as u32, c as u32, &x);
    let gt = b.i32(2, 4, &flat(&clips));
    let mut runs = Vec::new();
    for size in [[2u32, 3u32], [0, 2]] {
        let (mut cut, mut bounds) = (Vec::new(), vec![0i32]);
        for clip in &clips {
            let side = |size: u32, n: i32| if size == 0 { n } else { size as i32 };
            let (wh, ww) = (side(size[0], clip[1]), side(size[1], clip[2]));
            for t in 0..clip[0] {
                for h0 in (0..clip[1]).step_by(wh as usize) {
                    for w0 in (0..clip[2]).step_by(ww as usize) {
                        for at in 0..wh * ww {
                            let (h, w) = (h0 + at / ww, w0 + at % ww);
                            let held = h < clip[1] && w < clip[2];
                            let row = held.then(|| ravel(*clip, t, h, w) as usize * c);
                            cut.extend((0..c).map(|col| row.map_or(0.0, |row| x[row + col])));
                        }
                        bounds.push((cut.len() / c) as i32);
                    }
                }
            }
        }
        // two rows and two bounds past the last window's
        let end = *bounds.last().unwrap();
        cut.extend(std::iter::repeat_n(0.0, 2 * c));
        bounds.extend([end; 2]);
        let y = b.bf16((cut.len() / c) as u32, c as u32, &vec![7.0; cut.len()]);
        let ends = b.i32(bounds.len() as u32, 1, &vec![7; bounds.len()]);
        let back = b.bf16(rows as u32, c as u32, &vec![7.0; rows * c]);
        runs.push((size, y, ends, back, cut, bounds));
    }
    if !b
        .run(|ctx| {
            for (size, y, ends, back, ..) in &runs {
                backend_xla::lower::lower(ctx, |l| {
                    let (xv, gv) = (l.read(xt)?, l.read(gt)?);
                    let (landing, bounds) = (y.landing(), ends.landing());
                    let (v, p) = conv::windows::windows(l.f(), xv, gv, *size, landing, bounds, 0)?;
                    l.land(*y, v)?;
                    l.land(*ends, p)
                })?;
                backend_xla::lower::lower(ctx, |l| {
                    let (yv, gv) = (l.read(*y)?, l.read(gt)?);
                    let v = conv::windows::unwindows(l.f(), yv, gv, *size, back.landing(), 0)?;
                    l.land(*back, v)
                })?;
            }
            Ok(())
        })
        .unwrap()
    {
        return;
    }
    for (_, y, ends, back, cut, bounds) in &runs {
        assert_close(&b.read_f32(*y), cut, 0.0, 0.0);
        assert_eq!(&b.read_i32(*ends), bounds);
        let raster: Vec<f32> = (0..rows * c)
            .map(|i| lane_of(&clips, (i / c) as i32).map_or(0.0, |_| x[i]))
            .collect();
        assert_close(&b.read_f32(*back), &raster, 0.0, 0.0);
    }
}

/// A convolution over f16 rows and weight, by gather and by convolution, and
/// a clip's blocks shuffled in f32, there and back.
#[test]
fn a_convolution_of_halves_and_a_shuffle_of_full_rows_answer_the_host() {
    use dtype::Dtype::{F16, F32};
    let clips: Vec<Clip> = vec![[9, 1, 1, 0], [6, 1, 1, 9]];
    let (rows, c_in, c_out) = (15usize, 4usize, 3usize);
    let conv = Conv3d {
        k: [7, 1, 1],
        stride: [1, 1, 1],
        pad: [3, 0, 0],
        pad_back: [3, 0, 0],
        causal_t: false,
        pad_mode: [PadMode::Zero; 3],
        dilation: [1, 1, 1],
        depthwise: false,
    };
    let x = data(rows * c_in, 31);
    let w: Vec<f32> = data(c_out * 7 * c_in, 32)
        .iter()
        .map(|v| round_bf16(v * 0.2))
        .collect();
    let mut b = Bench::new();
    let grid = b.i32(2, 4, &flat(&clips));
    let host = |v: &[Clip]| -> Vec<[u32; 4]> { v.iter().map(|c| c.map(|n| n as u32)).collect() };
    let xt = b.bf16(rows as u32, c_in as u32, &x);
    let wt = b.bf16(c_out as u32, 7 * c_in as u32, &w);
    let xh = b.zeros(F16, rows as u32, c_in as u32);
    let wh = b.zeros(F16, c_out as u32, 7 * c_in as u32);
    let halves = [(); 2].map(|()| b.zeros(F16, rows as u32, c_out as u32));
    let outs = [(); 2].map(|()| b.zeros(F32, rows as u32, c_out as u32));
    // Blocks of 3 by 2 by 1, a third of each value past what a half holds.
    let (packed, whole): (Vec<Clip>, Vec<Clip>) = (
        vec![[2, 2, 3, 0], [1, 1, 2, 12]],
        vec![[6, 4, 3, 0], [3, 2, 2, 72]],
    );
    let deep: Vec<f32> = data(14 * 12, 33).iter().map(|v| v / 3.0).collect();
    let (pg, wg) = (b.i32(2, 4, &flat(&packed)), b.i32(2, 4, &flat(&whole)));
    let deep_t = b.f32(14, 12, &deep);
    let (wide, back) = (b.zeros(F32, 84, 2), b.zeros(F32, 14, 12));
    if !b
        .run(|ctx| {
            backend_xla::lower::lower(ctx, |l| {
                for (from, to) in [(xt, xh), (wt, wh)] {
                    let v = l.read(from)?.f32(l.f());
                    l.land(to, v)?;
                }
                Ok(())
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let (g, x, w) = (l.read(grid)?, l.read(xh)?, l.read(wh)?);
                let [y, yb] = halves;
                let v =
                    conv::conv3d::conv3d(l.f(), x, g, w, None, conv, None, y.landing(), g, [0, 0])?;
                l.land(y, v)?;
                let c = host(&clips);
                let v = conv::conv3d::conv3d_boxed(
                    l.f(),
                    x,
                    &c,
                    w,
                    None,
                    conv,
                    None,
                    yb.landing(),
                    &c,
                )?;
                l.land(yb, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                for (from, to) in halves.into_iter().zip(outs) {
                    let v = l.read(from)?.f32(l.f());
                    l.land(to, v)?;
                }
                let (x, pg, wg) = (l.read(deep_t)?, l.read(pg)?, l.read(wg)?);
                let v = conv::resample::unpatchify(
                    l.f(),
                    x,
                    pg,
                    [3, 2, 1],
                    wide.landing(),
                    wg,
                    [0, 0],
                )?;
                l.land(wide, v)
            })?;
            backend_xla::lower::lower(ctx, |l| {
                let (x, pg, wg) = (l.read(wide)?, l.read(pg)?, l.read(wg)?);
                let v =
                    conv::resample::patchify(l.f(), x, wg, [3, 2, 1], back.landing(), pg, [0, 0])?;
                l.land(back, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let none = vec![0.0; c_out];
    let want = conv_ref(
        &x, &clips, &w, &none, &conv, None, c_in, c_out, &clips, rows,
    );
    for y in outs {
        assert_close(&b.read_f32(y), &want, 5e-3, 5e-3);
    }
    let mut shuffled = vec![0.0f32; 84 * 2];
    for m in 0..84 {
        let (l, og) = lane_of(&whole, m).unwrap();
        let (t, h, w) = unravel(og, m - og[3]);
        let row = ravel(packed[l], t / 3, h / 2, w) as usize;
        for col in 0..2 {
            let at = col * 6 + (t % 3 * 2 + h % 2) as usize;
            shuffled[m as usize * 2 + col] = deep[row * 12 + at];
        }
    }
    assert_close(&b.read_f32(wide), &shuffled, 0.0, 0.0);
    assert_close(&b.read_f32(back), &deep, 0.0, 0.0);
}

/// A voxel attends its clip's, in bf16 and in f16: the host's answer, a row
/// of no clip zero.
#[test]
fn a_voxel_attends_its_clip_in_either_half() {
    use dtype::Dtype::{Bf16, F16, F32};
    let (rows, c, scale) = (17usize, 6usize, 0.4f32);
    let clips: [Clip; 2] = [[1, 2, 5, 0], [2, 1, 3, 10]];
    let [q, k, v] = [41, 42, 43].map(|seed| data(rows * c, seed));
    let mut b = Bench::new();
    let (r, w) = (rows as u32, c as u32);
    let grid = b.i32(2, 4, &flat(&clips));
    let short = [&q, &k, &v].map(|x| b.bf16(r, w, x));
    let half = [(); 3].map(|()| b.zeros(F16, r, w));
    let (y, y_half, back) = (b.zeros(Bf16, r, w), b.zeros(F16, r, w), b.zeros(F32, r, w));
    if !b
        .run(|ctx| {
            for (from, to) in short.into_iter().zip(half) {
                backend_xla::lower::lower(ctx, |l| {
                    let v = l.read(from)?.f32(l.f());
                    l.land(to, v)
                })?;
            }
            for ([q, k, v], o) in [(short, y), (half, y_half)] {
                backend_xla::lower::lower(ctx, |l| {
                    let (q, k, v) = (l.read(q)?, l.read(k)?, l.read(v)?);
                    let (g, segment) = (l.read(grid)?, poem_ir::VoxelSegment::Clip);
                    let to = o.landing();
                    let y = attn::voxel::attention(l.f(), q, k, v, g, segment, scale, to, 0)?;
                    l.land(o, y)
                })?;
            }
            backend_xla::lower::lower(ctx, |l| {
                let v = l.read(y_half)?.f32(l.f());
                l.land(back, v)
            })
        })
        .unwrap()
    {
        return;
    }
    let mut want = vec![0.0f32; rows * c];
    for clip in clips {
        let held = clip[3] as usize..(clip[3] + clip[0] * clip[1] * clip[2]) as usize;
        for row in held.clone() {
            let score = |key: usize| -> f64 {
                let dot: f32 = (0..c).map(|i| q[row * c + i] * k[key * c + i]).sum();
                f64::from(dot * scale).exp()
            };
            let sum: f64 = held.clone().map(score).sum();
            for i in 0..c {
                let mixed: f64 = held
                    .clone()
                    .map(|key| score(key) * f64::from(v[key * c + i]))
                    .sum();
                want[row * c + i] = (mixed / sum) as f32;
            }
        }
    }
    assert_close(&b.read_f32(y), &want, 1e-3, 5e-3);
    assert_close(&b.read_f32(back), &want, 5e-4, 1e-3);
}
