//! `ssm.dyn_conv` against a host reference, over whole fires and over the
//! windows two classes cut of one.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::ssm::RowSpan;
use backend_gpu::kernels_slang::ssm::dyn_conv::dyn_conv;
use poem_ir::Dtype;

use crate::gpu::{CSR_AT, Gpu, csr_at, lane_cuts, noise};

/// A conv's base taps and its shape.
pub struct Base<'a> {
    /// Side by side, tap by tap, a value a channel.
    pub taps_of: &'a [f32],
    pub side: usize,
    pub taps: usize,
    pub group: usize,
}

/// One lane's rows convolved: a channel of a row sums the rows from it back,
/// `taps` of them or as many as the lane has, each times the base's tap for
/// how far back it lies and the row's own tap of the channel's group. `coeff`
/// is a row's own taps, both sides', a value a group each.
pub fn reference(x: &[Vec<f32>], coeff: &[Vec<f32>], base: &Base<'_>) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for (r, row) in x.iter().enumerate() {
        let channels = row.len();
        let groups = channels / base.group;
        let mut landed = vec![0.0f64; channels];
        for back in (0..base.taps).filter(|&back| back <= r) {
            let tap = base.side * base.taps + back;
            for (c, sum) in landed.iter_mut().enumerate() {
                let shared = f64::from(base.taps_of[tap * channels + c]);
                let own = f64::from(coeff[r][tap * groups + c / base.group]);
                *sum += (shared + own) * f64::from(x[r - back][c]);
            }
        }
        out.push(landed);
    }
    out
}

fn rows_of(v: &[f32], width: usize) -> Vec<Vec<f32>> {
    v.chunks(width).map(<[f32]>::to_vec).collect()
}

#[test]
fn a_dyn_conv_answers_the_reference_window_by_window() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const HELD: f32 = -7.0;
    // Lanes of one row, of none, and of more rows than taps.
    let indptr = [0i32, 3, 4, 4, 11, 13];
    let rows = 13usize;
    // A block drafter's two taps in groups of 16; an odd width, whose rows
    // share words.
    for (channels, taps, group) in [(512usize, 2usize, 16usize), (35, 3, 5)] {
        let pitch = 2 * taps * (channels / group);
        let (x, x_v) = gpu.up(&noise(3, rows * channels));
        let (coeff, coeff_v) = gpu.up(&noise(5, rows * pitch));
        let (base, base_v) = gpu.up(&noise(7, 2 * taps * channels));
        let (x_v, coeff_v) = (rows_of(&x_v, channels), rows_of(&coeff_v, pitch));
        let plane = |buf, rows: usize, width: usize| {
            Tensor::new(buf, rows as u32, width as u32, Dtype::Bf16)
        };
        for side in [0usize, 1] {
            let shape = Base {
                taps_of: &base_v,
                side,
                taps,
                group,
            };
            let want: Vec<Vec<f64>> = indptr
                .windows(2)
                .map(|w| w[0] as usize..w[1] as usize)
                .flat_map(|lane| reference(&x_v[lane.clone()], &coeff_v[lane], &shape))
                .collect();
            for (cut, windows) in lane_cuts(&indptr).into_iter().enumerate() {
                for at in CSR_AT {
                    // The windows in the fire's order, and the later first.
                    for backwards in [false, true] {
                        let case = format!(
                            "{channels} channels, side {side}, cut {cut}, CSR at {at}, \
                             backwards {backwards}"
                        );
                        let (y, _) = gpu.up(&vec![HELD; (rows + 1) * channels]);
                        let mut order = windows.clone();
                        if backwards {
                            order.reverse();
                        }
                        let mut landed = vec![false; rows + 1];
                        for (row0, csr) in &order {
                            let span = RowSpan {
                                row0: *row0,
                                rows: csr[csr.len() - 1] as u32,
                            };
                            let csr = csr_at(&mut gpu, csr, at);
                            gpu.run(|c| {
                                dyn_conv(
                                    c,
                                    plane(x, rows, channels),
                                    csr,
                                    plane(coeff, rows, pitch),
                                    plane(base, 2 * taps, channels),
                                    side as u32,
                                    taps as u32,
                                    group as u32,
                                    plane(y, rows, channels),
                                    span,
                                )
                            });
                            landed[*row0 as usize..(row0 + span.rows) as usize].fill(true);
                            let got = gpu.down(y, (rows + 1) * channels);
                            for (at, got) in got.iter().enumerate() {
                                let (r, c) = (at / channels, at % channels);
                                let (want, bound) = if landed[r] {
                                    (want[r][c], want[r][c].abs() / 256.0 + 1e-5)
                                } else {
                                    (f64::from(HELD), 0.0)
                                };
                                assert!(
                                    (f64::from(*got) - want).abs() <= bound,
                                    "{case}: row {r}, channel {c}: {got}, not {want}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
