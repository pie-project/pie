#![cfg(target_vendor = "apple")]
//! An attention's rows rescaled by its sinks (`fused.sink`, one a head every
//! row shares; `fused.sink_rows`, Inkling 2's, each row's own) answer the
//! host's chain of the composite (`sink` / `ops.attn.sink_rows`): each head's
//! rows times `sigmoid(lse · ln 2 − sink)` where its log-sum-exp is finite,
//! kept where it is not, rounded once to bf16, within a bf16 ulp.

use crate::common::{bytes, f32s, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::{Tensor, attn};
use poem_ir::Dtype;

fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

#[test]
fn the_sink_rescale_answers_its_host_chain() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    let (d, heads) = (128usize, 24usize);
    for (rows, per_row) in [(7usize, false), (7, true), (1, false)] {
        let o = vals(rows * heads * d, 11);
        let mut lse: Vec<f32> = vals(rows * heads, 23).iter().map(|x| x * 6.0).collect();
        // A head whose row attended to nothing keeps its rows.
        lse[(rows - 1) * heads + 3] = f32::INFINITY;
        let sinks = vals(if per_row { rows * heads } else { heads }, 37);
        let upload = |v: &[u8]| {
            let mut b = Buffer::zeroed(&dev, v.len() as u64).unwrap();
            b.write(0, v).unwrap();
            b
        };
        let ob = upload(&bytes(&o));
        let lb = upload(
            &lse.iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let sb = upload(&bytes(&sinks));
        let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).unwrap();
        let tensor =
            |b: &Buffer, r: usize, c: usize, t: Dtype| Tensor::new(bind(b), r as u32, c as u32, t);
        let frame = dev.frame().unwrap();
        attn::sink(
            &Sink::new(&dev, &frame, &pipes, &handles),
            tensor(&ob, rows, heads * d, Dtype::Bf16),
            tensor(&lb, rows, heads, Dtype::F32),
            tensor(&sb, if per_row { rows } else { 1 }, heads, Dtype::Bf16),
            d as u32,
        )
        .unwrap();
        frame.commit().unwrap();
        let got = f32s(&handles.read(bind(&ob), ob.bytes()).unwrap());
        for t in 0..rows {
            for h in 0..heads {
                let l = lse[t * heads + h];
                let s = sinks[if per_row { t * heads + h } else { h }];
                let r = if l.abs() < 3.0e38 {
                    1.0 / (1.0 + (-(l * std::f32::consts::LN_2 - s)).exp())
                } else {
                    1.0
                };
                for j in 0..d {
                    let at = (t * heads + h) * d + j;
                    let want = bf16_bits(o[at] * r);
                    let have = bf16_bits(got[at]);
                    assert!(
                        want.abs_diff(have) <= 1,
                        "rows={rows} per_row={per_row} row {t} head {h} col {j}: {} vs {}",
                        got[at],
                        o[at] * r
                    );
                }
            }
        }
    }
}
