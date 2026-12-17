#![cfg(target_vendor = "apple")]
//! Inkling's relative-position bias (`linear.rel_bias`) answers its f64
//! reference: each row's heads' relative features against the profile bank,
//! one f32 a head and distance, at Inkling's shape and at the most relative
//! features a head the kernel holds, an extent short of a threadgroup's too;
//! and refuses a head of more features than that.

use crate::common::{bf16_bytes, bf16_round, vals};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::linear::rel_bias::{REL_D_MAX, rel_bias};
use poem_ir::Dtype;

#[test]
fn the_relative_bias_answers_its_host_reference() {
    let _device = crate::device_alone();
    let Ok(dev) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipes = Pipelines::new();
    // (rows, heads, d_rel, extent).
    for (rows, heads, d_rel, extent) in [
        (7usize, 16usize, 24usize, 1024usize),
        (3, 4, REL_D_MAX as usize, 300),
        (2, 3, 5, 40),
    ] {
        let r: Vec<f32> = vals(rows * heads * d_rel, 11)
            .into_iter()
            .map(bf16_round)
            .collect();
        let proj: Vec<f32> = vals(d_rel * extent, 29)
            .into_iter()
            .map(bf16_round)
            .collect();
        let upload = |bytes: &[u8]| {
            let mut buffer = Buffer::zeroed(&dev, bytes.len() as u64).expect("a plane");
            buffer.write(0, bytes).expect("upload");
            buffer
        };
        let planes = [
            upload(&bf16_bytes(&r)),
            upload(&bf16_bytes(&proj)),
            Buffer::zeroed(&dev, (rows * heads * extent * 4) as u64).expect("bias"),
        ];
        let at = |plane: usize, rows: usize, width: usize, dtype: Dtype| {
            let buffer = &planes[plane];
            let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
            Tensor::new(handle, rows as u32, width as u32, dtype)
        };
        let frame = dev.frame().expect("frame");
        rel_bias(
            &Sink::new(&dev, &frame, &pipes, &handles),
            at(0, rows, heads * d_rel, Dtype::Bf16),
            at(1, d_rel, extent, Dtype::Bf16),
            heads as u32,
            d_rel as u32,
            extent as u32,
            at(2, rows, heads * extent, Dtype::F32),
        )
        .expect("the bias fires");
        frame.commit().expect("commit");
        let bias = &planes[2];
        let raw = handles
            .read(
                handles.bind(bias, 0, bias.bytes()).expect("bind"),
                bias.bytes(),
            )
            .expect("read");
        let got: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        for row in 0..rows {
            for h in 0..heads {
                for d in 0..extent {
                    let (mut want, mut size) = (0.0f64, 0.0f64);
                    for j in 0..d_rel {
                        let product = f64::from(r[(row * heads + h) * d_rel + j])
                            * f64::from(proj[j * extent + d]);
                        want += product;
                        size += product.abs();
                    }
                    let actual = f64::from(got[(row * heads + h) * extent + d]);
                    assert!(
                        (actual - want).abs() <= 1e-5 * size + 1e-7,
                        "rows={rows} heads={heads} d_rel={d_rel} extent={extent} at ({row},{h},{d}): {actual} vs {want}"
                    );
                }
            }
        }
    }
    // A head of more features than the kernel holds is refused, not run short.
    let plane = Buffer::zeroed(&dev, 1 << 16).expect("a plane");
    let handle = handles.bind(&plane, 0, plane.bytes()).expect("bind");
    let d_rel = REL_D_MAX + 1;
    let frame = dev.frame().expect("frame");
    assert!(
        rel_bias(
            &Sink::new(&dev, &frame, &pipes, &handles),
            Tensor::new(handle, 1, d_rel, Dtype::Bf16),
            Tensor::new(handle, d_rel, 8, Dtype::Bf16),
            1,
            d_rel,
            8,
            Tensor::new(handle, 1, 8, Dtype::F32),
        )
        .is_err(),
        "a head of {d_rel} relative features is refused"
    );
}
