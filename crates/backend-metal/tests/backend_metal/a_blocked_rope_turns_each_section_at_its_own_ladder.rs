#![cfg(target_vendor = "apple")]

//! `elemwise.rope` by a grid's blocks on Metal (`MropeForm::Blocked`): each
//! section of a head's pairs turns by its own axis at a ladder of its own, a
//! pair half the turned columns apart, the columns past them untouched.

use crate::common::{bf16_bytes, bf16_floats, bf16_round};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::elemwise::rope_mrope;
use poem_ir::Dtype;

const ROWS: usize = 3;
const HEADS: usize = 2;
const HEAD: usize = 80;
const THETA: f32 = 1.0e4;

#[test]
fn a_blocked_rope_turns_each_section_at_its_own_ladder() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        eprintln!("not asked: no Metal device");
        return;
    };
    let (handles, pipelines) = (Handles::new(), Pipelines::new());
    let width = HEADS * HEAD;
    let positions: Vec<i32> = (0..ROWS * 3).map(|at| (at * 7 % 46) as i32).collect();
    let mut p = Buffer::zeroed(&device, (ROWS * 3 * 4) as u64).expect("positions");
    let bytes: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
    p.write(0, &bytes).expect("write positions");
    let hp = handles.bind(&p, 0, p.bytes()).expect("a handle");
    for sections in [[13u32, 13, 13], [0, 12, 28]] {
        let turned = 2 * sections.iter().sum::<u32>() as usize;
        let planes = [3usize, 5].map(|salt| {
            let held: Vec<f32> = (0..ROWS * width)
                .map(|at| bf16_round((at * at * salt % 997) as f32 / 498.0 - 1.0))
                .collect();
            let mut plane = Buffer::zeroed(&device, (held.len() * 2) as u64).expect("a plane");
            plane.write(0, &bf16_bytes(&held)).expect("write a plane");
            let handle = handles.bind(&plane, 0, plane.bytes()).expect("a handle");
            (plane, handle, held)
        });
        let [q, k] = [&planes[0], &planes[1]]
            .map(|(_, handle, _)| Tensor::new(*handle, ROWS as u32, width as u32, Dtype::Bf16));
        let at = Tensor::new(hp, ROWS as u32, 3, Dtype::I32);
        let frame = device.frame().expect("a frame");
        let sink = Sink::new(&device, &frame, &pipelines, &handles);
        rope_mrope::blocked(&sink, q, k, at, sections, turned as u32, HEAD as u32, THETA)
            .expect("the launch");
        frame.commit().expect("the commit");
        for (plane, handle, held) in &planes {
            let got = bf16_floats(&handles.read(*handle, plane.bytes()).expect("read a plane"));
            let mut want = held.clone();
            for (n, head) in want.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                let mut pair = 0;
                for (axis, &s) in sections.iter().enumerate() {
                    for j in 0..s {
                        let freq = THETA.powf(-(j as f32) / s as f32);
                        let by = positions[3 * (n / HEADS) + axis] as f32 * freq;
                        let (a, b) = (head[pair], head[pair + turned / 2]);
                        head[pair] = a * by.cos() - b * by.sin();
                        head[pair + turned / 2] = b * by.cos() + a * by.sin();
                        pair += 1;
                    }
                }
            }
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (got - want).abs() <= 1.5e-2,
                    "{sections:?} [{i}]: {got}, want {want}"
                );
            }
        }
    }
}
