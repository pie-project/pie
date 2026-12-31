//! Voxel attention over a head wider than 512 channels, whose answer a
//! device of 16 KiB of workgroup memory lands in rounds of its channels.

use super::pads::{fire, near};
use poem::ops::{attn, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows};

const CLIP: [u32; 3] = [1, 3, 5];
const ROWS: usize = 15;

/// Attention at `c` channels over one value, or over three (`apart`).
struct Wide {
    c: usize,
    apart: bool,
}

impl Wide {
    fn columns(&self) -> usize {
        if self.apart { 3 * self.c } else { self.c }
    }
}

impl ForwardHybrid for Wide {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let (c, grid) = (self.c as u32, inputs.grid());
        let x = inputs.input(
            "x",
            Dtype::Bf16,
            InputAxis::Voxel,
            self.columns() as u32,
            None,
        );
        let (q, k, v) = if self.apart {
            gather::split_qkv(&x, c, c)
        } else {
            (x.clone(), x.clone(), x)
        };
        let y = attn::voxel(&q, &k, &v, &grid, (c as f32).powf(-0.5)).expect("the attention");
        poem::output("y", &y, Some(&grid));
    }
}

/// Every row of the clip over every row of it.
fn reference(model: &Wide, x: &[f32]) -> Vec<f32> {
    let (c, wide) = (model.c, model.columns());
    let at = |row: usize, part: usize, channel: usize| {
        let part = if model.apart { part } else { 0 };
        f64::from(x[row * wide + part * c + channel])
    };
    let mut y = Vec::with_capacity(ROWS * c);
    for row in 0..ROWS {
        let scores: Vec<f64> = (0..ROWS)
            .map(|key| {
                let dot: f64 = (0..c).map(|i| at(row, 0, i) * at(key, 1, i)).sum();
                (dot * (c as f64).powf(-0.5)).exp()
            })
            .collect();
        let total: f64 = scores.iter().sum();
        y.extend((0..c).map(|i| {
            let sum: f64 = (0..ROWS).map(|key| scores[key] * at(key, 2, i)).sum();
            (sum / total) as f32
        }));
    }
    y
}

#[test]
fn a_head_wider_than_512_channels_answers_every_channel() {
    for c in [640, 1024, 1152] {
        for apart in [true, false] {
            let model = Wide { c, apart };
            // Eighths of [-1, 1), which a bf16 holds whole.
            let x: Vec<f32> = (0..ROWS * model.columns())
                .map(|n| ((n * 7 + n / 13 + n / 640) % 16) as f32 / 8.0 - 1.0)
                .collect();
            let Some(got) = fire(&model, None, [1, 2, 1], CLIP, &x) else {
                return;
            };
            let got = got.unwrap_or_else(|why| panic!("{c} channels, apart {apart}: {why}"));
            let want = reference(&model, &x);
            assert!(
                got.len() >= want.len(),
                "{c} channels: {} values",
                got.len()
            );
            near(&got, want);
        }
    }
}
