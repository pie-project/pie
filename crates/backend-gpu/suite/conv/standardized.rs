//! Rows standardized by a program's planes in f32, `(x - bias) * scale` as
//! the catalog's one launch: by every digit a plane holds.

use crate::backend::{self, Boot, Clips, Lane, Seated, Shell};
use poem::ops::elemwise;
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, Weight, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};

const CLIP: [u32; 3] = [1, 3, 5];
const ROWS: usize = 15;

struct Standardized {
    planes: [Weight; 2],
    width: usize,
    /// Whether it casts its planes, f32 as they are, to f32.
    cast: bool,
}

impl ForwardHybrid for Standardized {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let grid = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, self.width as u32, None);
        let [bias, scale] = [&self.planes[0], &self.planes[1]].map(|w| {
            let plane = inputs.recorder().weight_value(w);
            if self.cast {
                elemwise::cast(&plane, Dtype::F32)
            } else {
                plane
            }
        });
        let y = elemwise::mul(
            &elemwise::sub(&elemwise::cast(&x, Dtype::F32), &bias),
            &scale,
        );
        poem::output("y", &elemwise::cast(&y, Dtype::Bf16), Some(&grid));
    }
}

#[test]
fn a_programs_f32_planes_standardize_its_rows() {
    for width in [16, 3] {
        standardize(width, false);
        standardize(width, true);
    }
}

fn standardize(width: usize, cast: bool) {
    let device = crate::gpu::device_boot();
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-standardized-{width}-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("w.zt");
    // What is left of a one once most of it is taken off: digits a bf16
    // drops.
    let plane = |at: fn(f32) -> f32| (0..width).map(|c| at(c as f32)).collect::<Vec<_>>();
    let planes = [
        ("bias", plane(|c| 1.0 + (c - 7.5) / 8192.0)),
        ("scale", plane(|c| 1024.0 + c * 0.5)),
    ];
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    for (name, values) in &planes {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dims = vec![width as u64];
        (writer.add(*name, dims, ztensor::Leaf::F32, &bytes)).expect("the plane");
    }
    writer.finish().expect("the container closes");
    let model = Standardized {
        planes: planes
            .each_ref()
            .map(|(name, _)| Weight::sym(*name, [width as u64], Dtype::F32)),
        width,
        cast,
    };
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        let mut b = poem::import::Builder::new(&source, 1, backend::PLATFORM);
        for w in &model.planes {
            b.read_own(w).expect("the plane reads");
        }
        b.build().expect("the contract builds")
    };
    let mut shell = Shell::load(Boot {
        trace: trace_hybrid("standardized", &model, backend::PLATFORM),
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(4, 16),
        patches: None,
        voxels: Some(VoxelLadder::new(256, 4)),
        profile: None,
        page_size: 16,
        context: 64,
        declared: None,
        slots: 4,
        runahead: engine::runahead::Runahead::F1,
        device: &device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        check: None,
        places_programs: false,
    })
    .expect("the model loads");
    shell.open(0).expect("slot 0 opens");
    let payload: Vec<u8> = (0..ROWS * width)
        .flat_map(|_| ((1.0f32.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let lanes = [Seated {
        kv_less: true,
        ..Seated::of(Lane {
            slot: 0,
            word: 0,
            tokens: &[0],
        })
    }];
    let clips = [Clips {
        lane: 0,
        boxes: &[CLIP],
        payload: &payload,
        input: 0,
    }];
    let got = shell.fire_voxels(&lanes, &clips).expect("the fire runs");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(got.len() >= ROWS * width, "{} values", got.len());
    for (at, got) in got[..ROWS * width].iter().enumerate() {
        let c = at % width;
        let want = (1.0 - planes[0].1[c]) * planes[1].1[c];
        assert!(
            (got - want).abs() <= want.abs() / 128.0,
            "value {at} of rows of {width}, cast {cast}: {got}, not {want}"
        );
    }
}
