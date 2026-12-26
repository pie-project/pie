#![cfg(target_vendor = "apple")]

//! A weight no walk reads, taken from where it lies in the serving file, is
//! checked against the file's digests at load: one changed byte refuses the
//! load by the weight's name, a dense weight mapped and a table seated.

use std::collections::BTreeMap;
use std::path::Path;

use checkpoint::file::emit::{self, Object};
use checkpoint::layout::Records;
use engine::Engine;
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops};

const WIDTH: u64 = 64;

struct Mini;

impl ForwardHybrid for Mini {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let sym = |name| Weight::sym(name, [WIDTH, WIDTH], Dtype::Bf16);
        let x = ops::gather::embed(&inputs.tokens(), &sym("embed"), WIDTH as u32);
        let x = ops::linear::matmul(&x, &sym("proj"));
        let x = ops::gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &x, None);
    }
}

fn write(path: &Path) {
    let raw: Vec<u8> = (0..WIDTH * WIDTH)
        .flat_map(|at| (0x3c00 + (at % 512) as u16).to_le_bytes())
        .collect();
    // Two objects of the same bytes would lie in one span.
    let other: Vec<u8> = raw.iter().rev().copied().collect();
    let leaf = |name, bytes| Object::leaf(name, vec![WIDTH, WIDTH], ztensor::Leaf::BF16, bytes);
    emit::write(
        path,
        &Records::canonical(),
        &Default::default(),
        4096,
        &[leaf("embed", &raw), leaf("proj", &other)],
        |o, p, _| panic!("{o}/{p} is not streamed here"),
    )
    .expect("the artifact writes");
}

#[test]
fn a_damaged_weight_read_where_it_lies_is_refused() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-damaged-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let load = |damaged: Option<&str>| {
        let path = dir.join(format!("{}.zt", damaged.unwrap_or("whole")));
        write(&path);
        if let Some(name) = damaged {
            let manifest = ztensor::read::manifest_of(&path).unwrap().unwrap();
            let at = manifest.objects[name].blob.offset as usize + 1000;
            let mut bytes = std::fs::read(&path).unwrap();
            bytes[at] ^= 1;
            std::fs::write(&path, bytes).unwrap();
        }
        let contract_for = super::a_refused_lane_is_refused_alone::contract_for;
        backend_metal::Metal::new(backend_metal::DeviceBoot::default(), contract_for)
            .load(LoadRequest {
                trace: poem::trace_hybrid("damaged", &Mini, Platform::Metal),
                checkpoint: Checkpoint::Path(path),
                budgets: Budgets {
                    max_lanes: 1,
                    max_tokens: 16,
                    buckets: vec![16],
                    max_adapters: 0,
                    page_size: 16,
                    max_context: 64,
                    context_from: Default::default(),
                    slots: 1,
                    max_patches: None,
                    max_images: None,
                    max_voxels: None,
                    max_clips: None,
                },
                residency: Residency {
                    device: engine::Allowance::WHOLE,
                    weights_held: true,
                    ..Residency::default()
                },
                ordinal: 0,
                frames_in_flight: 1,
                steps: Default::default(),
                contract: None,
            })
            .map(drop)
    };
    load(None).expect("the file as it was written loads");
    for name in ["embed", "proj"] {
        let why = load(Some(name)).expect_err("a changed byte").to_string();
        assert!(
            why.contains(&format!("block 0 of \"{name}\"")),
            "{name}: {why}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
