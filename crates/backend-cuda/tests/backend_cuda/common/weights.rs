//! A fixture's planes, held on the host as well as written for the card.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use checkpoint::contract::ModelContract;
use checkpoint::file::emit::{self, Object};
use checkpoint::layout::Records;
use poem::{Dtype, Platform, Trace};

use super::{Lcg, bf16, bf16_bits, f16};

pub struct Weights {
    pub planes: BTreeMap<String, (Vec<u64>, Vec<f32>)>,
    /// The planes the trace states f16, held at f16; the rest are bf16.
    f16: BTreeSet<String>,
}

impl Weights {
    pub fn random(trace: &Trace, seed: u64) -> Weights {
        let mut rng = Lcg::seeded(seed);
        let mut planes = BTreeMap::new();
        let mut f16s = BTreeSet::new();
        for param in &trace.params {
            let shape: Vec<u64> = param.shape.clone();
            let count: u64 = shape.iter().product();
            let fan_in = shape.last().copied().unwrap_or(1) as f32;
            let scale = 1.0 / fan_in.sqrt();
            let half = param.dtype == Dtype::F16;
            let held = |v: f32| if half { f16(v) } else { bf16(v) };
            let values: Vec<f32> = (0..count).map(|_| held(rng.wide() * scale)).collect();
            if half {
                f16s.insert(param.name.clone());
            }
            planes.insert(param.name.clone(), (shape, values));
        }
        Weights { planes, f16: f16s }
    }

    pub fn get(&self, name: &str) -> &[f32] {
        let plane = self.planes.get(name);
        &plane.unwrap_or_else(|| panic!("no plane {name}")).1
    }

    pub fn write(&self, dir: &Path) -> PathBuf {
        let path = dir.join("model.zt");
        let planes: Vec<(&String, &Vec<u64>, ztensor::Leaf, Vec<u8>)> = (self.planes.iter())
            .map(|(name, (shape, values))| {
                let values = values.iter();
                let (leaf, bytes) = if self.f16.contains(name) {
                    let bits = values.map(|&v| half::f16::from_f32(v).to_bits());
                    let bytes = bits.flat_map(u16::to_le_bytes).collect();
                    (ztensor::Leaf::F16, bytes)
                } else {
                    let bytes = values.flat_map(|&v| bf16_bits(v).to_le_bytes()).collect();
                    (ztensor::Leaf::BF16, bytes)
                };
                (name, shape, leaf, bytes)
            })
            .collect();
        let objects: Vec<Object<'_>> = (planes.iter())
            .map(|(name, shape, leaf, raw)| Object::leaf(name, (*shape).clone(), *leaf, raw))
            .collect();
        emit::write(
            &path,
            &Records::canonical(),
            &Default::default(),
            4096,
            &objects,
            |o, p, _| panic!("{o}/{p} is not streamed here"),
        )
        .expect("the artifact writes");
        path
    }
}

pub fn contract_for(trace: &Trace, path: &Path) -> Result<ModelContract, String> {
    let source = ztensor_compat::index(path).map_err(|why| why.to_string())?;
    poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .map_err(|why| why.to_string())
}

pub fn matmul_bf16(x: &[f32], rows: usize, k: usize, w: &[f32], n: usize) -> Vec<f32> {
    let mut y = vec![0f32; rows * n];
    for r in 0..rows {
        for c in 0..n {
            let mut acc = 0f32;
            for i in 0..k {
                acc = x[r * k + i].mul_add(w[c * k + i], acc);
            }
            y[r * n + c] = bf16(acc);
        }
    }
    y
}

pub fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 4.0e-2 * w.abs().max(1.0),
            "{what} at {i}: device {g} against host {w}"
        );
    }
}
