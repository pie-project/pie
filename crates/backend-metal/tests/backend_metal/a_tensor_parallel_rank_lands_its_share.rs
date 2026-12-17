#![cfg(target_vendor = "apple")]

//! A tensor-parallel rank lands its share of each cut weight off the whole
//! checkpoint: the plan a TP=2 projection declares is half of every cut
//! plane, and the load lands that half for its rank. It landed the whole
//! plane for every rank ("`embed` lands 311164928 bytes and the plan
//! declares 155582464"), so no Metal TP rank loaded.
//!
//! Runs off an imported Qwen3-0.6B (`PIE_METAL_QWEN3_ZT`, its `.metal.zt`):
//! the checkpoint's canonical planes, as `pie serve --tp-shards` reads them.
//! Skips without it.

use std::path::PathBuf;

use poem::Platform;
use poem_compiler::project::{MeshPlan, project_all_stages};

use super::a_scattered_pool_serves_the_same_logits::{Fixture, Load};

#[test]
fn a_tensor_parallel_rank_lands_its_share() {
    let _device = crate::device_alone();
    let Some(zt) = std::env::var_os("PIE_METAL_QWEN3_ZT").map(PathBuf::from) else {
        eprintln!("skipping: PIE_METAL_QWEN3_ZT names no imported Qwen3-0.6B");
        return;
    };
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let deployment = poem_compiler::catalog::deployments()
        .find(|d| d.name == "qwen3(size=0p6b)-bf16-kv-bf16")
        .expect("the deployment is listed");
    let rank_trace =
        project_all_stages(&deployment.trace(Platform::Metal), &MeshPlan::new(1, 2, 1))
            .expect("tp=2 projects")
            .into_iter()
            .next()
            .expect("a rank's trace")
            .trace;
    let source = ztensor::Source::open(&zt).expect("the checkpoint opens");
    let contract = poem::import::own_contract(&source, &rank_trace.params, 2, Platform::Metal)
        .expect("the plan reads its share of the planes");
    let fixture = Fixture::over(rank_trace, contract, zt);
    for rank in 0..2 {
        Load {
            context: 256,
            residency: backend_metal::ResidencyPlan::default().with_partition(rank, 2),
            ..Load::default()
        }
        .boot(&fixture)
        .unwrap_or_else(|why| panic!("rank {rank} of 2 lands its share: {why}"));
    }
}
