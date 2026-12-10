use alloc::vec::Vec;

use crate::plan::CompiledStage;

use super::fused::analyze_direct_argmax;
use super::validate::{second_party_region_supported, validate_generated_region};
use crate::codegen::op_view::{OpView, result_bases};

pub use eta_ir::artifact::{DirectArgmax, RegionAnalysis};

pub fn analyze_program(stages: &[CompiledStage]) -> Vec<RegionAnalysis> {
    let mut out = Vec::new();
    for (stage_index, stage) in stages.iter().enumerate() {
        let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
        let bases = result_bases(&ops);
        for (region_index, region) in stage.fused.regions.iter().enumerate() {
            let direct = analyze_direct_argmax(stage, region, &bases);
            let mut records = Vec::new();
            for node in 0..direct.intrinsic.len() {
                let output = direct.intrinsic[node];
                if output != u16::MAX {
                    records.push(DirectArgmax {
                        node: node as u32,
                        source_value: direct.source_value[node],
                        output,
                        requires_single_row: direct.requires_single_row[node] != 0,
                    });
                }
            }
            let skipped: Vec<u32> = direct
                .skipped
                .iter()
                .enumerate()
                .filter(|&(_, &flag)| flag != 0)
                .map(|(node, _)| node as u32)
                .collect();

            out.push(RegionAnalysis {
                stage_index: stage_index as u32,
                region_index: region_index as u32,
                second_party_supported: second_party_region_supported(stage, region),
                generated_valid: validate_generated_region(stage, region).is_ok(),
                direct_argmax: records,
                skipped,
            });
        }
    }
    out
}
