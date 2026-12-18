use std::collections::{BTreeMap, HashMap};

use poem::Platform;
use poem_compiler::{Budget, CompiledModel, DeviceProfile, FamilyCosts, Lowering, Region, compile};
use poem_exec::KernelError;
use poem_exec::dispatch::{
    DispatchAttn, DispatchCollective, DispatchConv, DispatchElemwise, DispatchFused,
    DispatchGather, DispatchLinear, DispatchSampling, DispatchSsm,
};
use poem_exec::fire::{EventId, Filter, FireDescriptor, Lane, Sink, compose, walk};
use poem_ir::{
    Attn, Collective, Conv, Elemwise, Gather, Linear, Operands, Operation, Sampling, Ssm, Trace,
};

/// Served with its MTP head, whose drafted rows are a class bit of their
/// own: the classes it resolves are those of the plain model twice over.
const DEPLOYMENT: &str = "qwen35(drafter=mtp,size=d0p8b)-mtp-bf16-kv-bf16";

const CORRECTION: &str = "fused.lora_shrink_expand";

fn budget() -> Budget {
    Budget {
        max_lanes: 256,
        max_tokens: 8192,
        buckets: vec![
            1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
        ],
        max_adapters: 8,
        readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
    }
}

fn trace() -> Trace {
    let mut trace = poem_compiler::catalog::deployment(DEPLOYMENT)
        .unwrap_or_else(|| panic!("`{DEPLOYMENT}` is in the catalog"))
        .trace(Platform::Cuda);
    poem_compiler::regime::desugar_with_defaults(&mut trace, &[])
        .expect("regime desugar restores the decode/prefill axis");
    let catalog =
        poem_compiler::kernels::builtin_catalog("cuda").filtered(|spec| spec.symbol == CORRECTION);
    poem_compiler::fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new())
}

fn bake(trace: &Trace, profile: &DeviceProfile) -> CompiledModel {
    compile(trace, &budget(), profile).unwrap_or_else(|why| panic!("`{DEPLOYMENT}` bakes: {why:?}"))
}

fn split_arm() -> DeviceProfile {
    let base = DeviceProfile::default();
    DeviceProfile {
        family_us: FamilyCosts {
            linear: 1.0,
            ..base.family_us
        },
        ..base
    }
}

fn grouped_arm() -> DeviceProfile {
    DeviceProfile {
        grouped: vec![CORRECTION.to_string()],
        ..DeviceProfile::default()
    }
}

fn corrections(trace: &Trace) -> Vec<u32> {
    trace
        .covers
        .iter()
        .filter(|cover| {
            cover
                .candidates
                .iter()
                .any(|cand| cand.call.as_ref().is_some_and(|c| c.symbol == CORRECTION))
        })
        .map(|cover| cover.span.start)
        .collect()
}

fn one_lane_per_class(compiled: &CompiledModel) -> Vec<Lane> {
    compiled
        .classes
        .classes
        .iter()
        .map(|class| {
            let decode = class.word() & 1 == 1;
            Lane::new(class.word(), if decode { 1 } else { 3 })
        })
        .collect()
}

fn fire(compiled: &CompiledModel, lanes: &[Lane]) -> FireDescriptor {
    FireDescriptor::of(&compose(compiled, &budget(), lanes).expect("the lanes compose"))
}

struct MockDispatch {
    at: HashMap<usize, u32>,
    seen: Vec<u32>,
}

impl MockDispatch {
    fn new(trace: &Trace) -> MockDispatch {
        MockDispatch {
            at: trace
                .nodes
                .iter()
                .enumerate()
                .map(|(j, node)| (payload(&node.op), j as u32))
                .collect(),
            seen: Vec::new(),
        }
    }

    fn counts(&self) -> HashMap<u32, usize> {
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for &node in &self.seen {
            *counts.entry(node).or_default() += 1;
        }
        counts
    }

    fn note<T: Operands>(&mut self, op: &T) -> Result<(), KernelError> {
        let node = *self
            .at
            .get(&address(op))
            .expect("every dispatched op is a node of the plan the mock was built from");
        self.seen.push(node);
        Ok(())
    }
}

fn address<T>(value: &T) -> usize {
    std::ptr::from_ref(value).cast::<()>() as usize
}

fn payload(op: &Operation) -> usize {
    match op {
        Operation::Attn(op) => address(op),
        Operation::Linear(op) => address(op),
        Operation::Elemwise(op) => address(op),
        Operation::Gather(op) => address(op),
        Operation::Collective(op) => address(op),
        Operation::Sampling(op) => address(op),
        Operation::Ssm(op) => address(op),
        Operation::Conv(op) => address(op),
        Operation::Extern(op) => address(op),
    }
}

impl poem_exec::fire::fallback::Serve for MockDispatch {}

impl DispatchAttn for MockDispatch {
    fn dispatch(&mut self, op: &Attn) -> Result<(), KernelError> {
        self.note(op)
    }
}
impl DispatchLinear for MockDispatch {
    fn dispatch(&mut self, op: &Linear) -> Result<(), KernelError> {
        self.note(op)
    }
}
impl DispatchElemwise for MockDispatch {
    fn dispatch(&mut self, op: &Elemwise) -> Result<(), KernelError> {
        self.note(op)
    }
}
impl DispatchGather for MockDispatch {
    fn dispatch(&mut self, op: &Gather) -> Result<(), KernelError> {
        self.note(op)
    }
}
impl DispatchSsm for MockDispatch {
    fn dispatch(&mut self, op: &Ssm) -> Result<(), KernelError> {
        self.note(op)
    }
}

impl DispatchSampling for MockDispatch {
    fn dispatch(&mut self, op: &Sampling) -> Result<(), KernelError> {
        self.note(op)
    }
}

impl DispatchCollective for MockDispatch {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError> {
        self.note(op)
    }
}
impl DispatchFused for MockDispatch {
    fn cover(
        &mut self,
        _trace: &Trace,
        cover: &poem_ir::Cover,
        _rows: u32,
    ) -> Result<bool, KernelError> {
        if cover
            .candidates
            .iter()
            .any(|cand| cand.call.as_ref().is_some_and(|c| c.symbol == CORRECTION))
        {
            self.seen.push(cover.span.start);
            return Ok(true);
        }
        Ok(false)
    }
}

impl DispatchConv for MockDispatch {
    fn dispatch(&mut self, op: &Conv) -> Result<(), KernelError> {
        self.note(op)
    }
}

#[derive(Default)]
struct Runs {
    per_region: Vec<u32>,
}

impl Sink for Runs {
    fn region_begin(&mut self, _region: &Region) {
        self.per_region.push(0);
    }
    fn region_end(&mut self, _region: &Region) {}
    fn run(&mut self, run: u32, runs: u32) {
        let held = self
            .per_region
            .last_mut()
            .expect("a run is always announced inside a region");
        assert_eq!(*held, run, "runs arrive in order, from zero");
        *held = run + 1;
        assert!(run < runs, "run {run} of {runs}");
    }
    fn cond_begin(&mut self, _lowering: &Lowering) {}
    fn cond_arm(&mut self, _arm: u8) {}
    fn cond_end(&mut self) {}
    fn fork(&mut self, _event: EventId) {}
    fn join(&mut self, _event: EventId) {}
}

fn walked(
    trace: &Trace,
    compiled: &CompiledModel,
    lanes: &[Lane],
) -> (HashMap<u32, usize>, Vec<u32>) {
    let descriptor = fire(compiled, lanes);
    let mut dispatch = MockDispatch::new(trace);
    let mut runs = Runs::default();
    walk(
        trace,
        compiled,
        &descriptor,
        &mut dispatch,
        &mut runs,
        Filter::default(),
    )
    .expect("a fragmented fire walks");
    (dispatch.counts(), runs.per_region)
}

#[test]
fn the_grouped_arm_pays_one_launch_where_the_split_arm_pays_r() {
    let trace = trace();
    let corrections = corrections(&trace);
    assert!(!corrections.is_empty(), "the deployment states corrections");

    let split = bake(&trace, &split_arm());
    let grouped = bake(&trace, &grouped_arm());
    let lanes = one_lane_per_class(&split);
    // The attention mask is per-lane data, no class bit: the classes the
    // deployment resolves are the maskless ones.
    assert_eq!(lanes.len(), 16, "`{DEPLOYMENT}` resolves 16 classes");

    let descriptor = fire(&split, &lanes);
    let mask = split
        .template()
        .iter()
        .find(|region| region.nodes.clone().any(|node| corrections.contains(&node)))
        .map(|region| region.mask.clone())
        .expect("some region holds a correction");
    let r = descriptor.spans(&mask).len();
    assert!(
        r > 1,
        "this composition leaves the adapter window in one piece, so there is \
         nothing for `Grouped` to do and nothing for this test to compare",
    );

    let (split_counts, split_runs) = walked(&trace, &split, &lanes);
    let (grouped_counts, grouped_runs) = walked(&trace, &grouped, &lanes);

    for &node in &corrections {
        assert_eq!(
            split_counts.get(&node).copied().unwrap_or(0),
            r,
            "the split arm runs node {node} once per interval",
        );
        assert_eq!(
            grouped_counts.get(&node).copied().unwrap_or(0),
            1,
            "the grouped arm runs node {node} ONCE — a grouped answer that was \
             secretly still splitting would read {r} here",
        );
    }

    let region_of = |compiled: &CompiledModel| {
        compiled
            .template()
            .iter()
            .position(|region| region.nodes.clone().any(|node| corrections.contains(&node)))
            .expect("some region holds a correction")
    };
    assert_eq!(split_runs[region_of(&split)], r as u32);
    assert_eq!(grouped_runs[region_of(&grouped)], 1);

    let mut compared = 0usize;
    for (node, count) in &split_counts {
        if corrections.contains(node) {
            continue;
        }
        compared += 1;
        assert_eq!(
            grouped_counts.get(node).copied().unwrap_or(0),
            *count,
            "node {node} costs a different number of launches under the grouped bake",
        );
    }
    assert_eq!(
        split_runs.len(),
        grouped_runs.len(),
        "one template, two bakes"
    );
    assert!(
        compared > 0,
        "the plan has nodes besides its corrections — `{DEPLOYMENT}`, 32 classes in one fire: \
         adapter window = {r} intervals, correction launches {r} -> 1 per node over {} nodes",
        corrections.len(),
    );
}

impl poem_exec::DispatchProbe for MockDispatch {}
