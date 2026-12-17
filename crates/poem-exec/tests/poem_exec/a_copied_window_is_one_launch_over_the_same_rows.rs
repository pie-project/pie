use std::collections::HashMap;

use poem::Platform;
use poem_compiler::{Budget, CompiledModel, DeviceProfile, Lowering, Region, compile};
use poem_exec::KernelError;
use poem_exec::dispatch::{
    DispatchAttn, DispatchCollective, DispatchConv, DispatchElemwise, DispatchFused,
    DispatchGather, DispatchLinear, DispatchSampling, DispatchSsm,
};
use poem_exec::fire::{
    EventId, Filter, FireDescriptor, Lane, Serve, Sink, compose, fallback, walk,
};
use poem_ir::{
    Attn, Collective, Conv, Elemwise, Gather, Linear, Operands, Operation, Sampling, Ssm, Trace,
};

/// A deployment whose bake, as Metal states it, withdraws masks a copy
/// carries, over both a prepare and a capture region. (Qwen3.5's withdrawn
/// masks write rows no copy scatters back: they split at every bucket.)
const DEPLOYMENT: &str = "gemma4(size=e2b)-bf16-kv-bf16";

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

struct MockDispatch {
    at: HashMap<usize, u32>,
    seen: Vec<u32>,
    copies: bool,
    moved: Vec<(u32, &'static str)>,
}

impl MockDispatch {
    fn new(trace: &Trace, copies: bool) -> MockDispatch {
        MockDispatch {
            at: trace
                .nodes
                .iter()
                .enumerate()
                .map(|(j, node)| (payload(&node.op), j as u32))
                .collect(),
            seen: Vec::new(),
            copies,
            moved: Vec::new(),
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
impl DispatchFused for MockDispatch {}

impl DispatchConv for MockDispatch {
    fn dispatch(&mut self, op: &Conv) -> Result<(), KernelError> {
        self.note(op)
    }
}

impl Serve for MockDispatch {
    fn copies(&self, _region: &Region) -> bool {
        self.copies
    }

    fn gather(&mut self, region: &Region) -> Result<(), KernelError> {
        self.moved.push((region.nodes.start, "gather"));
        Ok(())
    }

    fn scatter(&mut self, region: &Region) -> Result<(), KernelError> {
        self.moved.push((region.nodes.start, "scatter"));
        Ok(())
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

fn deployment() -> (Trace, CompiledModel) {
    let mut trace = poem_compiler::catalog::deployment(DEPLOYMENT)
        .unwrap_or_else(|| panic!("`{DEPLOYMENT}` is in the catalog"))
        .trace(Platform::Metal);
    poem_compiler::regime::desugar_with_defaults(&mut trace, &[])
        .expect("regime desugar restores the decode/prefill axis");
    let compiled = compile(&trace, &budget(), &DeviceProfile::default())
        .unwrap_or_else(|refusal| panic!("`{DEPLOYMENT}` bakes: {refusal:?}"));
    (trace, compiled)
}

/// Three one-row lanes of three classes whose composition leaves some window
/// in pieces, each piece one the table copies at the fire's bucket.
fn fragmenting(compiled: &CompiledModel) -> Vec<Lane> {
    let n = compiled.classes.classes.len();
    let lanes = |picked: [usize; 3]| -> Vec<Lane> {
        picked
            .iter()
            .map(|&class| Lane::new(compiled.classes.classes[class].word(), 1))
            .collect()
    };
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                if a == b || b == c || a == c {
                    continue;
                }
                let picked = lanes([a, b, c]);
                let Ok(composition) = compose(compiled, &budget(), &picked) else {
                    continue;
                };
                let Some(bucket) = budget()
                    .buckets
                    .iter()
                    .position(|&rows| rows == composition.bucket())
                else {
                    continue;
                };
                let descriptor = FireDescriptor::of(&composition);
                let fragmented: Vec<&Region> = compiled
                    .template()
                    .iter()
                    .filter(|region| descriptor.spans(&region.mask).len() > 1)
                    .collect();
                if !fragmented.is_empty()
                    && fragmented.iter().all(|region| {
                        fallback::copies(
                            compiled,
                            poem_ir::RowAxis::Tokens,
                            &region.mask,
                            bucket as u32,
                        )
                    })
                {
                    return picked;
                }
            }
        }
    }
    panic!("no three classes of `{DEPLOYMENT}` leave a window in pieces")
}

fn fire(
    trace: &Trace,
    compiled: &CompiledModel,
    lanes: &[Lane],
    copies: bool,
) -> (Runs, MockDispatch) {
    let composition = compose(compiled, &budget(), lanes).expect("the fire composes");
    let descriptor = FireDescriptor::of(&composition);
    let mut dispatch = MockDispatch::new(trace, copies);
    let mut runs = Runs::default();
    walk(
        trace,
        compiled,
        &descriptor,
        &mut dispatch,
        &mut runs,
        Filter::default(),
    )
    .expect("the fire walks");
    (runs, dispatch)
}

#[test]
fn a_copied_window_is_one_launch_over_the_same_rows_every_case() {
    a_copied_window_costs_one_launch_where_a_split_one_costs_its_runs();
    the_schedule_builder_takes_the_same_answer_as_the_consumers_that_read_it();
}

fn a_copied_window_costs_one_launch_where_a_split_one_costs_its_runs() {
    let (trace, compiled) = deployment();
    let lanes = fragmenting(&compiled);

    let composition = compose(&compiled, &budget(), &lanes).expect("three lanes compose");
    assert_eq!(
        composition.present().len(),
        3,
        "three classes stand in the fire"
    );
    let bucket = budget()
        .buckets
        .iter()
        .position(|&rows| rows == composition.bucket())
        .expect("the fire lands in the lattice") as u32;
    let descriptor = FireDescriptor::of(&composition);

    let fragmented: Vec<usize> = compiled
        .template()
        .iter()
        .enumerate()
        .filter(|(_, region)| descriptor.spans(&region.mask).len() > 1)
        .map(|(at, _)| at)
        .collect();
    assert!(
        !fragmented.is_empty(),
        "no window of this composition is in pieces, so this gate fires an ordinary fire",
    );
    let copied: Vec<usize> = fragmented
        .iter()
        .copied()
        .filter(|&at| {
            fallback::copies(
                &compiled,
                poem_ir::RowAxis::Tokens,
                &compiled.template()[at].mask,
                bucket,
            )
        })
        .collect();
    assert_eq!(
        copied, fragmented,
        "at bucket {bucket} the table asks for a copy on some fragmented windows and \
         not others, and this file's premise is that it asks for one on all of them",
    );

    let (split, split_dispatch) = fire(&trace, &compiled, &lanes, false);
    let (copy, copy_dispatch) = fire(&trace, &compiled, &lanes, true);

    for (at, region) in compiled.template().iter().enumerate() {
        let runs = descriptor.spans(&region.mask).len().max(1) as u32;
        assert_eq!(
            split.per_region[at], runs,
            "region {at} ({:?}) split into the wrong number of launches",
            region.nodes,
        );
        let want = if fragmented.contains(&at) { 1 } else { runs };
        assert_eq!(
            copy.per_region[at], want,
            "region {at} ({:?}) costs {} launches under a copy",
            region.nodes, copy.per_region[at],
        );
    }
    let (split_launches, copy_launches) = (
        split.per_region.iter().sum::<u32>(),
        copy.per_region.iter().sum::<u32>(),
    );
    let saved: u32 = split_launches - copy_launches;
    assert!(
        saved > 0,
        "the copy saved no launch at all: {} fragmented regions, {split_launches} launches \
         split against {copy_launches} copied",
        fragmented.len(),
    );

    let mut want: Vec<(u32, &str)> = Vec::new();
    for &at in &fragmented {
        let node = compiled.template()[at].nodes.start;
        want.push((node, "gather"));
        want.push((node, "scatter"));
    }
    assert_eq!(copy_dispatch.moved, want);
    assert!(
        split_dispatch.moved.is_empty(),
        "a split moved rows, and the whole point of a split is that it does not",
    );

    let split_counts = split_dispatch.counts();
    let copy_counts = copy_dispatch.counts();
    assert_eq!(
        split_counts.len(),
        copy_counts.len(),
        "the two walks dispatched different node SETS",
    );
    for (node, ran) in &copy_counts {
        let region = compiled
            .template()
            .iter()
            .position(|region| region.nodes.contains(node))
            .expect("every dispatched node stands in a region");
        let want = if fragmented.contains(&region) {
            1
        } else {
            split_counts[node]
        };
        assert_eq!(*ran, want, "node {node} of region {region}");
    }
}

fn the_schedule_builder_takes_the_same_answer_as_the_consumers_that_read_it() {
    let (_, compiled) = deployment();
    let lanes = fragmenting(&compiled);
    let composition = compose(&compiled, &budget(), &lanes).expect("three lanes compose");
    let bucket = budget()
        .buckets
        .iter()
        .position(|&rows| rows == composition.bucket())
        .expect("the fire lands in the lattice") as u32;
    let descriptor = FireDescriptor::of(&composition);

    let mut prepare = 0usize;
    let mut capture = 0usize;
    for region in compiled.template() {
        if descriptor.spans(&region.mask).len() < 2 {
            continue;
        }
        assert!(
            fallback::copies(&compiled, poem_ir::RowAxis::Tokens, &region.mask, bucket),
            "region {:?} is in pieces and takes a different answer from its own mask",
            region.nodes,
        );
        match region.phase {
            poem_compiler::Phase::Prepare => prepare += 1,
            poem_compiler::Phase::Capture => capture += 1,
        }
    }
    assert!(
        prepare > 0 && capture > 0,
        "this fire fragments {prepare} prepare and {capture} capture regions, and the \
         claim is about a builder and its readers being both",
    );

    for region in compiled.template() {
        if region.phase != poem_compiler::Phase::Prepare {
            continue;
        }
        if descriptor.spans(&region.mask).len() < 2 {
            continue;
        }
        assert!(
            fallback::answers(&compiled, poem_ir::RowAxis::Tokens, region.nodes.clone()).is_empty(),
            "P4 wrote a row for a prepare region, and this test's reason to exist \
             was that it does not",
        );
    }
}

impl poem_exec::DispatchProbe for MockDispatch {}
