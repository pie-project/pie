//! A region whose classes the class order parts, another class between them,
//! lies in several runs of a fire's rows and is run whole over each. A
//! value it leaves for a later one is not written over by the next run: no
//! other value of the region lies on its bytes, for the rows of the two may
//! differ in width.

use poem_compiler::arena::Placement;
use poem_compiler::testing::deployment;
use poem_compiler::{Budget, Budgets, DeviceProfile, VoxelLadder, compile_axes};
use poem_ir::{ClassSet, Def, Operands as _, Platform, ValueId};

#[test]
fn a_value_leaving_a_parted_region_shares_no_bytes_in_it() {
    let trace = deployment("flux3-bf16-kv-bf16").trace(Platform::Metal);
    let budgets = Budgets::of(Budget::new(6, 512)).with_voxels(VoxelLadder::new(8192, 6));
    let compiled = compile_axes(&trace, &budgets, &DeviceProfile::default()).expect("it compiles");
    let placements = &compiled.arena.placements;
    let held = |id: ValueId| {
        let mut at = id.0;
        while let Placement::Alias(to) = &placements[at as usize] {
            at = to.0;
        }
        match placements[at as usize] {
            Placement::Arena { offset, bytes, .. } => Some((at, offset..offset + bytes)),
            _ => None,
        }
    };
    let mut readers = vec![Vec::new(); trace.values.len()];
    for (at, node) in (0u32..).zip(&trace.nodes) {
        let mut read = Vec::new();
        node.op.inputs(&mut read);
        // (a merge is read through its arms)
        while let Some(id) = read.pop() {
            readers[id.0 as usize].push(at);
            if let Def::Merge(arms) = &trace.values[id.0 as usize].def {
                read.extend(arms.iter().map(|(arm, _)| *arm));
            }
        }
    }
    let every = ClassSet::of(0..compiled.classes.classes.len());
    let mut left = 0;
    for (at, region) in compiled.template().iter().enumerate() {
        // The stretches its classes lie in, where the fire holds every class.
        let order = (compiled.order_for(compiled.axis_of(at))).map(|order| {
            let order = order.class_order(&every);
            let own = order
                .iter()
                .map(|&class| region.mask.contains(usize::from(class)));
            own.collect::<Vec<bool>>()
        });
        let stretches = order.map_or(1, |own| {
            own.split(|own| !own).filter(|run| !run.is_empty()).count()
        });
        if stretches < 2 {
            continue;
        }
        let mut made = Vec::new();
        for node in region.nodes.clone() {
            trace.nodes[node as usize].op.outputs(&mut made);
        }
        let leaves = |id: &ValueId| {
            let mut read = readers[id.0 as usize].iter();
            read.any(|at| !region.nodes.contains(at))
        };
        for id in made.iter().filter(|id| leaves(id)) {
            let Some((own, bytes)) = held(*id) else {
                continue;
            };
            left += 1;
            for other in &made {
                let Some((at, over)) = held(*other) else {
                    continue;
                };
                assert!(
                    at == own || over.end <= bytes.start || bytes.end <= over.start,
                    "v{} lies on the bytes of v{}, which nodes {:?} leave to a later region",
                    other.0,
                    id.0,
                    region.nodes
                );
            }
        }
    }
    assert!(left > 0, "no region leaves a value");
}
