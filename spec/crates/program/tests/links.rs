use command::{Access, Command, CommandGraph, KernelId, Operand, Slot, View};
use program::*;
use std::sync::Arc;
use target::{Target, cpu};

#[test]
fn two_calls_share_one_trusted_revision_with_all_backing_reads() {
    let target = Arc::new(Target {
        driver: None,
        toolchain: None,
        libraries: vec![],
        installed: vec![target::Implementation {
            id: Revision {
                name: "lookup".into(),
                revision: "1".into(),
            },
            mode: "native".into(),
            scratch_bound: 0,
            persistent_bound: 0,
        }],
        architecture: target::Architecture::Cpu(cpu::Target::Aarch64 {
            neon: true,
            dot_product: false,
            bf16: false,
            sve_bits: None,
        }),
    });
    let parameter = Parameter {
        representation: Representation::Bytes,
        access: Access::Read,
        placement: Placement::Accessible,
        alignment: 8,
        min_bytes: 8,
    };
    let entry = Entry {
        id: Revision {
            name: "lookup".into(),
            revision: "1".into(),
        },
        parameters: vec![parameter; 2],
        indirect_reads: vec![(0, 1)],
        allowed_overlap: vec![],
        rule: "lookup".into(),
    };
    let image = || Kernel {
        entry: entry.clone(),
        target: target.clone(),
        image: Image::Installed,
        arguments: vec![Argument::Window {
            operands: vec![0],
            alignment: 8,
        }],
        scratch_bytes: 0,
    };
    let call = || Command::Call {
        kernel: KernelId(0),
        operands: vec![
            Operand::Read(View::Whole(Slot(0))),
            Operand::Read(View::Whole(Slot(1))),
        ],
    };
    let mut graph = CommandGraph {
        dependencies: vec![],
        commands: vec![call(), call()],
        resources: vec![],
    };
    let installed = std::slice::from_ref(&entry);
    assert!(links(&graph, &[image()], &target, installed));
    assert!(!links(&graph, &[], &target, installed));
    assert!(!links(&graph, &[image(), image()], &target, installed));
    assert!(!links(&graph, &[image()], &target, &[]));
    if let Command::Call { kernel, .. } = &mut graph.commands[1] {
        *kernel = KernelId(1);
    }
    assert!(!links(&graph, &[image()], &target, installed));
    graph.commands[1] = call();
    let mut changed = (*target).clone();
    changed.driver = Some(Revision {
        name: "driver".into(),
        revision: "2".into(),
    });
    assert!(!links(&graph, &[image()], &changed, installed));

    let mut bounded = image();
    Arc::make_mut(&mut bounded.target).installed[0].scratch_bound = 64;
    let actual = bounded.target.clone();
    assert!(!links(
        &graph,
        std::slice::from_ref(&bounded),
        &actual,
        installed
    ));
    bounded.scratch_bytes = 64;
    assert!(links(&graph, &[bounded], &actual, installed));

    let mut stale = image();
    stale.entry.id.revision = "2".into();
    assert!(!links(&graph, &[stale], &target, installed));
    if let Command::Call { operands, .. } = &mut graph.commands[1] {
        operands[1] = Operand::Write(View::Whole(Slot(1)))
    }
    assert!(!links(&graph, &[image()], &target, installed));
    if let Command::Call { operands, .. } = &mut graph.commands[1] {
        operands.pop();
    }
    assert!(!links(&graph, &[image()], &target, installed));
}
