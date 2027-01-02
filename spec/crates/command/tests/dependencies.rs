use command::{Command, CommandGraph, Edge, KernelId};

#[test]
fn edges_order_commands_independently_of_vector_order() {
    let mut graph = CommandGraph {
        resources: vec![],
        commands: (0..4)
            .map(|_| Command::Call {
                kernel: KernelId(0),
                operands: vec![],
            })
            .collect(),
        dependencies: vec![Edge { from: 2, to: 0 }, Edge { from: 2, to: 1 }],
    };
    assert!(graph.acyclic());
    for (from, to) in [(0, 2), (3, 3), (4, 0), (0, u32::MAX)] {
        graph.dependencies.push(Edge { from, to });
        assert!(!graph.acyclic());
        graph.dependencies.pop();
    }
}
