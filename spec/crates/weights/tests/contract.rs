//! These checks must run even when no container feature is enabled.
use dtype::{DType, Scalar};
use tensor::{Layout, Storage, TensorType};
use weights::{
    Contract, Definition, DestinationKind, Environment, Error, Expr, Input, Output, Partition,
    Placement, Schema, Snapshot, plan,
};

#[test]
fn split_q_but_replicate_kv_in_pairs() {
    let mut kv = Vec::new();
    for rank in 0..4 {
        let part = Partition { rank, world: 4 };
        let first = 2 * u64::from(rank);
        assert_eq!(part.share(8, 1), Ok(first..first + 2));
        kv.push(part.share(2, 2).unwrap());
    }
    assert_eq!(kv, [0..1, 0..1, 1..2, 1..2]);
    for (world, rank, replicas) in [(0, 0, 1), (4, 4, 1), (4, 0, 0), (4, 0, 3), (3, 0, 1)] {
        assert!(Partition { rank, world }.share(8, replicas).is_err());
    }
}

struct Unused;
impl Schema for Unused {
    fn snapshot(&self) -> Snapshot {
        Snapshot {
            owner: 5,
            generation: 7,
        }
    }
    fn describe(&self, _: &str) -> Result<Input, Error> {
        panic!("unexpected lookup")
    }
}

fn environment() -> Environment {
    Environment {
        revision: "cpu".into(),
        rank: 0,
        alignment: 4,
        actions: vec![command::Opcode::Copy],
        transforms: vec![],
        max_tile_bytes: 4096,
        scratch_limit: 0,
    }
}

fn output(name: &str) -> Output {
    Output {
        definition: Definition {
            name: name.into(),
            tensor: TensorType {
                element: DType::Scalar(Scalar::F32),
                shape: vec![2],
            },
            value: Expr::Src("q".into()),
        },
        layout: Layout {
            alignment_bytes: 4,
            storage: Storage::Planes(vec![]),
        },
        placement: Placement {
            rank: 0,
            destination: DestinationKind::Free,
        },
    }
}

#[test]
fn a_nested_cast_requires_conversion_even_if_the_output_type_matches() {
    let mut out = output("q");
    out.definition.value = Expr::Concat {
        axis: 0,
        parts: vec![Expr::Cast {
            input: Box::new(Expr::Src("q".into())),
            element: out.definition.tensor.element.clone(),
            rule: "exact".into(),
        }],
    };
    let contract = Contract {
        definitions: vec![],
        outputs: vec![out],
    };
    assert!(matches!(
        plan(&Unused, &contract, &environment()),
        Err(Error::InvalidContract(_))
    ));
}

#[test]
fn even_unused_private_arithmetic_requires_conversion() {
    let mut d = output("norm").definition;
    d.value = Expr::Sum {
        input: Box::new(d.value),
        axes: vec![0],
    };
    let contract = Contract {
        definitions: vec![d],
        outputs: vec![output("q")],
    };
    assert!(contract.check_preservation().is_err());
}

#[test]
fn repeated_values_are_legal_but_duplicate_names_and_wrong_ranks_are_not() {
    let mut c = Contract {
        definitions: vec![],
        outputs: vec![output("x"), output("y")],
    };
    assert!(c.check_preservation().is_ok());
    c.outputs[1].definition.name = "x".into();
    assert!(matches!(
        plan(&Unused, &c, &environment()),
        Err(Error::InvalidContract(_))
    ));
    c.outputs[1].definition.name = "y".into();
    c.outputs[1].placement.rank = 1;
    assert!(matches!(
        plan(&Unused, &c, &environment()),
        Err(Error::InvalidContract(_))
    ));
}

#[test]
fn expert_partition_wraps_and_keeps_repetitions() {
    let ep = Partition { world: 4, rank: 3 };
    let actual = (0..160).map(|i| ep.expert(512, 160, i).unwrap());
    assert!(actual.eq((480..512).chain(0..128)));
    assert_eq!(ep.expert(2, 5, 0), ep.expert(2, 5, 2));
    assert!(ep.expert(0, 5, 0).is_err());
    assert!(ep.expert(2, 5, 5).is_err());
}
