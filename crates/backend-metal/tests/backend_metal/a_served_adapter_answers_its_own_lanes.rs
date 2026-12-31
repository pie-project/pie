//! Lanes of two adapters a load serves, and one of none, in one fire: each
//! answers what the `backend-cpu` oracle answers it alone. The second adapter
//! corrects one of the two places the first does.

use std::collections::BTreeMap;

use backend_metal::{Lane, ResidencyPlan, Seated};
use engine::{AdapterPlane, AdapterRegistration};
use poem::Request;
use poem_ir::{Dtype, Platform};

use super::a_scattered_pool_serves_the_same_logits::{Load, fixture_from};
use super::the_served_logits_answer_the_cpu_oracle::floats;

/// The plane of `bank` in adapter `id`: values a bf16 holds as they are, the
/// smaller the wider its rank.
fn plane(bank: &poem_ir::BankDecl, id: usize) -> Vec<f32> {
    let count = bank.shape.iter().product::<u64>() as usize;
    if id == 1 && bank.name.contains("down") {
        return vec![0.0; count];
    }
    let rank = bank.shape.iter().rev().take(2).min().copied().unwrap_or(1);
    let unit = if rank > 4 { 1.0 / 512.0 } else { 1.0 / 64.0 };
    (0..count)
        .map(|at| (((at * 37 + at / 11 + 5 * id) % 17) as f32 - 8.0) * unit)
        .collect()
}

#[test]
fn a_served_adapter_answers_its_own_lanes() {
    // (the last beside places for programs' own, which widen the chunks)
    for (rank, brought) in [(4, true), (256, false), (256, true)] {
        lanes_of(
            "qwen3(size=0p6b)",
            ["layers.0.attn.q", "layers.1.mlp.down"],
            rank,
            brought,
        );
    }
}

/// The second place an expert bank's: a page an expert of each adapter.
#[test]
fn a_served_adapter_corrects_its_lanes_experts() {
    lanes_of(
        "qwen3_moe(size=30b_a3b,experts=8)",
        ["layers.0.gate", "layers.1.down"],
        4,
        false,
    );
}

fn lanes_of(model: &str, sites: [&str; 2], rank: u32, brought: bool) {
    let Some(_device) = crate::device_alone() else {
        return;
    };
    let deploy = poem::star::Deploy {
        layers: Some(2),
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let sites = sites.map(|at| (at.to_string(), rank));
    let trace = poem_compiler::catalog::target(model, deploy)
        .and_then(|model| model.adapting(sites.into()).recorded(Platform::Metal))
        .unwrap_or_else(|why| panic!("{}", why.0));
    assert_eq!(trace.banks.len(), 4);
    let planes = |id: usize| -> BTreeMap<String, Vec<f32>> {
        (trace.banks.iter())
            .map(|bank| (bank.name.clone(), plane(bank, id)))
            .collect()
    };
    let served = [0, 1].map(|id| AdapterRegistration {
        id: id as u32,
        // (a bank an adapter leaves alone is given no plane)
        planes: (planes(id).into_iter())
            .filter(|(_, values)| values.iter().any(|&v| v != 0.0))
            .map(|(bank, values)| AdapterPlane {
                bank,
                bytes: (values.iter())
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            })
            .collect(),
    });

    let weights = floats(&trace);
    let mut oracle =
        backend_cpu::Forward::new(trace.clone(), None, &|name, _| weights[name].clone())
            .expect("the oracle reads every op")
            .exact();
    for id in [0, 1] {
        oracle.bind_adapter(id, &planes(id)).expect("it binds");
    }
    let prompts: [Vec<u32>; 3] = [7, 12, 9].map(|rows| {
        (0..rows)
            .map(|at| (3 + rows * 29 + at * 41) % 997)
            .collect()
    });
    let of = [Some(1u32), None, Some(0)];
    let word = |tokens: &[u32], id: Option<u32>| {
        let asked = Request::new(tokens.len() as u32, false).adapted(id.is_some());
        trace.facts.word(&asked)
    };
    let mut wanted = |tokens: &[u32], id: Option<u32>| {
        let routes = vec![id.map_or(-1, |id| id as i32); tokens.len()];
        let outs = oracle
            .step_adapted(tokens, 0, word(tokens, id), &routes)
            .expect("the oracle answers");
        match outs.into_iter().find(|out| out.name == "logits") {
            Some(backend_cpu::forward::Output {
                values: backend_cpu::forward::Values::F32(v),
                ..
            }) => v,
            _ => panic!("the oracle's logits"),
        }
    };

    let fixture = fixture_from(trace.clone(), "served-adapters");
    let mut shell = Load {
        residency: ResidencyPlan::default()
            .with_adapters(&served)
            .with_brought_adapters(brought),
        ..Load::default()
    }
    .boot(&fixture)
    .and_then(|mut shell| shell.raise_whole().map(|()| shell))
    // (as a server's load is: what its walk doesn't build is refused)
    .and_then(|mut shell| {
        let budget = shell.budget();
        let steps = engine::StepShapes::of(
            &engine::StepRules::runtime(),
            &engine::StepFacts::of(
                &shell.pool_chunk_facts(),
                budget.max_lanes,
                budget.max_tokens,
                u32::try_from(poem_compiler::arena::readouts_ceiling(budget)).expect("readouts"),
                engine::Attachments::default(),
            ),
        );
        shell.warm_pipelines_over(&steps).map(|_| shell)
    })
    .and_then(|shell| shell.seal_pipelines().map(|()| shell))
    .expect("the load serves them");
    let lanes: Vec<_> = (prompts.iter().zip(of).enumerate())
        .map(|(slot, (tokens, adapter))| Seated {
            adapter,
            ..Seated::of(Lane {
                slot: slot as u32,
                word: word(tokens, adapter),
                tokens,
            })
        })
        .collect();
    let answers = shell.fire_seated(&lanes).expect("they share a fire");
    let worst = |a: &[f32], b: &[f32]| {
        (a.iter().zip(b)).fold(0.0f32, |most, (a, b)| most.max((a - b).abs()))
    };
    for ((tokens, id), got) in prompts.iter().zip(of).zip(&answers) {
        let want = wanted(tokens, id);
        let off = worst(got, &want);
        // Of any other lane's adapter, or none, it would be further by far.
        for other in [None, Some(0), Some(1)]
            .into_iter()
            .filter(|&other| other != id)
        {
            let apart = worst(&wanted(tokens, other), &want);
            assert!(
                4.0 * off < apart,
                "{id:?}: {off} off, and {apart} from {other:?}"
            );
        }
    }
}
