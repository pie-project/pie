//! A readout program reads its logits again from the rows a fire's forward
//! returned: the program the load lays, run on inputs fed in, answers the
//! host's forward over the same tokens and weights.

use std::path::Path;

use dtype::Dtype;

use super::{Boot, Shell};
use crate::api::DeviceBoot;
use crate::bench::{Bench, round_bf16};
use crate::trace::Source;

/// Each parameter of `main` in `text`: its dims and element type.
pub(super) fn params_of(text: &str) -> Vec<(Vec<u32>, String)> {
    let head = &text[text.find("@main(").expect("a main")..];
    let head = &head[..head.find(") ->").expect("a signature")];
    head.split("tensor<")
        .skip(1)
        .map(|t| {
            let t = &t[..t.find('>').expect("a closed type")];
            let mut parts: Vec<&str> = t.split('x').collect();
            let elem = parts.pop().expect("an element type").to_string();
            (
                parts.iter().map(|d| d.parse().expect("a dim")).collect(),
                elem,
            )
        })
        .collect()
}

/// ESM-2 at two layers (its logits read a weight cast to f32, a value of
/// fixed rows), two lanes of unequal length in one fire: the readout
/// program reads each picked row's logits as the host's forward makes them.
#[test]
fn a_readout_program_reads_the_logits_the_host_s_forward_makes() {
    let name = "esm2(layers=2)-bf16-kv-bf16";
    let trace = poem_compiler::catalog::deployment(name)
        .expect("the deployment is listed")
        .trace(poem::Platform::Xla);
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let paging = crate::store::kv::Paging::of(16, 512, 4, 128).expect("the paging lays out");
    let rules = engine::StepRules::runtime();
    let shell = Shell::load_dry(
        Boot {
            trace: trace.clone(),
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget {
                max_lanes: 4,
                max_tokens: 64,
                buckets: Vec::new(),
                max_adapters: 0,
                readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
                lane_readouts: poem_compiler::arena::lane_readouts(&trace),
            },
            patches: None,
            page_size: 16,
            context: 512,
            slots: 4,
            kv_budget: Some(crate::store::pool_demand(&trace, paging).expect("the pools size")),
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&rules),
        },
        poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 8),
        false,
    )
    .expect("the dry shell loads");
    let [entry] = shell.readout_entries[..] else {
        panic!("ESM-2's readout program reads one entry, its final hidden rows");
    };

    // Weights as the host reads them, at bf16 as the device holds them.
    let seeded = backend_cpu::deterministic_weights(7);
    let weight = move |name: &str, n: usize| -> Vec<f32> {
        let scale = if name.contains("norm") { 20.0 } else { 10.0 };
        seeded(name, n)
            .iter()
            .map(|x| round_bf16(x * scale))
            .collect()
    };

    // The host's forward (of the program as the host traces it), its final
    // hidden rows returned beside its logits: the rows the host's own
    // readout slice reads.
    let mut host = poem_compiler::catalog::deployment(name)
        .expect("the deployment is listed")
        .trace(poem::Platform::Cuda);
    let (host_entries, _) =
        crate::rows::readout_slice(&host, "logits").expect("the host's logits read their rows");
    let [host_entry] = host_entries[..] else {
        panic!("the host's logits read one entry");
    };
    assert_eq!(
        (host.values[host_entry.0 as usize].ty).clone(),
        (trace.values[entry.0 as usize].ty).clone(),
        "the host's entry is the program's"
    );
    // The host reads out a lane's last row; here it reads out every row,
    // in order, as the readout program's lanes do.
    for decl in &mut host.values {
        if matches!(
            decl.def,
            poem_ir::Def::Input(poem_ir::RuntimeInput::ReadoutRows)
        ) {
            decl.def = poem_ir::Def::Input(poem_ir::RuntimeInput::RowPermutation {
                select: poem_ir::Selection::ALL,
            });
        }
    }
    host.outputs.push(poem_ir::Output {
        name: "entry".into(),
        value: host_entry,
        grid: None,
        planes: Vec::new(),
    });
    let lanes: [Vec<u32>; 2] = [(4..11).collect(), (12..17).rev().collect()];
    let (mut hidden, mut logits) = (Vec::new(), Vec::new());
    for tokens in &lanes {
        let mut forward = backend_cpu::Forward::new(host.clone(), None, &weight)
            .expect("the host lays the forward");
        let outs = forward.step(tokens, 0, 0).expect("the host steps");
        let floats = |name: &str| match &outs.iter().find(|o| o.name == name).expect(name).values {
            backend_cpu::forward::Values::F32(v) => v.clone(),
            other => panic!("`{name}` is {other:?}"),
        };
        hidden.extend(floats("entry").iter().map(|x| round_bf16(*x)));
        let read = floats("logits");
        assert_eq!(read.len() % tokens.len(), 0, "the host reads out every row");
        logits.push(read);
    }
    let rows = lanes.iter().map(Vec::len).sum::<usize>();
    let vocab = logits[0].len() / lanes[0].len();
    let logits: Vec<f32> = logits.concat();
    let logit = |r: usize| &logits[r * vocab..(r + 1) * vocab];
    assert!(
        (0..rows)
            .all(|r| (0..r).all(|s| (logit(r).iter().zip(logit(s)))
                .any(|(a, b)| (a - b).abs() > 0.1 * (1.0 + a.abs())))),
        "the host's logits tell every row from every other"
    );
    // Every row the program reads is its own: a row read at the wrong seat
    // shows.
    let width = hidden.len() / rows;
    let row = |r: usize| &hidden[r * width..(r + 1) * width];
    assert!(
        (0..rows).all(|r| (0..r).all(|s| row(r) != row(s))),
        "the forward's rows are distinct"
    );

    // Readout rows picking the fire's rows backward, across both lanes.
    let store = shell.readout_store_rows().expect("a readout store");
    let pick: Vec<i32> = (0..store as i32)
        .map(|i| {
            if (i as usize) < rows {
                rows as i32 - 1 - i
            } else {
                0
            }
        })
        .collect();
    let (text, sig, image) = shell
        .readout_program_of(rows as u32, &pick)
        .expect("the readout program traces");

    let mut b = Bench::new();
    let mut params = Vec::new();
    let mut readouts = Vec::new();
    for (source, (dims, elem)) in sig.params.iter().zip(params_of(&text)) {
        let (r, w) = (dims[0], dims.get(1).copied().unwrap_or(1));
        params.push(match *source {
            Source::Stage => {
                let mut words = image.clone();
                words.resize((r * w) as usize, 0);
                b.u32(r, w, &words)
            }
            Source::Entry { index: 0 } => b.bf16(r, w, &hidden),
            Source::Weight {
                param, transposed, ..
            } => {
                let name = &trace.params[param as usize].name;
                let v = weight(name, (r * w) as usize);
                // A transposed plane lies `[width, rows]` of the weight.
                let v = if transposed {
                    let (lr, lw) = (w as usize, r as usize);
                    (0..r as usize * w as usize)
                        .map(|i| v[(i % lr) * lw + i / lr])
                        .collect()
                } else {
                    v
                };
                assert_eq!(elem, "bf16", "weight `{name}` lies in bf16");
                b.bf16(r, w, &v)
            }
            Source::Readout { .. } => {
                let t = b.zeros(Dtype::F32, r, w);
                readouts.push(t);
                t
            }
            ref other => panic!("the readout program reads {other:?}"),
        });
    }
    let ids: Vec<u32> = params.iter().map(|t| t.buf).collect();
    let written: Vec<u32> = readouts.iter().map(|t| t.buf).collect();
    if !b
        .run_module(&text, &ids, &written)
        .expect("the program runs")
    {
        return;
    }
    let ring = (readouts.iter())
        .find(|t| t.width as usize == vocab)
        .expect("a ring of logits");
    let got = b.read_f32(*ring);
    for (i, &at) in pick.iter().take(rows).enumerate() {
        let at = at as usize;
        let (got, want) = (
            &got[i * vocab..(i + 1) * vocab],
            &logits[at * vocab..(at + 1) * vocab],
        );
        let worst = (got.iter().zip(want))
            .map(|(g, w)| (g - w).abs() / (1.0 + w.abs()))
            .fold(0.0f32, f32::max);
        assert!(
            worst < 3e-2,
            "readout row {i} (fire row {at}): got {:?}, want {:?}",
            &got[..6],
            &want[..6]
        );
    }
}
