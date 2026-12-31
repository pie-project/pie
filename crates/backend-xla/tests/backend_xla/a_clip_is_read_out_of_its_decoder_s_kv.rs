//! An encoder-decoder's memory is the first rows of its decoder's kv: Whisper
//! encodes a clip, appends its memory in one pass, and its prompt and its
//! steps read it there, each token its own rows past it. Over a dry device.

use std::path::Path;

use backend_xla::dit::Clips;
use backend_xla::serve::InputCell;
use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use poem::{Dtype, Platform, Request};
use poem_ir::InputAxis;

const FRAMES: u32 = 3000;
const MEMORY: u32 = 1500;

#[test]
fn a_clip_is_read_out_of_its_decoder_s_kv() {
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    let target = poem_compiler::catalog::target("whisper(size=base)", deploy).unwrap();
    let trace = target.try_trace(Platform::Xla).unwrap();
    let voxels = poem_compiler::VoxelLadder::of(&trace, None, None, 8);
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let mut shell = Shell::load_dry(
        Boot {
            trace: trace.clone(),
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(8, 2608),
            patches: None,
            page_size: 16,
            context: 2048,
            slots: 8,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&engine::StepRules::runtime()),
        },
        voxels,
        false,
    )
    .unwrap();
    let decls = shell.input_decls();
    let pages = shell.pools().scratch(0, 2048 / 16).pages;
    let mut held = 0;
    // (reading, stream, rows, clip, whether its rows are kept)
    for (reading, stream, rows, clip, keeps) in [
        ("audio.conv", None, 1, Some([FRAMES, 1, 1]), false),
        ("audio.encode", None, MEMORY, None, false),
        ("decode", Some("memory"), MEMORY, None, true),
        ("decode", Some("tokens"), 4, None, true),
        ("decode", Some("tokens"), 1, None, true),
        ("decode", Some("tokens"), 1, None, true),
    ] {
        let mut request = Request::new(rows, false).switched("reading", reading);
        if let Some(stream) = stream {
            request = request.switched("stream", stream);
        }
        let word = trace.facts.word(&request);
        let tokens = vec![0; rows as usize];
        let mut planes = Vec::new();
        for (id, decl) in (0u32..).zip(&decls).filter(|(_, d)| d.read_by(word)) {
            let count = match decl.axis {
                InputAxis::Voxel => clip.map_or(0, |clip: [u32; 3]| clip.iter().product()),
                InputAxis::Row => rows,
                _ => 1,
            };
            let element = if decl.dtype == Dtype::Bf16 { 2 } else { 4 };
            let bytes = vec![0u8; (count * decl.width * element) as usize];
            planes.push((id, decl.axis == InputAxis::Voxel, bytes));
        }
        let cells: Vec<InputCell<'_>> = (planes.iter().filter(|(_, voxel, _)| !voxel))
            .map(|(id, _, bytes)| InputCell { id: *id, bytes })
            .collect();
        let clips: Vec<Clips<'_>> = (planes.iter().filter(|(_, voxel, _)| *voxel))
            .map(|(id, _, bytes)| Clips {
                lane: 0,
                clips: clip.as_slice(),
                payload: bytes,
                input: *id,
            })
            .collect();
        let lane = Seated {
            kv_less: !keeps,
            pages: if keeps { &pages } else { &[] },
            held: keeps.then_some(held),
            quiet: stream == Some("memory"),
            inputs: &cells,
            ..Seated::of(Lane {
                slot: 0,
                word,
                tokens: &tokens,
            })
        };
        shell
            .fire_full_with(&[lane], &clips)
            .unwrap_or_else(|why| panic!("{reading} {stream:?} of {rows}: {why}"));
        held += if keeps { rows } else { 0 };
    }
    assert_eq!(held, MEMORY + 6);
}
