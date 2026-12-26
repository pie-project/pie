//! Gemma 4 norms each pooled row of a picture with no gain before it
//! projects it, and its first picture was refused: "this backend has no
//! `fused.rmsnorm`". Over a dry device.

use std::path::Path;

use backend_xla::serve::Media;
use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use poem::star::Deploy;
use poem::{Dtype, Platform, Request};

/// Fires one still of `side` by `side` patches of `patch` bytes on `name`, its
/// rows reading on to row `last`.
fn fire_a_picture(name: &str, side: u32, patch: usize, last: i32) -> Result<(), String> {
    let deploy = Deploy {
        parts: vec!["vision".to_string()],
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let target = poem_compiler::catalog::target(name, deploy).unwrap();
    let trace = target.try_trace(Platform::Xla).unwrap();
    // (a token's block of patches is pooled)
    let patches = side * side;
    let live = patches / trace.patch_fold();
    let rows = live + 2;
    let word = trace
        .facts
        .word(&Request::new(rows, false).with_media(true));
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let ladder = poem_compiler::PatchLadder::new(1024, 4);
    let mut shell = Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(64, 512),
            patches: Some(ladder),
            page_size: 16,
            context: 2048,
            slots: 4,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&engine::StepRules::runtime()),
        },
        None,
        false,
    )
    .unwrap();
    let tokens = vec![0; rows as usize];
    let scratch = shell.pools().scratch(0, rows.div_ceil(16) as usize);
    let payload = vec![0u8; patches as usize * patch];
    let routes: Vec<i32> = (0..patches)
        .map(|at| if at < live { at as i32 } else { 0 })
        .collect();
    let positions: Vec<i32> = (0..patches)
        .flat_map(|at| [0, (at / side) as i32, (at % side) as i32])
        .collect();
    let ends: Vec<[i32; 2]> = (0..live as i32).map(|at| [at, last]).collect();
    let lane = Seated {
        pages: &scratch.pages,
        fixed: &scratch.fixed,
        held: Some(0),
        media: Some(Media {
            rows: &[patches],
            patches: &payload,
            routes: &routes,
            positions: &positions,
            grids: &[1, side as i32, side as i32],
            token_positions: &[],
            marks: &[],
            ends: &ends,
            runs: &[0],
            places: &[],
        }),
        ..Seated::of(Lane {
            slot: 0,
            word,
            tokens: &tokens,
        })
    };
    let fired = shell.fire_full(&[lane]);
    fired.map(|_| ()).map_err(|why| why.to_string())
}

#[test]
fn a_picture_normed_with_no_gain_fires() {
    fire_a_picture("gemma4(size=e2b)", 24, 768, 63).unwrap();
}

/// Gemma 3 reads each row of a picture on to the picture's last; an end past
/// the rows its fire holds is refused by name.
#[test]
fn a_picture_read_on_to_its_end_fires() {
    fire_a_picture("gemma3(size=4b)", 16, 588, 15).unwrap();
    let why = fire_a_picture("gemma3(size=4b)", 16, 588, 18).unwrap_err();
    assert!(why.contains("a fire holds a picture whole"), "{why}");
}
