//! `mlx-community/gpt-oss-20b-MXFP4-Q4`, which nothing named an entry for:
//! its affine u4g64 trunk beside the experts split into `gate_proj`,
//! `up_proj` and `down_proj` MXFP4 words, read by gpt-oss 20B's entry as it
//! is stored.

use poem::star::Shelf;
use poem_compiler::catalog::entries;
use poem_compiler::identify::identify_entry;
use poem_ir::Platform;

use crate::equivalence::gpt_oss::{GptOss, GptOssLayout, gpt_oss_checkpoint};
use crate::equivalence::{Scratch, models};

#[test]
fn the_split_experts_of_mlx_lm_are_recognized() {
    let dir = Scratch::new("gpt-oss-mlx-identify");
    let twenty = GptOss {
        layers: 24,
        experts: 32,
        dflash: None,
    };
    let src = gpt_oss_checkpoint(dir.path(), &twenty, GptOssLayout::Mlx(64));
    let metadata = checkpoint::file::read::parse_metadata(dir.path()).unwrap();
    let mut shelf = Shelf::over(poem::star::Source::dir(models()));
    let programs = entries().iter().map(|stem| {
        let program = shelf
            .open(&format!("{stem}.poem"))
            .unwrap_or_else(|e| panic!("`{stem}`: {e:#}"));
        (stem.as_str(), program)
    });
    let found = identify_entry(programs, &src, &metadata, |_| false, Platform::Cuda)
        .unwrap_or_else(|why| panic!("no entry reads the mlx_lm checkpoint: {why}"));
    assert_eq!(found.served.name, "gpt_oss_20b");
    assert!(
        found.served.deploy.parts.is_empty(),
        "{:?}",
        found.served.deploy
    );
}
