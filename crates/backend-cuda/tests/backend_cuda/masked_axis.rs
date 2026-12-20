use poem::Platform;
use poem_ir::{Attn, Operation, Trace};

/// The formats each program is swept at.
const TARGETS: &[(poem_ir::Dtype, poem_ir::Dtype)] = &[
    (poem_ir::Dtype::Bf16, poem_ir::Dtype::Bf16),
    (poem_ir::Dtype::U4g64, poem_ir::Dtype::Bf16),
];

/// A split, a part and each kind of drafter, each on a small program that
/// has it.
const ROWS: &[&str] = &[
    "qwen35(size=d9b)-u4g64-kv-bf16-tp2",
    "qwen35(size=d9b)-vision-u4g64-kv-bf16",
    "qwen35(drafter=mtp,size=d9b)-mtp-u4g64-kv-bf16",
    "qwen35(drafter=dflash,size=d9b)-dflash-u4g64-kv-bf16",
    "qwen35(drafter=eagle,size=d0p8b)-eagle-u4g64-kv-bf16",
    "qwen35(drafter=dflash2,size=3p6_35b_a3b)-dflash2-u4g64-kv-bf16",
    "qwen35(drafter=dspark,size=3p8_27b)-dspark-u4g64-kv-bf16",
];

fn masked_arms(trace: &Trace) -> usize {
    trace
        .nodes
        .iter()
        .filter(|node| {
            matches!(
                node.op,
                Operation::Attn(Attn::Paged {
                    mask: Some(_),
                    selection: None,
                    bias: None,
                    ..
                })
            )
        })
        .count()
}

/// Masked arms the CUDA kernel refuses: its relative-bias arm is causal and
/// reads no custom mask (`kernels_cuda::attn`).
fn unmaskable_arms(trace: &Trace) -> usize {
    trace
        .nodes
        .iter()
        .filter(|node| {
            matches!(
                node.op,
                Operation::Attn(Attn::Paged {
                    mask: Some(_),
                    rel: Some(_),
                    ..
                })
            )
        })
        .count()
}

/// The masked axis is model text, not a family list: since #1755 any
/// decoder states `attend(.., mask = True)`, and the CUDA kernels apply a
/// lane's mask on every causal or wide paged arm, windowed or sunk, that
/// carries no selection and no relative bias. What stays fixed is the
/// families that must keep declaring it, the ones a kernel gap keeps from
/// it, and that no row asks for a mask on an arm the kernel refuses one on.
/// Over the catalog's sample, and [`MASKLESS_RIG`]'s row, which it names.
#[test]
fn the_masked_axis_is_declared_where_cuda_masks_and_not_where_it_cannot() {
    let rig = poem_compiler::catalog::deployment(MASKLESS_RIG);
    let mut names = std::collections::BTreeSet::new();
    the_masked_axis_over(
        poem_compiler::testing::targets(TARGETS)
            .chain(poem_compiler::testing::rows(ROWS))
            .chain(rig)
            .filter(|row| names.insert(row.name.clone())),
    );
}

const MASKLESS_RIG: &str = "glm5(size=a12b)-bf16-kv-bf16";

fn the_masked_axis_over(rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>) {
    // The programs, by their entries: a row's own ([`program`]).
    const DECLARE: &[&str] = &[
        "gemma4",
        "gemma4_diffusion",
        "glm4",
        "gpt_oss",
        "hunyuan3_image",
        "llama3",
        "mimo2",
        "minimax_m2",
        "minimax_m3",
        "muse_glimmer",
        "muse_spark",
        "nemotron_h",
        "qwen3",
        "qwen35",
    ];
    const GAPPED: [&str; 3] = ["deepseek4", "glm5", "kimi_k3"];

    let rows: Vec<_> = rows.collect();
    let swept =
        poem_compiler::testing::sweep_over(rows.iter().copied(), Platform::Cuda, |row, trace| {
            (
                row.name.clone(),
                masked_arms(&trace),
                unmaskable_arms(&trace) > 0,
            )
        });
    if swept.len() < rows.len() {
        for row in &rows {
            if !swept.iter().any(|(name, ..)| *name == row.name) {
                drop(row.trace(Platform::Cuda));
            }
        }
    }
    let mut declaring: Vec<(String, usize)> = Vec::new();
    let mut maskless: Vec<String> = Vec::new();
    let mut unmaskable: Vec<String> = Vec::new();
    for (deployment, arms, refused) in swept {
        if refused {
            unmaskable.push(deployment.clone());
        }
        if arms > 0 {
            declaring.push((deployment, arms));
        } else {
            maskless.push(deployment);
        }
    }

    assert!(
        unmaskable.is_empty(),
        "these rows declare `attn.masked` on a relative-bias arm, which the \
         CUDA kernel refuses at the first masked fire: {unmaskable:?}"
    );
    assert!(
        !declaring.is_empty(),
        "no deployment declares `attn.masked` at all, and then the axis has no \
         model text to be exercised by"
    );

    for family in DECLARE {
        assert!(
            declaring
                .iter()
                .any(|(deployment, _)| program(deployment) == *family),
            "no `{family}` deployment declares `attn.masked` any more, so the \
             axis lost a family: {declaring:?}"
        );
    }

    for family in GAPPED {
        let grew: Vec<&(String, usize)> = declaring
            .iter()
            .filter(|(deployment, _)| program(deployment) == family)
            .collect();
        assert!(
            grew.is_empty(),
            "`{family}` grew an `attn.masked` arm in its own text, and a \
             kernel gap was written down as the reason it could not have one — \
             the note and the text now disagree: {grew:?}"
        );
        assert!(
            maskless
                .iter()
                .any(|deployment| program(deployment) == family),
            "no `{family}` deployment is in the catalog at all, so this gate asserts \
             nothing about it"
        );
    }

    assert!(
        maskless.iter().any(|deployment| deployment == MASKLESS_RIG),
        "`{MASKLESS_RIG}` is either gone from the catalog or bakes an \
         `attn.masked` arm, and it is the artifact the maskless rig boots \
         to watch a maskless model refuse a mask — pick another row that is \
         genuinely maskless and name it here: {maskless:?}"
    );
}

/// The program a row's name spells, its entry's stem: `gemma4` of
/// `gemma4-bf16-kv-bf16` and of `gemma4(size=e4b)-bf16-kv-bf16` alike, and
/// not of `gemma4_diffusion-bf16-kv-bf16`.
fn program(deployment: &str) -> &str {
    deployment.split(['(', '-']).next().unwrap_or(deployment)
}
