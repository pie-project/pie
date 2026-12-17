use poem::{Attn, BlockDrafter, Dtype, Operation, Platform, Sampling, Trace};
use poem_ir::Ssm;

const PLATFORMS: [Platform; 2] = [Platform::Metal, Platform::Cuda];

/// The deployment `name` spells, else the first listed whose name starts
/// with it.
fn row(name: &str) -> poem_compiler::catalog::Deployment {
    poem_compiler::testing::mixed(name)
        .or_else(|| {
            poem_compiler::catalog::deployment(name)
                .or_else(|| {
                    poem_compiler::catalog::deployments().find(|row| row.name.starts_with(name))
                })
                .cloned()
        })
        .unwrap_or_else(|| panic!("this build ships no `{name}*` row"))
}

fn count(trace: &Trace, op: impl Fn(&Operation) -> bool) -> usize {
    trace.nodes.iter().filter(|n| op(&n.op)).count()
}

fn non_causal(op: &Operation) -> bool {
    matches!(
        op,
        Operation::Attn(Attn::Paged {
            causal: false,
            mask: None,
            selection: None,
            bias: None,
            lse: None,
            ..
        })
    )
}

fn block_dyn_conv(op: &Operation) -> bool {
    matches!(op, Operation::Ssm(Ssm::DynConv { .. }))
}

fn top_k(op: &Operation) -> bool {
    matches!(op, Operation::Sampling(Sampling::TopK { .. }))
}

#[test]
fn the_block_drafters_state_their_facts_every_case() {
    every_drafter_states_its_block();
    a_plain_row_states_no_drafter();
    the_dflash2_plan_convolves_and_reads_its_block_out_once();
    the_dspark_plan_walks_a_bigram_from_the_anchor();
    a_drafter_head_reads_its_block_both_ways();
}

fn every_drafter_states_its_block() {
    let drafter = |rows, mask_token, proposals_from| BlockDrafter {
        rows,
        mask_token,
        proposals_from,
    };
    let table = [
        ("qwen36_27b-dflash-u4g64-kv-bf16", drafter(16, 248_070, 1)),
        (
            "qwen36_35b_a3b(drafter=dflash)-dflash-u4g64-kv-bf16",
            drafter(16, 248_077, 1),
        ),
        (
            "qwen38_27b(drafter=dflash2)-dflash2-u4g64-kv-bf16",
            drafter(8, 248_070, 1),
        ),
        (
            "qwen38_27b(drafter=dflash2)-vision-dflash2-u4g64-kv-bf16",
            drafter(8, 248_070, 1),
        ),
        (
            "qwen36_35b_a3b(drafter=dflash2)-dflash2-u4g64-kv-bf16",
            drafter(8, 248_077, 1),
        ),
        (
            "qwen38_27b(drafter=dspark)-dspark-u4g64-kv-bf16",
            drafter(15, 248_200, 0),
        ),
        ("gemma4-26b-a4b-dflash-", drafter(16, 4, 1)),
        (
            "gpt_oss_20b-dflash-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4,drafter=u4g64",
            drafter(8, 200_000, 1),
        ),
    ];
    for (prefix, want) in table {
        for platform in PLATFORMS {
            let trace = row(prefix).trace(platform);
            assert_eq!(trace.drafter, Some(want), "{prefix}* on {platform:?}");
            let seams: Vec<&str> = trace.outputs.iter().map(|s| s.name.as_str()).collect();
            assert!(
                seams.iter().any(|s| s.contains("mtp")),
                "{prefix}* on {platform:?} plants no draft seam; seams are {seams:?}"
            );
            for node in &trace.nodes {
                if let Operation::Sampling(Sampling::SelectorWalk { unary, .. }) = node.op {
                    let unmasked = |op: &Operation| matches!(op, Operation::Sampling(Sampling::TopK { values, .. }) if *values == unary);
                    assert_eq!(count(&trace, unmasked) == 0, prefix.contains("-vision-"));
                }
            }
        }
    }
}

fn a_plain_row_states_no_drafter() {
    let plain = row("qwen38_27b-u4g64-kv-bf16");
    assert_eq!(plain.trace(Platform::Metal).drafter, None, "{}", plain.name);
    let id = "gemma4-26b-a4b";
    let row = poem_compiler::catalog::deployments()
        .find(|row| {
            row.model.id == id && row.deploy.drafter.is_none() && row.deploy.parts.is_empty()
        })
        .unwrap_or_else(|| panic!("this build ships no plain `{id}` row"));
    assert_eq!(row.trace(Platform::Metal).drafter, None, "{}", row.name);
}

fn the_dflash2_plan_convolves_and_reads_its_block_out_once() {
    for platform in PLATFORMS {
        let trace = row("qwen38_27b(drafter=dflash2)-dflash2-u4g64-kv-bf16").trace(platform);
        assert_eq!(
            count(&trace, block_dyn_conv),
            20,
            "{platform:?}: five blocks x two sublayers x two sides"
        );
        let walks = count(&trace, |op| {
            matches!(op, Operation::Sampling(Sampling::SelectorWalk { .. }))
        });
        assert_eq!(
            (count(&trace, top_k), walks),
            (1, 1),
            "{platform:?}: the selector reads the block out once"
        );
    }
}

fn the_dspark_plan_walks_a_bigram_from_the_anchor() {
    let trace = row("qwen38_27b(drafter=dspark)-dspark-u4g64-kv-bf16").trace(Platform::Metal);
    assert_eq!(count(&trace, block_dyn_conv), 0);
    assert_eq!(count(&trace, top_k), 1);
    let walks: Vec<_> = trace
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            Operation::Sampling(Sampling::SelectorWalk { hp, first, .. }) => Some((*hp, *first)),
            _ => None,
        })
        .collect();
    assert_eq!(
        walks,
        [(None, 0)],
        "a bigram lattice walked from the anchor row"
    );
}

fn a_drafter_head_reads_its_block_both_ways() {
    for (prefix, full, why) in [
        (
            "gemma4-26b-a4b-dflash-",
            1,
            "the head's full layer is the one non-causal read",
        ),
        (
            "gpt_oss_20b-dflash-u4g64-mxfp4-kv-bf16@table=u4g64,head=u4g64,proj=u4g64,router=u8g64,experts=mxfp4,drafter=u4g64",
            8,
            "every layer of this head is full attention over the block",
        ),
        (
            "qwen38_27b(drafter=dflash2)-dflash2-u4g64-kv-bf16",
            5,
            "every sliding layer of this head reads its block both ways",
        ),
        (
            "qwen36_35b_a3b(drafter=dflash2)-dflash2-u4g64-kv-bf16",
            6,
            "every sliding layer of this head reads its block both ways",
        ),
    ] {
        let trace = row(prefix).trace(Platform::Metal);
        assert_eq!(count(&trace, non_causal), full, "{prefix}*: {why}");
    }
}

#[test]
fn qwen38_dflash2_subtracts_one_from_aux_norms_on_hf_and_mlx_targets() {
    use ztensor::Leaf;
    use ztensor::provide::{Catalog, Entry, Location, Store, StoreId};

    fn recorded_reads(trunk: &str, head: &str, weights: Dtype, parts: &[&str]) -> Vec<String> {
        let program = crate::programs::program("qwen38_27b(drafter=dflash2).poem");
        let mut parts: std::collections::BTreeSet<String> =
            parts.iter().map(|part| (*part).into()).collect();
        parts.insert("dflash2".into());
        let knobs = poem::star::Knobs {
            compute: Some(Dtype::Bf16),
            weights: Some(weights),
            parts: Some(parts),
            ..poem::star::Knobs::default()
        };
        let dir = std::env::temp_dir().join(format!(
            "pie_qwen38_dflash2_norm_{}_{:?}",
            std::process::id(),
            weights
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("synthetic.bin");
        std::fs::File::create(&path)
            .unwrap()
            .set_len(268_435_456)
            .unwrap();

        let mut names = vec![
            format!("{trunk}embed_tokens.weight"),
            format!("{trunk}norm.weight"),
            head.to_string(),
            "aux.hidden_norm.weight".to_string(),
            "aux.norm.weight".to_string(),
            "aux.fc.weight".to_string(),
            "aux.candidate_selector.hidden_projection.weight".to_string(),
            "aux.candidate_selector.predecessor_codebook".to_string(),
            "aux.candidate_selector.successor_codebook".to_string(),
        ];
        if weights == Dtype::U4g64 {
            for stem in [
                format!("{trunk}embed_tokens"),
                head.trim_end_matches(".weight").to_string(),
                "aux.candidate_selector.hidden_projection".to_string(),
            ] {
                names.push(format!("{stem}.scales"));
                names.push(format!("{stem}.biases"));
            }
        }
        for l in 0..64 {
            let p = format!("{trunk}layers.{l}");
            for leaf in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "linear_attn.in_proj_b.weight",
                "linear_attn.in_proj_a.weight",
                "linear_attn.conv1d.weight",
                "linear_attn.dt_bias",
                "linear_attn.A_log",
                "linear_attn.norm.weight",
            ] {
                names.push(format!("{p}.{leaf}"));
            }
            for proj in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.out_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                names.push(format!("{p}.{proj}.weight"));
                if weights == Dtype::U4g64 {
                    names.push(format!("{p}.{proj}.scales"));
                    names.push(format!("{p}.{proj}.biases"));
                }
            }
        }
        for l in 0..5 {
            let p = format!("aux.layers.{l}");
            for leaf in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "attention_conv.base_kernel",
                "mlp_conv.base_kernel",
            ] {
                names.push(format!("{p}.{leaf}"));
            }
            for proj in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "attention_conv.kernel_projection",
                "mlp_conv.kernel_projection",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                names.push(format!("{p}.{proj}.weight"));
                if weights == Dtype::U4g64 {
                    names.push(format!("{p}.{proj}.scales"));
                    names.push(format!("{p}.{proj}.biases"));
                }
            }
        }

        let log = loop {
            let mut catalog = Catalog::new();
            for name in &names {
                let (shape, leaf) = if name.ends_with("conv1d.weight") {
                    (vec![1, 1, 1], Leaf::BF16)
                } else if name.ends_with(".base_kernel") {
                    (vec![4, 5120], Leaf::BF16)
                } else if name == "aux.fc.weight" {
                    (vec![5120, 25600], Leaf::BF16)
                } else if name.ends_with(".scales") || name.ends_with(".biases") {
                    (vec![1, 1], Leaf::BF16)
                } else if weights == Dtype::U4g64
                    && (name.ends_with("_proj.weight")
                        || name.ends_with("in_proj_qkv.weight")
                        || name.ends_with("in_proj_z.weight")
                        || name.ends_with("kernel_projection.weight")
                        || name.ends_with("hidden_projection.weight")
                        || name.ends_with("embed_tokens.weight")
                        || name.ends_with("lm_head.weight"))
                {
                    (vec![1, 1], Leaf::U32)
                } else {
                    (vec![1], Leaf::BF16)
                };
                let elem = match leaf {
                    Leaf::U32 => 4,
                    _ => 2,
                };
                let len = shape.iter().product::<u64>() * elem;
                catalog.insert(
                    name.clone(),
                    Entry::leaf(
                        shape,
                        leaf,
                        Location {
                            store: StoreId(0),
                            offset: 0,
                            len,
                        },
                    ),
                );
            }
            let store = Store::index(&path, "safetensors").unwrap();
            let src = ztensor::Source::from_parts(vec![store], catalog).unwrap();
            let (res, log) =
                poem::import::recording(|| program.import(&src, Platform::Cuda, &knobs));
            match res {
                Ok(_) => break log,
                Err(poem::import::Error::Missing(missing)) => {
                    let first = missing.split("` or `").next().unwrap().to_string();
                    assert!(
                        !names.contains(&first),
                        "`{first}` is already present and still reported missing"
                    );
                    names.push(first);
                }
                Err(other) => panic!("unexpected import error: {other}"),
            }
        };
        let _ = std::fs::remove_dir_all(&dir);
        log
    }

    let read_of = |log: &[String], target: &str| -> String {
        log.iter()
            .find(|entry| entry.contains(&format!("name: \"{target}\"")))
            .unwrap_or_else(|| panic!("missing recorded read for `{target}`"))
            .clone()
    };

    let aux_norms = [
        "dflash.hidden_norm.w",
        "dflash.norm.w",
        "dflash.blocks.0.mixer_norm.w",
        "dflash.blocks.0.mlp_norm.w",
        "dflash.blocks.0.attn.q_norm.w",
        "dflash.blocks.0.attn.k_norm.w",
    ];

    let minus_one = format!("Uniform({})", (-1.0f32).to_bits());

    // HF BF16 target (`is_mlx == false`): trunk norms are zero-centered as stored,
    // whereas DFlash2 auxiliary norms store direct multipliers and must subtract 1.0.
    let hf_log = recorded_reads("model.language_model.", "lm_head.weight", Dtype::Bf16, &[]);
    assert!(
        !read_of(&hf_log, "final_norm.w").contains(&minus_one),
        "HF Qwen3.8 trunk norm is already zero-centered"
    );
    for aux in aux_norms {
        let entry = read_of(&hf_log, aux);
        assert!(
            entry.contains("Bias {") && entry.contains(&minus_one),
            "HF-paired DFlash2 norm `{aux}` must apply `.bias(-1.0)`: {entry}"
        );
    }

    // MLX target (`is_mlx == true`): both trunk norms and DFlash2 auxiliary norms subtract 1.0.
    let mlx_log = recorded_reads(
        "language_model.model.",
        "language_model.lm_head.weight",
        Dtype::U4g64,
        &["vision"],
    );
    assert!(
        read_of(&mlx_log, "tower.patch_embed.w").contains("vision_tower.patch_embed.proj.weight")
    );
    assert!(
        read_of(&mlx_log, "final_norm.w").contains(&minus_one),
        "MLX Qwen3.8 trunk norm subtracts 1.0"
    );
    for aux in aux_norms {
        let entry = read_of(&mlx_log, aux);
        assert!(
            entry.contains("Bias {") && entry.contains(&minus_one),
            "MLX-paired DFlash2 norm `{aux}` must apply `.bias(-1.0)`: {entry}"
        );
    }
}
