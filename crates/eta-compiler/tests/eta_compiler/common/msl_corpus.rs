use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{Axis, EngineCaps, OutputDecl, Stage};
use eta_ir::types::{Dtype, Shape};
use eta_ir::validate::bind;

pub const GOLDEN_NAMES: &[&str] = &[
    "beam_epilogue",
    "counter_pingpong",
    "dfa_ingraph",
    "extern_contrastive",
    "greedy_argmax",
    "lora_prologue",
    "matrix_mask_apply_packed",
    "matrix_select_mask",
    "mtp_verify_tail",
    "neg_body_type_error",
    "neg_intrinsic_wrong_stage",
    "neg_model_gated_missing",
    "neg_sink_at_epilogue",
    "neg_spsc_second_producer",
    "neg_t10_nonreplayable",
    "nucleus_sample",
    "pivot_predicates_multistage",
    "section3_masked_gumbel",
    "structured_masks",
];

pub fn golden_dir() -> String {
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden").into()
}

pub fn unhex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|index| u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).unwrap())
        .collect()
}

pub fn golden_container(name: &str) -> TraceContainer {
    let path = format!("{}/{name}.txt", golden_dir());
    let text = std::fs::read_to_string(&path).unwrap_or_else(|_| panic!("{path} missing"));
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix("container: "))
        .unwrap_or_else(|| panic!("{path} has no container line"));
    eta_ir::container::decode(&unhex(line)).unwrap_or_else(|e| panic!("{name}: {e:?}"))
}

/// The model a corpus program is bound against: one lane reading its
/// logits, a draft head's (where `drafts`), a hidden row and the scores.
#[derive(Clone, Copy, Debug)]
pub struct Served {
    pub vocab: u32,
    pub drafts: bool,
    pub caps: EngineCaps,
}

fn decl(name: &str, axis: Axis, width: u32, dtype: Dtype, readout: bool) -> OutputDecl {
    OutputDecl {
        name: name.into(),
        axis,
        width,
        dtype,
        layers: 0,
        readout,
    }
}

impl Served {
    pub fn of(vocab: u32) -> Served {
        Served {
            vocab,
            drafts: true,
            caps: EngineCaps {
                lora: true,
                attn_page_mask: true,
            },
        }
    }

    pub fn outputs(&self) -> Vec<Vec<OutputDecl>> {
        let mut lane = vec![
            decl("logits", Axis::Row, self.vocab, Dtype::F32, true),
            decl("hidden", Axis::Row, 8, Dtype::F32, false),
            decl("attn.scores", Axis::Lane, 2048, Dtype::F32, false),
        ];
        if self.drafts {
            lane.push(decl("mtp.logits", Axis::Row, self.vocab, Dtype::F32, true));
            lane.push(decl("mtp.drafts", Axis::Row, 3, Dtype::I32, true));
        }
        vec![lane]
    }

    pub fn bind(
        &self,
        container: TraceContainer,
    ) -> Result<eta_ir::validate::BoundTrace, eta_ir::validate::ValidateError> {
        bind(container, self.outputs(), self.caps)
    }
}

pub fn golden_served(name: &str) -> Served {
    match name {
        "counter_pingpong"
        | "lora_prologue"
        | "neg_body_type_error"
        | "neg_intrinsic_wrong_stage"
        | "neg_sink_at_epilogue"
        | "neg_spsc_second_producer"
        | "section3_masked_gumbel"
        | "structured_masks"
        | "neg_t10_nonreplayable" => Served::of(32),
        "staged_dispatch" => Served::of(4),
        "neg_model_gated_missing" => Served {
            drafts: false,
            ..Served::of(32)
        },
        _ => Served::of(8),
    }
}

fn chan(shape: Shape, dtype: Dtype, host_role: HostRole, seeded: bool) -> ChannelDecl {
    ChannelDecl {
        shape,
        dtype: ChanDType::Concrete(dtype),
        capacity: 1,
        host_role,
        seeded,
    }
}

fn epilogue(channels: Vec<ChannelDecl>, ops: Vec<Op>) -> TraceContainer {
    TraceContainer {
        names: Vec::new(),
        channels,
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops,
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

pub fn synthetic_traces() -> Vec<(&'static str, TraceContainer, Served)> {
    let small = Served::of(8);
    let with_sink = small;
    vec![
        (
            "synthetic_sort_desc",
            epilogue(
                vec![
                    chan(Shape::vector(8), Dtype::F32, HostRole::None, true),
                    chan(Shape::vector(8), Dtype::F32, HostRole::Reader, false),
                    chan(Shape::vector(8), Dtype::U32, HostRole::Reader, false),
                ],
                vec![
                    Op::ChanRead(0),
                    Op::SortDesc(0),
                    Op::ChanPut { chan: 1, value: 1 },
                    Op::ChanPut { chan: 2, value: 2 },
                ],
            ),
            small,
        ),
        (
            "synthetic_matmul",
            epilogue(
                vec![
                    chan(Shape::matrix(2, 3), Dtype::F32, HostRole::None, true),
                    chan(Shape::matrix(3, 4), Dtype::F32, HostRole::None, true),
                    chan(Shape::matrix(2, 4), Dtype::F32, HostRole::Reader, false),
                ],
                vec![
                    Op::ChanRead(0),
                    Op::ChanRead(1),
                    Op::MatMul(0, 1),
                    Op::ChanPut { chan: 2, value: 2 },
                ],
            ),
            small,
        ),
        (
            "synthetic_mtp_drafts",
            TraceContainer {
                names: vec!["mtp.drafts".into(), "mtp.logits".into()],
                ..epilogue(
                    vec![chan(Shape::vector(3), Dtype::I32, HostRole::Reader, false)],
                    vec![
                        Op::Output {
                            index: 0,
                            lane: 0,
                            shape: Shape::matrix(1, 3),
                            dtype: Dtype::I32,
                        },
                        Op::Reshape {
                            value: 0,
                            shape: Shape::vector(3),
                        },
                        Op::Output {
                            index: 1,
                            lane: 0,
                            shape: Shape::matrix(3, 8),
                            dtype: Dtype::F32,
                        },
                        Op::ReduceArgmax(2),
                        Op::Cast {
                            value: 3,
                            dtype: Dtype::I32,
                        },
                        Op::Add(1, 4),
                        Op::ChanPut { chan: 0, value: 5 },
                    ],
                )
            },
            small,
        ),
        (
            "synthetic_sink_call",
            TraceContainer {
                names: vec!["lora".into()],
                channels: vec![chan(Shape::vector(4), Dtype::F32, HostRole::None, true)],
                ports: Vec::new(),
                stages: vec![StageProgram {
                    stage: Stage::Prologue,
                    ops: vec![
                        Op::ChanRead(0),
                        Op::SinkCall {
                            name: 0,
                            args: vec![0],
                        },
                    ],
                }],
                externs: Vec::new(),
                inputs: Vec::new(),
            },
            with_sink,
        ),
    ]
}
