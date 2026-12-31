//! The guest-program contract every guest-capable backend runs: a program's
//! stage as an inferlet registered it, the seeds and logits a fire is given,
//! and what the host interpreter answers. A backend registers the case's
//! program, binds it with [`Case::wire_seeds`], fires it over
//! [`Case::buffer`] seated at [`Case::seats`] and reads [`Case::readers`]:
//! each channel's bytes are [`Case::expected`]'s, exactly.
//!
//! The split cases ([`split_stage`]) are that step's width-1 candidates
//! over one row a backend splits across its lane's blocks.
//!
//! The table cases ([`table_stage`]) read a table's rows, the table a channel
//! or a view of a vector.
//!
//! The beam cases are beam_search's step on Qwen3.5-0.8B (a 248,320-token
//! vocabulary): the beams' logits, their log-softmax plus the beams'
//! scores, flattened and cut to the top `width`, split into parent and
//! token, and the parents' mask rows gathered.

use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;

use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer, decode};
use eta_ir::op::Op;
use eta_ir::registry::{Axis, EngineCaps, OutputDecl, Stage};
use eta_ir::types::{Dtype, Literal, Shape, ValueId};
use eta_ir::validate::{BoundTrace, bind};

use crate::eval::interp::{Instance, NoKernels, PassInputs, Value};

/// Qwen3.5's vocabulary: the logits' width the beam cases bind at.
pub const QWEN35_VOCAB: u32 = 248_320;

/// How a case's logits are seated in the program's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// One lane's seat holds every row, one after another.
    OneLane,
    /// Each row is its own lane's seat, lane `r` the row `r`: an instance
    /// over several lanes of a fire, each lane's readout row wherever the
    /// fire lays it. The rows are laid last first, a row's gap between and
    /// NaN in it, so a backend that read every row from lane 0's seat reads
    /// the wrong ones.
    LaneARow,
}

/// One output seat a case binds: the program's `lane` reads `width` wide
/// rows `row_stride` apart from byte `offset` of [`Case::buffer`], from row
/// `row_offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seat {
    pub lane: u32,
    pub offset: u64,
    pub width: u32,
    pub row_stride: u32,
    pub row_offset: u32,
}

/// One case of the contract.
pub struct Case {
    pub name: &'static str,
    pub binding: Binding,
    pub bound: BoundTrace,
    /// The lanes' rows the fire carries (the beams).
    pub rows: u32,
    /// The width of each row of `logits`.
    pub vocab: u32,
    /// Every seeded channel's cell.
    pub seeds: Vec<(u32, Value)>,
    /// The model's logits, `rows` rows of `vocab`.
    pub logits: Vec<f32>,
    /// The channels the host reads, which the backend's must equal.
    pub readers: Vec<u32>,
}

/// What a platform documents of the f32 functions a guest step lowers
/// to: the most ulps each answers off the exact value. Its basic
/// arithmetic (+, -, *, /) is correctly rounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Accuracy {
    pub exp_ulps: u32,
    pub log_ulps: u32,
}

impl Accuracy {
    /// Metal's precise math (`MTLMathMode::Safe`, precise functions, which
    /// guest libraries compile with): Metal Shading Language Specification
    /// 4.1, Table 8.1, `exp` <= 4 ulp, `log` <= 4 ulp, `x + y`, `x - y`,
    /// `x * y`, `x / y` correctly rounded.
    pub const METAL_PRECISE: Accuracy = Accuracy {
        exp_ulps: 4,
        log_ulps: 4,
    };

    /// The interpreter's: Rust's `f32::exp` and `f32::ln`, the platform's
    /// libm, faithfully rounded (within 1 ulp) on the hosts the contract
    /// runs on.
    pub const HOST: Accuracy = Accuracy {
        exp_ulps: 1,
        log_ulps: 1,
    };
}

/// The beam step at widths 2 and 4, its logits in one lane's seat and a
/// lane a row.
#[must_use]
pub fn beam_stage() -> Vec<Case> {
    let w2 = include_bytes!("../fixtures/beam_stage/qwen35_w2.ptir");
    let w4 = include_bytes!("../fixtures/beam_stage/qwen35_w4.ptir");
    vec![
        case("beam w2", w2, QWEN35_VOCAB, Binding::OneLane),
        case("beam w4", w4, QWEN35_VOCAB, Binding::OneLane),
        case("beam w2, a lane a row", w2, QWEN35_VOCAB, Binding::LaneARow),
        case("beam w4, a lane a row", w4, QWEN35_VOCAB, Binding::LaneARow),
    ]
}

/// The split-row cases: a width-1 beam step's candidates (its carried score
/// relative to the best, broadcast over the row, plus the row's bf16
/// log-softmax), read off the model's row through views (squeezed to `[v]`,
/// then back to `[1, v]`) and cut to its top eight, values and ids: the
/// region a backend runs across its lane's blocks, each block a stretch of
/// the row. At a width that is a whole number of every split's 128-element
/// stretches and at one that is not, a stretch a block leaves unwritten
/// lands among the top (the row's log-probabilities are all below zero), so
/// the readers answer the interpreter's only where every element was
/// written as the one-block region writes it. The region ends in the row's
/// copy a later region reads: a block that copies past its own stretch
/// reads cells another block writes, a read before the write where it wins
/// (a backend's runner fills the region's scratch with a value above every
/// log-probability, so such a read lands among the top).
#[must_use]
pub fn split_stage() -> Vec<Case> {
    vec![
        split_case("split rows, whole stretches", 65_536),
        split_case("split rows, a ragged last stretch", 70_001),
        // Qwen3.5's vocabulary over sixteen blocks: an exact share of the
        // row's 16-byte quads cuts it off the 128-element stretches (block
        // 0's share ends at 15520, its stretch at 15488), so a copy cut by
        // shares reads cells another block writes.
        split_case("split rows, shares off the stretches", QWEN35_VOCAB),
    ]
}

fn split_case(name: &'static str, vocab: u32) -> Case {
    let row = Shape::matrix(1, vocab);
    let cell = |len: u32, dtype: Dtype, host_role: HostRole, seeded: bool| ChannelDecl {
        shape: Shape::vector(len),
        dtype: ChanDType::Concrete(dtype),
        capacity: 2,
        host_role,
        seeded,
    };
    let ops = vec![
        Op::ChanTake(0),
        Op::Output {
            index: 0,
            lane: 0,
            shape: row,
            dtype: Dtype::F32,
        },
        Op::Reshape {
            value: 1,
            shape: Shape::vector(vocab),
        },
        Op::Reshape {
            value: 2,
            shape: row,
        },
        Op::Cast {
            value: 3,
            dtype: Dtype::Bf16,
        },
        Op::ReduceMax(0),
        Op::Broadcast {
            value: 5,
            shape: Shape::vector(1),
        },
        Op::Sub(0, 6),
        Op::Cast {
            value: 7,
            dtype: Dtype::Bf16,
        },
        Op::Broadcast {
            value: 8,
            shape: row,
        },
        Op::ReduceMax(4),
        Op::Broadcast {
            value: 10,
            shape: row,
        },
        Op::Sub(4, 11),
        Op::Exp(12),
        Op::ReduceSum(13),
        Op::Log(14),
        Op::Broadcast {
            value: 15,
            shape: row,
        },
        Op::Sub(12, 16),
        Op::Add(9, 17),
        Op::Reshape {
            value: 18,
            shape: Shape::vector(vocab),
        },
        Op::TopK { input: 19, k: 8 },
        Op::Cast {
            value: 20,
            dtype: Dtype::F32,
        },
        Op::ChanPut { chan: 1, value: 22 },
        Op::ChanPut { chan: 2, value: 21 },
    ];
    let container = TraceContainer {
        names: vec!["logits".into()],
        channels: vec![
            cell(1, Dtype::F32, HostRole::Writer, true),
            cell(8, Dtype::F32, HostRole::Reader, false),
            cell(8, Dtype::U32, HostRole::Reader, false),
        ],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops,
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    };
    let logits = OutputDecl {
        name: "logits".into(),
        axis: Axis::Row,
        width: vocab,
        dtype: Dtype::F32,
        layers: 0,
        readout: true,
    };
    let caps = EngineCaps {
        lora: true,
        attn_page_mask: true,
    };
    let bound = bind(container, vec![vec![logits]], caps).expect("the split case binds");
    Case {
        name,
        binding: Binding::OneLane,
        bound,
        rows: 1,
        vocab,
        seeds: vec![(0, Value::F32(vec![-1.5]))],
        logits: plane(vocab as usize),
        readers: vec![1, 2],
    }
}

/// The width of the model's rows in every table case.
pub const TABLE_READ: u32 = 40;

/// The table cases: a table a channel holds, read by row. The channel is the
/// table, or (`flat`) a vector the program reshapes to it, which a backend
/// that copies nothing for a reshape reads by the vector's address and the
/// table's rows. Over one row, two and many.
///
/// The placed ones lay the model's columns beside those the table holds, as
/// a prompt's encodings are laid into a denoiser's input
/// (`inferlet::latent::conditions`): the rows gathered and transposed, the
/// columns set over them, transposed back and set in the table. The read
/// ones gather, set, broadcast, map and reduce the table's rows.
#[must_use]
pub fn table_stage() -> Vec<Case> {
    vec![
        placed_case("placed in 1 row of 2048", 1, 2048, false),
        placed_case("placed in 1 row of 2048, flat", 1, 2048, true),
        placed_case("placed in 1 row", 1, 64, false),
        placed_case("placed in 1 row, flat", 1, 64, true),
        placed_case("placed in 2 rows", 2, 64, false),
        placed_case("placed in 2 rows, flat", 2, 64, true),
        placed_case("placed in 33 rows", 33, 64, false),
        placed_case("placed in 33 rows, flat", 33, 64, true),
        read_case("1 row read", 1, false),
        read_case("1 row read, flat", 1, true),
        read_case("2 rows read", 2, false),
        read_case("2 rows read, flat", 2, true),
        read_case("33 rows read", 33, false),
        read_case("33 rows read, flat", 33, true),
    ]
}

/// The integer unaries at their edges, over a row of [`TABLE_READ`]: neg, abs
/// and sign of the least i32 (each wraps to itself, or is -1), of the values
/// about zero and of the largest an f32 holds; and of u32 past the i32s.
#[must_use]
pub fn integer_unaries() -> Case {
    const SIGNED: [f32; 10] = [
        -2_147_483_648.0,
        -2_147_483_520.0,
        -16_777_216.0,
        -3.0,
        -1.0,
        0.0,
        1.0,
        2.0,
        16_777_216.0,
        2_147_483_520.0,
    ];
    const UNSIGNED: [f32; 5] = [0.0, 1.0, 3.0, 2_147_483_648.0, 4_294_967_040.0];
    let row = Shape::matrix(1, TABLE_READ);
    let mut t = Tabled::new(false);
    for dtype in [Dtype::I32, Dtype::U32] {
        let value = t.table(1, TABLE_READ);
        let value = t.op(Op::Cast { value, dtype });
        for op in [Op::Neg(value), Op::Abs(value), Op::Sign(value)] {
            let value = t.op(op);
            let read = t.op(Op::Cast {
                value,
                dtype: Dtype::F32,
            });
            t.puts.push((row, read));
        }
    }
    let mut case = t.case("integer unaries", 1);
    let cells = |of: &[f32]| {
        Value::F32(
            of.iter()
                .copied()
                .cycle()
                .take(TABLE_READ as usize)
                .collect(),
        )
    };
    case.seeds = vec![(0, cells(&SIGNED)), (1, cells(&UNSIGNED))];
    case
}

/// A step that reads a value it picks, over `rows` of seven cells in every
/// dtype: a row's last word is not full. `step` is given the values (from -50
/// for the signed), others beside them, a table to pick by, and its dtype;
/// what it answers is read as f32.
fn picked_case(
    name: &'static str,
    [rows, picks]: [u32; 2],
    by: &[f32],
    dtypes: &[Dtype],
    step: impl Fn(&mut Tabled, [ValueId; 3], Dtype) -> (Shape, Op),
) -> Case {
    const WIDE: u32 = 7;
    let mut t = Tabled::new(false);
    let tables = [t.table(rows, WIDE), t.table(picks, WIDE)];
    let table = t.table(1, by.len() as u32);
    let by_shape = Shape::vector(by.len() as u32);
    let value = t.op(Op::Reshape {
        value: table,
        shape: by_shape,
    });
    let half = t.op(Op::Const(Literal::F32(50.0)));
    for &dtype in dtypes {
        let [x, y] = tables.map(|table| {
            let signed = !matches!(dtype, Dtype::U32 | Dtype::Bool);
            let value = if signed {
                t.op(Op::Sub(table, half))
            } else {
                table
            };
            t.op(Op::Cast { value, dtype })
        });
        let (shape, op) = step(&mut t, [x, y, value], dtype);
        let value = t.op(op);
        let read = t.op(Op::Cast {
            value,
            dtype: Dtype::F32,
        });
        t.puts.push((shape, read));
    }
    let mut case = t.case(name, 1);
    let cells = |rows: u32, by: u32| {
        let cell = |at: u32| (at * by % 101) as f32;
        Value::F32((0..rows * WIDE).map(cell).collect())
    };
    case.seeds = vec![
        (0, cells(rows, 37)),
        (1, cells(picks, 53)),
        (2, Value::F32(by.to_vec())),
    ];
    case
}

/// Every dtype a step reads a value of.
const EVERY: [Dtype; 5] = [Dtype::F32, Dtype::Bf16, Dtype::I32, Dtype::U32, Dtype::Bool];

/// The rows a scatter or a gather is asked: past each end, and one twice.
const ROWS: [f32; 6] = [4.0, -1.0, 0.0, 9.0, 4.0, 2.0];

/// A select and the scatters, in every dtype.
#[must_use]
pub fn selects_and_scatters() -> Vec<Case> {
    let by: Vec<f32> = (0..35).map(|at| (at % 3) as f32).collect();
    let laid = Shape::matrix(5, 7);
    let index = |t: &mut Tabled, value| {
        t.op(Op::Cast {
            value,
            dtype: Dtype::I32,
        })
    };
    vec![
        picked_case("select", [5, 5], &by, &EVERY, |t, [a, b, by], _| {
            let by = t.op(Op::Reshape {
                value: by,
                shape: laid,
            });
            let one = t.op(Op::Const(Literal::F32(1.0)));
            let cond = t.op(Op::Eq(by, one));
            (laid, Op::Select { cond, a, b })
        }),
        picked_case(
            "scatter set",
            [5, 6],
            &ROWS,
            &EVERY,
            |t, [base, vals, by], _| {
                let idx = index(t, by);
                (laid, Op::ScatterSet { base, idx, vals })
            },
        ),
        picked_case(
            "scatter add",
            [5, 6],
            &ROWS,
            &EVERY[..4],
            |t, [base, vals, by], _| {
                let idx = index(t, by);
                (laid, Op::ScatterAdd { base, idx, vals })
            },
        ),
    ]
}

/// The gathers of rows and of a cell a row, in every dtype.
#[must_use]
pub fn gathers() -> Vec<Case> {
    let index = |t: &mut Tabled, value| {
        t.op(Op::Cast {
            value,
            dtype: Dtype::I32,
        })
    };
    let cells = [6.0, -1.0, 0.0, 7.0, 3.0];
    vec![
        picked_case("gather", [5, 5], &ROWS, &EVERY, |t, [src, _, by], _| {
            let idx = index(t, by);
            (Shape::matrix(6, 7), Op::Gather { src, idx })
        }),
        picked_case(
            "gather a row",
            [5, 5],
            &cells,
            &EVERY,
            |t, [src, _, by], _| {
                let idx = index(t, by);
                (Shape::vector(5), Op::GatherRow { src, idx })
            },
        ),
    ]
}

/// A table case's ops, each of one result, and its channels: the seeded
/// ones, then the readers.
struct Tabled {
    flat: bool,
    ops: Vec<Op>,
    seeded: Vec<Shape>,
    puts: Vec<(Shape, ValueId)>,
}

impl Tabled {
    fn new(flat: bool) -> Tabled {
        Tabled {
            flat,
            ops: Vec::new(),
            seeded: Vec::new(),
            puts: Vec::new(),
        }
    }

    fn op(&mut self, op: Op) -> ValueId {
        self.ops.push(op);
        self.ops.len() as ValueId - 1
    }

    fn constant(&mut self, value: u32) -> ValueId {
        self.op(Op::Const(Literal::U32(value)))
    }

    /// `[rows, width]` a channel is seeded with.
    fn table(&mut self, rows: u32, width: u32) -> ValueId {
        let shape = Shape::matrix(rows, width);
        let chan = self.seeded.len() as u32;
        self.seeded.push(if self.flat {
            Shape::vector(rows * width)
        } else {
            shape
        });
        let value = self.op(Op::ChanTake(chan));
        if self.flat {
            self.op(Op::Reshape { value, shape })
        } else {
            value
        }
    }

    fn output(&mut self, rows: u32, width: u32) -> ValueId {
        self.op(Op::Output {
            index: 0,
            lane: 0,
            shape: Shape::matrix(rows, width),
            dtype: Dtype::F32,
        })
    }

    fn case(mut self, name: &'static str, rows: u32) -> Case {
        let cell = |shape: Shape, host_role: HostRole| ChannelDecl {
            shape,
            dtype: ChanDType::Concrete(Dtype::F32),
            capacity: 2,
            host_role,
            seeded: host_role == HostRole::Writer,
        };
        let held = self.seeded.len() as u32;
        let mut channels: Vec<ChannelDecl> = Vec::new();
        channels.extend(self.seeded.iter().map(|&s| cell(s, HostRole::Writer)));
        for (chan, &(shape, value)) in (held..).zip(&self.puts) {
            channels.push(cell(shape, HostRole::Reader));
            self.ops.push(Op::ChanPut { chan, value });
        }
        let readers = (held..channels.len() as u32).collect();
        let seeds = (0..)
            .zip(&self.seeded)
            .map(|(chan, shape)| {
                let cells = (0..shape.numel()).map(|at| (at + 1) as f32).collect();
                (chan, Value::F32(cells))
            })
            .collect();
        let container = TraceContainer {
            names: vec!["logits".into()],
            channels,
            ports: Vec::new(),
            stages: vec![StageProgram {
                stage: Stage::Epilogue,
                ops: self.ops,
            }],
            externs: Vec::new(),
            inputs: Vec::new(),
        };
        let logits = OutputDecl {
            name: "logits".into(),
            axis: Axis::Row,
            width: TABLE_READ,
            dtype: Dtype::F32,
            layers: 0,
            readout: true,
        };
        let bound = bind(container, vec![vec![logits]], EngineCaps::default())
            .expect("the table case binds");
        Case {
            name,
            binding: Binding::OneLane,
            bound,
            rows,
            vocab: TABLE_READ,
            seeds,
            logits: plane((rows * TABLE_READ) as usize),
            readers,
        }
    }
}

/// The model's columns laid last in a table of `[rows, width]`.
fn placed_case(name: &'static str, rows: u32, width: u32, flat: bool) -> Case {
    let mut t = Tabled::new(flat);
    let base = t.table(rows, width);
    let part = t.output(rows, TABLE_READ);
    let idx = t.op(Op::Iota { len: rows });
    let strip = t.op(Op::Gather { src: base, idx });
    let strip = t.op(Op::Transpose(strip));
    let columns = t.op(Op::Iota { len: TABLE_READ });
    let from = t.constant(width - TABLE_READ);
    let columns = t.op(Op::Add(columns, from));
    let part = t.op(Op::Transpose(part));
    let strip = t.op(Op::ScatterSet {
        base: strip,
        idx: columns,
        vals: part,
    });
    let vals = t.op(Op::Transpose(strip));
    let laid = t.op(Op::ScatterSet { base, idx, vals });
    t.puts.push((Shape::matrix(rows, width), laid));
    t.case(name, rows)
}

/// A table's rows gathered, set, broadcast, mapped and summed.
fn read_case(name: &'static str, rows: u32, flat: bool) -> Case {
    const WIDTH: u32 = TABLE_READ;
    let mut t = Tabled::new(flat);
    let (whole, three) = (Shape::matrix(rows, WIDTH), Shape::matrix(3, WIDTH));
    let table = t.table(rows, WIDTH);
    // The last row, the first, and the second (or the first).
    let idx = t.op(Op::Iota { len: 3 });
    let last = t.constant(rows - 1);
    let idx = t.op(Op::Add(idx, last));
    let count = t.constant(rows);
    let idx = t.op(Op::Rem(idx, count));
    let read = t.op(Op::Gather { src: table, idx });
    let mapped = t.op(Op::Neg(read));
    t.puts.extend([(three, read), (three, mapped)]);
    let idx = t.op(Op::Broadcast {
        value: last,
        shape: Shape::vector(1),
    });
    let vals = t.output(1, WIDTH);
    let base = table;
    let set = t.op(Op::ScatterSet { base, idx, vals });
    t.puts.push((whole, set));
    let row = t.table(1, WIDTH);
    let row = t.op(Op::Broadcast {
        value: row,
        shape: three,
    });
    t.puts.push((three, row));
    let column = t.table(rows, 1);
    let column = t.op(Op::Broadcast {
        value: column,
        shape: whole,
    });
    let sum = t.op(Op::Add(table, column));
    t.puts.push((whole, sum));
    let sum = t.op(Op::ReduceSum(table));
    t.puts.push((Shape::vector(rows), sum));
    t.case(name, 1)
}

fn case(name: &'static str, bytes: &[u8], vocab: u32, binding: Binding) -> Case {
    let container = decode(bytes).expect("a fixture decodes");
    let rows = container.channels[0].shape.dims()[0];
    let mut seeds = Vec::new();
    for (index, channel) in container.channels.iter().enumerate() {
        if !channel.seeded {
            continue;
        }
        let cells: u32 = channel
            .shape
            .dims()
            .iter()
            .take(channel.shape.rank())
            .product();
        let cells = cells as usize;
        let value = match channel.dtype {
            ChanDType::Concrete(Dtype::F32) => {
                Value::F32((0..cells).map(|k| -(k as f32) * 0.75).collect())
            }
            ChanDType::Concrete(Dtype::I32) => Value::I32((0..cells).map(|k| k as i32).collect()),
            ChanDType::Concrete(Dtype::U32) => {
                Value::U32((0..cells).map(|k| (k as u32) % 3).collect())
            }
            ChanDType::Concrete(Dtype::Bool) => {
                Value::Bool((0..cells).map(|k| k % 5 == 0).collect())
            }
            other => panic!("{name}: channel {index} of {other:?}"),
        };
        seeds.push((index as u32, value));
    }
    let readers = container
        .channels
        .iter()
        .enumerate()
        .filter(|(_, channel)| channel.host_role == HostRole::Reader)
        .map(|(index, _)| index as u32)
        .collect();
    let logits = OutputDecl {
        name: "logits".into(),
        axis: Axis::Row,
        width: vocab,
        dtype: Dtype::F32,
        layers: 0,
        readout: true,
    };
    let caps = EngineCaps {
        lora: true,
        attn_page_mask: true,
    };
    let bound = bind(container, vec![vec![logits]], caps).expect("a fixture binds");
    Case {
        name,
        binding,
        bound,
        rows,
        vocab,
        seeds,
        logits: plane(rows as usize * vocab as usize),
        readers,
    }
}

/// Logits in [-8, 8): a fixed xorshift stream.
fn plane(len: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 / (1u64 << 53) as f64) as f32 * 16.0 - 8.0
        })
        .collect()
}

/// A cell as a channel carries it on the wire: a bool a bit, the first in
/// the first byte's lowest bit; any other value its little-endian bytes.
#[must_use]
pub fn wire(value: &Value) -> Vec<u8> {
    match value {
        Value::Bool(bits) => {
            let mut out = vec![0u8; bits.len().div_ceil(8)];
            for (index, &bit) in bits.iter().enumerate() {
                if bit {
                    out[index / 8] |= 1 << (index % 8);
                }
            }
            out
        }
        other => other.to_le_bytes(),
    }
}

impl Case {
    /// Where row `row` of [`Case::logits`] lies in [`Case::buffer`], in
    /// floats.
    fn row_at(&self, row: u32) -> u64 {
        let pitch = u64::from(self.vocab);
        match self.binding {
            Binding::OneLane => u64::from(row) * pitch,
            Binding::LaneARow => u64::from(self.rows - 1 - row) * 2 * pitch,
        }
    }

    /// The f32 buffer a backend uploads and seats the logits in.
    #[must_use]
    pub fn buffer(&self) -> Vec<f32> {
        let vocab = self.vocab as usize;
        let len = (0..self.rows)
            .map(|row| self.row_at(row) as usize + vocab)
            .max()
            .unwrap_or(0);
        let mut out = vec![f32::NAN; len];
        for row in 0..self.rows {
            let (at, from) = (self.row_at(row) as usize, row as usize * vocab);
            out[at..at + vocab].copy_from_slice(&self.logits[from..from + vocab]);
        }
        out
    }

    /// The seats a backend binds the logits to, byte offsets into
    /// [`Case::buffer`].
    #[must_use]
    pub fn seats(&self) -> Vec<Seat> {
        let seat = |lane: u32, row: u32| Seat {
            lane,
            offset: self.row_at(row) * 4,
            width: self.vocab,
            row_stride: self.vocab,
            row_offset: 0,
        };
        match self.binding {
            Binding::OneLane => vec![seat(0, 0)],
            Binding::LaneARow => (0..self.rows).map(|row| seat(row, row)).collect(),
        }
    }

    /// The seeds as a bind takes them.
    #[must_use]
    pub fn wire_seeds(&self) -> Vec<(u32, Vec<u8>)> {
        self.seeds
            .iter()
            .map(|(channel, value)| (*channel, wire(value)))
            .collect()
    }

    /// The most an f32 cell this step writes may stand off the
    /// interpreter's, a backend whose math is `device`'s answering it:
    /// equal up to stated rounding (the guest-lowering contract: float math
    /// agrees within rounding, while integer, comparison, ordering, mask and
    /// RNG-bit results are exact), derived from what each side documents,
    /// not picked.
    ///
    /// The step is a log-softmax over `vocab` (a score is `x - max -
    /// log(S)`, `S` the sum of `exp(x - max)`, then added to a carried
    /// score). Both sides sum in the canonical order (32-lane trees, five
    /// adds a level), so the sum's own rounding differs only through its
    /// inputs and each add's last bit. Per side:
    /// - each `exp` is off by its ulps, relative to the term;
    /// - each of the tree's adds on the path rounds once (half an ulp,
    ///   relative);
    /// - `log(S)` is off by its ulps of `log(S)`, at most `log(vocab)`
    ///   since `S` lies in `[1, vocab]`, plus the sum's relative error;
    /// - the three correctly rounded adds after it round once each.
    #[must_use]
    pub fn f32_bound(&self, device: Accuracy, cell: f32) -> f32 {
        let host = Accuracy::HOST;
        let ulp = |x: f64| -> f64 {
            2f64.powi(x.abs().max(f64::from(f32::MIN_POSITIVE)).log2().floor() as i32 - 23)
        };
        let unit = 2f64.powi(-24);
        let levels = f64::from(self.vocab.max(2)).log(32.0).ceil();
        let depth = 5.0 * levels;
        let exp = f64::from(device.exp_ulps + host.exp_ulps) * 2f64.powi(-23);
        let sum = exp + 2.0 * depth * unit;
        let log =
            f64::from(device.log_ulps + host.log_ulps) * ulp(f64::from(self.vocab).ln()) + sum;
        (log + 6.0 * ulp(f64::from(cell))) as f32
    }

    /// Whether `got` answers `want` for channel `channel`, as a backend of
    /// `device`'s math writes it `steps` steps in (each side carrying its own
    /// scores, so the bound adds up a step at a time): an f32 cell within
    /// `steps` times [`Case::f32_bound`] of the interpreter's, every other
    /// cell (ids, parents, masks) byte for byte. The one check every
    /// backend's contract test makes.
    ///
    /// # Errors
    ///
    /// Each cell that disagrees, by index, with both values and the bound.
    pub fn agrees(
        &self,
        channel: u32,
        got: &[u8],
        want: &[u8],
        device: Accuracy,
        steps: u32,
    ) -> Result<(), String> {
        if got.len() != want.len() {
            return Err(format!(
                "{}: channel {channel}: {} bytes, the interpreter's {}",
                self.name,
                got.len(),
                want.len()
            ));
        }
        let floats = matches!(
            self.bound
                .container
                .channels
                .get(channel as usize)
                .map(|c| c.dtype),
            Some(ChanDType::Concrete(Dtype::F32))
        );
        if !floats {
            return if got == want {
                Ok(())
            } else {
                Err(format!(
                    "{}: channel {channel}: {got:02x?} != {want:02x?}",
                    self.name
                ))
            };
        }
        let cell = |bytes: &[u8; 4]| f32::from_le_bytes(*bytes);
        let wrong: Vec<String> = got
            .as_chunks::<4>()
            .0
            .iter()
            .zip(want.as_chunks::<4>().0)
            .enumerate()
            .filter_map(|(at, (g, w))| {
                let (g, w) = (cell(g), cell(w));
                let bound = self.f32_bound(device, w) * steps.max(1) as f32;
                let off = (g - w).abs();
                // a NaN is off too
                off.partial_cmp(&bound).is_none_or(std::cmp::Ordering::is_gt).then(|| {
                    format!(
                        "cell {at}: {g} ({:#010x}) vs {w} ({:#010x}), off {off:e} past {bound:e}",
                        g.to_bits(),
                        w.to_bits()
                    )
                })
            })
            .collect();
        if wrong.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "{}: channel {channel}: {}",
                self.name,
                wrong.join("; ")
            ))
        }
    }

    /// What the host interpreter puts in each of [`Case::readers`], as the
    /// wire carries it.
    #[must_use]
    pub fn expected(&self) -> Vec<Vec<u8>> {
        let mut reference = Instance::new(&self.bound, &self.seeds).expect("the case instantiates");
        let inputs = PassInputs {
            outputs: vec![("logits".to_string(), 0, Value::F32(self.logits.clone()))],
        };
        let stepped = reference
            .step(&self.bound, &inputs, &mut NoKernels)
            .expect("the interpreter steps");
        assert!(stepped.committed, "{}: {:?}", self.name, stepped.missed);
        self.readers
            .iter()
            .map(|&channel| {
                wire(
                    &reference
                        .host_take(&self.bound, channel)
                        .expect("a reader holds a cell"),
                )
            })
            .collect()
    }
}

/// One bf16 step at `x`'s magnitude: the spacing of bf16 values in `x`'s
/// binade, `2^(exponent - 7)`.
#[must_use]
pub fn bf16_step(x: f32) -> f32 {
    let x = x.abs();
    if x == 0.0 || !x.is_finite() {
        return 0.0;
    }
    (2f32).powi(x.log2().floor() as i32 - 7)
}

/// How far two paths' logit rows at one step moved apart: the drift a
/// parting is read against ([`near_tie`]).
#[derive(Clone, Copy, Debug)]
pub enum Drift<'a> {
    /// Both paths' full logit rows at the parting's step, the same history
    /// before it.
    Rows { a: &'a [f32], b: &'a [f32] },
    /// No row to measure: the per-logit drift is stated, `steps` bf16 steps
    /// at the top logit `top`, the depth the logits passed through
    /// propagating each layer's rounding up to them.
    Depth { top: f32, steps: f32 },
}

/// The top-p sampler a parting's decision was drawn under: a token is kept
/// while the probability mass (at `temperature`) of the tokens ranked above
/// it is below `top_p`, as `CummassLe` keeps it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nucleus {
    pub temperature: f32,
    pub top_p: f32,
}

/// Which clause of the rule admitted a parting ([`near_tie`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clause {
    /// The decision's gap is within twice the drift.
    Gap,
    /// A contested token's nucleus membership flipped on the drift's move of
    /// the mass above it.
    NucleusEdge,
}

impl Clause {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Clause::Gap => "gap",
            Clause::NucleusEdge => "nucleus-edge",
        }
    }
}

/// A parting of two runs read under contract A: what was measured and the
/// verdict.
#[derive(Clone, Debug, PartialEq)]
pub struct Parting {
    /// The decision's gap at the parting: its top-1 less its top-2, in
    /// logit units.
    pub gap: f32,
    /// The largest per-logit drift between the two paths' rows (or the
    /// stated one, [`Drift::Depth`]).
    pub drift_max: f32,
    /// The drift's root mean square over the row (the stated drift where no
    /// row was measured).
    pub drift_rms: f32,
    /// Each contested token's rank by its |drift| among the row's: how many
    /// entries moved strictly more (0 is the row's largest move). Empty
    /// where no row was measured.
    pub ranks: Vec<usize>,
    /// The gap's bound: twice the drift.
    pub bound: f32,
    /// Whether the drift is diffuse: no contested token moved more than
    /// every other entry of the row. `None` where no row was measured.
    pub diffuse: Option<bool>,
    /// Each contested token's exclusive mass (the mass ranked above it) in
    /// each path, where a [`Nucleus`] was given and rows were measured.
    pub excl: Vec<(f64, f64)>,
    /// The clause that admitted the parting; `None` where none did.
    pub clause: Option<Clause>,
    /// The verdict: a near-tie contract A admits.
    pub tie: bool,
}

/// Whether two runs that part at one step part on a near-tie contract A
/// admits ("equal up to stated bf16 near-ties"), the decision there going
/// to a different one of `contested` (each path's pick) by `gap` (the
/// decision's top-1 less its top-2, in logit units), drawn under `nucleus`
/// where a top-p sampler drew it.
///
/// The rule, as stated for the contract. The drift must be diffuse, and one
/// of the two clauses must hold:
/// - Diffuse: a contested token's |drift| is an outlier when it exceeds the
///   |drift| of every entry of the row other than the contested pair, i.e.
///   the move that decided the parting is larger than any move rounding
///   made anywhere else in the row. A concentrated move on the contested
///   tokens is a bug even within the bounds below: rounding has no reason
///   to favour the tokens the decision weighed.
/// - Gap ([`Clause::Gap`]): the gap is within twice the largest per-logit
///   drift between the two paths at that step, measured over the full row:
///   each of the two contested logits may round its own way by up to that
///   drift, so the pair's difference can move by twice it.
/// - Nucleus edge ([`Clause::NucleusEdge`]): a contested token is kept by
///   one path's nucleus and not the other's (`top_p` lies between its two
///   exclusive masses), and the masses differ by no more than the largest
///   drift `D` can move them: `excl x (e^(2 D / T) - 1)`, every probability
///   above the token scaled by at most `e^(2 D / T)` against the sum.
///
/// Without a row ([`Drift::Depth`]) only the gap clause is read, against
/// twice the stated drift (2 x bf16 step x the propagated depth bound),
/// and `diffuse` is `None`.
#[must_use]
pub fn near_tie(
    gap: f32,
    contested: &[usize],
    drift: Drift<'_>,
    nucleus: Option<Nucleus>,
) -> Parting {
    match drift {
        Drift::Depth { top, steps } => {
            let drift = bf16_step(top) * steps;
            let tie = gap <= 2.0 * drift;
            Parting {
                gap,
                drift_max: drift,
                drift_rms: drift,
                ranks: Vec::new(),
                bound: 2.0 * drift,
                diffuse: None,
                excl: Vec::new(),
                clause: tie.then_some(Clause::Gap),
                tie,
            }
        }
        Drift::Rows { a, b } => {
            let moved: Vec<f32> = a.iter().zip(b).map(|(x, y)| (y - x).abs()).collect();
            let drift_max = moved.iter().copied().fold(0.0f32, f32::max);
            let drift_rms = if moved.is_empty() {
                0.0
            } else {
                let squares: f64 = moved.iter().map(|d| f64::from(*d) * f64::from(*d)).sum();
                (squares / moved.len() as f64).sqrt() as f32
            };
            let at = |token: usize| moved.get(token).copied().unwrap_or(f32::INFINITY);
            let ranks = contested
                .iter()
                .map(|&token| moved.iter().filter(|d| **d > at(token)).count())
                .collect();
            let elsewhere = moved
                .iter()
                .enumerate()
                .filter(|(token, _)| !contested.contains(token))
                .map(|(_, d)| *d)
                .fold(0.0f32, f32::max);
            let diffuse = contested.iter().all(|&token| at(token) <= elsewhere);
            let bound = 2.0 * drift_max;
            let excl: Vec<(f64, f64)> = nucleus.map_or_else(Vec::new, |n| {
                contested
                    .iter()
                    .map(|&token| {
                        (
                            exclusive_mass(a, n.temperature, token),
                            exclusive_mass(b, n.temperature, token),
                        )
                    })
                    .collect()
            });
            let edge = nucleus
                .is_some_and(|n| excl.iter().any(|&(x, y)| nucleus_edge(x, y, n, drift_max)));
            let clause = if !diffuse {
                None
            } else if gap <= bound {
                Some(Clause::Gap)
            } else if edge {
                Some(Clause::NucleusEdge)
            } else {
                None
            };
            Parting {
                gap,
                drift_max,
                drift_rms,
                ranks,
                bound,
                diffuse: Some(diffuse),
                excl,
                clause,
                tie: clause.is_some(),
            }
        }
    }
}

/// The probability mass `row`'s softmax at `temperature` ranks above
/// `token`: every token of greater probability, and of equal probability at
/// a lower index, as a descending sort orders them.
#[must_use]
pub fn exclusive_mass(row: &[f32], temperature: f32, token: usize) -> f64 {
    let t = f64::from(temperature);
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weight = |x: f32| ((f64::from(x) - f64::from(top)) / t).exp();
    let total: f64 = row.iter().map(|x| weight(*x)).sum();
    let Some(&own) = row.get(token) else {
        return f64::NAN;
    };
    row.iter()
        .enumerate()
        .filter(|&(at, x)| *x > own || (*x == own && at < token))
        .map(|(_, x)| weight(*x))
        .sum::<f64>()
        / total
}

/// The nucleus-edge clause of [`near_tie`] for one contested token whose
/// exclusive mass is `a` in one path and `b` in the other: the nucleus
/// keeps it in one path alone, and the masses differ by no more than a
/// drift of `drift_max` moves them.
#[must_use]
pub fn nucleus_edge(a: f64, b: f64, nucleus: Nucleus, drift_max: f32) -> bool {
    let p = f64::from(nucleus.top_p);
    let flipped = (a < p) != (b < p);
    let reach =
        a.max(b) * ((2.0 * f64::from(drift_max) / f64::from(nucleus.temperature)).exp() - 1.0);
    flipped && (a - b).abs() <= reach
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device's score one ulp off the interpreter's agrees, as the
    /// documented accuracy allows (an M5 Pro's precise exp / log answered
    /// 0xc11a7965 where the host answered 0xc11a7966); a score off past the
    /// bound does not, nor does a token id off by one.
    #[test]
    fn a_score_within_the_documented_rounding_agrees_and_an_id_is_exact() {
        let cases = beam_stage();
        let w2 = &cases[2];
        let scores = |words: [u32; 2]| -> Vec<u8> {
            words
                .iter()
                .flat_map(|w| f32::from_bits(*w).to_le_bytes())
                .collect()
        };
        let want = scores([0xC11A_7966, 0xC11A_7966]);
        let float = w2
            .bound
            .container
            .channels
            .iter()
            .position(|c| matches!(c.dtype, ChanDType::Concrete(Dtype::F32)))
            .expect("a score channel") as u32;
        let near = scores([0xC11A_7965, 0xC11A_7965]);
        assert_eq!(
            w2.agrees(float, &near, &want, Accuracy::METAL_PRECISE, 1),
            Ok(())
        );
        let bound = w2.f32_bound(Accuracy::METAL_PRECISE, f32::from_bits(0xC11A_7966));
        assert!(bound < 1e-4, "the bound is rounding, not slack: {bound:e}");
        let far = scores([
            0xC11A_7966,
            (f32::from_bits(0xC11A_7966) + 4.0 * bound).to_bits(),
        ]);
        assert!(
            w2.agrees(float, &far, &want, Accuracy::METAL_PRECISE, 1)
                .is_err()
        );
        let ids = w2.readers[0];
        let id = 51_616u32.to_le_bytes().to_vec();
        let off = 51_617u32.to_le_bytes().to_vec();
        assert!(
            w2.agrees(ids, &off, &id, Accuracy::METAL_PRECISE, 1)
                .is_err()
        );
        assert_eq!(w2.agrees(ids, &id, &id, Accuracy::METAL_PRECISE, 1), Ok(()));
    }

    /// The 48_6 parting (Qwen3-0.6B on Vulkan, a 48-row tiled prefill
    /// against a 16-row tail over cached pages): a 0.092 gap, the row
    /// moving up to 3 steps everywhere and the contested pair 1 and 2: a
    /// near-tie. The same gap with the pair alone moving is a bug, and a gap
    /// past twice the drift is no tie.
    #[test]
    fn a_parting_is_a_tie_on_diffuse_drift_within_twice_its_largest_move() {
        let step = bf16_step(14.0625);
        assert_eq!(step, 0.0625);
        let mut a = vec![0.0f32; 64];
        let mut b = a.clone();
        for (at, x) in a.iter_mut().enumerate() {
            *x = 10.0 + at as f32 / 8.0;
        }
        for (at, (x, y)) in a.iter().zip(b.iter_mut()).enumerate() {
            *y = x + step * [0.0, 1.0, -1.0, 2.0][at % 4];
        }
        b[40] = a[40] + 3.0 * step;
        // The contested pair: 943 and 729's moves, -1 and +2 steps.
        b[5] = a[5] - step;
        b[7] = a[7] + 2.0 * step;
        let parting = near_tie(0.092, &[5, 7], Drift::Rows { a: &a, b: &b }, None);
        assert!(parting.tie, "{parting:?}");
        assert_eq!(parting.drift_max, 3.0 * step);
        assert_eq!(parting.diffuse, Some(true));
        assert!(
            parting.ranks.iter().all(|rank| *rank > 0),
            "{:?}",
            parting.ranks
        );
        assert!(
            !near_tie(0.40, &[5, 7], Drift::Rows { a: &a, b: &b }, None).tie,
            "past twice the drift"
        );

        // The decision's pair alone moving past every other entry: structured.
        let mut c = a.clone();
        c[3] = a[3] + step;
        c[5] = a[5] - 2.0 * step;
        c[7] = a[7] + 2.0 * step;
        let concentrated = near_tie(0.092, &[5, 7], Drift::Rows { a: &a, b: &c }, None);
        assert_eq!(concentrated.diffuse, Some(false));
        assert!(!concentrated.tie, "{concentrated:?}");
        assert_eq!(concentrated.ranks, vec![0, 0]);

        let stated = near_tie(
            0.092,
            &[5, 7],
            Drift::Depth {
                top: 14.0625,
                steps: 1.0,
            },
            None,
        );
        assert_eq!(
            (stated.bound, stated.diffuse, stated.tie),
            (0.125, None, true)
        );
    }

    /// Seed 12's parting (Qwen3-0.6B on Vulkan, top-p T 0.6 p 0.95, token
    /// 16): a 1.45 gap past twice its 0.219 drift, but token 990's
    /// exclusive mass is 0.9522 in one path (dropped) and 0.9477 in the
    /// other (kept): the nucleus edge moved across p on rounding. A row
    /// built the same way is admitted by that clause, by name; the same
    /// flip on a mass move the drift cannot reach is not.
    #[test]
    fn a_nucleus_edge_crossed_on_rounding_is_a_tie_by_its_own_clause() {
        let seed12 = Nucleus {
            temperature: 0.6,
            top_p: 0.95,
        };
        assert!(nucleus_edge(0.952_162, 0.947_712, seed12, 0.218_75));
        assert!(
            !nucleus_edge(0.952_162, 0.951_000, seed12, 0.218_75),
            "kept by neither"
        );
        assert!(
            !nucleus_edge(0.99, 0.90, seed12, 0.001),
            "past what the drift moves"
        );

        // Three tokens at T 1: token 2's mass above it is 0.952 in one path
        // (dropped at p 0.95) and 0.9475 in the other (kept); token 1 moves
        // more than either contested token, so the drift is diffuse.
        let nucleus = Nucleus {
            temperature: 1.0,
            top_p: 0.95,
        };
        let logits = |probs: [f64; 3]| probs.map(|p| p.ln() as f32).to_vec();
        let a = logits([0.900, 0.052, 0.048]);
        let b = logits([0.890, 0.0575, 0.0525]);
        let parting = near_tie(1.0, &[0, 2], Drift::Rows { a: &a, b: &b }, Some(nucleus));
        assert_eq!(parting.clause, Some(Clause::NucleusEdge), "{parting:?}");
        assert!(parting.tie);
        assert_eq!(Clause::NucleusEdge.name(), "nucleus-edge");
        assert!(
            (parting.excl[1].0 - 0.952).abs() < 1e-6 && (parting.excl[1].1 - 0.9475).abs() < 1e-6
        );
        assert_eq!(
            near_tie(1.0, &[0, 2], Drift::Rows { a: &a, b: &b }, None).clause,
            None
        );
        assert_eq!(
            near_tie(0.01, &[0, 2], Drift::Rows { a: &a, b: &b }, Some(nucleus)).clause,
            Some(Clause::Gap)
        );
    }
}
