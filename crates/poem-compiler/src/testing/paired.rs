//! One small program an op, each of two classes that run the same maths over
//! weights of their own: a fire of both puts one class's rows behind the
//! other's, and a kernel that leaves out its window's first row or first lane
//! answers there with rows not its own. The device suites fire them
//! (`backend-gpu/suite/paired.rs`), each lane against what it answers alone.
//!
//! [`CASES`] is held to the IR's ops: one with no case and no reason in
//! [`UNPAIRED`] fails [`uncovered`]'s test.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use poem::ops::elemwise::ModulateForm::{Scale, ScaleShift, TanhGate};
use poem::ops::{attn, conv, elemwise, gather, linear, rows, sampling, ssm};
use poem::{
    Dtype, ForwardHybrid, IndexScore, Input, InputAxis, Platform, Request, StateRows, Trace, Value,
    Weight, fact,
};
use poem_ir::{
    ConvOut, Def, GluAct, Operands as _, Operation, PixelOrder, Pooling, RaggedMask, ReduceAxis,
    RopeForm, RouteScore, TapKind, Turn, UnaryOp,
};

/// The two classes, in the order the program names them.
pub const CLASSES: [&str; 2] = ["one", "two"];
pub const VOCAB: u32 = 64;
/// The voxels of a token row where a case reads clips.
pub const PATCH: [u32; 3] = [1, 2, 2];
/// The side of a pixel patch, and the merge its rows are pooled by.
pub const SIDE: u32 = 4;
pub const MERGE: u32 = 2;
/// The positions one pool entry holds.
const RATIO: u32 = 4;
/// What a row's `top_k` keeps: the one count every engine has a kernel for.
const TOP: u32 = 8;

const W: u32 = 64;
const HEAD: u32 = 32;
const HEADS: u32 = 2;
const PLANE: u32 = HEAD * HEADS;
const SCALE: f32 = 0.18;

/// What a lane of a case brings beside its tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Brings {
    Tokens,
    /// A clip of [`PATCH`] voxels a token row, one channel each, f32.
    Clip,
    /// A clip of one voxel a token row, which no token row reads: alone, the
    /// lane brings a longer one, so only there do its axes lie apart.
    ClipApart,
    /// A picture of `MERGE x MERGE` patches a token row.
    Picture,
}

/// The state a case's lanes keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Keeps {
    Nothing,
    /// Keys and values, one row a position.
    Kv,
    /// A record that every row steps.
    Record,
}

pub struct Case {
    pub name: &'static str,
    pub brings: Brings,
    pub keeps: Keeps,
    /// Whether its load is asked to take rows back
    /// ([`poem_ir::Facts::retracts`]).
    retracts: bool,
    /// Whether the second class's maths runs over the rows its lanes read out,
    /// every row they fire, where a lane of the first reads out its last
    /// alone: the class's values then start at one row of the fire, and its
    /// tokens' tables at another. As served, neither class's does.
    pub reads_out: bool,
    states: fn(&mut StateRows),
    /// What both classes read, made once over the rows of either.
    shared: fn(&Class) -> Vec<Value>,
    /// What the case compares, a row a token row each.
    body: fn(&Class) -> Vec<Value>,
    /// Where the classes' rows meet again before they are token rows: what
    /// the case compares, made over both classes' parts laid together.
    after: Option<fn(&Class) -> Vec<Value>>,
}

/// How a case's program is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Laid {
    /// Each class its own maths from its tokens on: every weight its own,
    /// every op a class's.
    Apart,
    /// What the ops read is made over the whole fire, and one part's ops
    /// alone are each class's own. An engine that keeps what it launches
    /// keeps a class's rows where every op beside them finds its own: the
    /// tables, products and appends of [`Laid::Apart`] do not, and the ops
    /// among them are then walked whatever class lies ahead.
    Alone(usize),
    /// One maths over every lane, no switch read: a chat's program, whose
    /// prompts and steps an engine tells apart itself.
    Served,
}

/// One class's side of a program: its rows, and weights of its own name.
pub struct Class {
    inputs: Input,
    name: &'static str,
    /// The class's rows of what [`Case::shared`] made.
    shared: Vec<Value>,
    /// What the classes read together, where they do.
    fire: Option<Rc<Fire>>,
    /// Whether its rows are those its lanes read out ([`Case::reads_out`]).
    reads_out: bool,
}

/// The rows of both classes, and what was made over them, by name.
struct Fire {
    whole: Class,
    made: RefCell<BTreeMap<String, Vec<Value>>>,
}

impl Class {
    fn weight(&self, name: &str, dims: &[u32], dtype: Dtype) -> Weight {
        let dims: Vec<u64> = dims.iter().map(|&d| u64::from(d)).collect();
        Weight::sym(format!("{}.{name}", self.name), dims, dtype)
    }

    fn w(&self, name: &str, out: u32, inner: u32) -> Weight {
        self.weight(name, &[out, inner], Dtype::Bf16)
    }

    /// What `make` makes under `name`: the class's own, or this class's rows
    /// of what both read, made once.
    fn read(&self, name: &str, make: impl Fn(&Class) -> Vec<Value>) -> Vec<Value> {
        let Some(fire) = &self.fire else {
            return make(self);
        };
        let held = fire.made.borrow().get(name).cloned();
        let held = held.unwrap_or_else(|| {
            let made = make(&fire.whole);
            fire.made
                .borrow_mut()
                .insert(name.to_string(), made.clone());
            made
        });
        (held.iter())
            .map(|value| value.on(fact::switch_is("class", self.name)))
            .collect()
    }

    /// `out` columns of the lane's tokens, from a table of the name's own.
    fn row(&self, name: &str, out: u32) -> Value {
        let row = self.read(&format!("row {name} {out}"), |c| {
            let table = c.w(name, VOCAB, out);
            vec![gather::embed(&c.inputs.tokens(), &table, VOCAB)]
        });
        self.out(&row[0])
    }

    /// `rows`, a token row each, as the class runs over them.
    fn out(&self, rows: &Value) -> Value {
        match self.reads_out {
            true => gather::gather_rows(rows, &self.inputs.readout_rows()),
            false => rows.clone(),
        }
    }

    /// As [`Self::row`], through a product: a value an op may take in place.
    fn turned(&self, name: &str, out: u32) -> Value {
        let turned = self.read(&format!("turned {name} {out}"), |c| {
            vec![linear::matmul(&c.row("x", W), &c.w(name, out, W))]
        });
        match self.fire {
            Some(_) => self.out(&turned[0]),
            None => turned[0].clone(),
        }
    }

    /// Files the rows' keys `k` columns wide under `kv`, and their values
    /// `v` wide where it holds any.
    fn append(&self, kv: &str, k: u32, v: Option<u32>) {
        self.read(&format!("append {kv}"), |c| {
            attn::kv_append(
                &c.turned("k", k),
                v.map(|v| c.turned("v", v)).as_ref(),
                c.inputs.kv(kv),
                &c.inputs.write_page(kv),
                &c.inputs.write_offset(kv),
            );
            Vec::new()
        });
    }

    /// The class's clip at `width` channels.
    fn clip(&self, width: u32) -> Value {
        let clip = self.read("clip", |c| {
            let x = c
                .inputs
                .input(c.name, Dtype::F32, InputAxis::Voxel, 1, None);
            let x = elemwise::cast(&x, Dtype::Bf16);
            vec![linear::matmul(&x, &c.w("lift", width, 1))]
        });
        clip[0].clone()
    }

    /// Voxel rows of the input grid, a token row each patch of them.
    fn rows(&self, y: &Value) -> Value {
        let y = elemwise::cast(y, Dtype::F32);
        conv::patchify(
            &y,
            &self.inputs.grid(),
            PATCH,
            &self.inputs.token_grid(PATCH),
        )
    }
}

/// Every third row and column of a plane.
const THIRDS: conv::ConvShape = conv::ConvShape::conv2d([3, 3], [3, 3], [1, 1]);

/// The keys a windowed row reads, its own among them.
const WINDOW: u32 = 16;

/// The keys behind a drafted block's last that its rows read.
const SUNK: u32 = 8;

/// A drafted block's attention: each row reads the window that ends at its
/// lane's last key, wherever its own lies.
fn sunk(c: &Class) -> Vec<Value> {
    let i = &c.inputs;
    let (heads, head) = (64, 512);
    c.append("kv", head, None);
    let ends = attn::kv_ends(&i.request_of_token(), i.kv("kv"));
    let sunk = attn::window_sink(
        &c.turned("q", heads * head),
        &ends,
        &i.request_of_token(),
        i.kv("kv"),
        &c.weight("sink", &[heads], Dtype::F32),
        SUNK,
        head,
        1.0 / (head as f32).sqrt(),
    );
    vec![ends, sunk]
}

/// The scale and the shift the plane `name`'s numbers are drawn at, beside
/// the others': a scan's `slow` decays and faint `skip` leave its rows to
/// what its record remembers.
#[must_use]
pub fn drawn(name: &str) -> (f32, f32) {
    match name.rsplit('.').next() {
        Some("slow") => (1.0, -4.0),
        Some("skip") => (0.1, 0.0),
        Some("lo") => (0.1, -0.5),
        Some("hi") => (0.1, 0.5),
        _ => (1.0, 0.0),
    }
}

/// What row `at` of the plane `name` holds instead of the numbers drawn for
/// it: the tables named so hold no finite number for the tokens of the
/// vocabulary's upper half, infinities and none in turn.
#[must_use]
pub fn unfinite(name: &str, at: u32) -> Option<f32> {
    let upper = at >= VOCAB / 2;
    let held = [f32::INFINITY, f32::NAN, f32::NEG_INFINITY][at as usize % 3];
    (upper && name.contains(".unfinite")).then_some(held)
}

/// A small tower over a lane's picture, its merged and its pooled patches
/// landed on token rows.
fn tower(c: &Class) -> Vec<Value> {
    // Only a lane with a picture has these, and lands them.
    let media = || fact::has(fact::Media);
    let i = &c.inputs.on(media());
    let raw = i.pixels(3 * SIDE * SIDE, None);
    let x = gather::pixels(&raw, [0.5; 3], [0.25; 3], PixelOrder::Hwc, 1);
    let x = linear::matmul(
        &elemwise::cast(&x, Dtype::Bf16),
        &c.w("p", W, 3 * SIDE * SIDE),
    );
    let (ids, weights) = gather::grid_taps(
        &i.patch_positions(),
        &i.image_grids(),
        &i.patch_segments(),
        TapKind::Corners,
        8,
    );
    let placed = gather::embed_weighted(&ids, &weights, &c.w("table", 64, W), 64);
    let x = elemwise::add(&x, &elemwise::cast(&placed, Dtype::Bf16));
    let merged = gather::merge_rows(&x, MERGE);
    let pooled = gather::pool_rows(&x, MERGE);
    let lay = |y: &Value, name: &str| {
        let row = c.row(name, W);
        let bare = elemwise::add(&row, &row).on(!media());
        let landed = gather::scatter_live_rows(y, &i.patch_routes(), &row.on(media()));
        Value::merge(vec![landed, bare])
    };
    let merged = linear::matmul(&merged, &c.w("m", W, W * MERGE * MERGE));
    vec![lay(&merged, "under"), lay(&pooled, "over")]
}

/// A row's heads side by side, as a value declared so.
fn flat(x: &Value) -> Value {
    let width = x.width();
    gather::slice(&gather::reshape(x, &[width]), 0, width as u32)
}

/// A number a row as a column of its own, f32.
fn column(x: &Value) -> Value {
    let x = elemwise::cast(x, Dtype::F32);
    elemwise::add(&x, &elemwise::fill(&x, 0.0))
}

fn none(_: &mut StateRows) {}

fn kv(spec: &mut StateRows) {
    let plane = u64::from(PLANE);
    spec.kv("kv", Dtype::Bf16, [plane, plane], HEAD);
}

fn pooled(spec: &mut StateRows) {
    kv(spec);
    spec.kv("keys", Dtype::Bf16, [u64::from(HEAD)], HEAD);
    spec.kv("pool", Dtype::Bf16, [u64::from(HEAD / RATIO)], HEAD);
}

/// Latent rows and their `rope` rotated dims, filed and attended.
fn latent(c: &Class, rope: u32) -> Vec<Value> {
    let i = &c.inputs;
    let (rank, nope, wide) = (PLANE, 16, 16);
    let pages = i.kv("kv");
    c.read("filed", |c| {
        let i = &c.inputs;
        let cut = gather::split_cols(&c.turned("kv_a", rank + rope), &[rank, rope]);
        attn::mla_kv_append(
            &elemwise::rmsnorm(&cut[0], &c.weight("norm", &[rank], Dtype::Bf16), 1e-5),
            &cut[1],
            i.kv("kv"),
            &i.write_page("kv"),
            &i.write_offset("kv"),
        );
        Vec::new()
    });
    let q_b = c.turned("q", HEADS * (nope + rope));
    let (q_nope, q_pe) = attn::mla_split_q_b(&q_b, HEADS, nope, rope);
    let b = c.w("b", HEADS * (nope + wide), rank);
    let plan = attn::mla_plan(i, HEADS, rank);
    let q = attn::mla_absorb_q(&q_nope, &b, HEADS, rank, nope, wide);
    let (read, _) = attn::mla_paged(
        &q, &plan, &q_pe, pages, HEADS, rank, SCALE, None, false, None,
    );
    vec![attn::mla_absorb_out(&read, &b, HEADS, rank, nope, wide)]
}

fn full() -> Turn {
    Turn::Full { interleaved: false }
}

const TOKENS: Case = Case {
    name: "",
    brings: Brings::Tokens,
    keeps: Keeps::Nothing,
    retracts: false,
    reads_out: false,
    states: none,
    shared: |_| Vec::new(),
    body: |_| Vec::new(),
    after: None,
};

pub const CASES: &[Case] = &[
    Case {
        name: "embed, matmul",
        body: |c| {
            let x = c.row("x", W);
            vec![
                gather::embed(&c.inputs.tokens(), &c.w("table", VOCAB, W), VOCAB),
                linear::matmul(&x, &c.w("a", PLANE, W)),
                linear::matmul(&x, &c.w("odd", 7, W)),
            ]
        },
        ..TOKENS
    },
    // What an engine may launch as one kernel with its product, or apart.
    Case {
        name: "a product and the op after it",
        body: |c| {
            let x = c.row("x", W);
            vec![
                elemwise::silu(&linear::matmul(&x, &c.w("a", W, W))),
                elemwise::residual_add(&linear::matmul(&x, &c.w("b", W, W)), &x),
            ]
        },
        ..TOKENS
    },
    // Each operand's column taken for the result in turn.
    Case {
        name: "binary, either operand in place",
        body: |c| {
            let pair = |n: u32| (c.turned(&format!("a{n}"), W), c.turned(&format!("b{n}"), W));
            let ((a, b), (d, e), (f, g), (h, i)) = (pair(0), pair(1), pair(2), pair(3));
            let later = elemwise::add(&a, &b);
            let last = elemwise::add(&later, &a);
            vec![
                last,
                elemwise::residual_add(&d, &e),
                elemwise::mul(&g, &f),
                elemwise::sub(&h, &i),
                elemwise::max(&c.row("x", W), &h),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "unary, cast, reduce, select, fill, iota, peer",
        body: |c| {
            let x = c.turned("a", W);
            let f = elemwise::cast(&x, Dtype::F32);
            let at = sampling::top_k(&x, TOP).1;
            let wide = c.read("wide", |c| {
                vec![elemwise::cast(&c.turned("c", W), Dtype::F32)]
            });
            vec![
                elemwise::silu(&x),
                elemwise::gelu(&c.turned("b", W), true),
                elemwise::unary(&f, UnaryOp::Neg),
                elemwise::reduce_sum(&f, ReduceAxis::Row),
                elemwise::reduce_max(&f, ReduceAxis::Row),
                elemwise::select(
                    &elemwise::gt(&f, &elemwise::fill(&f, 0.0)),
                    &f,
                    &elemwise::iota(&f, W),
                ),
                elemwise::peer(&f, &elemwise::cast(&at, Dtype::F32)),
                elemwise::cast(&wide[0], Dtype::Bf16),
            ]
        },
        ..TOKENS
    },
    // Rows of three bf16 values: a class behind an odd count of them starts
    // inside a word, and at no offset a device binds.
    Case {
        name: "pointwise over rows of three columns",
        body: |c| {
            let x = |name: &str| c.turned(name, 3);
            let f = elemwise::cast(&x("f"), Dtype::F32);
            let half = |v: &Value| elemwise::cast(v, Dtype::Bf16);
            let number = |v: f32| elemwise::fill(&f, v);
            let of =
                |name: &str, n: u32| elemwise::weight_val(&f, &c.weight(name, &[n], Dtype::F32));
            // (a learned bound rides the element of the rows it clamps)
            let bound = |name: &str| elemwise::weight_val(&f, &c.weight(name, &[1], Dtype::Bf16));
            let wide = |name: &str| elemwise::cast(&x(name), Dtype::F32);
            let within =
                |v: &Value, lo: &Value, hi: &Value| half(&elemwise::min(&elemwise::max(v, lo), hi));
            let turned = elemwise::sin(&elemwise::mul(&f, &elemwise::exp(&of("alpha", 3))));
            let under = elemwise::add(&elemwise::exp(&of("beta", 3)), &number(1e-9));
            let snaked = elemwise::div(&elemwise::mul(&turned, &turned), &under);
            // A row the program states itself, in no window's rows.
            let own = elemwise::silu(&elemwise::cast(&of("own", 3), Dtype::F32));
            let (a, b) = (x("a"), x("b"));
            vec![
                f.clone(),
                elemwise::add(&f, &elemwise::mul(&own, &of("gain", 3))),
                elemwise::add(&a, &b),
                elemwise::mul(&a, &gather::slice(&b, 1, 1)),
                elemwise::residual_add(&x("r"), &x("s")),
                elemwise::add_bias(&c.weight("bias", &[3], Dtype::Bf16), &x("t")),
                elemwise::mul_scalar(1.5, &x("m")),
                elemwise::silu_scaled(0.5, &x("n")),
                elemwise::silu(&x("o")),
                elemwise::gelu(&x("p"), false),
                elemwise::tanh(&x("q")),
                elemwise::unary(&b, UnaryOp::Neg),
                within(&wide("u"), &number(-0.4), &number(0.3)),
                within(&wide("v"), &bound("lo"), &bound("hi")),
                half(&elemwise::add(&f, &snaked)),
                half(&elemwise::mul(&wide("w"), &elemwise::sigmoid(&wide("g")))),
                elemwise::select(&elemwise::gt(&a, &b), &a, &b),
                elemwise::reduce_sum(&a, ReduceAxis::Row),
                elemwise::iota(&a, 3),
                elemwise::peer(
                    &a,
                    &elemwise::cast(&sampling::argmax(&[&wide("b")]), Dtype::F32),
                ),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "rope",
        body: |c| {
            let at = c.inputs.positions();
            let (q, k) = (c.turned("q", PLANE), c.turned("k", PLANE));
            let (q, k) = elemwise::rope(&q, &at, HEAD, 1e4, full(), Some(&k), None);
            let axes = column(&at);
            let turned = elemwise::rope_axes(
                &c.turned("axes", PLANE),
                &axes,
                [HEAD, 0, 0, 0],
                [1e4, 0.0, 0.0, 0.0],
                RopeForm::Interleaved,
                HEAD,
                HEAD,
            );
            vec![q, k.expect("the keys are turned"), turned]
        },
        ..TOKENS
    },
    Case {
        name: "columns split, joined, sliced and transposed",
        body: |c| {
            let x = c.turned("a", W);
            let cut = gather::split_cols(&x, &[7, W - 7]);
            let (left, right) = gather::split_heads(&c.turned("b", W), 4, 6, W / 4 - 6);
            let (q, k, v) =
                gather::split_qkv_padded(&c.turned("packed", 2 * 8 + 8 + 16), [2, 1], [8, 16], 16);
            let turned = gather::transpose(&gather::reshape(&x, &[4, u64::from(W) / 4]), &[1, 0]);
            vec![
                gather::concat_cols(&[&cut[1], &cut[0]]),
                left,
                right,
                q,
                k,
                v,
                gather::slice(&x, 3, 9),
                flat(&turned),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "argmax, top_k, embed_weighted",
        body: |c| {
            let x = c.turned("a", VOCAB);
            let (values, ids) = sampling::top_k(&x, TOP);
            let best = sampling::argmax(&[&x]);
            let weights = elemwise::cast(&values, Dtype::F32);
            vec![
                gather::embed(&best, &c.w("of", VOCAB, W), VOCAB),
                gather::embed_weighted(&ids, &weights, &c.w("by", VOCAB, W), VOCAB),
                values,
                ids,
            ]
        },
        ..TOKENS
    },
    Case {
        name: "heads multiplied and mixed, bias",
        body: |c| {
            let x = gather::reshape(&c.turned("a", W), &[4, u64::from(W) / 4]);
            let by_head = c.weight("heads", &[4, 8, W / 4], Dtype::Bf16);
            let mix = c.w("mix", 3, 4);
            let table = c.w("rel", 8, 2 * 8 - 1);
            vec![
                flat(&linear::einsum("mbk,bnk->mbn", &x, &by_head)),
                flat(&linear::einsum("mhd,nh->mnd", &x, &mix)),
                elemwise::add_bias(&c.weight("bias", &[W], Dtype::Bf16), &c.turned("b", W)),
                linear::rel_bias(&c.turned("r", 4 * 8), &table, 4, 8, 2 * 8 - 1),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "experts",
        body: |c| {
            let x = c.row("x", W);
            let route = |name: &str, score, bias: Option<&Weight>| {
                let logits = c.turned(name, 8);
                linear::moe_route(&logits, 8, 2, score, bias, None, None, None, None)
            };
            let sigmoid = RouteScore::Sigmoid {
                renormalize: true,
                scaling: 1.5,
            };
            let (routes, weights) = route("route", RouteScore::Softmax, None);
            let (other, gains) = route("other", sigmoid, Some(&c.weight("bias", &[8], Dtype::F32)));
            let bank = c.weight("bank", &[8, 48, W], Dtype::Bf16);
            let routed = linear::indexed_matmul(&x, &bank, &routes, 2, None);
            let groups = linear::group_routes(&x, 4);
            // Each routed expert's bias, by its weight, onto the token's row.
            let f32s = |x: &Value| elemwise::cast(x, Dtype::F32);
            let biases = c.weight("biases", &[8, W], Dtype::Bf16);
            let given = gather::embed_weighted(&routes, &weights, &biases, 8);
            let biased = elemwise::add(&f32s(&c.turned("y", W)), &f32s(&given));
            vec![
                linear::weighted_sum(&routed, &weights),
                elemwise::cast(&biased, Dtype::Bf16),
                // (17: no hyper-connection's mix, which has a kernel of its own)
                linear::matmul(
                    &f32s(&c.turned("few", 6)),
                    &c.weight("small", &[17, 6], Dtype::F32),
                ),
                other,
                gains,
                linear::matmul_grouped(&x, &c.w("grouped", 32, W / 4), &groups, 4),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "experts over a clip's rows, four a layer and six",
        brings: Brings::Clip,
        body: |c| {
            let mut x = c.clip(W);
            for experts in [4, 6] {
                let logits = linear::matmul(&x, &c.w(&format!("route{experts}"), experts, W));
                let softmax = RouteScore::Softmax;
                let (routes, _) =
                    linear::moe_route(&logits, experts, 1, softmax, None, None, None, None, None);
                let bank = c.weight(&format!("bank{experts}"), &[experts, W, W], Dtype::Bf16);
                x = linear::indexed_matmul(&x, &bank, &routes, 1, None);
            }
            vec![c.rows(&x)]
        },
        ..TOKENS
    },
    Case {
        name: "rows packed, pooled and unpacked",
        body: |c| {
            let i = &c.inputs;
            let (x, perm) = (c.turned("a", W), i.row_permutation());
            let packed = gather::pack_rows(&x, &perm);
            let csr = i.group_indptr();
            let (groups, lanes) = (i.group_of_lane(), i.request_of_token());
            let pooled = gather::segment_pool(&packed, &i.lane_indptr(), Pooling::Mean);
            let wide = elemwise::cast(&packed, Dtype::F32);
            vec![
                gather::unpack_rows(&packed, &perm),
                gather::group_rows(&csr, &groups, &lanes),
                gather::group_first(&wide, &csr, &groups, &lanes),
                gather::gather_rows(&pooled, &lanes),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "dense, ragged, relative_bucket_bias",
        body: |c| {
            let i = &c.inputs;
            let perm = i.row_permutation();
            let packed = |name: &str| gather::pack_rows(&c.turned(name, PLANE), &perm);
            let (q, k, v) = (packed("q"), packed("k"), packed("v"));
            let segments = i.lane_indptr();
            let table = elemwise::relative_bucket_bias(
                i.recorder(),
                &c.w("rel_bias", 32, HEADS),
                64,
                32,
                128.0,
                true,
            );
            let bias = attn::relative_bias(&table, 64, None).expect("a table over positions");
            let own = |mask| {
                attn::ragged(&q, &k, &v, &segments, &segments, HEAD, SCALE, mask)
                    .expect("the rows' own segments")
            };
            [
                attn::dense(&q, &k, &v, &segments, HEAD, SCALE),
                own(RaggedMask::GroupBlockDiagonal),
                own(bias),
            ]
            .iter()
            .map(|o| gather::unpack_rows(o, &perm))
            .collect()
        },
        ..TOKENS
    },
    Case {
        name: "dyn_conv",
        body: |c| {
            let x = c.turned("a", W);
            let coeff = c.turned("coeff", 2 * 3 * (W / 8));
            let base = c.w("base", 2 * 3, W);
            vec![
                ssm::dyn_conv(&x, &coeff, &base, 0, 3, 8),
                ssm::dyn_conv(&x, &coeff, &base, 1, 3, 8),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "markov_walk, selector_walk",
        body: |c| {
            let i = &c.inputs;
            let logits = c.turned("a", VOCAB);
            let (unary, cand) = sampling::top_k(&c.turned("b", VOCAB), TOP);
            let ends = elemwise::cast(&column(&i.positions()), Dtype::I32);
            let (biased, picks) = sampling::markov_walk(
                &logits,
                &i.tokens(),
                &i.positions(),
                &ends,
                &c.w("embed", VOCAB, 256),
                &c.w("head", VOCAB, 256),
                4,
            );
            let pred = c.w("pred", VOCAB, 16);
            let succ = c.w("succ", VOCAB, 16);
            let walked = sampling::selector_walk(&cand, &unary, None, &i.tokens(), &pred, &succ, 0);
            vec![biased, picks, walked]
        },
        ..TOKENS
    },
    // Rows a few words long: a class behind another starts at no offset a
    // device binds.
    Case {
        name: "modulated, gated and standardized rows of six columns",
        body: |c| {
            let cols = 6;
            let x = |name: &str| c.turned(name, cols);
            let i = &c.inputs;
            let lanes = i.request_of_token();
            let packed = gather::pack_rows(&x("a"), &i.row_permutation());
            let pooled = gather::segment_pool(&packed, &i.lane_indptr(), Pooling::Mean);
            let own = elemwise::cast(&pooled, Dtype::Bf16);
            let flat = elemwise::cast(&x("s"), Dtype::F32);
            let of = |name: &str| {
                let plane = c.weight(name, &[cols], Dtype::F32);
                elemwise::weight_val(&flat, &plane)
            };
            let standard = elemwise::mul(&elemwise::sub(&flat, &of("bias")), &of("scale"));
            vec![
                elemwise::modulate(&x("b"), &c.turned("m", 2 * cols), None, ScaleShift),
                elemwise::modulate(&x("d"), &x("e"), None, Scale),
                elemwise::modulate(&x("f"), &own, Some(&lanes), TanhGate),
                elemwise::gated_residual_add(&x("g"), &x("h"), &x("j"), None),
                elemwise::gated_residual_add(&x("k"), &own, &x("l"), Some(&lanes)),
                elemwise::cast(&standard, Dtype::Bf16),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "gated units, hyper-connections and merged readings of six columns",
        body: |c| {
            let (cols, streams) = (6, 4);
            let x = |name: &str| c.turned(name, cols);
            let wide = |name: &str| c.turned(name, streams * cols);
            let f32s = |name: &str, n: u32| elemwise::cast(&c.turned(name, n), Dtype::F32);
            let plane = |name: &str, n: u32| c.weight(name, &[n], Dtype::F32);
            let glu = |x: &Value, act, up: Option<&Value>, limit| {
                linear::glu(x, act, up.is_none().then_some(cols), up, None, limit)
            };
            let situ = GluAct::Situ {
                beta: 2.0,
                up_cap: Some(3.0),
            };
            // A row of `x` beside every stream's columns.
            let beside = |x: &Value, wide: &Value| {
                let at = elemwise::iota(wide, streams * cols);
                let at = elemwise::mod_(&at, &elemwise::fill(wide, cols as f32));
                elemwise::cast(&elemwise::peer(x, &at), Dtype::F32)
            };
            let over = ReduceAxis::Stride(cols);
            let (held, normed) = (wide("held"), wide("normed"));
            let row = elemwise::hc_rmsnorm_f32(&held, 1e-6);
            let mixes = streams * 2 + streams * streams;
            let mix = |name: &str, n: u32| {
                let project = c.weight(name, &[n, streams * cols], Dtype::F32);
                elemwise::hc_project(&row, &project, streams)
            };
            let (gate, trunk) = (mix("mix", mixes), mix("trunk", streams));
            let (scale, base) = (plane("scale", 3), plane("base", mixes));
            let (into, post, comb) =
                elemwise::hc_gates(&gate, &held, &scale, &base, streams, 1e-6, 2.0, 3);
            let mixed = elemwise::mul(
                &elemwise::cast(&normed, Dtype::F32),
                &elemwise::sigmoid(&elemwise::cast(&wide("open"), Dtype::F32)),
            );
            let shares = elemwise::mul_scalar(0.25, &f32s("share", streams));
            let shares = elemwise::mul_scalar(2.0, &elemwise::sigmoid(&shares));
            let hyper = wide("hyper");
            let given = elemwise::mul(&beside(&x("o"), &hyper), &rows::spread(&shares, cols));
            let (o, lse) = attn::merge_lse(
                &wide("o1"),
                &f32s("lse1", streams),
                &wide("o2"),
                &f32s("lse2", streams),
                streams,
                cols,
            );
            vec![
                glu(&c.turned("a", 2 * cols), GluAct::Swiglu, None, None),
                glu(&c.turned("b", 2 * cols), situ, None, None),
                glu(&x("d"), GluAct::GegluTanh, Some(&x("e")), None),
                glu(&x("f"), GluAct::Swiglu, Some(&x("g")), Some(0.5)),
                elemwise::hc_expand(&x("h"), streams),
                into.clone(),
                elemwise::hc_fold(&x("s"), &held, &post, &comb),
                elemwise::hc_collapse(
                    &trunk,
                    &held,
                    &plane("trunk_scale", 1),
                    &plane("trunk_base", streams),
                    streams,
                    1e-6,
                ),
                elemwise::cast(
                    &elemwise::mul_scalar(0.25, &elemwise::reduce_sum(&mixed, over)),
                    Dtype::Bf16,
                ),
                elemwise::cast(
                    &elemwise::add(&elemwise::cast(&hyper, Dtype::F32), &given),
                    Dtype::Bf16,
                ),
                o,
                lse,
            ]
        },
        ..TOKENS
    },
    // Logits of an odd vocabulary: a class behind an odd count of rows reads
    // them from inside a word, and at no offset a device binds.
    Case {
        name: "logits over an odd vocabulary",
        body: |c| {
            let i = &c.inputs;
            // (Metal draws the 8 or 16 best alone, and walks a head of rank 256)
            let (odd, few, rank) = (33, 8, 256);
            let logits = c.turned("a", odd);
            let (values, ids) = sampling::top_k(&logits, few);
            let ends = elemwise::cast(&column(&i.positions()), Dtype::I32);
            let (biased, picks) = sampling::markov_walk(
                &logits,
                &i.tokens(),
                &i.positions(),
                &ends,
                &c.w("embed", odd, rank),
                &c.w("head", odd, rank),
                4,
            );
            let capped = elemwise::tanh(&elemwise::mul_scalar(1.0 / 0.7, &logits));
            let walked = sampling::selector_walk(
                &ids,
                &values,
                Some(&c.turned("hidden", few)),
                &i.tokens(),
                &c.w("pred", odd, few),
                &c.w("succ", odd, few),
                0,
            );
            vec![
                sampling::argmax(&[&logits]),
                elemwise::mul_scalar(0.7, &capped),
                values,
                ids,
                biased,
                picks,
                walked,
            ]
        },
        ..TOKENS
    },
    Case {
        name: "kv_append, plan, paged",
        keeps: Keeps::Kv,
        states: kv,
        body: |c| {
            let i = &c.inputs;
            let q = c.turned("q", PLANE);
            c.append("kv", PLANE, Some(PLANE));
            let read = |window| {
                attn::attend(
                    &q, i, "kv", HEADS, HEADS, HEAD, SCALE, window, None, None, false, None, None,
                    false, false,
                )
            };
            vec![read(None), read(Some(5))]
        },
        ..TOKENS
    },
    Case {
        name: "an attention over the rows read out",
        keeps: Keeps::Kv,
        reads_out: true,
        states: kv,
        body: |c| {
            let i = &c.inputs;
            let q = c.turned("q", PLANE);
            c.append("kv", PLANE, Some(PLANE));
            let read = |window| {
                attn::attend(
                    &q, i, "kv", HEADS, HEADS, HEAD, SCALE, window, None, None, false, None, None,
                    false, false,
                )
            };
            vec![read(None), read(Some(5))]
        },
        ..TOKENS
    },
    // Heads as wide as most chats', which some engines plan on the host.
    Case {
        name: "kv_append, plan, paged over wide heads",
        keeps: Keeps::Kv,
        states: |spec| {
            let plane = u64::from(PLANE);
            spec.kv("kv", Dtype::Bf16, [plane, plane], PLANE);
        },
        body: |c| {
            let q = c.turned("q", PLANE);
            c.append("kv", PLANE, Some(PLANE));
            let read = |window| {
                attn::attend(
                    &q, &c.inputs, "kv", 1, 1, PLANE, SCALE, window, None, None, false, None, None,
                    false, false,
                )
            };
            // The first class's rows read on to their lane's last key, beside
            // the second's, which end at their own. (A window of its own: two
            // reads of one share a plan, which neither may read alone.)
            let window = Some(7);
            let onward = attn::PagedOpts {
                window,
                causal: c.name == CLASSES[1],
                ..attn::PagedOpts::default()
            };
            let plan = attn::plan(&c.inputs, 1, 1, PLANE, window);
            let pages = c.inputs.kv("kv");
            let onward = attn::paged(&q, &plan, pages, PLANE, 1, SCALE, onward);
            vec![read(None), read(Some(5)), onward.expect("a window alone").0]
        },
        ..TOKENS
    },
    // Keys kept no further back than they are read, in rings.
    Case {
        name: "a windowed attention over its rings",
        keeps: Keeps::Kv,
        states: |spec| {
            let plane = u64::from(PLANE);
            spec.kv("kv", Dtype::Bf16, [plane, plane], HEAD)
                .window(WINDOW);
        },
        body: |c| {
            c.append("kv", PLANE, Some(PLANE));
            vec![attn::attend(
                &c.turned("q", PLANE),
                &c.inputs,
                "kv",
                HEADS,
                HEADS,
                HEAD,
                SCALE,
                Some(WINDOW),
                None,
                None,
                false,
                None,
                None,
                false,
                false,
            )]
        },
        ..TOKENS
    },
    // The one shape the engines have a kernel for: a plane both keys and
    // values, 64 heads of 512.
    Case {
        name: "window_sink, kv_ends",
        keeps: Keeps::Kv,
        states: |spec| {
            spec.kv("kv", Dtype::Bf16, [512], 512);
        },
        body: sunk,
        ..TOKENS
    },
    // The same keys kept as far as they are read: their page table still
    // tells each lane's end.
    Case {
        name: "window_sink, kv_ends over a window's rings",
        keeps: Keeps::Kv,
        states: |spec| {
            spec.kv("kv", Dtype::Bf16, [512], 512).window(SUNK);
        },
        body: sunk,
        ..TOKENS
    },
    Case {
        name: "a selected attention: index_topk, index_block_mean, pool_boundary, pool_kv_append",
        keeps: Keeps::Kv,
        states: pooled,
        body: |c| {
            let i = &c.inputs;
            let q = c.turned("q", PLANE);
            c.append("kv", PLANE, Some(PLANE));
            let pick = |c: &Class| {
                attn::index_topk(
                    &c.turned("iq", PLANE),
                    None,
                    c.inputs.kv("keys"),
                    HEADS,
                    HEAD,
                    2,
                    RATIO,
                    IndexScore::Pooled,
                )
            };
            let picked = c.read("picked", |c| {
                let i = &c.inputs;
                let keys = i.kv("keys");
                let (page, offset) = (i.write_page("keys"), i.write_offset("keys"));
                attn::index_kv_append(&c.turned("key", HEAD), keys, &page, &offset);
                let (at, lane, _) = attn::pool_boundary(&i.positions(), &i.row_valid(), RATIO);
                let mean = attn::index_block_mean(&at, &lane, keys, HEAD, RATIO, Dtype::Bf16);
                attn::pool_kv_append(&mean, &at, &lane, keys, &page, &offset, RATIO);
                vec![pick(c)]
            });
            let read = attn::attend(
                &q,
                i,
                "kv",
                HEADS,
                HEADS,
                HEAD,
                SCALE,
                None,
                None,
                None,
                false,
                Some(&picked[0]),
                Some(RATIO),
                false,
                false,
            );
            // (what the attention reads is made over the whole fire where its
            // part is alone: the class's own pick is a part of its own)
            vec![read, pick(c)]
        },
        ..TOKENS
    },
    Case {
        name: "pool_state_write, pool_gather, pool_lse",
        keeps: Keeps::Kv,
        states: |spec| {
            spec.kv("keys", Dtype::Bf16, [u64::from(HEAD)], HEAD);
            spec.kv("pool", Dtype::Bf16, [u64::from(HEAD / RATIO)], HEAD);
        },
        body: |c| {
            let i = &c.inputs;
            c.read("filed", |c| {
                let i = &c.inputs;
                let keys = i.kv("keys");
                let (page, offset) = (i.write_page("keys"), i.write_offset("keys"));
                attn::pool_state_write(
                    // At this ratio an entry gathers its own block and the one
                    // before it, each from a half of the columns.
                    &c.turned("kv", 2 * HEAD),
                    &c.turned("score", 2 * HEAD),
                    keys,
                    &page,
                    &offset,
                    HEAD,
                    RATIO,
                );
                let (at, lane, _) = attn::pool_boundary(&i.positions(), &i.row_valid(), RATIO);
                let entries = attn::pool_gather(&at, &lane, keys, None, HEAD, RATIO, Dtype::Bf16);
                attn::pool_kv_append(
                    &entries,
                    &at,
                    &lane,
                    i.kv("pool"),
                    &i.write_page("pool"),
                    &i.write_offset("pool"),
                    RATIO,
                );
                Vec::new()
            });
            let (read, lse) = attn::pool_lse(
                &c.turned("q", PLANE),
                &i.positions(),
                &i.request_of_token(),
                i.kv("pool"),
                RATIO,
                HEADS,
                HEAD,
                SCALE,
                None,
                None,
            )
            .expect("the pool is read");
            // A row no entry stands before has no mass to compare.
            let big = elemwise::fill(&lse, 1e30);
            let some = elemwise::lt(&elemwise::abs(&lse), &big);
            let lse = elemwise::select(&some, &lse, &elemwise::fill(&lse, 0.0));
            vec![read, lse]
        },
        ..TOKENS
    },
    Case {
        name: "latent attention",
        keeps: Keeps::Kv,
        states: |spec| {
            spec.kv("kv", Dtype::Bf16, [u64::from(PLANE), 64], 0);
        },
        body: |c| latent(c, 64),
        ..TOKENS
    },
    Case {
        name: "latent attention that turns no half",
        keeps: Keeps::Kv,
        states: |spec| {
            spec.kv("kv", Dtype::Bf16, [u64::from(PLANE)], 0);
        },
        body: |c| latent(c, 0),
        ..TOKENS
    },
    Case {
        name: "a latent attention over the rows read out",
        keeps: Keeps::Kv,
        reads_out: true,
        states: |spec| {
            spec.kv("kv", Dtype::Bf16, [u64::from(PLANE), 64], 0);
        },
        body: |c| latent(c, 64),
        ..TOKENS
    },
    Case {
        name: "causal_conv1d, ngram_ids",
        keeps: Keeps::Record,
        states: |spec| {
            spec.state("conv", [4, u64::from(W)], Dtype::Bf16);
            spec.state("odd", [4, 9], Dtype::Bf16);
            spec.state("ids", [2], Dtype::I32);
        },
        body: |c| {
            let i = &c.inputs;
            let ids = gather::ngram_ids(
                &i.tokens(),
                i.state("ids"),
                0,
                &[1_000_003, 999_983, 998_839],
                &[31, 29],
                &[0, 31],
                1,
                None,
            );
            vec![
                ssm::causal_conv1d(
                    &c.turned("a", W),
                    &c.w("taps", W, 4),
                    None,
                    i.state("conv"),
                    4,
                ),
                // (rows an odd count of halves wide: two share a word)
                ssm::causal_conv1d(
                    &c.turned("nine", 9),
                    &c.w("odd_taps", 9, 4),
                    None,
                    i.state("odd"),
                    4,
                ),
                gather::embed_concat(&ids, &c.w("memory", VOCAB, W), VOCAB),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "short convs alone, their rows taken back",
        keeps: Keeps::Record,
        retracts: true,
        states: |spec| {
            spec.state("adds", [3, u64::from(W)], Dtype::Bf16);
            spec.state("plain", [4, u64::from(W)], Dtype::Bf16);
        },
        body: |c| {
            let i = &c.inputs;
            vec![
                ssm::short_conv(
                    &c.turned("a", W),
                    &c.w("adds_taps", W, 3),
                    i.state("adds"),
                    3,
                    None,
                ),
                ssm::causal_conv1d_epilogue(
                    &c.turned("b", W),
                    &c.w("plain_taps", W, 4),
                    None,
                    i.state("plain"),
                    4,
                    1,
                    ConvOut::Plain,
                ),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "replay_floor",
        keeps: Keeps::Record,
        states: |spec| {
            spec.state("floor", [1], Dtype::I32);
        },
        body: |c| {
            // The rows mark how far their lane is, and read it back.
            let i = &c.inputs;
            let _ = attn::replay_floor(&i.positions(), i.state("floor"), true);
            let floor = attn::replay_floor(&i.positions(), i.state("floor"), false);
            vec![column(&floor)]
        },
        ..TOKENS
    },
    Case {
        name: "gated_delta",
        keeps: Keeps::Record,
        states: |spec| {
            let head = u64::from(HEAD);
            spec.state("conv", [4, 3 * u64::from(PLANE)], Dtype::Bf16);
            spec.state("delta", [u64::from(HEADS), head, head], Dtype::F32);
        },
        body: |c| {
            // A load keeps the conv's input and the gates' to replay them.
            let qkv = ssm::causal_conv1d(
                &c.turned("qkv", 3 * PLANE),
                &c.w("taps", 3 * PLANE, 4),
                None,
                c.inputs.state("conv"),
                4,
            );
            let gates = ssm::gdn_gates(
                &c.turned("gates", 2 * HEADS),
                &c.weight("dt_bias", &[HEADS], Dtype::Bf16),
                &c.weight("a_log", &[HEADS], Dtype::F32),
            );
            vec![ssm::gated_delta(
                &qkv,
                &gates,
                c.inputs.state("delta"),
                HEADS,
                HEADS,
                HEAD,
                HEAD,
            )]
        },
        ..TOKENS
    },
    Case {
        name: "kda",
        keeps: Keeps::Record,
        states: |spec| {
            let head = u64::from(HEAD);
            spec.state("conv", [4, 3 * u64::from(PLANE)], Dtype::Bf16);
            spec.state("state", [u64::from(HEADS), head, head], Dtype::F32);
        },
        body: |c| {
            // Its rows come of a short conv, whose input a load keeps to
            // replay it.
            let mixed = ssm::causal_conv1d(
                &c.turned("mixed", 3 * PLANE),
                &c.w("taps", 3 * PLANE, 4),
                None,
                c.inputs.state("conv"),
                4,
            );
            vec![ssm::kda(
                &mixed,
                &c.turned("decay", PLANE),
                &c.turned("beta", HEADS),
                &c.weight("dt_bias", &[HEADS, HEAD], Dtype::F32),
                &c.weight("a_log", &[HEADS], Dtype::F32),
                c.inputs.state("state"),
                HEADS,
                HEAD,
                1e-6,
                0.0,
            )]
        },
        ..TOKENS
    },
    Case {
        name: "mamba2",
        keeps: Keeps::Record,
        states: |spec| {
            spec.state("conv", [4, u64::from(HEADS) * 64 + 256], Dtype::Bf16);
            spec.state("state", [u64::from(HEADS), 64, 128], Dtype::F32);
        },
        body: |c| {
            // The heads and the state the engines have a kernel for.
            let (inner, state) = (HEADS * 64, 128);
            let head = |name: &str| c.weight(name, &[HEADS], Dtype::F32);
            let xbc = ssm::causal_conv1d(
                &c.turned("xbc", inner + 2 * state),
                &c.w("taps", inner + 2 * state, 4),
                None,
                c.inputs.state("conv"),
                4,
            );
            vec![ssm::mamba2(
                &xbc,
                &c.turned("dt", HEADS),
                &c.turned("z", inner),
                &head("slow"),
                &head("dt_bias"),
                &head("skip"),
                &c.weight("norm", &[inner], Dtype::Bf16),
                1e-6,
                c.inputs.state("state"),
                HEADS,
                1,
                state,
            )]
        },
        ..TOKENS
    },
    // Nothing to replay them from: they commit as they run.
    Case {
        name: "gated_delta, kda, mamba2 no short conv feeds",
        keeps: Keeps::Record,
        states: |spec| {
            let head = u64::from(HEAD);
            spec.state("delta", [u64::from(HEADS), head, head], Dtype::F32);
            spec.state("kda", [u64::from(HEADS), head, head], Dtype::F32);
            spec.state("mamba", [u64::from(HEADS), 64, 128], Dtype::F32);
        },
        body: |c| {
            let i = &c.inputs;
            let head = |name: &str| c.weight(name, &[HEADS], Dtype::F32);
            let gates = ssm::gdn_gates(
                &c.turned("gates", 2 * HEADS),
                &c.weight("delta.dt_bias", &[HEADS], Dtype::Bf16),
                &head("delta.a_log"),
            );
            let (inner, state) = (HEADS * 64, 128);
            vec![
                ssm::gated_delta(
                    &c.turned("qkv", 3 * PLANE),
                    &gates,
                    i.state("delta"),
                    HEADS,
                    HEADS,
                    HEAD,
                    HEAD,
                ),
                ssm::kda(
                    &c.turned("mixed", 3 * PLANE),
                    &c.turned("decay", PLANE),
                    &c.turned("beta", HEADS),
                    &c.weight("kda.dt_bias", &[HEADS, HEAD], Dtype::F32),
                    &head("kda.a_log"),
                    i.state("kda"),
                    HEADS,
                    HEAD,
                    1e-6,
                    0.0,
                ),
                ssm::mamba2(
                    &c.turned("xbc", inner + 2 * state),
                    &c.turned("dt", HEADS),
                    &c.turned("z", inner),
                    &head("a_log"),
                    &head("dt_bias"),
                    &head("d"),
                    &c.weight("norm", &[inner], Dtype::Bf16),
                    1e-6,
                    i.state("mamba"),
                    HEADS,
                    1,
                    state,
                ),
            ]
        },
        ..TOKENS
    },
    // A lane's voxels lie at the rows its tokens do, and are read first: the
    // ops after them still need their own lanes' bounds.
    Case {
        name: "as many tokens as voxels",
        brings: Brings::ClipApart,
        keeps: Keeps::Record,
        states: |spec| {
            kv(spec);
            spec.state("conv", [4, u64::from(W)], Dtype::Bf16);
        },
        body: |c| {
            let i = &c.inputs;
            let plane = elemwise::cast(&elemwise::silu(&c.clip(8)), Dtype::F32);
            poem::output(&format!("{}.plane", c.name), &plane, Some(&i.grid()));
            c.append("kv", PLANE, Some(PLANE));
            vec![
                ssm::causal_conv1d(
                    &c.turned("a", W),
                    &c.w("taps", W, 4),
                    None,
                    i.state("conv"),
                    4,
                ),
                attn::attend(
                    &c.turned("q", PLANE),
                    i,
                    "kv",
                    HEADS,
                    HEADS,
                    HEAD,
                    SCALE,
                    None,
                    None,
                    None,
                    false,
                    None,
                    None,
                    false,
                    false,
                ),
            ]
        },
        ..TOKENS
    },
    Case {
        name: "conv3d, group_norm",
        brings: Brings::Clip,
        body: |c| {
            let (x, grid) = (c.clip(8), c.inputs.grid());
            let taps = c.weight("taps", &[8, 8 * 9], Dtype::Bf16);
            let shape = conv::ConvShape::conv2d([3, 3], [1, 1], [1, 1]);
            let bias = c.weight("bias", &[8], Dtype::Bf16);
            let (y, _) = conv::conv3d(&x, &grid, &taps, Some(&bias), shape, None);
            let gain = c.weight("gain", &[8], Dtype::F32);
            let shift = c.weight("shift", &[8], Dtype::F32);
            let normed = conv::group_norm(&y, &grid, 2, &gain, &shift, 1e-6, false);
            vec![c.rows(&y), c.rows(&normed)]
        },
        ..TOKENS
    },
    // A stride of three leaves a clip rows by its shape, not its voxels, and
    // they are carved at a share: where the second class's lie is no share
    // of the first's voxels, and one grid boxes both once they are merged.
    Case {
        name: "a strided conv3d a class, merged and normed on one grid",
        brings: Brings::Clip,
        body: |c| {
            let taps = c.weight("taps", &[8, 8 * 9], Dtype::Bf16);
            vec![conv::conv3d(&c.clip(8), &c.inputs.grid(), &taps, None, THIRDS, None).0]
        },
        after: Some(|c| {
            let (x, grid) = (&c.shared[0], c.inputs.grid());
            let coarse = conv::grid(&grid, THIRDS.rule());
            let gain = c.weight("gain", &[8], Dtype::F32);
            let shift = c.weight("shift", &[8], Dtype::F32);
            let normed = conv::group_norm(x, &coarse, 2, &gain, &shift, 1e-6, false);
            [x, &normed]
                .map(|y| c.rows(&conv::resize_bilinear(y, &coarse, &grid, false)))
                .to_vec()
        }),
        ..TOKENS
    },
    // A clip no token row reads, before the clip of a class whose rows do:
    // the second's is still found at its own place in the token grid.
    Case {
        name: "a clip of no token rows before one of some",
        brings: Brings::Clip,
        body: |c| {
            let y = elemwise::silu(&c.clip(16));
            if c.name == CLASSES[0] {
                let plane = elemwise::cast(&y, Dtype::F32);
                poem::output("plane", &plane, Some(&c.inputs.grid()));
                return vec![elemwise::cast(&c.row("x", 16 * 4), Dtype::F32)];
            }
            vec![c.rows(&y)]
        },
        ..TOKENS
    },
    Case {
        name: "planes resampled, shuffled and pooled",
        brings: Brings::Clip,
        body: |c| {
            let (x, grid) = (c.clip(8), c.inputs.grid());
            let twice = [1, 2, 2];
            let (up, fine) = conv::upsample_nearest(&x, &grid, twice, false);
            let (most, _) = conv::max_down(&elemwise::mul(&up, &up), &fine, twice);
            let (mean, _) = conv::avg_down(&up, &fine, twice, 1);
            let smooth = conv::resize_bilinear(&x, &grid, &fine, false);
            let (smooth, _) = conv::avg_down(&smooth, &fine, twice, 1);
            // (a run of channels over a block of one voxel, and one over two)
            let wide = linear::matmul(&x, &c.w("wide", 128, 8));
            let (pairs, _) = conv::avg_down(&wide, &grid, [1, 1, 1], 2);
            let (across, _) = conv::avg_down(&up, &fine, twice, 8);
            let (coarse, small) = conv::pixel_unshuffle(&x, &grid, twice);
            let (back, _) = conv::pixel_shuffle(&elemwise::silu(&coarse), &small, twice);
            [most, mean, smooth, pairs, across, back]
                .iter()
                .map(|y| c.rows(y))
                .collect()
        },
        ..TOKENS
    },
    Case {
        name: "windows, unwindows, cells, unpatchify",
        brings: Brings::Clip,
        body: |c| {
            let (x, grid) = (c.clip(HEAD), c.inputs.grid());
            let tokens = c.inputs.token_grid(PATCH);
            let (tiled, bounds) = conv::windows(&x, &grid, [4, 4], [4, 1]);
            let read = attn::dense(&tiled, &tiled, &tiled, &bounds, HEAD, SCALE);
            let read = conv::unwindows(&read, &grid, [4, 4], [4, 1]);
            let back = conv::unpatchify(&c.turned("v", 4 * 4), &tokens, PATCH, &grid);
            let cell = conv::cells(&tokens, &c.inputs.positions(), 2);
            vec![c.rows(&read), c.rows(&back), cell]
        },
        ..TOKENS
    },
    Case {
        name: "attention within a clip: voxel, channel, rel_pos",
        brings: Brings::Clip,
        body: |c| {
            let (x, grid) = (c.clip(PLANE), c.inputs.grid());
            let of = |name: &str| linear::matmul(&x, &c.w(name, PLANE, PLANE));
            let (q, k, v) = (of("q"), of("k"), of("v"));
            let bias = |name: &str| c.weight(name, &[HEADS, HEAD], Dtype::F32);
            let rel = attn::rel_pos(
                &q,
                &k,
                &v,
                &grid,
                &c.w("rel_k", PLANE, PLANE),
                &bias("bias_u"),
                &bias("bias_v"),
                SCALE,
                None,
                None,
                None,
            );
            [
                attn::voxel(&q, &k, &v, &grid, SCALE),
                attn::channel(&q, &k, &v, &grid, HEAD),
                rel,
            ]
            .into_iter()
            .map(|y| c.rows(&y.expect("a clip's own rows")))
            .collect()
        },
        ..TOKENS
    },
    Case {
        name: "a box around each voxel: voxel_window",
        brings: Brings::Clip,
        body: |c| {
            let (x, grid) = (c.clip(PLANE), c.inputs.grid());
            let of = |name: &str| linear::matmul(&x, &c.w(name, PLANE, PLANE));
            let (q, k, v) = (of("q"), of("k"), of("v"));
            // (heads the tensor cores take, and one they do not)
            [PLANE / 2, PLANE / 8]
                .map(|dim| attn::voxel_window(&q, &k, &v, &grid, [3, 3, 5], dim, SCALE))
                .into_iter()
                .map(|y| c.rows(&y.expect("a clip's own rows")))
                .collect()
        },
        ..TOKENS
    },
    Case {
        name: "a picture: pixels, grid_taps, merge_rows, pool_rows, scatter_live_rows",
        brings: Brings::Picture,
        // A tower reads a fire's pictures at once, whatever their lanes'
        // classes, and its rows land at once.
        shared: tower,
        body: |c| {
            vec![
                linear::matmul(&c.shared[0], &c.w("under", W, W)),
                linear::matmul(&c.shared[1], &c.w("over", W, W)),
            ]
        },
        ..TOKENS
    },
    // A class's own tower: its merged rows, their routes and the rows they
    // land on all lie past another class's patches.
    Case {
        name: "a picture, a tower each: merge_rows, pool_rows, scatter_live_rows",
        brings: Brings::Picture,
        body: tower,
        ..TOKENS
    },
];

/// Each op whose result may lie over what it reads ([`Operation::over`]),
/// made twice of the same values: of an input that dies at it, and of one
/// read after it. Its parts stand by twos, the second's first columns the
/// same op's as the first's.
pub const OVER: Case = Case {
    name: "a result over what it reads",
    body: over,
    ..TOKENS
};

fn over(c: &Class) -> Vec<Value> {
    let half = c.row("over", 2 * W);
    let full = elemwise::cast(&half, Dtype::F32);
    let mut parts = Vec::new();
    // `op` of `count` runs of `width` columns, a half apart; the first
    // `lives` of them live on, and the rest die at the op.
    let mut pair = |of: &Value, count, width: u32, lives, op: &dyn Fn(&[Value]) -> Value| {
        for lives in [lives, count] {
            let xs: Vec<Value> = (0..count)
                .map(|at| gather::slice(of, at * W, width))
                .collect();
            let z = op(&xs);
            let mut part = vec![&z];
            part.extend(&xs[..lives as usize]);
            parts.push(match part[..] {
                [z] => gather::slice(z, 0, width),
                _ => gather::concat_cols(&part),
            });
        }
    };
    for of in [&half, &full] {
        for op in [
            UnaryOp::Neg,
            UnaryOp::Sin,
            UnaryOp::Tanh,
            UnaryOp::Silu,
            UnaryOp::Gelu { tanh: false },
            UnaryOp::Gelu { tanh: true },
        ] {
            pair(of, 1, W, 0, &|x| elemwise::unary(&x[0], op));
        }
        for op in [elemwise::add, elemwise::sub, elemwise::mul, elemwise::max] {
            pair(of, 2, W, 0, &|x| op(&x[0], &x[1]));
            pair(of, 2, W, 1, &|x| op(&x[0], &x[1]));
            // (a row of one value is a scalar to some kernels)
            pair(of, 2, 1, 1, &|x| op(&x[0], &x[1]));
        }
        pair(of, 1, W, 0, &|x| elemwise::mul(&x[0], &x[0]));
        let one = gather::slice(of, 3, 1);
        pair(of, 1, W, 0, &|x| elemwise::mul(&x[0], &one));
    }
    parts
}

/// The head widths [`LANES`] attends at.
const WIDTHS: [u32; 3] = [32, 64, 128];

/// The attentions a lane reads its own rows by, over segments and over pages:
/// it answers the same whatever the lanes beside it hold ([`unfinite`]).
pub const LANES: Case = Case {
    name: "a lane beside others, whatever they hold",
    keeps: Keeps::Kv,
    states: |spec| {
        for head in WIDTHS {
            let plane = u64::from(HEADS * head);
            for of in ["k", "v"] {
                spec.kv(format!("{of}{head}"), Dtype::Bf16, [plane; 2], head);
            }
        }
    },
    body: lanes,
    ..TOKENS
};

fn lanes(c: &Class) -> Vec<Value> {
    let i = &c.inputs;
    let perm = i.row_permutation();
    let segments = i.lane_indptr();
    let mut parts = Vec::new();
    for head in WIDTHS {
        let plane = HEADS * head;
        let q = c.turned(&format!("q{head}"), plane);
        for of in ["k", "v"] {
            let drawn = |name: &str| match name == of {
                true => c.row(&format!("unfinite_{name}{head}"), plane),
                false => c.turned(&format!("{name}{head}{of}"), plane),
            };
            let (k, v) = (drawn("k"), drawn("v"));
            let kv = format!("{of}{head}");
            attn::kv_append(
                &k,
                Some(&v),
                i.kv(&kv),
                &i.write_page(&kv),
                &i.write_offset(&kv),
            );
            parts.push(attn::attend(
                &q, i, &kv, HEADS, HEADS, head, SCALE, None, None, None, false, None, None, false,
                false,
            ));
            let [q, k, v] = [&q, &k, &v].map(|x| gather::pack_rows(x, &perm));
            for o in [
                attn::dense(&q, &k, &v, &segments, head, SCALE),
                attn::ragged(
                    &q,
                    &k,
                    &v,
                    &segments,
                    &segments,
                    head,
                    SCALE,
                    RaggedMask::GroupBlockDiagonal,
                )
                .expect("the rows' own segments"),
            ] {
                parts.push(gather::unpack_rows(&o, &perm));
            }
        }
    }
    parts
}

/// The ops no pair is made of, each with why.
pub const UNPAIRED: &[(&str, &str)] = &[
    ("collective.all_reduce", "runs between ranks"),
    ("collective.all_gather", "runs between ranks"),
    ("collective.reduce_scatter", "runs between ranks"),
    ("collective.send", "runs between ranks"),
    ("collective.recv", "runs between ranks"),
    ("collective.dispatch", "runs between ranks"),
    ("collective.combine", "runs between ranks"),
    (
        "attn.score_capture",
        "lands in the reading guest's region, no row of the fire",
    ),
    (
        "attn.score_pages",
        "lands in the reading guest's region, no row of the fire",
    ),
    (
        "conv.cache_store",
        "a carried clip's frames, which need the fire before",
    ),
    ("conv.grid", "a clip's extent, no row"),
];

/// A case as a program, and its parts' columns as the last recording had them.
struct Program<'a> {
    case: &'a Case,
    laid: Laid,
    widths: RefCell<Vec<u32>>,
}

impl ForwardHybrid for Program<'_> {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        (self.case.states)(&mut spec);
        spec
    }

    fn forward(&self, inputs: Input) {
        let whole = |shared| Class {
            inputs: inputs.clone(),
            name: "both",
            shared,
            fire: None,
            reads_out: false,
        };
        let shared = (self.case.shared)(&whole(Vec::new()));
        if self.laid == Laid::Served {
            return self.lands(&inputs, &self.kept(&(self.case.body)(&whole(shared))));
        }
        inputs.recorder().declare_switch("class", &CLASSES);
        let fire = matches!(self.laid, Laid::Alone(_)).then(|| {
            Rc::new(Fire {
                whole: whole(Vec::new()),
                made: RefCell::default(),
            })
        });
        let arms = CLASSES.map(|name| {
            let of = || fact::switch_is("class", name);
            (self.case.body)(&Class {
                inputs: inputs.on(of()),
                name,
                shared: shared.iter().map(|value| value.on(of())).collect(),
                fire: fire.clone(),
                reads_out: self.case.reads_out && name == CLASSES[1],
            })
        });
        let rows = match self.case.after {
            None if self.case.reads_out => {
                let [one, two] = arms.map(|parts| elemwise::cast(&self.kept(&parts), Dtype::F32));
                let own = inputs.on(fact::switch_is("class", CLASSES[0]));
                let one = gather::gather_rows(&one, &own.readout_rows());
                return poem::output("logits", &Value::merge(vec![one, two]), None);
            }
            None => Value::merge(arms.map(|parts| self.kept(&parts)).to_vec()),
            Some(after) => {
                let [one, two] = &arms;
                let met = one.iter().zip(two);
                self.kept(&after(&Class {
                    inputs: inputs.clone(),
                    name: "met",
                    shared: met
                        .map(|(one, two)| Value::merge(vec![one.clone(), two.clone()]))
                        .collect(),
                    fire: None,
                    reads_out: false,
                }))
            }
        };
        self.lands(&inputs, &rows);
    }
}

impl Program<'_> {
    /// The parts compared, side by side in a row.
    fn kept(&self, parts: &[Value]) -> Value {
        let kept: Vec<Value> = match self.laid {
            // The part's own type: a cast here would lie beside its op.
            Laid::Alone(part) => vec![parts[part].clone()],
            Laid::Apart | Laid::Served => (parts.iter())
                .map(|part| elemwise::cast(part, Dtype::F32))
                .collect(),
        };
        *self.widths.borrow_mut() = kept.iter().map(|part| part.width() as u32).collect();
        match &kept[..] {
            [one] => one.clone(),
            parts => gather::concat_cols(&parts.iter().collect::<Vec<_>>()),
        }
    }

    fn lands(&self, inputs: &Input, rows: &Value) {
        let rows = elemwise::cast(rows, Dtype::F32);
        let read = gather::gather_rows(&rows, &inputs.readout_rows());
        poem::output("logits", &read, None);
    }
}

impl Case {
    /// Whether the case records the op named `op`.
    #[must_use]
    pub fn holds(&self, op: &str, platform: Platform) -> bool {
        let (trace, _) = self.trace(platform, Laid::Apart);
        trace.nodes.iter().any(|node| op_name(&node.op) == op)
    }

    /// The ops the part `part`, fired alone, is computed by over one class's
    /// rows, a set for each of [`CLASSES`].
    #[must_use]
    pub fn own(&self, platform: Platform, part: usize) -> [BTreeSet<&'static str>; 2] {
        let (trace, _) = self.trace(platform, Laid::Alone(part));
        let words = CLASSES.map(|class| {
            let lane = Request::new(2, false).with_media(self.brings == Brings::Picture);
            trace.facts.word(&lane.switched("class", class))
        });
        let mut own = [BTreeSet::new(), BTreeSet::new()];
        let mut seen = BTreeSet::new();
        let mut todo: Vec<_> = (trace.outputs.iter()).map(|out| out.value).collect();
        while let Some(value) = todo.pop() {
            if !seen.insert(value.0) {
                continue;
            }
            match &trace.values[value.0 as usize].def {
                Def::Merge(arms) => todo.extend(arms.iter().map(|(arm, _)| *arm)),
                Def::Op(at) => {
                    let node = &trace.nodes[*at as usize];
                    match words.map(|word| node.guard.holds(word)) {
                        [true, false] => own[0].insert(op_name(&node.op)),
                        [false, true] => own[1].insert(op_name(&node.op)),
                        _ => false,
                    };
                    node.op.inputs(&mut todo);
                }
                _ => {}
            }
        }
        own
    }

    /// The case's program, and the columns of each part side by side in its
    /// rows.
    #[must_use]
    pub fn trace(&self, platform: Platform, laid: Laid) -> (Trace, Vec<u32>) {
        let program = Program {
            case: self,
            laid,
            widths: RefCell::default(),
        };
        let mut trace = poem::trace_hybrid("paired", &program, platform);
        trace.facts.retracts = self.retracts;
        (trace, program.widths.into_inner())
    }

    /// The fact word of a lane of `class` firing `rows`, `bare` where it
    /// brings no picture though the case's lanes do.
    #[must_use]
    pub fn word(&self, trace: &Trace, class: usize, rows: u32, bare: bool) -> u64 {
        let pictured = self.brings == Brings::Picture && !bare;
        let lane = Request::new(rows, false).with_media(pictured);
        trace.facts.word(&lane.switched("class", CLASSES[class]))
    }
}

/// The parts, by their case, of which some class computes nothing by itself
/// where they are fired alone ([`Laid::Alone`]): made over the whole fire, no
/// row of theirs lies behind another class's.
#[must_use]
pub fn hollow(platform: Platform) -> Vec<(&'static str, usize)> {
    (CASES.iter())
        .flat_map(|case| {
            let parts = case.trace(platform, Laid::Apart).1.len();
            (0..parts).map(move |part| (case, part))
        })
        .filter(|(case, part)| (case.own(platform, *part).iter()).any(BTreeSet::is_empty))
        .map(|(case, part)| (case.name, part))
        .collect()
}

/// The ops of the IR that no case records on `platform` and [`UNPAIRED`]
/// gives no reason for.
#[must_use]
pub fn uncovered(platform: Platform) -> Vec<&'static str> {
    let mut seen = BTreeSet::new();
    for case in CASES {
        let (trace, _) = case.trace(platform, Laid::Apart);
        seen.extend(trace.nodes.iter().map(|node| op_name(&node.op)));
    }
    Operation::vocabulary()
        .filter(|op| !seen.contains(op) && !UNPAIRED.iter().any(|(name, _)| name == op))
        .collect()
}

fn op_name(op: &Operation) -> &'static str {
    op.name()
}
