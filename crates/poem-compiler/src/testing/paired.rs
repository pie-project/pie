//! One small program an op, each of two classes that run the same maths over
//! weights of their own: a fire of both puts one class's rows behind the
//! other's, and a kernel that leaves out its window's first row or first lane
//! answers there with rows not its own. The device suites fire them
//! (`backend-gpu/suite/paired.rs`), each lane against what it answers alone.
//!
//! [`CASES`] is held to the IR's ops: one with no case and no reason in
//! [`UNPAIRED`] fails [`uncovered`]'s test.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use poem::ops::{attn, conv, elemwise, gather, linear, sampling, ssm};
use poem::{
    Dtype, ForwardHybrid, IndexScore, Input, InputAxis, Platform, Request, StateRows, Trace, Value,
    Weight, fact,
};
use poem_ir::{
    Operation, PixelOrder, Pooling, RaggedMask, ReduceAxis, RopeForm, RouteScore, TapKind, Turn,
    UnaryOp,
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
}

/// One class's side of a program: its rows, and weights of its own name.
pub struct Class {
    inputs: Input,
    name: &'static str,
    /// The class's rows of what [`Case::shared`] made.
    shared: Vec<Value>,
    /// What the classes read together, where they do.
    fire: Option<Rc<Fire>>,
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
        row[0].clone()
    }

    /// As [`Self::row`], through a product: a value an op may take in place.
    fn turned(&self, name: &str, out: u32) -> Value {
        let turned = self.read(&format!("turned {name} {out}"), |c| {
            vec![linear::matmul(&c.row("x", W), &c.w(name, out, W))]
        });
        turned[0].clone()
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

/// A plane halved along both its sides.
const HALVES: conv::ConvShape = conv::ConvShape::conv2d([3, 3], [2, 2], [1, 1]);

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

fn latent(spec: &mut StateRows) {
    spec.kv("kv", Dtype::Bf16, [u64::from(PLANE), 64], 0);
}

fn full() -> Turn {
    Turn::Full { interleaved: false }
}

const TOKENS: Case = Case {
    name: "",
    brings: Brings::Tokens,
    keeps: Keeps::Nothing,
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
        name: "codebook_lut",
        body: |c| {
            let codes = sampling::top_k(&c.turned("a", 16), TOP).1;
            let table = c.weight("codes", &[16], Dtype::F32);
            vec![gather::codebook_lut(&codes, &table)]
        },
        ..TOKENS
    },
    Case {
        name: "bit_unpack",
        body: |c| {
            let bits = elemwise::cast(&sampling::top_k(&c.turned("a", W), TOP).1, Dtype::U32);
            vec![elemwise::bit_unpack(&bits, 4, false)]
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
                linear::moe_route(&logits, 8, 2, score, bias, None, None, None, None, None)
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
            vec![
                linear::weighted_sum(&routed, &weights),
                other,
                gains,
                linear::matmul_grouped(&x, &c.w("grouped", 32, W / 4), &groups, 4),
            ]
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
            let picked = c.read("picked", |c| {
                let i = &c.inputs;
                let keys = i.kv("keys");
                let (page, offset) = (i.write_page("keys"), i.write_offset("keys"));
                attn::index_kv_append(&c.turned("key", HEAD), keys, &page, &offset);
                let (at, lane, _) = attn::pool_boundary(&i.positions(), &i.row_valid(), RATIO);
                let mean = attn::index_block_mean(&at, &lane, keys, HEAD, RATIO, Dtype::Bf16);
                attn::pool_kv_append(&mean, &at, &lane, keys, &page, &offset);
                vec![attn::index_topk(
                    &c.turned("iq", PLANE),
                    None,
                    keys,
                    HEADS,
                    HEAD,
                    2,
                    RATIO,
                    IndexScore::Pooled,
                )]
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
            vec![read, picked[0].clone()]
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
        states: latent,
        body: |c| {
            let i = &c.inputs;
            let (rank, rope, nope, wide) = (PLANE, 64, 16, 16);
            let pages = i.kv("kv");
            c.read("filed", |c| {
                let i = &c.inputs;
                attn::mla_kv_append(
                    &c.turned("c", rank),
                    &c.turned("pe", rope),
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
        },
        ..TOKENS
    },
    Case {
        name: "causal_conv1d, ngram_ids",
        keeps: Keeps::Record,
        states: |spec| {
            spec.state("conv", [4, u64::from(W)], Dtype::Bf16);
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
                gather::embed_concat(&ids, &c.w("memory", VOCAB, W), VOCAB),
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
            spec.state("delta", [u64::from(HEADS), head, head], Dtype::Bf16);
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
                &c.turned("z", PLANE),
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
                &head("a_log"),
                &head("dt_bias"),
                &head("d"),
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
            spec.state("delta", [u64::from(HEADS), head, head], Dtype::Bf16);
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
                    &c.turned("delta.z", PLANE),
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
    // Two strides of two leave a clip rows by its shape, not its voxels, and
    // they are carved at a share: where the second class's lie is no share
    // of the first's voxels, and one grid boxes both once they are merged.
    Case {
        name: "a strided conv3d a class, merged and normed on one grid",
        brings: Brings::Clip,
        body: |c| {
            let taps = c.weight("taps", &[8, 8 * 9], Dtype::Bf16);
            let (x, grid) = conv::conv3d(&c.clip(8), &c.inputs.grid(), &taps, None, HALVES, None);
            vec![conv::conv3d(&x, &grid, &taps, None, HALVES, None).0]
        },
        after: Some(|c| {
            let (x, grid) = (&c.shared[0], c.inputs.grid());
            let coarse = conv::grid(&conv::grid(&grid, HALVES.rule()), HALVES.rule());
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
            let (coarse, small) = conv::pixel_unshuffle(&x, &grid, twice);
            let (back, _) = conv::pixel_shuffle(&elemwise::silu(&coarse), &small, twice);
            [most, mean, smooth, back]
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
        inputs.recorder().declare_switch("class", &CLASSES);
        let fire = (self.laid != Laid::Apart).then(|| {
            Rc::new(Fire {
                whole: Class {
                    inputs: inputs.clone(),
                    name: "both",
                    shared: Vec::new(),
                    fire: None,
                },
                made: RefCell::default(),
            })
        });
        let shared = (self.case.shared)(&Class {
            inputs: inputs.clone(),
            name: "both",
            shared: Vec::new(),
            fire: None,
        });
        let arms = CLASSES.map(|name| {
            let of = || fact::switch_is("class", name);
            (self.case.body)(&Class {
                inputs: inputs.on(of()),
                name,
                shared: shared.iter().map(|value| value.on(of())).collect(),
                fire: fire.clone(),
            })
        });
        // The part's own type: a cast here would lie beside its op.
        let kept = |parts: Vec<Value>| -> Value {
            let kept: Vec<Value> = match self.laid {
                Laid::Alone(part) => vec![parts[part].clone()],
                Laid::Apart => (parts.iter())
                    .map(|part| elemwise::cast(part, Dtype::F32))
                    .collect(),
            };
            *self.widths.borrow_mut() = kept.iter().map(|part| part.width() as u32).collect();
            match &kept[..] {
                [one] => one.clone(),
                parts => gather::concat_cols(&parts.iter().collect::<Vec<_>>()),
            }
        };
        let rows = match self.case.after {
            None => Value::merge(arms.map(kept).to_vec()),
            Some(after) => {
                let [one, two] = &arms;
                let met = one.iter().zip(two);
                kept(after(&Class {
                    inputs: inputs.clone(),
                    name: "met",
                    shared: met
                        .map(|(one, two)| Value::merge(vec![one.clone(), two.clone()]))
                        .collect(),
                    fire: None,
                }))
            }
        };
        let rows = elemwise::cast(&rows, Dtype::F32);
        poem::output(
            "logits",
            &gather::gather_rows(&rows, &inputs.readout_rows()),
            None,
        );
    }
}

impl Case {
    /// Whether the case records the op named `op`.
    #[must_use]
    pub fn holds(&self, op: &str, platform: Platform) -> bool {
        let (trace, _) = self.trace(platform, Laid::Apart);
        trace.nodes.iter().any(|node| op_name(&node.op) == op)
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
        let trace = poem::trace_hybrid("paired", &program, platform);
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

/// The ops of the IR that no case records on `platform` and [`UNPAIRED`]
/// gives no reason for.
#[must_use]
pub fn uncovered(platform: Platform) -> Vec<&'static str> {
    let mut seen = std::collections::BTreeSet::new();
    for case in CASES {
        let (trace, _) = case.trace(platform, Laid::Apart);
        seen.extend(trace.nodes.iter().map(|node| op_name(&node.op)));
    }
    Operation::vocabulary()
        .filter(|op| !seen.contains(op) && !UNPAIRED.iter().any(|(name, _)| name == op))
        .collect()
}

fn op_name(op: &Operation) -> &'static str {
    use poem_ir::operands::Operands as _;
    op.name()
}
