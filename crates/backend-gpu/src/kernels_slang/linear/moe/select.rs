//! Routed matmuls a route at a time (`linear.moe_select`, its bias
//! and quantized forms, and `linear.matmul_grouped` over them) from
//! `kernels/linear/moe/select.slang`: eight output rows of one route a
//! workgroup. At `Tier::Subgroup` (WGSL) a strip folds by shuffles and the
//! route's activations sit in workgroup memory.
#![allow(clippy::too_many_arguments)]

use dtype::Dtype;

use crate::kernels_slang::encode::{
    Arg, ArgValue, Ctx, Fire, Target, Tier, dtype_dispatch, instantiated, nonzero, refuse, stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::{Bank, Segments, Tensor};

/// A routed bank read through the weight cache's expert table
/// (`kernels/prim/experts.slang`): an expert of a MoE layer is one atom of
/// a weight shape, its plane of every bank of the layer back to back in one
/// slot of the pool. `units[atom_first + e]` names the pool unit expert
/// `e`'s slot starts at (`unit_words` words a unit) or `u32::MAX`; an
/// expert no slot holds was staged for this fire, `staged[atom_first + e]`
/// its seat of `stage` (`atom_words` words a seat). Each plane of the bank
/// lies `origins` words into the atom, laid as one expert of the
/// contiguous bank: `[codes or the dense plane, scales, zero points, the
/// expert bias]`. A tabled kernel reads the elements the contiguous bank's
/// kernel reads, in its order, so it lands the same bits. A route counts a
/// use of its expert in `hits` where `count` is set (a layer's first bank).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertTable {
    pub units: Tensor,
    pub staged: Tensor,
    pub stage: Tensor,
    pub hits: Tensor,
    pub pool: Segments,
    pub unit_words: u32,
    pub atom_words: u32,
    pub atom_first: u32,
    pub origins: [u32; 4],
    pub count: bool,
}

impl ExpertTable {
    /// The table's bindings, in `PIE_EXPERT_TABLE`'s order.
    pub(crate) fn buffers(&self) -> Vec<ArgValue> {
        let mut out = vec![
            self.units.arg(),
            self.staged.arg(),
            self.stage.arg(),
            self.hits.arg_mut(),
        ];
        out.extend(self.pool.args(false));
        out
    }

    /// The scalars after a kernel's own: where the pool's segments split,
    /// a unit's and an atom's words, the layer's first atom.
    pub(crate) fn place(&self) -> [ArgValue; 4] {
        [
            self.pool.words.arg(),
            self.unit_words.arg(),
            self.atom_words.arg(),
            self.atom_first.arg(),
        ]
    }

    /// [`ExpertTable::place`], then the four plane origins and whether
    /// routes count uses.
    fn params(&self) -> Vec<ArgValue> {
        let mut out = self.place().to_vec();
        out.extend(self.origins.map(Arg::arg));
        out.push(u32::from(self.count).arg());
        out
    }
}

const SELECT: &str = "linear/moe/select.slang";

/// Output rows a workgroup lands.
const ROWS: u32 = 8;

/// The MXFP4 block, codes a scale.
const MXFP4_BLOCK: u32 = 32;

/// The token row a launch's first is: in the activations and results, bound
/// whole, and in the routes, whose pass of their own starts at 0. The
/// tensors a launch is handed count its own rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct First {
    pub row: u32,
    pub route: u32,
}

/// A routed fire's fan-out: tokens, routes a token, and how the activation
/// strides by token and by route (0: every route of a token reads one row).
pub(crate) struct Fan {
    pub tokens: u32,
    pub top_k: u32,
    pub x_row_stride: u32,
    pub x_slot_stride: u32,
}

pub(crate) fn fan(op: &'static str, x: Tensor, routes: Tensor, y: Tensor) -> Result<Fan, Error> {
    debug_assert_eq!(routes.dtype, Dtype::I32, "`{op}` walks i32 routes");
    nonzero(op, "the routed fan-out", routes.width)?;
    nonzero(op, "K, the activation's width", x.width)?;
    nonzero(op, "N, the bank's output width", y.width)?;
    let routed = routes.rows.checked_mul(routes.width).ok_or_else(|| {
        refuse(
            op,
            format!(
                "the route run will not launch: {} tokens x {} fan-out",
                routes.rows, routes.width
            ),
        )
    })?;
    debug_assert_eq!(y.rows, routed, "the result lands one row per route");
    let (x_row_stride, x_slot_stride) = if x.rows == routes.rows {
        (x.width, 0)
    } else if x.rows == routed {
        let row = x.width.checked_mul(routes.width).ok_or_else(|| {
            refuse(
                op,
                format!(
                    "the activation's row will not stride: {} wide x {} fan-out",
                    x.width, routes.width
                ),
            )
        })?;
        (row, x.width)
    } else {
        return Err(refuse(
            op,
            format!(
                "the activation's {} rows are neither the fire's tokens nor its routes",
                x.rows
            ),
        ));
    };
    Ok(Fan {
        tokens: routes.rows,
        top_k: routes.width,
        x_row_stride,
        x_slot_stride,
    })
}

fn grid(op: &'static str, fan: &Fan, out_width: u32) -> Result<[u32; 3], Error> {
    let blocks = out_width.div_ceil(ROWS);
    if u64::from(fan.tokens) * u64::from(blocks) * u64::from(fan.top_k) > u64::from(u32::MAX) {
        return Err(refuse(
            op,
            format!(
                "the {} token rows x {blocks} output blocks x {} slots will not launch",
                fan.tokens, fan.top_k
            ),
        ));
    }
    Ok([fan.tokens, blocks, fan.top_k])
}

fn push(
    op: &'static str,
    x: Tensor,
    y: Tensor,
    fan: &Fan,
    first: First,
) -> Result<[ArgValue; 7], Error> {
    Ok([
        stated(op, x.width)?.arg(),
        stated(op, y.width)?.arg(),
        stated(op, fan.x_slot_stride)?.arg(),
        stated(op, fan.x_row_stride)?.arg(),
        stated(op, fan.top_k)?.arg(),
        first.row.arg(),
        first.route.arg(),
    ])
}

fn fire_at(entry: &'static str, tier: Tier, groups: [u32; 3]) -> Fire {
    Fire::at(SELECT, entry)
        .tier(tier)
        .groups(groups)
        .group([32, ROWS, 1])
}

/// The tier a select fires at: WGSL's subgroup tier where the engine has it,
/// else the baseline.
fn tier_of(ctx: &Ctx<'_>, tier: Tier) -> Tier {
    if ctx.target() == Target::Wgsl && tier == Tier::Subgroup {
        Tier::Subgroup
    } else {
        Tier::Baseline
    }
}

/// `y[route] = x[token] * bank[expert]^T` over a dense bf16 bank.
pub fn matmul_select(
    ctx: &Ctx<'_>,
    tier: Tier,
    x: Tensor,
    bank: Tensor,
    routes: Tensor,
    y: Tensor,
    first: First,
) -> Result<(), Error> {
    const OP: &str = "linear.indexed_matmul";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "linear_moe_select_dense_bf16" });
    debug_assert_eq!(bank.dtype, x.dtype, "the bank rides the activation's dtype");
    let fan = fan(OP, x, routes, y)?;
    if !x.width.is_multiple_of(4) {
        return Err(refuse(
            OP,
            format!(
                "K is {}, not a whole number of the four codes a lane walks",
                x.width
            ),
        ));
    }
    let push = push(OP, x, y, &fan, first)?;
    ctx.fire(
        fire_at(entry, tier_of(ctx, tier), grid(OP, &fan, y.width)?),
        &[
            bank.arg(),
            x.arg(),
            y.arg_mut(),
            routes.arg(),
            push[0],
            push[1],
            push[2],
            push[3],
            push[4],
            push[5],
            push[6],
        ],
    )
}

/// [`matmul_select`] over a dense bf16 bank read through `table`.
pub fn matmul_select_tabled(
    ctx: &Ctx<'_>,
    tier: Tier,
    x: Tensor,
    table: &ExpertTable,
    routes: Tensor,
    y: Tensor,
    first: First,
) -> Result<(), Error> {
    const OP: &str = "linear.indexed_matmul";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "linear_moe_select_tabled_dense_bf16" });
    let fan = fan(OP, x, routes, y)?;
    if !x.width.is_multiple_of(4) {
        return Err(refuse(
            OP,
            format!(
                "K is {}, not a whole number of the four codes a lane walks",
                x.width
            ),
        ));
    }
    let push = push(OP, x, y, &fan, first)?;
    let mut args = vec![x.arg(), y.arg_mut(), routes.arg()];
    args.extend(table.buffers());
    args.extend(push);
    args.extend(table.params());
    ctx.fire(
        fire_at(entry, tier_of(ctx, tier), grid(OP, &fan, y.width)?),
        &args,
    )
}

/// [`matmul_select_quant`] (`biased`: [`matmul_select_bias`]) over a
/// quantized bank read through `table`; `bank` states its scheme (its
/// planes are not read).
pub fn matmul_select_quant_tabled(
    ctx: &Ctx<'_>,
    tier: Tier,
    x: Tensor,
    bank: Bank,
    biased: bool,
    table: &ExpertTable,
    routes: Tensor,
    y: Tensor,
    first: First,
) -> Result<(), Error> {
    const OP: &str = "linear.indexed_matmul";
    dtype_dispatch!(OP, x.dtype, { Bf16 => () });
    let entry = instantiated(
        OP,
        point(OP, bank, biased)?.replacen("linear_moe_select_", "linear_moe_select_tabled_", 1),
    )?;
    let fan = fan(OP, x, routes, y)?;
    check_bank(OP, x, bank)?;
    let push = push(OP, x, y, &fan, first)?;
    let mut args = vec![x.arg(), y.arg_mut(), routes.arg()];
    args.extend(table.buffers());
    args.extend(push);
    args.extend(table.params());
    ctx.fire(
        fire_at(entry, tier_of(ctx, tier), grid(OP, &fan, y.width)?),
        &args,
    )
}

/// The affine banks a routed select runs, `(group, bits)`: each instantiated
/// in `linear/moe/select.slang` and `linear/moe/select_tiled.slang`, plain
/// and tabled, with and without bias. GGUF's Q4_0, Q4_K and Q8_0 banks land
/// at groups of 32.
pub(crate) const AFFINE: [(u32, u32); 7] = [
    (32, 2),
    (64, 2),
    (128, 2),
    (32, 4),
    (64, 4),
    (32, 8),
    (64, 8),
];

/// The instantiated shape a quantized bank runs at.
pub(crate) fn point(op: &'static str, bank: Bank, biased: bool) -> Result<&'static str, Error> {
    let bias = if biased { "_bias" } else { "" };
    match (bank.biases.is_some(), bank.group, bank.bits) {
        (true, group, bits) if AFFINE.contains(&(group, bits)) => instantiated(
            op,
            format!("linear_moe_select_affine{bias}_bf16_gs_{group}_b_{bits}"),
        ),
        (false, MXFP4_BLOCK, 4) => {
            instantiated(op, format!("linear_moe_select_mxfp4{bias}_bf16_gs_32_b_4"))
        }
        (affine, group, bits) => Err(refuse(
            op,
            format!(
                "the bank is {} at {bits} bits in groups of {group}, and the routed select runs \
                 affine {AFFINE:?} (group, bits) and mxfp4/32/4 only",
                if affine { "affine" } else { "symmetric" }
            ),
        )),
    }
}

pub(crate) fn check_bank(op: &'static str, x: Tensor, bank: Bank) -> Result<(), Error> {
    if bank.biases.is_some() {
        debug_assert_eq!(
            bank.scales.dtype, x.dtype,
            "an affine bank's factors ride the activation's dtype"
        );
    } else {
        debug_assert!(
            matches!(bank.scales.dtype, Dtype::E8m0 | Dtype::U8),
            "an mxfp4 bank's scales are e8m0 exponent bytes"
        );
    }
    if !x.width.is_multiple_of(bank.group) {
        return Err(refuse(
            op,
            format!(
                "K is {}, not a whole number of {}-code groups",
                x.width, bank.group
            ),
        ));
    }
    Ok(())
}

pub(crate) fn zero_points(ctx: &Ctx<'_>, bank: Bank) -> Result<ArgValue, Error> {
    match bank.biases {
        Some(biases) => Ok(biases.arg()),
        None => ctx.absent(),
    }
}

fn quantized(
    ctx: &Ctx<'_>,
    op: &'static str,
    tier: Tier,
    x: Tensor,
    bank: Bank,
    bias: Option<Tensor>,
    routes: Tensor,
    y: Tensor,
    first: First,
) -> Result<(), Error> {
    dtype_dispatch!(op, x.dtype, { Bf16 => () });
    let entry = point(op, bank, bias.is_some())?;
    let fan = fan(op, x, routes, y)?;
    check_bank(op, x, bank)?;
    let push = push(op, x, y, &fan, first)?;
    ctx.fire(
        fire_at(entry, tier_of(ctx, tier), grid(op, &fan, y.width)?),
        &[
            bank.codes.arg(),
            bank.scales.arg(),
            zero_points(ctx, bank)?,
            x.arg(),
            y.arg_mut(),
            match bias {
                Some(bias) => bias.arg(),
                None => ctx.absent()?,
            },
            routes.arg(),
            push[0],
            push[1],
            push[2],
            push[3],
            push[4],
            push[5],
            push[6],
        ],
    )
}

/// `y[route] = x[token] * dequant(bank[expert])^T + bias[expert]`.
pub fn matmul_select_bias(
    ctx: &Ctx<'_>,
    tier: Tier,
    x: Tensor,
    bank: Bank,
    bias: Tensor,
    routes: Tensor,
    y: Tensor,
    first: First,
) -> Result<(), Error> {
    debug_assert_eq!(
        bias.dtype, x.dtype,
        "the expert bias rides the activation's dtype"
    );
    quantized(
        ctx,
        "linear.indexed_matmul",
        tier,
        x,
        bank,
        Some(bias),
        routes,
        y,
        first,
    )
}

/// `y[route] = x[token] * dequant(bank[expert])^T`.
pub fn matmul_select_quant(
    ctx: &Ctx<'_>,
    tier: Tier,
    x: Tensor,
    bank: Bank,
    routes: Tensor,
    y: Tensor,
    first: First,
) -> Result<(), Error> {
    quantized(
        ctx,
        "linear.indexed_matmul",
        tier,
        x,
        bank,
        None,
        routes,
        y,
        first,
    )
}

/// A grouped plane: an expert bank, quantized or dense.
#[derive(Clone, Copy)]
pub enum GroupedPlane {
    Bank(Bank),
    Dense(Tensor),
}

/// `linear.matmul_grouped`: each row cut into `groups` slices, slice `g`
/// projected by the plane `routes[row, g]` names, from row `first` of each.
pub fn matmul_grouped(
    ctx: &Ctx<'_>,
    tier: Tier,
    x: Tensor,
    plane: GroupedPlane,
    routes: Tensor,
    groups: u32,
    y: Tensor,
    first: First,
) -> Result<(), Error> {
    const OP: &str = "linear.matmul_grouped";
    let groups_nz = nonzero(OP, "the group count", groups)?;
    if !x.width.is_multiple_of(groups_nz)
        || !y.width.is_multiple_of(groups_nz)
        || routes.width != groups_nz
    {
        return Err(refuse(
            OP,
            format!(
                "{groups} groups do not divide a {}-wide row into a {}-wide one, or the routes are \
                 {} wide",
                x.width, y.width, routes.width
            ),
        ));
    }
    let rows = x.rows.checked_mul(groups_nz).ok_or_else(|| {
        refuse(
            OP,
            format!("{} rows x {groups} groups will not stride", x.rows),
        )
    })?;
    let x = Tensor::new(x.buf, rows, x.width / groups_nz, x.dtype);
    let y = Tensor::new(y.buf, rows, y.width / groups_nz, y.dtype);
    match plane {
        GroupedPlane::Bank(bank) => matmul_select_quant(ctx, tier, x, bank, routes, y, first),
        GroupedPlane::Dense(dense) => matmul_select(ctx, tier, x, dense, routes, y, first),
    }
}

const SORT: &str = "linear/moe/route_sort.slang";

const TILED: &str = "linear/moe/select_tiled.slang";

/// The largest expert count the sort holds.
const SORT_MAX_EXPERTS: u32 = 1024;

/// The scratch a batched route sorts through: the sorted places (`perm`,
/// `row_expert`), each tile's expert, each route's place (`inv`), and the
/// sorted activation and result rows.
#[derive(Clone, Copy, Debug)]
pub struct RoutedScratch {
    pub perm: Tensor,
    pub row_expert: Tensor,
    pub tile_expert: Tensor,
    pub inv: Tensor,
    /// The sorted rows. A tile reads them 128 bits a load, and each room of
    /// the scratch starts on 256 bytes (`crate::scratch`).
    pub x: Tensor,
    pub y: Tensor,
}

/// How an engine sorts and tiles a batched route on its device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Batch {
    /// Rows a tile (`kernel.moe.tile_rows`: 16, 32 or 64; else it declines).
    pub tile: u32,
    /// The sorted rows, every expert's run padded to whole tiles.
    pub padded: u32,
    /// `Tier::Coopmat` tiles 64 columns with cooperative matrices (SPIR-V);
    /// `Tier::Bf16Matrix` too, an MXFP4 bank's of bf16 values.
    pub tier: Tier,
    /// Invocations the sort runs: 1024, or 256 (WGSL always 256).
    pub sort_lanes: u32,
}

/// The routed matmul over sorted expert tiles: sort the routes, gather their
/// rows, multiply a tile an expert, scatter the results back. `Ok(false)`
/// where the shape or the scratch does not serve it, and nothing fired.
pub fn matmul_select_batched(
    ctx: &Ctx<'_>,
    op: &'static str,
    x: Tensor,
    bank: Bank,
    bias: Option<Tensor>,
    routes: Tensor,
    experts: u32,
    scratch: RoutedScratch,
    y: Tensor,
    first: First,
    batch: Batch,
) -> Result<bool, Error> {
    batched(
        ctx,
        op,
        x,
        bank,
        bias.is_some(),
        bias,
        None,
        routes,
        experts,
        scratch,
        y,
        first,
        batch,
        false,
    )
}

/// [`matmul_select_batched`] over a bank read through `table` (`biased`:
/// its expert bias too); `bank` states its scheme. `keeps`: a route that
/// names no expert keeps the row `y` holds, another pass's.
pub fn matmul_select_batched_tabled(
    ctx: &Ctx<'_>,
    op: &'static str,
    x: Tensor,
    bank: Bank,
    biased: bool,
    table: &ExpertTable,
    routes: Tensor,
    experts: u32,
    scratch: RoutedScratch,
    y: Tensor,
    first: First,
    batch: Batch,
    keeps: bool,
) -> Result<bool, Error> {
    batched(
        ctx,
        op,
        x,
        bank,
        biased,
        None,
        Some(table),
        routes,
        experts,
        scratch,
        y,
        first,
        batch,
        keeps,
    )
}

fn batched(
    ctx: &Ctx<'_>,
    op: &'static str,
    x: Tensor,
    bank: Bank,
    biased: bool,
    bias: Option<Tensor>,
    table: Option<&ExpertTable>,
    routes: Tensor,
    experts: u32,
    scratch: RoutedScratch,
    y: Tensor,
    first: First,
    batch: Batch,
    keeps: bool,
) -> Result<bool, Error> {
    dtype_dispatch!(op, x.dtype, { Bf16 => () });
    let fan = fan(op, x, routes, y)?;
    check_bank(op, x, bank)?;
    let (pairs, tile, padded) = (y.rows, batch.tile, batch.padded);
    if !matches!(tile, 16 | 32 | 64) || !x.width.is_multiple_of(32) || experts > SORT_MAX_EXPERTS {
        return Ok(false);
    }
    let wgsl = ctx.target() == Target::Wgsl;
    if wgsl && (!x.width.is_multiple_of(2) || !y.width.is_multiple_of(2)) {
        return Ok(false);
    }
    let family = match (bank.biases.is_some(), bank.group, bank.bits) {
        (false, 32, 4) => "mxfp4",
        (true, group, bits) if AFFINE.contains(&(group, bits)) => "affine",
        _ => return Ok(false),
    };
    if scratch.x.rows < padded || scratch.y.rows < padded {
        return Ok(false);
    }
    let (gather_fan, pitch, gathered) = if fan.x_slot_stride == 0 {
        (fan.top_k, fan.x_row_stride, first.row)
    } else if fan.x_slot_stride == x.width && fan.x_row_stride == x.width * fan.top_k {
        (1, x.width, first.row * fan.top_k)
    } else {
        return Ok(false);
    };
    if wgsl && !pitch.is_multiple_of(2) {
        return Ok(false);
    }
    let coopmat = !wgsl && batch.tier.multiplies();
    let bn: u32 = if coopmat { 64 } else { 32 };
    let tiled = instantiated(
        op,
        format!(
            "linear_moe_select_tiled_{}{family}{}_bf16_gs_{}_b_{}_bm_{tile}_bn_{bn}",
            if table.is_some() { "tabled_" } else { "" },
            if biased { "_bias" } else { "" },
            bank.group,
            bank.bits
        ),
    )?;

    let sort = if !wgsl && batch.sort_lanes >= 1024 {
        Fire::at(SORT, "linear_moe_route_sort")
            .groups([1, 1, 1])
            .group([1024, 1, 1])
    } else {
        Fire::at(SORT, "linear_moe_route_sort_256")
            .groups([1, 1, 1])
            .group([256, 1, 1])
    };
    ctx.fire(
        sort,
        &[
            routes.arg(),
            scratch.perm.arg_mut(),
            scratch.row_expert.arg_mut(),
            scratch.tile_expert.arg_mut(),
            scratch.inv.arg_mut(),
            pairs.arg(),
            experts.arg(),
            fan.top_k.arg(),
            tile.arg(),
            padded.arg(),
            x.width.arg(),
            0u32.arg(),
            (first.route * fan.top_k).arg(),
        ],
    )?;
    ctx.fire(
        Fire::at(SORT, "linear_moe_route_sort_gather")
            .groups(moved(op, wgsl, x.width, padded)?)
            .group([256, 1, 1]),
        &[
            x.arg(),
            scratch.x.arg_mut(),
            scratch.perm.arg(),
            pairs.arg(),
            experts.arg(),
            gather_fan.arg(),
            tile.arg(),
            padded.arg(),
            x.width.arg(),
            pitch.arg(),
            gathered.arg(),
        ],
    )?;
    let (tier, local) = if coopmat {
        // (bf16 holds a block's codes as they are, and rounds an affine
        // bank's values, which halves hold nearer)
        let tier = match family {
            "mxfp4" => batch.tier,
            _ => Tier::Coopmat,
        };
        (tier, [32, 4, 1])
    } else if wgsl {
        (Tier::Baseline, [32, tile / 16, 1])
    } else {
        (Tier::Baseline, [32, 4, 1])
    };
    let tiles = Fire::at(TILED, tiled)
        .tier(tier)
        .groups([y.width.div_ceil(bn), padded / tile, 1])
        .group(local);
    match table {
        Some(table) => {
            let mut args = vec![
                scratch.x.arg(),
                scratch.y.arg_mut(),
                scratch.tile_expert.arg(),
            ];
            args.extend(table.buffers());
            args.push(stated(op, x.width)?.arg());
            args.push(stated(op, y.width)?.arg());
            args.extend(table.params());
            ctx.fire(tiles, &args)?;
        }
        None => ctx.fire(
            tiles,
            &[
                bank.codes.arg(),
                bank.scales.arg(),
                zero_points(ctx, bank)?,
                scratch.x.arg(),
                scratch.y.arg_mut(),
                match bias {
                    Some(bias) => bias.arg(),
                    None => ctx.absent()?,
                },
                scratch.tile_expert.arg(),
                stated(op, x.width)?.arg(),
                stated(op, y.width)?.arg(),
            ],
        )?,
    }
    ctx.fire(
        Fire::at(SORT, "linear_moe_route_sort_scatter")
            .groups(moved(op, wgsl, y.width, pairs)?)
            .group([256, 1, 1]),
        &[
            scratch.y.arg(),
            y.arg_mut(),
            scratch.inv.arg(),
            pairs.arg(),
            y.width.arg(),
            u32::from(keeps).arg(),
            (first.row * fan.top_k).arg(),
        ],
    )?;
    Ok(true)
}

/// The groups that move `rows` rows `width` wide, 256 invocations a group:
/// a value an invocation on SPIR-V, a word on WGSL.
fn moved(op: &'static str, wgsl: bool, width: u32, rows: u32) -> Result<[u32; 3], Error> {
    nonzero(op, "width", width)?;
    nonzero(op, "rows", rows)?;
    if wgsl {
        let words = u32::try_from((u64::from(width) * u64::from(rows)).div_ceil(2))
            .map_err(|_| refuse(op, format!("a {rows} x {width} plane will not launch")))?;
        Ok([words.div_ceil(256), 1, 1])
    } else {
        Ok([width.div_ceil(256), rows, 1])
    }
}
