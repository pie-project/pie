//! A windowed layer as state + buffer (CONTRACT-BC 19, 21) on the first
//! device against an f64 host reference: each lane's keys below its buffer
//! base read from the ring in its record (row `r` at place `r % R`, R not a
//! page multiple), keys from the base to its first row of the fire from its
//! window-buffer slots, and the fire's own rows from the fire's slots, under
//! one mask (a lane masked past its folded index) and one softmax: decode
//! (whole and split, every walk and tier) and prefill (tiled and walked, a
//! lane's rows past the window; and tiled, each row reading some of its
//! lane's keys past its own). Then the fold: the rows a lane folds land
//! in its ring at `r % R` from the buffer and the fire's slots, the rows of
//! the fire it does not fold in its buffer slots, every other ring row left
//! as it was; and a lane that folds nothing leaves its ring untouched.

use backend_gpu::kernels_slang::Tier;
use backend_gpu::kernels_slang::attn::sdpa;
use backend_gpu::kernels_slang::ssm::RowSpan;
use backend_gpu::kernels_slang::{KvPool, Ring, Segments, Tensor};
use backend_gpu::mask::{self, row_table};
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const PAGE: usize = 16;
const QH: usize = 8;
const KVH: usize = 2;
/// The rows each ring holds, and the window the layer reads through.
const R: usize = 40;
const W: usize = 32;
/// A record's pieces; the ring lies in the second.
const PIECES: usize = 2;
const PIECE: usize = 1;
/// Words of a record piece before its ring's keys.
const RING_AT: usize = 8;
const MASK_STRIDE: usize = 64;

/// One lane of the fire: its folded index, its buffer base (a page's first
/// row, at or below folded), its first row of the fire and its rows, and
/// its mask past folded where it states one.
#[derive(Clone)]
struct Lane {
    folded: usize,
    base: usize,
    first: usize,
    rows: usize,
    masked: bool,
}

/// Where the pool lays a fire's lanes: slot units of their buffer and fire
/// slots, the record units, and the element values the pool holds.
struct Laid {
    /// A lane's table: its buffer slots from its base, then its fire slots.
    tables: Vec<Vec<u32>>,
    /// Its first row of the fire's place in that table, counted in rows.
    places: Vec<usize>,
    /// Each lane's record units, `PIECES` a lane.
    records: Vec<i32>,
    /// Each lane's keys and values by row, `KVH * hd` elements a row.
    keys: Vec<Vec<Vec<f64>>>,
    values: Vec<Vec<Vec<f64>>>,
    /// The pool's elements as the device holds them.
    pool: Vec<f32>,
}

struct Geometry {
    hd: usize,
    /// The ring's rows and the window.
    r: usize,
    w: usize,
    /// Elements of one row (every kv head).
    row: usize,
    /// Words of one slot: `PAGE` rows of keys, then of values.
    slot_words: usize,
    /// Words of one record piece.
    piece_words: usize,
    /// Record units start here (units of `piece_words`).
    record0: usize,
    /// The pool's elements.
    elems: usize,
}

impl Geometry {
    fn of(hd: usize, slots: usize, lanes: usize) -> Geometry {
        let (r, w) = (R, W);
        let row = KVH * hd;
        let slot_words = PAGE * row;
        let piece_words = RING_AT + r * row + 8;
        let record0 = (slots * slot_words).div_ceil(piece_words);
        let words = (record0 + lanes * PIECES) * piece_words;
        Geometry {
            hd,
            r,
            w,
            row,
            slot_words,
            piece_words,
            record0,
            elems: 2 * words,
        }
    }

    /// Element of row `r` of slot `unit`, its keys or its values.
    fn slot_at(&self, unit: u32, r: usize, values: bool) -> usize {
        2 * unit as usize * self.slot_words
            + if values { PAGE * self.row } else { 0 }
            + r * self.row
    }

    /// Element of ring place `place` of lane `lane`, its keys or values.
    fn ring_at(&self, lane: usize, place: usize, values: bool) -> usize {
        let unit = self.record0 + lane * PIECES + PIECE;
        2 * (unit * self.piece_words + RING_AT)
            + if values { self.r * self.row } else { 0 }
            + place * self.row
    }
}

/// Lays `lanes` in a pool: every element noise, then each lane's rows where
/// its ring, buffer and fire slots hold them; slot units handed out
/// scattered. The fire's rows lie one lane's after the other, as a load's do:
/// lanes share its slots, and one's rows start and end inside them.
fn lay(g: &Geometry, lanes: &[Lane], seed: u64) -> Laid {
    let mut pool = noise(seed, g.elems);
    // Rounded as the device holds them.
    for x in &mut pool {
        *x = crate::gpu::widen(crate::gpu::bf16(*x));
    }
    let mut next = 0u32;
    let mut take = || {
        // Every other slot, so no two of a lane are neighbours.
        let unit = next * 2 + 1;
        next += 1;
        unit
    };
    let fired: usize = lanes.iter().map(|lane| lane.rows).sum();
    let fire: Vec<u32> = (0..fired.div_ceil(PAGE)).map(|_| take()).collect();
    let mut from = 0;
    let mut tables = Vec::new();
    let mut places = Vec::new();
    let mut records = Vec::new();
    let mut keys = Vec::new();
    let mut values = Vec::new();
    for (l, lane) in lanes.iter().enumerate() {
        let end = lane.first + lane.rows;
        let kv: Vec<Vec<f64>> = (0..end)
            .map(|r| {
                noise(seed + 100 + (l * 1000 + r) as u64, g.row)
                    .into_iter()
                    .map(|x| f64::from(crate::gpu::widen(crate::gpu::bf16(x))))
                    .collect()
            })
            .collect();
        let vv: Vec<Vec<f64>> = (0..end)
            .map(|r| {
                noise(seed + 7 + (l * 1000 + r) as u64 * 3, g.row)
                    .into_iter()
                    .map(|x| f64::from(crate::gpu::widen(crate::gpu::bf16(x))))
                    .collect()
            })
            .collect();
        let buffered = lane.first.saturating_sub(lane.base).div_ceil(PAGE);
        let own = from..from + lane.rows;
        from = own.end;
        let table: Vec<u32> = (0..buffered)
            .map(|_| take())
            .chain(
                fire[own.start / PAGE..own.end.div_ceil(PAGE)]
                    .iter()
                    .copied(),
            )
            .collect();
        let place = buffered * PAGE + own.start % PAGE;
        let mut put = |at: usize, row: &[f64]| {
            for (d, x) in row.iter().enumerate() {
                pool[at + d] = *x as f32;
            }
        };
        for r in lane.folded.saturating_sub(g.r)..lane.folded {
            put(g.ring_at(l, r % g.r, false), &kv[r]);
            put(g.ring_at(l, r % g.r, true), &vv[r]);
        }
        // Rows of a buffer slot below folded are the ring's to answer:
        // noise here, so a read of them from the buffer shows.
        for r in lane.folded.max(lane.base)..lane.first {
            let unit = table[(r - lane.base) / PAGE];
            put(g.slot_at(unit, (r - lane.base) % PAGE, false), &kv[r]);
            put(g.slot_at(unit, (r - lane.base) % PAGE, true), &vv[r]);
        }
        for r in lane.first..end {
            let at = place + r - lane.first;
            put(g.slot_at(table[at / PAGE], at % PAGE, false), &kv[r]);
            put(g.slot_at(table[at / PAGE], at % PAGE, true), &vv[r]);
        }
        tables.push(table);
        places.push(place);
        for piece in 0..PIECES {
            records.push((g.record0 + l * PIECES + piece) as i32);
        }
        keys.push(kv);
        values.push(vv);
    }
    Laid {
        tables,
        places,
        records,
        keys,
        values,
        pool,
    }
}

/// Row `p` of lane `l`'s mask column `c` (key `folded + c`).
fn admits(l: usize, p: usize, c: usize) -> bool {
    !(c * 5 + l * 3 + p).is_multiple_of(4)
}

/// The keys past its own a row of the two-sided form reads at most.
const AHEAD: usize = 5;

/// The keys row `p` of `lane` reads: its window and `ahead` of its lane's
/// keys past its own, and past its folded index its mask where it states one
/// (its own key and those after it always).
fn keys_of(w: usize, l: usize, lane: &Lane, p: usize, ahead: usize) -> Vec<usize> {
    ((p + 1).saturating_sub(w)..(p + ahead + 1).min(lane.first + lane.rows))
        .filter(|&kp| !lane.masked || kp < lane.folded || kp >= p || admits(l, p, kp - lane.folded))
        .collect()
}

fn reference(
    g: &Geometry,
    lanes: &[Lane],
    laid: &Laid,
    q: &[f64],
    ahead: usize,
) -> (Vec<f64>, Vec<f64>) {
    let scale = 1.0 / (g.hd as f64).sqrt();
    let mut o = Vec::new();
    let mut lse = Vec::new();
    let mut row = 0;
    for (l, lane) in lanes.iter().enumerate() {
        for p in lane.first..lane.first + lane.rows {
            let keys = keys_of(g.w, l, lane, p, ahead);
            for h in 0..QH {
                let kh = h / (QH / KVH);
                let qv = &q[(row * QH + h) * g.hd..][..g.hd];
                let s: Vec<f64> = keys
                    .iter()
                    .map(|&kp| {
                        let k = &laid.keys[l][kp][kh * g.hd..][..g.hd];
                        qv.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() * scale
                    })
                    .collect();
                let top = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = s.iter().map(|x| (x - top).exp()).sum();
                lse.push((z.ln() + top) * std::f64::consts::LOG2_E);
                for d in 0..g.hd {
                    o.push(
                        keys.iter()
                            .zip(&s)
                            .map(|(&kp, x)| (x - top).exp() * laid.values[l][kp][kh * g.hd + d])
                            .sum::<f64>()
                            / z,
                    );
                }
            }
            row += 1;
        }
    }
    (o, lse)
}

fn pack(b: &[u8]) -> Vec<u32> {
    b.chunks(4)
        .map(|c| {
            u32::from_le_bytes([
                c[0],
                *c.get(1).unwrap_or(&0),
                *c.get(2).unwrap_or(&0),
                *c.get(3).unwrap_or(&0),
            ])
        })
        .collect()
}

/// The fire's tables and the pool over `laid`, uploaded.
struct Staged {
    pool: KvPool,
    tables: sdpa::Tables,
    /// Each row's own key and its lane, as a sink's rows state them.
    ends: Tensor,
    owners: Tensor,
}

/// `to`: each lane's folded index after the fire, which the fold reads.
fn stage(gpu: &mut Gpu, g: &Geometry, lanes: &[Lane], laid: &Laid, to: &[usize]) -> Staged {
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let (pool_buf, _) = gpu.up(&laid.pool);
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    for table in &laid.tables {
        indices.extend_from_slice(table);
        indptr.push(indices.len() as u32);
    }
    // A lane's fold, then its record's units.
    let ring_lanes: Vec<i32> = lanes
        .iter()
        .zip(to)
        .enumerate()
        .flat_map(|(l, (lane, &to))| {
            // Alone on its set: its lineage is the set's slots.
            [
                lane.folded as i32,
                lane.base as i32,
                lane.first as i32,
                to as i32,
                0,
                lane.folded as i32,
                laid.places[l] as i32,
            ]
            .into_iter()
            .chain(laid.records[l * PIECES..][..PIECES].iter().copied())
        })
        .collect();
    let rows: usize = lanes.iter().map(|lane| lane.rows).sum();
    let mut positions = Vec::new();
    let mut owner = Vec::new();
    let mut mask = vec![0u8; rows * MASK_STRIDE];
    let mut words = [sdpa::MASK_NONE, 0].repeat(rows);
    let mut row = 0;
    for (l, lane) in lanes.iter().enumerate() {
        for p in lane.first..lane.first + lane.rows {
            positions.push(p as i32);
            owner.push(l as i32);
            if lane.masked {
                words[2 * row] = lane.folded as u32;
                words[2 * row + 1] = (row * MASK_STRIDE) as u32;
                for c in 0..MASK_STRIDE {
                    let kp = lane.folded + c;
                    mask[row * MASK_STRIDE + c] = u8::from(kp >= p || admits(l, p, c));
                }
            }
            row += 1;
        }
    }
    let (pi, pp) = (gpu.up_u32(&indices), gpu.up_u32(&indptr));
    let rl = gpu.up_i32(&ring_lanes);
    let (pos, own) = (gpu.up_i32(&positions), gpu.up_i32(&owner));
    let staged = mask::Staged {
        bytes: Vec::new(),
        words,
    };
    let rt = gpu.up_i32(&row_table(&positions, &owner, Some(&staged)));
    let mb = gpu.up_u32(&pack(&mask));
    let words = u32::try_from(g.elems / 2).expect("the pool's words");
    let cells = |w: usize| t(pool_buf, g.elems / w, w, Dtype::Bf16);
    let pool = KvPool {
        keys: cells(g.row),
        values: cells(g.row),
        page_indices: t(pi, indices.len().max(1), 1, Dtype::U32),
        page_indptr: t(pp, indptr.len(), 1, Dtype::U32),
        page_size: PAGE as i32,
        seq_stride: g.row as u64,
        head_stride: g.hd as u64,
        pool: Segments::one(pool_buf, words),
        page_stride: [g.slot_words as u32, g.slot_words as u32],
        origin: [0, (PAGE * g.row / 2) as u32],
        ring: Some(Ring {
            lanes: t(rl, ring_lanes.len(), 1, Dtype::I32),
            rows: g.r as u32,
            piece: PIECE as u32,
            values_piece: PIECE as u32,
            pieces: PIECES as u32,
            keys: RING_AT as u32,
            values: (RING_AT + g.r * g.row / 2) as u32,
            slot_stride: g.piece_words as u32,
        }),
    };
    let tables = sdpa::Tables {
        row_table: t(rt, rows, 4, Dtype::U32),
        mask: t(mb, 1, rows * MASK_STRIDE, Dtype::U8),
        row0: 0,
        table0: 0,
        rows: rows as u32,
    };
    Staged {
        pool,
        tables,
        ends: t(pos, rows, 1, Dtype::I32),
        owners: t(own, rows, 1, Dtype::I32),
    }
}

/// `pool` moved past 8 GiB of the pool's words: its one buffer the fourth
/// segment of segments of 4 GiB, every place it names (pages' origins, the
/// rings') three segments up. A bf16 element index there passes a u32.
fn high(pool: &KvPool) -> KvPool {
    const SEG: u32 = 1 << 30;
    let mut moved = *pool;
    moved.pool = Segments {
        bufs: [
            backend_gpu::kernels_slang::ABSENT,
            backend_gpu::kernels_slang::ABSENT,
            backend_gpu::kernels_slang::ABSENT,
            pool.pool.bufs[0],
        ],
        words: SEG,
    };
    moved.origin = [pool.origin[0] + 3 * SEG, pool.origin[1] + 3 * SEG];
    if let Some(ring) = &mut moved.ring {
        ring.keys += 3 * SEG;
        ring.values += 3 * SEG;
    }
    moved
}

/// Decode lanes: the ring and a buffer page straddling folded, a lane whose
/// buffer holds only folded rows of a page, a lane with no ring yet, a
/// masked one; prefill lanes: rows past the window from the fire's own,
/// starting inside a page and on one.
fn decodes() -> Vec<Lane> {
    vec![
        Lane {
            folded: 50,
            base: 48,
            first: 55,
            rows: 1,
            masked: false,
        },
        Lane {
            folded: 20,
            base: 16,
            first: 20,
            rows: 1,
            masked: false,
        },
        Lane {
            folded: 0,
            base: 0,
            first: 3,
            rows: 1,
            masked: false,
        },
        Lane {
            folded: 70,
            base: 64,
            first: 81,
            rows: 1,
            masked: true,
        },
        Lane {
            folded: 120,
            base: 112,
            first: 120,
            rows: 1,
            masked: true,
        },
    ]
}

fn prefills() -> Vec<Lane> {
    vec![
        Lane {
            folded: 50,
            base: 48,
            first: 55,
            rows: 37,
            masked: false,
        },
        Lane {
            folded: 64,
            base: 64,
            first: 64,
            rows: 40,
            masked: false,
        },
        Lane {
            folded: 0,
            base: 0,
            first: 0,
            rows: 21,
            masked: false,
        },
        Lane {
            folded: 70,
            base: 64,
            first: 75,
            rows: 9,
            masked: true,
        },
        // Carrying nothing and folding most of its rows: its table starts
        // past its first row, at the folded index after the fire.
        Lane {
            folded: 30,
            base: 96,
            first: 30,
            rows: 80,
            masked: false,
        },
    ]
}

#[test]
fn a_windowed_layer_reads_its_ring_buffer_and_fire_rows_under_one_mask() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    answers(&mut gpu, &[64, 256], None);
}

/// On a device that gives a workgroup 16 KiB, WebGPU's default, the decode a
/// load takes for a windowed layer's heads 512 wide, whole and split, with
/// and without its LSE, answers the reference.
#[test]
fn a_windowed_decode_of_wide_heads_answers_the_reference_at_16_kib_a_workgroup() {
    let Some(mut gpu) = Gpu::giving(16 << 10) else {
        eprintln!("not asked: no device");
        return;
    };
    let taken = crate::backend::sdpa(&gpu.device, 512);
    answers(&mut gpu, &[512], Some(taken));
}

/// A windowed layer over heads `widths` wide against the reference: decode
/// and prefill at every tactic, or the decode's forms alone at `taken`.
fn answers(gpu: &mut Gpu, widths: &[usize], taken: Option<sdpa::Tactic>) {
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let narrow = gpu.subgroup() < 32;
    for &hd in widths {
        for (what, lanes, tiled) in [("decode", decodes(), false), ("prefill", prefills(), true)] {
            if tiled && taken.is_some() {
                continue;
            }
            let g = Geometry::of(hd, 64, lanes.len());
            let laid = lay(&g, &lanes, hd as u64);
            let folded: Vec<usize> = lanes.iter().map(|lane| lane.folded).collect();
            let staged = stage(gpu, &g, &lanes, &laid, &folded);
            let rows = staged.tables.rows as usize;
            let (q, qr) = gpu.up(&noise(hd as u64 + 3, rows * QH * hd));
            let qr: Vec<f64> = qr.iter().map(|x| f64::from(*x)).collect();
            let (want_o, want_l) = reference(&g, &lanes, &laid, &qr, 0);
            let (want_ahead, _) = reference(&g, &lanes, &laid, &qr, AHEAD);
            let spans: Vec<i32> = (lanes.iter())
                .flat_map(|lane| [0, (lane.first + lane.rows) as i32].repeat(lane.rows))
                .collect();
            let spans = t(gpu.up_i32(&spans), rows, 2, Dtype::I32);
            let qt = t(q, rows, QH * hd, Dtype::Bf16);
            let n = rows * QH * hd;
            let (part_out, part_lse) = (
                gpu.up_f32(&vec![0.0; 8 * n]),
                gpu.up_f32(&vec![0.0; 8 * rows * QH]),
            );
            let split = sdpa::Split {
                part_out: t(part_out, 8 * rows * QH, hd, Dtype::F32),
                part_lse: t(part_lse, 8 * rows, QH, Dtype::F32),
            };
            // (subgroup, tile rows, tile lanes): the walked decode, and the
            // tiled prefill at 16 lanes a row and 32.
            let own = taken.map(|taken| {
                [(
                    taken.tier == backend_gpu::kernels_slang::Tier::Subgroup,
                    taken.tile_rows,
                    taken.tile_lanes,
                )]
            });
            let tactics: &[(bool, u32, u32)] = if let Some(own) = &own {
                own
            } else if tiled {
                &[(false, 16, 16), (true, 16, 16), (false, 32, 32)]
            } else {
                &[(true, 32, 32), (false, 32, 32)]
            };
            for &(subgroup, tile, lanes_a_row) in tactics {
                let floor = if !crate::backend::SPIRV {
                    32
                } else if lanes_a_row == 16 && tiled {
                    16
                } else {
                    0
                };
                if subgroup && gpu.subgroup() < floor {
                    continue;
                }
                let tactic = sdpa::Tactic {
                    tier: if subgroup {
                        backend_gpu::kernels_slang::Tier::Subgroup
                    } else {
                        backend_gpu::kernels_slang::Tier::Baseline
                    },
                    narrow,
                    decode_threads: taken.map_or(256, |taken| taken.decode_threads),
                    tile_rows: tile,
                    tile_lanes: lanes_a_row,
                    split_groups: 1024,
                    split_min_keys: 8,
                    prefill_work: 0,
                };
                // Split (decode), its LSE, the pool past 8 GiB of words, and
                // keys past a row's own (the tile's).
                for (splitting, with_lse, past, ahead) in [
                    (false, false, false, false),
                    (!tiled, true, true, false),
                    (false, true, false, false),
                    (!tiled, false, false, false),
                    (false, false, true, true),
                ] {
                    if ahead && !tiled {
                        continue;
                    }
                    let kv = if past {
                        high(&staged.pool)
                    } else {
                        staged.pool
                    };
                    let (o, l) = (gpu.zeros(n), gpu.up_f32(&vec![0.0; rows * QH]));
                    let lse = with_lse.then(|| t(l, rows, QH, Dtype::F32));
                    let ot = t(o, rows, QH * hd, Dtype::Bf16);
                    let (win, scale) = (Some(g.w as u32), (1.0 / (hd as f64).sqrt()) as f32);
                    gpu.run(|c| {
                        if tiled {
                            sdpa::prefill(
                                c,
                                tactic,
                                qt,
                                &staged.tables,
                                &kv,
                                win,
                                if ahead {
                                    sdpa::Reach::Span {
                                        rows: spans,
                                        ahead: Some(AHEAD as u32),
                                    }
                                } else {
                                    sdpa::Reach::Causal
                                },
                                None,
                                hd as u32,
                                scale,
                                ot,
                                lse,
                            )
                        } else {
                            let split = splitting.then_some(split);
                            sdpa::decode(
                                c,
                                tactic,
                                qt,
                                &staged.tables,
                                &kv,
                                win,
                                None,
                                hd as u32,
                                scale,
                                ot,
                                lse,
                                split,
                            )
                        }
                    });
                    let label = format!(
                        "ring {what} d {hd} subgroup {subgroup} tile {tile}x{lanes_a_row} split {splitting} past 8 GiB {past} ahead {ahead}"
                    );
                    let want = if ahead { &want_ahead } else { &want_o };
                    close(&gpu.down(o, n), want, &label);
                    if with_lse {
                        close(
                            &gpu.down_f32(l, rows * QH),
                            &want_l,
                            &format!("{label}: lse"),
                        );
                    }
                }
            }
        }
    }
}

/// The tile that takes its heads' sinks over the same lanes: a causal row's
/// attention, less the share its head's sink takes.
#[test]
fn a_windowed_layer_s_sinks_take_their_share_of_its_ring_and_buffer() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let hd = 512usize;
    let lanes: Vec<Lane> = (prefills().into_iter())
        .filter(|lane| !lane.masked)
        .collect();
    let g = Geometry::of(hd, 64, lanes.len());
    let laid = lay(&g, &lanes, hd as u64);
    let folded: Vec<usize> = lanes.iter().map(|lane| lane.folded).collect();
    let staged = stage(&mut gpu, &g, &lanes, &laid, &folded);
    let rows = staged.tables.rows as usize;
    let n = rows * QH * hd;
    let (q, qr) = gpu.up(&noise(hd as u64 + 3, n));
    let qr: Vec<f64> = qr.iter().map(|x| f64::from(*x)).collect();
    let taken: Vec<f32> = (0..QH).map(|h| h as f32 * 1.5).collect();
    let sinks = gpu.up(&taken).0;
    let (mut want, lse) = reference(&g, &lanes, &laid, &qr, 0);
    for (at, head) in want.chunks_mut(hd).enumerate() {
        let sink = f64::from(taken[at % QH]);
        let share = 1.0 / (1.0 + (sink - lse[at] * std::f64::consts::LN_2).exp());
        head.iter_mut().for_each(|value| *value *= share);
    }
    for tier in [Tier::Baseline, Tier::Subgroup] {
        if tier == Tier::Subgroup && !crate::backend::SPIRV {
            continue;
        }
        let tactic = sdpa::Tactic {
            tier,
            narrow: gpu.subgroup() < 32,
            decode_threads: 256,
            tile_rows: 32,
            tile_lanes: if gpu.subgroup() >= 16 { 16 } else { 32 },
            split_groups: 1,
            split_min_keys: 1,
            prefill_work: 0,
        };
        let o = gpu.zeros(n);
        gpu.run(|c| {
            sdpa::window_sink(
                c,
                tactic,
                t(q, rows, QH * hd, Dtype::Bf16),
                staged.ends,
                staged.owners,
                &staged.pool,
                t(sinks, 1, QH, Dtype::Bf16),
                g.w as u32,
                hd as u32,
                (1.0 / (hd as f64).sqrt()) as f32,
                t(o, rows, QH * hd, Dtype::Bf16),
                RowSpan {
                    row0: 0,
                    rows: rows as u32,
                },
            )
        });
        close(&gpu.down(o, n), &want, &format!("ring sinks {tier:?}"));
    }
}
