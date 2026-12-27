//! The stage-only pass: what a load's fires stage, measured by staging the
//! widest fire of each token rung and lane count through the same code real
//! fires take (`Shell::fire_inner`, stopped once its inputs are staged,
//! before anything is traced). Each rung's largest set is what its fires
//! take of the pool's slab (`ChunkFacts::act_chunks`); the largest of all
//! is the slab and every staging-ring slot.
//!
//! Each synthetic fire is the worst case of every array it stages:
//! - per-row tables (tokens, positions, cache rows, owning request, adapter
//!   routes, write pages and offsets): the rung's whole rows;
//! - per-lane tables (kv geometry, record ids): the lane count, every lane
//!   seated;
//! - page tables: every lane at the page bound (its slot's every page);
//! - readout tables: every row of every lane read back;
//! - the custom mask plane (classes that run one): every lane states a
//!   mask over its whole context, so the plane is rows by the widest
//!   stride a lane's keys can reach;
//! - device-fed token tables: every lane's every row fed off the device;
//! - recurrent replay maps (a load with recurrent state): every lane
//!   buffers its rows and the fire replays its rung's carried room
//!   (`crate::rs::carried_room`), spread over its lanes;
//! - streamed-expert staging tables (a load streaming experts): every fire
//!   staged as one whose experts are in no slot (`Shell::stage_all`);
//! - guest input planes: every declared input fed on every lane, a plane
//!   of its whole extent (the fire's lanes or rows by its width).
//!
//! The classes enumerated are the words the load's compiled classes run
//! (decode, prefill, and a masked lane's in every reading that applies a
//! mask, `Shell::masked_words`), not the warm ladder's: the ladder holds
//! no wide or corrected fire. A real fire past its slab is refused by name
//! (`crate::store::stage::Ring::write`), the proof none does.
//!
//! No synthetic fire carries a picture or a clip: what the most of them a
//! fire admits stage is counted ([`media_rows`]) and laid past every rung's
//! own, as a picture's fire may run at any.

use engine::fire::{FoldLen, Mask, Masking, RsVerb};
use poem_ir::Request;

use super::{Lane, Seated, Shell, TokenFeed};
use crate::error::Result;

impl Shell {
    /// `(rung tokens, rows)` each rung's widest fire stages, ascending.
    pub(crate) fn staged_sets(&mut self) -> Result<Vec<(u32, u32)>> {
        let facts = self.trace().facts.clone();
        let classes = &self.compiled.classes;
        let mut words = vec![
            (facts.word(&Request::new(1, false)), true, false),
            (facts.word(&Request::new(2, false)), false, false),
        ];
        for one_row in [true, false] {
            words.extend((self.masked_words(one_row).into_iter()).map(|w| (w, one_row, true)));
        }
        // Only words a compiled class runs.
        words.retain(|&(word, ..)| classes.class_of(word & classes.mask).is_some());
        let buckets = self.budgets.tokens.buckets.clone();
        let max_lanes = self.budgets.tokens.max_lanes;
        let lanes_cap = max_lanes.min(self.held.len() as u32).max(1);
        let kv_less = self.kv_less_words();
        let context = self.lane_rows();
        let mut sets: Vec<(u32, u32)> = Vec::new();
        self.sizing = Some(0);
        self.stage_all = self.streams_experts();
        let mut out = Ok(());
        'rungs: for &rung in &buckets {
            let mut most = 0u32;
            for &(word, decode, with_mask) in &words {
                // A decode fire's rows are its lanes; a prefill's the
                // rung's, over every lane count it can take.
                let counts: Vec<u32> = if decode {
                    if rung > lanes_cap {
                        continue;
                    }
                    vec![rung]
                } else {
                    buckets
                        .iter()
                        .copied()
                        .filter(|&n| n <= lanes_cap && n * 2 <= rung)
                        .chain(std::iter::once(1))
                        .collect()
                };
                for lanes in counts {
                    match self.stage_widest(word, rung, lanes, decode, with_mask, context, &[]) {
                        Ok(rows) => most = most.max(rows),
                        Err(fault) => {
                            out = Err(fault);
                            break 'rungs;
                        }
                    }
                }
            }
            // A masked load's mixed fire stages the mask plane whatever its
            // lanes' masks (`Shell::fire_full`): its decodes beside a prompt,
            // over the most lanes the rung seats, each at the page bound. The
            // lanes keeping no cache lie beside them, past the load's slots,
            // each class's rows a window of its own.
            let decode_word = words.iter().find(|w| w.1 && w.2).map(|w| w.0);
            let beside: Vec<u64> = decode_word.into_iter().chain(kv_less.clone()).collect();
            let most_seats = if kv_less.is_empty() {
                lanes_cap
            } else {
                max_lanes
            };
            // Lanes that all together hold fewer rows than the rung leave a
            // seat for the lane that pads it.
            let short = u64::from(most_seats) * u64::from(context) < u64::from(rung);
            let seats = most_seats - u32::from(short);
            let prompts = words.iter().filter(|w| !w.1 && w.2);
            for &(prompt_word, ..) in prompts {
                let lanes = rung.min(seats);
                if lanes > 1 {
                    match self.stage_widest(prompt_word, rung, lanes, false, true, context, &beside)
                    {
                        Ok(rows) => most = most.max(rows),
                        Err(fault) => {
                            out = Err(fault);
                            break 'rungs;
                        }
                    }
                }
            }
            if most > 0 {
                sets.push((rung, most));
            }
        }
        self.sizing = None;
        self.stage_all = false;
        out?;
        // and every fire the warm ladder lays, as it lays it: what its
        // shapes stage at their buckets (`Shell::ladder_staged`)
        for (bucket, rows) in self.ladder_staged()? {
            match sets.iter_mut().find(|(rung, _)| *rung == bucket) {
                Some(set) => set.1 = set.1.max(rows),
                None => sets.push((bucket, rows)),
            }
        }
        self.sizing = None;
        sets.sort_unstable();
        Ok(sets)
    }

    /// The rows the widest fire of `lanes` lanes at `rung` rows stages.
    #[allow(clippy::too_many_arguments)]
    fn stage_widest(
        &mut self,
        word: u64,
        rung: u32,
        lanes: u32,
        decode: bool,
        with_mask: bool,
        context: u32,
        beside: &[u64],
    ) -> Result<u32> {
        let slots = self.held.len().max(1) as u32;
        let page = self.paging().page_size.max(1);
        // No lane holds more rows than the context. A mixed fire (`beside`:
        // the words beside its prompts, in turn) is lanes of one row, then
        // the prompts the rung's other rows take, as few as hold them.
        let rows: Vec<u32> = if decode {
            vec![1; lanes as usize]
        } else if !beside.is_empty() {
            let mut left = rung.saturating_sub(lanes);
            let mut rows: Vec<u32> = (0..lanes)
                .map(|_| {
                    let more = left.min(context - 1);
                    left -= more;
                    1 + more
                })
                .collect();
            rows.reverse();
            rows
        } else {
            (0..lanes)
                .map(|at| (rung / lanes + u32::from(at < rung % lanes)).min(context))
                .collect()
        };
        // The most rows a fire reads out, the store's (`readout_store_rows`),
        // shared over the lanes: each reads out its last rows up to its
        // share, so the widest fire reads out what a served one can and no
        // more (it once read every row, past the ring). A load with no store
        // reads a lane's last row (a lane reading more is refused by name,
        // `serve::readout_program`).
        let share = match self.readout_store_rows() {
            Some(store) => (store / lanes.max(1)).max(1),
            None => 1,
        };
        // Every lane at the page bound: its slot's every page, its rows
        // last.
        #[allow(clippy::type_complexity)]
        let owned: Vec<(Vec<u32>, Vec<u32>, crate::store::Scratch, Option<Masking>)> = rows
            .iter()
            .map(|&n| {
                (
                    vec![0; n as usize],
                    (n.saturating_sub(share)..n).collect(),
                    self.pools.scratch(0, context.div_ceil(page) as usize),
                    with_mask.then(|| {
                        Masking::Extent(Mask {
                            runs: vec![0, context],
                            total: u64::from(context),
                        })
                    }),
                )
            })
            .collect();
        // Each lane's word, and whether it keeps no cache.
        let classes = &self.compiled.classes;
        let kinds: Vec<(u64, bool)> = (rows.iter().enumerate())
            .map(|(at, &n)| {
                let word = match beside {
                    [] => return (word, false),
                    _ if n > 1 || at + 1 == lanes as usize => word,
                    words => words[at % words.len()],
                };
                let class = classes.class_of(word & classes.mask);
                (word, class.is_some_and(|c| !self.kv_classes.contains(c)))
            })
            .collect();
        let replays = self.pools.rs_shape().is_some();
        // The rung's carried room, spread over the lanes that keep a cache:
        // one that keeps none buffers no rows for its state.
        let room = crate::rs::carried_room(rung);
        let keep = kinds.iter().filter(|(_, kv_less)| !kv_less).count().max(1) as u32;
        let mut kept = 0..keep;
        let verbs: Vec<RsVerb> = owned
            .iter()
            .enumerate()
            .map(|(at, (tokens, _, scratch, _))| {
                let first = context - tokens.len() as u32;
                if replays && !kinds[at].1 {
                    let at = kept.next().unwrap_or(0);
                    let carried = room / keep + u32::from(at < room % keep);
                    RsVerb::Buffer {
                        pages: scratch.rs.clone(),
                        base: 0,
                        folded: first.saturating_sub(carried),
                        fold: FoldLen::Host(carried),
                        lineage: engine::fire::Lineage::Set,
                    }
                } else {
                    RsVerb::Fold
                }
            })
            .collect();
        // Every declared guest input fed on every lane, a cell of its whole
        // size.
        let seats = self.dit.input_seats();
        let cells: Vec<Vec<(u32, Vec<u8>)>> = rows
            .iter()
            .map(|&n| {
                seats
                    .iter()
                    .map(|&(id, per_lane, row)| {
                        let count = if per_lane { 1 } else { n as usize };
                        (id, vec![0u8; count * row])
                    })
                    .collect()
            })
            .collect();
        let feeds: Vec<Vec<crate::dit::InputCell<'_>>> = cells
            .iter()
            .map(|lane| {
                lane.iter()
                    .map(|(id, bytes)| crate::dit::InputCell { id: *id, bytes })
                    .collect()
            })
            .collect();
        for slot in 0..lanes.min(slots) {
            self.open(slot)?;
        }
        self.token_feeds = rows
            .iter()
            .enumerate()
            .map(|(lane, &n)| TokenFeed {
                lane,
                at: vec![(0, 0); n as usize],
            })
            .collect();
        let seated: Vec<Seated<'_>> = owned
            .iter()
            .enumerate()
            .zip(verbs.iter().zip(&feeds))
            .map(|((at, (tokens, readout, scratch, mask)), (verb, inputs))| {
                let (word, kv_less) = kinds[at];
                let mut seated = Seated::of(Lane {
                    slot: at as u32 % slots,
                    word,
                    tokens,
                });
                seated.pages = &scratch.pages;
                seated.window = &scratch.window;
                seated.fixed = &scratch.fixed;
                seated.held = Some(context - tokens.len() as u32);
                seated.readout = Some(readout);
                seated.kv_less = kv_less;
                seated.mask = mask.as_ref().filter(|_| !kv_less);
                seated.rs = verb;
                seated.inputs = inputs;
                seated
            })
            .collect();
        self.sizing = Some(0);
        self.fire_full(&seated)?;
        Ok(self.sizing.unwrap_or(0))
    }
}

/// What a load's pictures and clips are admitted by.
pub(super) struct Media<'a> {
    /// The pictures' ladder and a patch row's bytes, and whether the plan
    /// reads where a run's stills are placed.
    pub patches: Option<(&'a poem_compiler::PatchLadder, u64, bool)>,
    /// The voxel inputs, and each class's own voxel rows
    /// (`poem_ir::LaneClass::voxel_rows`, `super::clips::held`).
    pub inputs: &'a [poem_ir::InputDecl],
    pub classes: &'a poem_ir::LaneClasses,
    /// The clips a fire carries at most.
    pub clips: u32,
    /// The record's pieces: a table of the clips' slots each.
    pub pieces: usize,
}

/// The pool rows the most pictures or clips one fire admits stage beside its
/// tokens' inputs. A fire of several voxel classes carries no more voxels
/// than the least of them seats, and each input its lanes read lays a row a
/// voxel of the fire: taking the classes by the voxels they seat, the most
/// is some first few's.
pub(super) fn media_rows(media: &Media<'_>) -> u32 {
    let words = |bytes: u64| bytes.div_ceil(4);
    let mut most = 0u64;
    if let Some((ladder, row_bytes, places)) = media.patches {
        let (rows, images) = (u64::from(ladder.max_patches), u64::from(ladder.max_images));
        // The payload, each row's route and position, each image's bound and
        // grid, and each row's place and the runs' bounds.
        most = words(rows * row_bytes) + 4 * rows + 4 * images + 1;
        if places {
            most += 4 * rows + images + 1;
        }
    }
    let mut classes: Vec<(u64, &poem_ir::LaneClass)> = (media.classes.classes.iter())
        .filter_map(|class| Some((class.voxel_rows?, class)))
        .collect();
    classes.sort_by_key(|(seats, _)| std::cmp::Reverse(*seats));
    let mut inputs: Vec<(usize, u64)> = Vec::new();
    for (voxels, class) in classes {
        for (at, input) in media.inputs.iter().enumerate() {
            let read = input.axis == poem_ir::InputAxis::Voxel
                && class.words.iter().any(|&word| input.read_by(word));
            if read && !inputs.iter().any(|&(held, _)| held == at) {
                let elem = poem_compiler::arena::elem_bytes(input.dtype).unwrap_or(0);
                inputs.push((at, u64::from(input.width) * elem));
            }
        }
        // Each clip's box, its tokens' and its slots.
        let tables = u64::from(media.clips) * (8 + media.pieces as u64);
        let laid: u64 = inputs.iter().map(|(_, row)| words(voxels * row)).sum();
        most = most.max(laid + tables);
    }
    let rows = most.div_ceil(crate::inputs::ROW_WORDS as u64);
    u32::try_from(rows.next_multiple_of(u64::from(crate::inputs::TILE_ROWS))).unwrap_or(u32::MAX)
}
