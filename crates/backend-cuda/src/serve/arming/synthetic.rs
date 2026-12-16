//! The synthetic fires arming captures its bodies by: their lanes, media,
//! voxels and patches, seated and fired.

#[allow(clippy::wildcard_imports)]
use super::*;

impl Shell {
    pub(super) fn synthetic_lanes(&self, lanes: &[LaneRows]) -> Vec<Synthetic> {
        self.synthetic_lanes_with(lanes, &[])
    }

    /// The records, kv pages and windowed pages the lattice's synthetic
    /// fires name ([`Pools::synthetic_room`]): the widest fire's.
    pub(super) fn synthetic_room(&self) -> (u32, u64, u64) {
        let page_size = u64::from(self.pools.paging().page_size).max(1);
        let lanes_most = self.fire_lanes().max(1);
        self.pools.synthetic_room(
            (self.held.len().max(1) as u32).min(lanes_most),
            u64::from(self.budget.max_tokens).div_ceil(page_size) + u64::from(lanes_most),
        )
    }

    /// What the runtime reads of this shell while it serves.
    #[must_use]
    pub fn live(&self) -> engine::live::Live {
        self.live.clone()
    }

    pub(super) fn synthetic_lanes_with(
        &self,
        lanes: &[LaneRows],
        media: &[LaneMedia],
    ) -> Vec<Synthetic> {
        let page_size = u64::from(self.pools.paging().page_size).max(1);
        // What the lanes name, inside the chunks the fit left the pool: a
        // stated kv budget may hold fewer records and pages than the
        // lattice's widest fire names, and a synthetic lane's rows are never
        // read back, so its lanes share them there. The pool seats what a
        // fire names for good, so every fire of the lattice folds into one
        // room: the widest fire's.
        let (slots, room, windowed) = self.synthetic_room();
        let slot_of = |at: u32| at;
        let page_of = |at: u64| u32::try_from(at).unwrap_or(u32::MAX);
        let mut next_page = 0u64;
        let row_bytes = self.patch_seat.map_or(0, |seat| seat.row_bytes) as usize;
        let fold = (self.patch_fold as usize).max(1);
        // The voxel seat's patches and clips the lanes feed from, in order.
        let mut voxel_room = self.voxels.as_ref().map_or((0, 0), |store| {
            let seat = store.seat();
            (
                u32::try_from(seat.rows).unwrap_or(u32::MAX),
                u32::try_from(seat.clips).unwrap_or(u32::MAX),
            )
        });
        // One voxel class a fire (M0: a spatial launch runs over the whole
        // voxel rectangle): the clips go to the lanes of the first class that
        // takes any, and a lane of another voxel class feeds none.
        let mut voxel_class: Option<usize> = None;
        lanes
            .iter()
            .enumerate()
            .map(|(at, &(class, rows))| {
                let wants_media = media.get(at).is_some_and(|(images, _)| *images > 0);
                let request = self.representative(class, rows, wants_media);
                let is_drafting_only = !self.landing[class].iter().any(poem_ir::Request::plain)
                    && self.landing[class]
                        .iter()
                        .any(engine::load::armed::drafts_only);
                Synthetic {
                    word: self.trace.facts.word(&request),
                    tokens: vec![0u32; rows as usize],
                    mask: request
                        .has_custom_mask()
                        .then(|| Masking::Extent(Mask::new(vec![0, rows], u64::from(rows)))),
                    adapter: request.has_adapter().then_some(0),
                    readout: synthetic_verify_readout(
                        is_drafting_only,
                        rows,
                        self.budget.readouts_per_lane,
                    ),
                    slot: slot_of((at as u32) % slots),
                    window: Vec::new(),
                    pages: {
                        let pages = u64::from(rows).div_ceil(page_size).max(1);
                        let table: Vec<u32> = (next_page..next_page + pages)
                            .map(|page| page_of(page % room))
                            .collect();
                        next_page += pages;
                        table
                    },
                    held: Some(0),
                    voxels: if voxel_class.is_none_or(|first| first == class) {
                        if voxel_class.is_none()
                            && let Some((most, _)) = self.seat_patches(class)
                        {
                            voxel_room.0 = voxel_room.0.min(most);
                        }
                        let voxels = self.synthetic_voxels(class, rows, &mut voxel_room);
                        if voxels.is_some() {
                            voxel_class = Some(class);
                        }
                        voxels
                    } else {
                        None
                    },
                    media: media
                        .get(at)
                        .copied()
                        .filter(|(images, patches)| *images > 0 && *patches > 0)
                        .map(|(images, patches)| {
                            let patches = patches as usize;
                            let per = patches / images as usize;
                            let mut per_image: Vec<u32> = vec![per as u32; images as usize];
                            per_image[0] += (patches - per * images as usize) as u32;
                            let live = patches / fold;
                            let mut routes = vec![
                                if self.drops_patch_rows {
                                    PATCH_ROUTE_DROP
                                } else {
                                    0
                                };
                                patches
                            ];
                            for (j, route) in routes.iter_mut().take(live).enumerate() {
                                *route = (j % rows.max(1) as usize) as i32;
                            }
                            let grids = per_image
                                .iter()
                                .flat_map(|&rows| [1, rows as i32, 1])
                                .collect();
                            SyntheticMedia {
                                rows: per_image,
                                patches: vec![0u8; patches * row_bytes],
                                routes,
                                positions: vec![0i32; patches * MROPE_COORDS],
                                grids,
                            }
                        }),
                }
            })
            .map(|mut lane| {
                // A synthetic lane's content is never read back, so its
                // pages fold into the windowed pool past the null page.
                let windowed = self
                    .pools
                    .paging()
                    .window_pages()
                    .min(windowed)
                    .saturating_sub(1)
                    .max(1);
                if self.pools.has_windowed() {
                    lane.window = lane
                        .pages
                        .iter()
                        .map(|&page| 1 + u32::try_from(u64::from(page) % windowed).unwrap_or(0))
                        .collect();
                }
                lane
            })
            .collect()
    }

    /// The voxel input a synthetic lane of `class` and `rows` token rows
    /// feeds, out of `room` (the seat's patches and clips the fire's lanes
    /// before it left): the most patches its rows bind (a lane's patches are
    /// at most its token rows), as clips ([`Shell::clips_of`]), at its
    /// input's width, so the body recorded carries any fire's (a voxel axis
    /// is not bucketed: a body's grids are its fire's). `None` where its
    /// class reads none, the load seats no voxel axis or no room is left.
    pub(super) fn synthetic_voxels(
        &self,
        class: usize,
        rows: u32,
        room: &mut (u32, u32),
    ) -> Option<SyntheticVoxels> {
        let row_bytes = self.voxel_row_bytes(class)?;
        let (most, _) = self.seat_patches(class)?;
        let patches = most.min(rows).min(room.0);
        let (clips, voxels) = self.clips_of(class, patches, room.1)?;
        room.0 -= patches;
        room.1 -= u32::try_from(clips.len()).unwrap_or(room.1);
        Some(SyntheticVoxels {
            clips,
            payload: vec![0u8; usize::try_from(u64::from(voxels) * row_bytes).ok()?],
        })
    }

    /// The bytes a voxel row of the input `class` reads takes (its own width,
    /// not the seat's widest); `None` where the class reads no voxel input.
    pub(super) fn voxel_row_bytes(&self, class: usize) -> Option<u64> {
        self.feeds
            .inputs
            .iter()
            .find(|(input, readers)| input.voxel() && readers.contains(class))
            .map(|(input, _)| input.row_bytes())
    }

    /// The token patches a fire of `class` feeds at most (the seat's rows its
    /// class reads, by its voxel growth, in whole patches) and the seat's
    /// clips; `None` where it reads none.
    pub(super) fn seat_patches(&self, class: usize) -> Option<(u32, u32)> {
        let seat = self.voxels.as_ref()?.seat();
        let (grown, read) = poem_compiler::arena::voxel_growth(&self.trace, &self.compiled.classes)
            .get(class)
            .copied()?;
        let rows = u32::try_from(seat.rows * u64::from(read) / u64::from(grown.max(1)))
            .unwrap_or(u32::MAX);
        let patches = rows / self.token_patch(class).iter().product::<u32>();
        let clips = u32::try_from(seat.clips.max(1)).unwrap_or(u32::MAX);
        (patches > 0).then_some((patches, clips))
    }

    /// The voxel seat's token patch for `class` (`[pt, ph, pw]`, a single
    /// voxel without one).
    pub(super) fn token_patch(&self, class: usize) -> [u32; 3] {
        self.voxels
            .as_ref()
            .and_then(|store| store.seat().patch_for_class(class))
            .unwrap_or([1, 1, 1])
            .map(|p| p.max(1))
    }

    /// `patches` token patches as clips: laid along t over at most `clips`
    /// clips, the first taking what the even split leaves; the boxes and
    /// their voxels. `None` where there are none.
    pub(super) fn clips_of(
        &self,
        class: usize,
        patches: u32,
        clips: u32,
    ) -> Option<(Vec<[u32; 3]>, u32)> {
        let [pt, ph, pw] = self.token_patch(class);
        // A class without a token patch lays its clips in spatial blocks
        // every grid rule of the trace admits ([`poem_ir::GridRule::admits`]),
        // so a strided stem's planes, carved at their share, hold the
        // synthetic fire's out rows.
        let [_, bh, bw] = voxel_block(&self.trace);
        if ph == 1 && pw == 1 && bh * bw > 1 {
            let units = patches / (bh * bw);
            let clips = clips.min(units);
            if clips == 0 {
                return None;
            }
            let each = units / clips;
            let boxes = (0..clips)
                .map(|at| {
                    [
                        (each + if at == 0 { units % clips } else { 0 }) * pt,
                        bh,
                        bw,
                    ]
                })
                .collect();
            return Some((boxes, units * pt * bh * bw));
        }
        let clips = clips.min(patches);
        if clips == 0 {
            return None;
        }
        let each = patches / clips;
        let boxes = (0..clips)
            .map(|at| {
                [
                    (each + if at == 0 { patches % clips } else { 0 }) * pt,
                    ph,
                    pw,
                ]
            })
            .collect();
        Some((boxes, patches * pt * ph * pw))
    }

    /// The class a lane of `class` lands in once it carries an adapter: the
    /// one whose requests depart from `class`'s as it does and by the
    /// adapter besides; `None` where the plan lands no such request.
    pub(super) fn adapted_twin(&self, class: usize) -> Option<usize> {
        let plain = self.landing.get(class)?.first()?;
        if plain.has_adapter() {
            return None;
        }
        self.landing.iter().position(|requests| {
            requests.iter().any(|request| {
                request.has_adapter()
                    && request.has_media() == plain.has_media()
                    && request.drafts() == plain.drafts()
                    && (request.query_len() == 1) == (plain.query_len() == 1)
                    && request.departures() == plain.departures() + 1
            })
        })
    }

    pub(super) fn representative(
        &self,
        class: usize,
        rows: u32,
        wants_media: bool,
    ) -> poem_ir::Request {
        let landing = &self.landing[class];
        // A bare request first (no adapter, no score capture): a switched
        // class's lands beside its adapter and scoring twins.
        let bare =
            |request: &&poem_ir::Request| !request.has_adapter() && !request.captures_scores();
        landing
            .iter()
            .filter(bare)
            .find(|request| {
                request.has_media() == wants_media && (request.query_len() == 1) == (rows == 1)
            })
            .or_else(|| {
                landing.iter().find(|request| {
                    request.has_media() == wants_media && (request.query_len() == 1) == (rows == 1)
                })
            })
            .or_else(|| {
                landing
                    .iter()
                    .find(|request| request.has_media() == wants_media)
            })
            .or_else(|| landing.first())
            .cloned()
            .unwrap_or_else(|| {
                panic!("the arming pass enumerated class {class}, which no request lands in")
            })
    }

    pub(super) fn seated(owned: &[Synthetic]) -> Vec<Seated<'_>> {
        owned
            .iter()
            .map(|lane| Seated {
                lane: Lane {
                    slot: lane.slot,
                    word: lane.word,
                    tokens: &lane.tokens,
                },
                positions: &[],
                pages: &lane.pages,
                held: lane.held,
                folded: 0,
                readable: 0,
                set: 0,
                kv_less: false,
                translation: &[],
                write_end: 0,
                window: &lane.window,
                window_fold: None,
                mask: lane.mask.as_ref(),
                adapter: lane.adapter,
                readout: lane.readout.as_deref(),
                rs: RsVerb::Fold,
                rs_reset: RsReset::Inferred,
                rs_slot: None,
                rs_read: None,
                rs_snapshots: &[],
                replay_stated: None,
                group: None,
                inputs: &[],
                reports: 0,
                tap: None,
            })
            .collect()
    }

    pub(super) fn fire_synthetic(&mut self, owned: &[Synthetic]) -> Result<()> {
        self.fire_synthetic_as(owned, crate::serve::Golden::Off)
            .map(|_| ())
    }

    pub(super) fn fire_synthetic_as(
        &mut self,
        owned: &[Synthetic],
        arm: crate::serve::Golden,
    ) -> Result<Vec<Vec<f32>>> {
        let seated = Self::seated(owned);

        let media: Vec<Media<'_>> = owned
            .iter()
            .enumerate()
            .filter_map(|(at, lane)| {
                lane.media.as_ref().map(|shot| Media {
                    lane: at as u32,
                    rows: &shot.rows,
                    patches: &shot.patches,
                    routes: &shot.routes,
                    positions: &shot.positions,
                    token_positions: &[],
                    marks: &[],
                    grids: &shot.grids,
                })
            })
            .collect();
        let voxels: Vec<crate::voxels::Clips<'_>> = owned
            .iter()
            .enumerate()
            .filter_map(|(at, lane)| {
                lane.voxels.as_ref().map(|shot| crate::voxels::Clips {
                    lane: at as u32,
                    clips: &shot.clips,
                    payload: &shot.payload,
                })
            })
            .collect();

        self.arming = true;
        self.golden_arm = arm;
        let armed = self.fire_view(&seated, &media, &voxels);
        self.golden_arm = crate::serve::Golden::Off;
        self.arming = false;
        armed
    }
}

/// The spatial block (`[1, h, w]`) every grid rule of `trace` admits
/// ([`grid_block`]) and every window tiling holds: a tiling that would pad a
/// clip of that block past its share (the rows its planes are carved at) has
/// the block hold whole windows of it, so that it pads nothing.
pub(super) fn voxel_block(trace: &poem_ir::Trace) -> [u32; 3] {
    use poem_ir::{Conv, Operation};

    let lcm = |a: u32, b: u32| {
        let (mut x, mut y) = (a, b);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        (a / x.max(1)).saturating_mul(b)
    };
    let mut block = grid_block(trace);
    for node in &trace.nodes {
        let Operation::Conv(
            Conv::Windows { grid, tiling, .. } | Conv::Unwindows { grid, tiling, .. },
        ) = &node.op
        else {
            continue;
        };
        let [h, w] = grid_factors(trace, *grid).map(|factor| factor.max(1));
        let plane = [block[1] / h, block[2] / w];
        // (a block grown after this still holds it: a whole multiple of a
        // plane pads to no larger a share)
        if !tiling.admits([1, plane[0], plane[1]]) {
            let [wh, ww] = tiling.window(plane);
            block = [
                1,
                lcm(block[1], h.saturating_mul(wh)),
                lcm(block[2], w.saturating_mul(ww)),
            ];
        }
    }
    block
}

/// The factors of the grid rules between the fire's grid and the grid `at`:
/// the product of each spatial axis's stride or factor where a rule divides
/// that axis's rows.
fn grid_factors(trace: &poem_ir::Trace, mut at: poem_ir::ValueId) -> [u32; 2] {
    use poem_ir::{Conv, Def, GridRule, Operation, RuntimeInput};

    let factor = |rule: GridRule| -> [u32; 2] {
        match rule {
            GridRule::Conv { stride, .. } => {
                // The axes `row_scale` divides by their stride.
                let (_, mut left) = rule.row_scale();
                let mut f = [1, 1];
                for at in [1, 2] {
                    let s = stride[at].max(1);
                    if s > 1 && left % s == 0 {
                        f[at - 1] = s;
                        left /= s;
                    }
                }
                f
            }
            GridRule::AvgDown { factor } => [factor[1].max(1), factor[2].max(1)],
            GridRule::Unshuffle { r } => [r[1].max(1), r[2].max(1)],
            GridRule::Upsample { .. } | GridRule::Shuffle { .. } => [1, 1],
        }
    };
    let made_by = |value: poem_ir::ValueId| {
        trace.nodes.iter().find_map(|node| match &node.op {
            Operation::Conv(Conv::Grid { grid, rule, y }) if *y == value => Some((*grid, *rule)),
            _ => None,
        })
    };
    let mut chain = [1u32, 1];
    // (a chain is no longer than the values it runs over)
    for _ in 0..trace.values.len() {
        let def = &trace.values[at.0 as usize].def;
        if matches!(def, Def::Input(RuntimeInput::Grid)) {
            break;
        }
        let Some((from, rule)) = made_by(at) else {
            break;
        };
        let f = factor(rule);
        chain = [chain[0].saturating_mul(f[0]), chain[1].saturating_mul(f[1])];
        at = from;
    }
    chain
}

/// The spatial block (`[1, h, w]`) every grid rule of `trace` admits: the
/// most any rule's factors back to the fire's grid ([`grid_factors`]) need.
fn grid_block(trace: &poem_ir::Trace) -> [u32; 3] {
    use poem_ir::{Conv, Operation};

    let mut block = [1u32, 1, 1];
    for node in &trace.nodes {
        if let Operation::Conv(Conv::Grid { y, .. }) = &node.op {
            let [h, w] = grid_factors(trace, *y);
            block = [1, block[1].max(h), block[2].max(w)];
        }
    }
    // A convolution padded by its whole kernel makes an extent its stride
    // does not divide (128 bands to 65, 33, 17), so strides and factors do
    // not multiply up to what a later unshuffle divides: the first longer
    // extent of one axis that every rule maps.
    let maps = |block: &[u32; 3]| crate::voxels::maps_clip(trace, *block);
    if maps(&block) {
        return block;
    }
    let [_, h, w] = block;
    (h..=LONGEST_BLOCK)
        .map(|h| [1, h, w])
        .find(maps)
        .or_else(|| (w..=LONGEST_BLOCK).map(|w| [1, h, w]).find(maps))
        .unwrap_or(block)
}

/// The longest spatial axis `voxel_block` looks for.
const LONGEST_BLOCK: u32 = 4096;

#[cfg(test)]
mod tests {
    use poem::star::{Knobs, Program, Source};

    /// The blocks the conformer subsamplers arm over: three strides of 2 and
    /// 16 bands, and Nemotron's, whose padding makes 17 bands of 122 to 129.
    #[test]
    fn a_block_is_one_every_grid_rule_maps() {
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        for (entry, block) in [
            ("parakeet_mini.poem", [1, 128, 8]),
            ("nemotron35_asr_mini.poem", [1, 122, 1]),
        ] {
            let trace = Program::open(&Source::dir(&models), entry)
                .unwrap()
                .trace(entry, poem::Platform::Cuda, &Knobs::default())
                .unwrap();
            assert_eq!(super::voxel_block(&trace), block, "{entry}");
            assert!(crate::voxels::maps_clip(&trace, block), "{entry}");
        }
    }
}
