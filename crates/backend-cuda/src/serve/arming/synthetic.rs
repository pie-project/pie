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
        // A synthetic fire arms one voxel class: the clips go to the lanes of
        // the first class that takes any, and a lane of another voxel class
        // feeds none. A fire of several voxel classes (a target picture and
        // its references) serves eagerly: laid out by every class, the load
        // walk's seriation would not bind its order.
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
    /// is not bucketed: a body's grids are its fire's). One that makes its
    /// voxel rows of its tokens feeds none, and states the clips they lie in
    /// all the same, as its fires do. `None` where its class reads no clip,
    /// the load seats no voxel axis or no room is left.
    pub(super) fn synthetic_voxels(
        &self,
        class: usize,
        rows: u32,
        room: &mut (u32, u32),
    ) -> Option<SyntheticVoxels> {
        let (most, _) = self.seat_patches(class)?;
        let patches = most.min(rows).min(room.0);
        let (clips, voxels) = self.clips_of(class, patches, room.1)?;
        room.0 -= patches;
        room.1 -= u32::try_from(clips.len()).unwrap_or(room.1);
        let mut payloads = (self.voxel_inputs_of(class).iter())
            .map(|input| {
                let bytes = usize::try_from(u64::from(voxels) * input.row_bytes()).ok()?;
                Some((input.id, vec![0u8; bytes]))
            })
            .collect::<Option<Vec<_>>>()?;
        if payloads.is_empty() {
            payloads.push((0, Vec::new()));
        }
        Some(SyntheticVoxels { clips, payloads })
    }

    /// Each voxel input `class` reads, each fed at its own width and
    /// element; none where the class reads none.
    pub(super) fn voxel_inputs_of(&self, class: usize) -> Vec<poem_exec::feeds::Seat> {
        (self.feeds.inputs.iter())
            .filter(|(input, readers)| input.voxel() && readers.contains(class))
            .map(|(input, _)| *input)
            .collect()
    }

    /// The token patches a fire of `class` feeds at most (the voxel rows its
    /// class carries, in whole patches) and the seat's clips; `None` where it
    /// reads none.
    pub(super) fn seat_patches(&self, class: usize) -> Option<(u32, u32)> {
        let seat = self.voxels.as_ref()?.seat();
        let rows = seat.class_rows.get(class).copied().flatten()?;
        let rows = u32::try_from(rows).unwrap_or(u32::MAX);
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

    /// `patches` token patches as clips ([`lay_clips`]), in blocks every
    /// grid rule `class` runs admits ([`voxel_block`]); a patch a plane
    /// where fewer patches than one block are left and its rules admit one;
    /// in one clip where the clips laid are too short for a conv reflecting
    /// its time to mirror (else `None`: the class arms at a larger bucket,
    /// [`Shell::unmirrored`] saying why where none is larger).
    pub(super) fn clips_of(
        &self,
        class: usize,
        patches: u32,
        clips: u32,
    ) -> Option<(Vec<[u32; 3]>, u32)> {
        self.laid(class, patches, clips, |rules, laid| {
            laid.0.iter().all(|clip| rules.maps(*clip))
        })
    }

    /// Why no clip a fire of `class` lays of `patches` patches is one each
    /// conv reflecting its pads mirrors
    /// ([`crate::voxels::ClipRules::unmirrored`]), where the clips its other
    /// rules admit are laid but are too small for one.
    pub(super) fn unmirrored(&self, class: usize, patches: u32, clips: u32) -> Option<String> {
        let mut why = None;
        self.laid(class, patches, clips, |rules, laid| {
            why = why
                .take()
                .or_else(|| laid.0.iter().find_map(|clip| rules.unmirrored(*clip)));
            false
        });
        why
    }

    /// The clips [`Shell::clips_of`] lays: in `clips` clips, and where a
    /// conv `class` runs reflects its pads and `keep` refuses those (asked
    /// with the class's rules), in one.
    fn laid(
        &self,
        class: usize,
        patches: u32,
        clips: u32,
        mut keep: impl FnMut(&crate::voxels::ClipRules, &(Vec<[u32; 3]>, u32)) -> bool,
    ) -> Option<(Vec<[u32; 3]>, u32)> {
        use poem_ir::{Conv, Operation, PadMode};

        let classes = &self.compiled.classes;
        let runs = |at: usize| crate::voxels::runs_over(&self.trace, classes, at, class);
        let patch = self.token_patch(class);
        let makers = &self.grid_makers;
        let plane = self.seat_patches(class).map_or(0, |(most, _)| {
            u32::try_from(u64::from(most) * u64::from(patch[1]) * u64::from(patch[2]))
                .unwrap_or(u32::MAX)
        });
        let block =
            (self.voxel_blocks).of(class, || voxel_block(&self.trace, makers, &runs, plane));
        let frames = (self.voxel_blocks).frames(class, || {
            let laid: [u32; 3] = std::array::from_fn(|axis| lcm(block[axis], patch[axis]));
            let rules = crate::voxels::ClipRules::of(&self.trace, makers, &runs);
            crate::voxels::Frames {
                longer: rules.longer(laid),
                least: rules.least_frames(),
            }
        });
        let lay = |clips| {
            lay_clips(block, patch, patches, clips, frames).or_else(|| {
                let least = [lcm(block[0], patch[0]), patch[1], patch[2]];
                (crate::voxels::ClipRules::of(&self.trace, makers, &runs).maps_plane(least))
                    .then(|| lay_clips([block[0], 1, 1], patch, patches, clips, frames))
                    .flatten()
            })
        };
        let reflects = (self.trace.nodes.iter().enumerate()).any(|(at, node)| {
            runs(at)
                && matches!(&node.op, Operation::Conv(Conv::Conv3d { pad_mode, .. })
                    if pad_mode.contains(&PadMode::Reflect))
        });
        if !reflects {
            return lay(clips);
        }
        let rules = crate::voxels::ClipRules::of(&self.trace, makers, &runs);
        [clips, 1]
            .into_iter()
            .take(if clips == 1 { 1 } else { 2 })
            .find_map(|clips| lay(clips).filter(|laid| keep(&rules, laid)))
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
                recordless: false,
                pageless: false,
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
        self.golden_arm = arm;
        let armed = self.synthetic_view(owned, |shell, seated, media, voxels| {
            shell.fire_view(seated, media, voxels)
        });
        self.golden_arm = crate::serve::Golden::Off;
        armed
    }

    /// States the composition a synthetic fire of `owned` makes eager by
    /// name, firing nothing: its key is learned where the fire is prepared
    /// (`Shell::state_view`), before anything reaches the device.
    pub(super) fn state_synthetic(&mut self, owned: &[Synthetic]) -> Result<()> {
        self.synthetic_view(owned, |shell, seated, media, voxels| {
            shell.state_view(seated, media, voxels)
        })
    }

    /// `then` over the lanes, media and voxels `owned` seats, as an arming
    /// fire.
    fn synthetic_view<R>(
        &mut self,
        owned: &[Synthetic],
        then: impl FnOnce(
            &mut Self,
            &[Seated<'_>],
            &[Media<'_>],
            &[crate::voxels::Clips<'_>],
        ) -> Result<R>,
    ) -> Result<R> {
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
                    ends: &[],
                    grids: &shot.grids,
                    runs: &[],
                    places: &[],
                })
            })
            .collect();
        let voxels: Vec<crate::voxels::Clips<'_>> = owned
            .iter()
            .enumerate()
            .flat_map(|(at, lane)| {
                lane.voxels.iter().flat_map(move |shot| {
                    (shot.payloads.iter()).map(move |(input, payload)| crate::voxels::Clips {
                        lane: at as u32,
                        clips: &shot.clips,
                        payload,
                        input: *input,
                    })
                })
            })
            .collect();

        self.arming = true;
        let armed = then(self, &seated, &media, &voxels);
        self.arming = false;
        armed
    }
}

/// The block (`[t, h, w]`) every grid rule of `trace` admits: `t` the frames
/// its group bounds divide a clip by, else one
/// ([`crate::voxels::ClipRules::frames`]); its plane, over
/// each rule's chain back to the fire's grid, the product of each spatial
/// axis's stride or factor where a rule divides that axis's rows; the most
/// any chain needs. A tiling's windows count as such a factor at its own
/// grid, so the block lands whole windows wherever the trace carves them.
/// Only the nodes `runs` keeps (by index: those that run over a class's
/// rows) count: a class never takes another reading's strides. A conv
/// reflecting its pads may need both axes grown, to a plane of at most
/// `plane` voxels, the most a clip of the class's seat lays: past it no
/// bucket lays the block, and the load says why ([`Shell::unmirrored`]).
pub(super) fn voxel_block(
    trace: &poem_ir::Trace,
    makers: &crate::voxels::GridMakers,
    runs: &dyn Fn(usize) -> bool,
    plane: u32,
) -> [u32; 3] {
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
    let made_by = |value: poem_ir::ValueId| makers.get(&value).copied();
    let mut block = [1u32, 1, 1];
    for (_, node) in trace.nodes.iter().enumerate().filter(|(at, _)| runs(*at)) {
        let (mut chain, mut at, tiled) = match &node.op {
            Operation::Conv(Conv::Grid { y, .. }) => ([1u32, 1], *y, false),
            Operation::Conv(
                Conv::Windows { grid, tiling, .. } | Conv::Unwindows { grid, tiling, .. },
            ) => (tiling.size.map(|n| n.max(1)), *grid, true),
            _ => continue,
        };
        let mut steps = 0;
        while !matches!(
            trace.values[at.0 as usize].def,
            Def::Input(RuntimeInput::Grid)
        ) {
            let Some((from, rule)) = made_by(at) else {
                break;
            };
            let f = factor(rule);
            chain = [chain[0].saturating_mul(f[0]), chain[1].saturating_mul(f[1])];
            at = from;
            steps += 1;
            if steps > trace.values.len() {
                break;
            }
        }
        // Whole windows: a multiple of the block so far, not the larger.
        let join = if tiled { lcm } else { u32::max };
        block = [1, join(block[1], chain[0]), join(block[2], chain[1])];
    }
    // A convolution padded by its whole kernel makes an extent its stride
    // does not divide (128 bands to 65, 33, 17), so strides and factors do
    // not multiply up to what a later unshuffle divides: the first longer
    // extent of one axis that every rule maps.
    // The rules found once, each probe asks arithmetic alone.
    let rules = crate::voxels::ClipRules::of(trace, makers, runs);
    let t = rules.frames();
    // (and the fewest of them the values read beside each other lie alike of)
    let t = (1..=8u32)
        .map(|n| t.saturating_mul(n))
        .find(|&t| rules.meets([t, block[1], block[2]]))
        .unwrap_or(t);
    let block = [t, block[1], block[2]];
    let maps = |block: &[u32; 3]| rules.maps_plane(*block);
    if maps(&block) {
        return block;
    }
    let [_, h, w] = block;
    (h..=LONGEST_BLOCK)
        .map(|h| [t, h, w])
        .find(maps)
        .or_else(|| (w..=LONGEST_BLOCK).map(|w| [t, h, w]).find(maps))
        .or_else(|| {
            // A conv reflecting its pads bounds both axes from below (a
            // side mirrored only shorter than its axis), which neither
            // axis grown alone meets: the least height, then width, that
            // maps within `plane`.
            let within = |h: u32, w: u32| u64::from(h) * u64::from(w) <= u64::from(plane);
            rules.mirrors().then(|| {
                (h..=LONGEST_BLOCK)
                    .take_while(|&h| within(h, w))
                    .find_map(|h| {
                        (w..=LONGEST_BLOCK)
                            .take_while(|&w| within(h, w))
                            .map(|w| [t, h, w])
                            .find(maps)
                    })
            })?
        })
        .unwrap_or(block)
}

/// `patches` token patches of `patch` as clips, laid along t (along w where
/// a clip holds no more `frames` than a block's) over at most `clips` clips,
/// as few as leave each the fewest `frames` its class makes a row of, the first taking what the even split leaves: each clip a
/// whole number of `block`'s frames, its plane a block of whole patches `block` divides, so a strided or windowed
/// class's planes hold the synthetic fire's out rows. The boxes and their
/// voxels; `None` where not one block is left.
fn lay_clips(
    block: [u32; 3],
    patch: [u32; 3],
    patches: u32,
    clips: u32,
    frames: crate::voxels::Frames,
) -> Option<(Vec<[u32; 3]>, u32)> {
    let [pt, ph, pw] = patch;
    let [bt, bh, bw] = [lcm(block[0], pt), lcm(block[1], ph), lcm(block[2], pw)];
    let units = patches / ((bt / pt) * (bh / ph) * (bw / pw));
    let clips = match frames.longer {
        true => clips.min(units / frames.least.div_ceil(bt).max(1)),
        false => clips.min(units),
    };
    if clips == 0 {
        return None;
    }
    let each = units / clips;
    let boxes = (0..clips)
        .map(|at| {
            let blocks = each + if at == 0 { units % clips } else { 0 };
            if frames.longer {
                [blocks * bt, bh, bw]
            } else {
                [bt, bh, blocks * bw]
            }
        })
        .collect();
    Some((boxes, units * bt * bh * bw))
}

/// The least common multiple of two axis factors.
fn lcm(a: u32, b: u32) -> u32 {
    let gcd = |mut a: u32, mut b: u32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a.max(1)
    };
    a / gcd(a, b) * b
}

/// The longest spatial axis `voxel_block` looks for.
const LONGEST_BLOCK: u32 = 4096;

#[cfg(test)]
mod tests {
    use poem::star::{Knobs, Program, Source};

    /// A class whose clips may be as long or as short as it likes.
    const LONG: crate::voxels::Frames = crate::voxels::Frames {
        longer: true,
        least: 1,
    };

    /// No lane of a walk is laid a clip some rule of its class makes nothing
    /// of, whatever its rows: Haru's encoder takes 3200 samples to a latent,
    /// a lane of 15 rows was laid 15 of them, and the empty convolution
    /// refused the load, as it did Mimi's and Moonshine's.
    #[test]
    fn no_lane_is_laid_a_clip_short_of_a_row() {
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let mut strides = std::collections::BTreeMap::new();
        for file in std::fs::read_dir(&models).unwrap() {
            let entry = file.unwrap().file_name().into_string().unwrap();
            let Ok(program) = Program::open(&Source::dir(&models), &entry) else {
                continue;
            };
            let Ok(trace) = program.trace(&entry, poem::Platform::Cuda, &Knobs::default()) else {
                continue;
            };
            let makers = crate::voxels::grid_makers(&trace);
            let shaped: Vec<usize> = (0..trace.nodes.len())
                .filter(|&at| matches!(trace.nodes[at].op, poem_ir::Operation::Conv(_)))
                .collect();
            let readings = (trace.facts.switches.iter())
                .find(|switch| switch.name == "reading")
                .map_or(vec![None], |s| s.values.iter().map(Some).collect());
            let mut seen = std::collections::HashSet::new();
            for reading in readings {
                let mut request = poem_ir::Request::new(1, false);
                if let Some(value) = reading {
                    request = request.switched("reading", value);
                }
                let word = trace.facts.word(&request);
                let runs = |at: usize| trace.nodes[at].guard.holds(word);
                let own: Vec<usize> = shaped.iter().copied().filter(|&at| runs(at)).collect();
                if own.is_empty() || !seen.insert(own) {
                    continue;
                }
                let rules = crate::voxels::ClipRules::of(&trace, &makers, &runs);
                let block = super::voxel_block(&trace, &makers, &runs, u32::MAX);
                let frames = crate::voxels::Frames {
                    longer: rules.longer(block),
                    least: rules.least_frames(),
                };
                let name = format!("{entry} {}", reading.map_or("", String::as_str));
                for rows in [1, 15, 3757, 40_000] {
                    let laid = super::lay_clips(block, [1, 1, 1], rows, 16, frames);
                    for clip in laid.iter().flat_map(|(clips, _)| clips) {
                        assert!(!rules.empties(*clip), "{name}: {rows} rows lay {clip:?}");
                    }
                }
                strides.insert(name, frames.least);
            }
        }
        for name in ["haru.poem audio.encode", "mimi.poem", "moonshine.poem"] {
            let held = (strides.iter()).any(|(of, &least)| of.starts_with(name) && least > 1);
            assert!(held, "{name}: {strides:?}");
        }
    }

    /// A conv reflecting height 2 and width 1 behind (backend-cuda's
    /// reflect test's `back`): a block mirrors it only 3 high and 2 wide
    /// together, which neither axis grown alone reaches; a seat whose clips
    /// lay no plane of 6 voxels gets none of it (the load then says why).
    #[test]
    fn a_reflecting_conv_grows_both_axes_of_its_block_within_the_seat() {
        use poem::ops::conv::{self, ConvShape};
        use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
        use poem_ir::{InputAxis, PadMode};

        struct Back(Weight);
        impl ForwardHybrid for Back {
            fn states(&self) -> StateRows {
                StateRows::new()
            }
            fn forward(&self, inputs: Input) {
                let g = inputs.grid();
                let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, 2, None);
                let shape = ConvShape::conv3d([1, 3, 3], [1, 1, 1], [0, 0, 0])
                    .pad_back([0, 2, 1])
                    .space_pad(PadMode::Reflect);
                let (y, to) = conv::conv3d(&x, &g, &self.0, None, shape, None);
                poem::output("y", &y, Some(&to));
            }
        }
        let w = Weight::sym("w", [1, 18], Dtype::Bf16).conv_taps_major(2, 9);
        let trace = poem::trace_hybrid("back", &Back(w), Platform::Cuda);
        let makers = crate::voxels::grid_makers(&trace);
        assert_eq!(
            super::voxel_block(&trace, &makers, &|_| true, 256),
            [1, 3, 2]
        );
        assert_eq!(super::voxel_block(&trace, &makers, &|_| true, 5), [1, 1, 1]);
    }

    /// A class reading group bounds at every second frame has its clips laid
    /// in pairs of them: 3360 rows of 80 bands went over 42 clips of a frame
    /// each, and the walk's refusal of one failed the load.
    #[test]
    fn clips_are_whole_in_the_frames_their_group_bounds_divide() {
        let (clips, rows) = super::lay_clips([2, 80, 1], [1, 1, 1], 3360, 42, LONG).unwrap();
        assert_eq!((clips.len(), rows), (21, 3360));
        assert!(clips.iter().all(|clip| *clip == [2, 80, 1]), "{clips:?}");
        assert_eq!(super::lay_clips([2, 80, 1], [1, 1, 1], 80, 42, LONG), None);
    }

    /// Qwen-Image's encoder folds two frames into one beside a convolution
    /// that keeps them: a load's walk laid its clips two frames and more, and
    /// the sum of the two refused the load. Its clips are one frame, laid
    /// wide; Wan's, which take their frames together, are laid long.
    #[test]
    fn a_picture_s_encoder_is_walked_over_clips_of_one_frame() {
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        for (entry, size, reading, longer) in [
            ("qwen_image.poem", "size=2p1", "vae.encode", false),
            ("qwen_image.poem", "size=2p1", "vae.decode", true),
            ("wan2.poem", "size=t2v_1p3b", "vae.decode", true),
        ] {
            let args = poem::Args::parse([size]).unwrap();
            let trace = Program::open_with_args(&Source::dir(&models), entry, &args)
                .unwrap()
                .trace(entry, poem::Platform::Cuda, &Knobs::default())
                .unwrap();
            let word =
                (trace.facts).word(&poem_ir::Request::new(1, false).switched("reading", reading));
            let runs = |at: usize| trace.nodes[at].guard.holds(word);
            let makers = crate::voxels::grid_makers(&trace);
            let block = super::voxel_block(&trace, &makers, &runs, u32::MAX);
            let rules = crate::voxels::ClipRules::of(&trace, &makers, &runs);
            assert_eq!(rules.longer(block), longer, "{entry} {reading}: {block:?}");
            let frames = crate::voxels::Frames {
                longer,
                least: rules.least_frames(),
            };
            let (clips, rows) = super::lay_clips(block, [1, 1, 1], 16800 * 256, 512, frames)
                .expect("the seat lays its blocks");
            assert_eq!((clips.len(), rows), (512, 16800 * 256), "{entry} {reading}");
            assert!(
                clips.iter().all(|clip| rules.maps(*clip)),
                "{entry} {reading}"
            );
        }
    }

    /// The blocks the conformer subsamplers arm over: three strides of 2 and
    /// 16 bands, and Nemotron's, whose padding makes 17 bands of 122 to 129.
    #[test]
    fn a_block_is_one_every_grid_rule_maps() {
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        for (entry, args, block) in [
            ("parakeet.poem", &["size=tdt_0p6b_v3"][..], [1, 128, 8]),
            ("nemotron_asr.poem", &["size=0p6b"][..], [1, 122, 1]),
        ] {
            let args = poem::Args::parse(args.iter().copied()).unwrap();
            let trace = Program::open_with_args(&Source::dir(&models), entry, &args)
                .unwrap()
                .trace(entry, poem::Platform::Cuda, &Knobs::default())
                .unwrap();
            assert_eq!(
                super::voxel_block(
                    &trace,
                    &crate::voxels::grid_makers(&trace),
                    &|_| true,
                    u32::MAX
                ),
                block,
                "{entry}"
            );
            assert!(
                crate::voxels::maps_clip(
                    &trace,
                    &crate::voxels::grid_makers(&trace),
                    &|_| true,
                    block
                ),
                "{entry}"
            );
        }
    }

    /// FLUX.2's denoise class, patched 2x2 beside the VAE encoder's stride
    /// of 8, lays its clips in its own patches, not the encoder's blocks;
    /// a seat short of a block lays none.
    #[test]
    fn a_patched_class_lays_its_own_blocks() {
        use poem_ir::{Conv, Operation};

        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let args = poem::Args::parse(["size=klein_4b"]).unwrap();
        let mut trace = Program::open_with_args(&Source::dir(&models), "flux2.poem", &args)
            .unwrap()
            .trace("flux2.poem", poem::Platform::Cuda, &Knobs::default())
            .unwrap();
        poem_compiler::regime::desugar_with_defaults(&mut trace, &[]).unwrap();
        let classes = poem_ir::check::classes::resolve_classes(&trace).unwrap();
        let patchify = trace
            .nodes
            .iter()
            .position(|node| matches!(node.op, Operation::Conv(Conv::Patchify { .. })))
            .unwrap();
        let whole = super::voxel_block(
            &trace,
            &crate::voxels::grid_makers(&trace),
            &|_| true,
            u32::MAX,
        );
        assert!(whole[1] >= 8 && whole[2] >= 8, "{whole:?}");
        for class in classes.node_mask[patchify].iter() {
            let runs = |at: usize| crate::voxels::runs_over(&trace, &classes, at, class);
            let block =
                super::voxel_block(&trace, &crate::voxels::grid_makers(&trace), &runs, u32::MAX);
            assert_eq!(
                super::lay_clips(block, [1, 2, 2], 16, 4, LONG),
                Some((vec![[4, 2, 2]; 4], 64)),
                "class {class}: {block:?}"
            );
        }
        assert_eq!(super::lay_clips([1, 8, 8], [1, 2, 2], 15, 4, LONG), None);
    }

    /// A load finds each class's block once: a second ask of the class is
    /// the first's answer, another class finds its own, and a trace swapped
    /// in (a reload's, which takes the blocks) finds them anew.
    #[test]
    fn a_class_finds_its_block_once_a_trace() {
        let found = &std::cell::Cell::new(0);
        let find = move |block: [u32; 3]| {
            move || {
                found.set(found.get() + 1);
                block
            }
        };
        let mut blocks = crate::voxels::Blocks::default();
        assert_eq!(blocks.of(3, find([1, 8, 8])), [1, 8, 8]);
        assert_eq!(blocks.of(3, find([1, 2, 2])), [1, 8, 8]);
        assert_eq!(found.get(), 1);
        assert_eq!(blocks.of(5, find([1, 2, 2])), [1, 2, 2]);
        assert_eq!(found.get(), 2);
        let _old = std::mem::take(&mut blocks);
        assert_eq!(blocks.of(3, find([1, 4, 4])), [1, 4, 4]);
        assert_eq!(found.get(), 3);
    }

    /// Wan 2.1's VAE: its rules found once, the search over every extent
    /// its axes may take asks arithmetic alone (not a walk of the trace a
    /// probe), and answers as each probe asked of the trace would.
    #[test]
    fn a_block_search_walks_the_trace_once() {
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let args = poem::Args::parse(["size=t2v_1p3b"]).unwrap();
        let trace = Program::open_with_args(&Source::dir(&models), "wan2.poem", &args)
            .unwrap()
            .trace("wan2.poem", poem::Platform::Cuda, &Knobs::default())
            .unwrap();
        let block = super::voxel_block(
            &trace,
            &crate::voxels::grid_makers(&trace),
            &|_| true,
            u32::MAX,
        );
        assert_eq!(block, [1, 8, 8]);
        let rules =
            crate::voxels::ClipRules::of(&trace, &crate::voxels::grid_makers(&trace), &|_| true);
        for extent in [[1, 8, 8], [1, 16, 8], [2, 64, 64], [1, 120, 2], block] {
            assert_eq!(
                rules.maps(extent),
                crate::voxels::maps_clip(
                    &trace,
                    &crate::voxels::grid_makers(&trace),
                    &|_| true,
                    extent
                ),
                "{extent:?}"
            );
        }
    }
}
