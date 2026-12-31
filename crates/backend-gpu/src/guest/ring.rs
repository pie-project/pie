//! The host-visible room a backend's guest passes stage their host-held
//! roots through and read their status and puts back into, laid once at the
//! load (by the load's shelf, before the pool is sized, so the ledger holds
//! it) and handed out a pass at a time. A pass takes a berth of exactly what
//! it stages and reads back when it is recorded, and gives it back when it
//! lands; nothing is reserved while serving. A pass larger than the whole
//! ring is refused by name; one that does not fit beside the passes still
//! in flight waits for one of them to land (each was submitted, so each
//! lands), but a pass recorded beside passes of its own frame, not yet
//! submitted, takes its berth without waiting ([`Ring::try_take`]): where
//! there is no room, its frame goes first.

use std::sync::{Arc, Condvar, Mutex};

use crate::error::{Fault, Result};

/// The alignment of a berth in the ring: the widest word a pass copies.
pub const BERTH_ALIGN: u64 = 16;

/// The ring: `buffer` of `bytes`, and the berths taken in it, by first byte.
#[derive(Debug)]
pub struct Ring<T> {
    buffer: T,
    bytes: u64,
    taken: Mutex<Vec<(u64, u64)>>,
    given: Condvar,
}

/// A span of the ring a pass holds until it drops.
#[derive(Debug)]
pub struct Berth<T> {
    ring: Arc<Ring<T>>,
    at: u64,
    bytes: u64,
}

impl<T> Ring<T> {
    /// A ring over the whole of `buffer`, `bytes` long.
    pub fn new(buffer: T, bytes: u64) -> Arc<Ring<T>> {
        Arc::new(Ring {
            buffer,
            bytes,
            taken: Mutex::new(Vec::new()),
            given: Condvar::new(),
        })
    }

    #[must_use]
    pub fn buffer(&self) -> &T {
        &self.buffer
    }

    /// The ring's bytes: the most one pass takes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The berths held now.
    #[must_use]
    pub fn held(&self) -> usize {
        self.taken.lock().expect("ring lock poisoned").len()
    }

    /// A berth of `bytes` where the ring has room for it now, else `None`:
    /// refused by name past the ring. A pass recorded beside passes of its
    /// own frame, which land only once that frame is submitted, takes its
    /// berth so, never waiting on them.
    pub fn try_take(self: &Arc<Self>, bytes: u64) -> Result<Option<Berth<T>>> {
        let want = self.wanted(bytes)?;
        let mut taken = self.taken.lock().expect("ring lock poisoned");
        Ok(room(&taken, want, self.bytes).map(|(index, at)| {
            taken.insert(index, (at, want));
            Berth {
                ring: Arc::clone(self),
                at,
                bytes: want,
            }
        }))
    }

    fn wanted(&self, bytes: u64) -> Result<u64> {
        let want = berth_bytes(bytes);
        if want > self.bytes {
            return Err(Fault::Ceiling {
                what: "bytes one guest pass stages and reads back (the guest ring the load laid)",
                need: want,
                have: self.bytes,
            });
        }
        Ok(want)
    }

    /// A berth of `bytes`: refused by name past the ring, and, where the
    /// passes in flight leave no room for it, taken once enough of them land.
    pub fn take(self: &Arc<Self>, bytes: u64) -> Result<Berth<T>> {
        let want = self.wanted(bytes)?;
        let mut taken = self.taken.lock().expect("ring lock poisoned");
        loop {
            if let Some((index, at)) = room(&taken, want, self.bytes) {
                taken.insert(index, (at, want));
                return Ok(Berth {
                    ring: Arc::clone(self),
                    at,
                    bytes: want,
                });
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                taken = self.given.wait(taken).expect("ring lock poisoned");
            }
            #[cfg(target_arch = "wasm32")]
            {
                drop(taken);
                crate::yield_turn("room in a guest ring");
                taken = self.taken.lock().expect("ring lock poisoned");
            }
        }
    }

    fn give(&self, at: u64) {
        let mut taken = self.taken.lock().expect("ring lock poisoned");
        if let Some(index) = taken.iter().position(|&(start, _)| start == at) {
            taken.remove(index);
        }
        self.given.notify_all();
    }
}

/// The berth a pass of `bytes` takes of the ring: whole aligned words.
#[must_use]
pub fn berth_bytes(bytes: u64) -> u64 {
    bytes.max(1).next_multiple_of(BERTH_ALIGN)
}

/// The first gap of `want` bytes among `taken` (sorted by first byte) in a
/// ring of `bytes`: where it goes in the list, and its first byte.
fn room(taken: &[(u64, u64)], want: u64, bytes: u64) -> Option<(usize, u64)> {
    let mut start = 0u64;
    for (index, &(at, len)) in taken.iter().enumerate() {
        if at - start >= want {
            return Some((index, start));
        }
        start = at + len;
    }
    (bytes - start >= want).then_some((taken.len(), start))
}

impl<T> Berth<T> {
    /// Its first byte in the ring's buffer.
    #[must_use]
    pub fn at(&self) -> u64 {
        self.at
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub fn buffer(&self) -> &T {
        &self.ring.buffer
    }
}

impl<T> Drop for Berth<T> {
    fn drop(&mut self) {
        self.ring.give(self.at);
    }
}

/// A pass's layout in its berth, laid before the berth is taken: each value
/// it may stage from the host, from the berth's first byte, then its
/// status, then each value it may read back, each from a word and each
/// once, however many of a fire's values the stage's compile folded into
/// it (two equal constants, a put of a value another put names). The berth
/// a pass takes is [`PassLayout::bytes`] of this layout, and every copy the
/// pass records lands at the byte this layout gave its value, so a pass
/// never asks for more of its berth than it took.
#[derive(Debug, Default, Clone)]
pub struct PassLayout {
    /// (value, byte in the berth, bytes) a root the host may stage.
    stage: Vec<(u32, u64, u64)>,
    status_at: u64,
    /// (value, byte in the berth, bytes) a value the host may read back.
    back: Vec<(u32, u64, u64)>,
    end: u64,
    /// Which of `stage` the pass staged, which of `back` it read back, and
    /// whether it copied its status.
    staged: Vec<bool>,
    read: Vec<bool>,
    status: bool,
}

impl PassLayout {
    /// The layout of a pass that may stage the roots `staged` and read back
    /// `read` (each a value and its bytes; a value named twice is laid
    /// once), its status of `status` bytes between them.
    pub fn plan(
        staged: impl IntoIterator<Item = (u32, u64)>,
        status: u64,
        read: impl IntoIterator<Item = (u32, u64)>,
    ) -> PassLayout {
        let mut end = 0u64;
        let mut lay = |bytes: u64| {
            let at = end;
            end = (at + bytes).next_multiple_of(4);
            at
        };
        let mut stage: Vec<(u32, u64, u64)> = Vec::new();
        for (value, bytes) in staged {
            if !stage.iter().any(|&(laid, _, _)| laid == value) {
                stage.push((value, lay(bytes), bytes));
            }
        }
        let status_at = lay(status);
        let mut back: Vec<(u32, u64, u64)> = Vec::new();
        for (value, bytes) in read {
            if !back.iter().any(|&(laid, _, _)| laid == value) {
                back.push((value, lay(bytes), bytes));
            }
        }
        PassLayout {
            staged: vec![false; stage.len()],
            read: vec![false; back.len()],
            stage,
            status_at,
            back,
            end,
            status: false,
        }
    }

    /// The berth the pass takes: every span it laid.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.end
    }

    /// Where root `value` stages to: its byte in the berth and bytes, marked
    /// staged. A value the layout did not lay is the caller's error, by name.
    pub fn stage(&mut self, value: u32) -> Result<(u64, u64)> {
        let index = self
            .stage
            .iter()
            .position(|&(laid, _, _)| laid == value)
            .ok_or_else(|| Fault::Program {
                at: "guest::ring",
                why: format!("value {value} was staged and its pass laid no span for it"),
            })?;
        self.staged[index] = true;
        let (_, at, bytes) = self.stage[index];
        Ok((at, bytes))
    }

    /// Where the status word lands, marked copied.
    pub fn status(&mut self) -> u64 {
        self.status = true;
        self.status_at
    }

    /// Where value `value` reads back to: its byte in the berth and bytes,
    /// marked read. A value the layout did not lay is the caller's error.
    pub fn read_back(&mut self, value: u32) -> Result<(u64, u64)> {
        let index = self
            .back
            .iter()
            .position(|&(laid, _, _)| laid == value)
            .ok_or_else(|| Fault::Program {
                at: "guest::ring",
                why: format!("value {value} was read back and its pass laid no span for it"),
            })?;
        self.read[index] = true;
        let (_, at, bytes) = self.back[index];
        Ok((at, bytes))
    }

    /// (value, byte in the berth, bytes) of each root the pass staged.
    pub fn staged(&self) -> impl Iterator<Item = (u32, u64, u64)> + '_ {
        self.stage
            .iter()
            .zip(&self.staged)
            .filter(|&(_, &staged)| staged)
            .map(|(&span, _)| span)
    }

    /// The status word's byte in the berth, once the pass copied it there.
    #[must_use]
    pub fn status_at(&self) -> Option<u64> {
        self.status.then_some(self.status_at)
    }

    /// Where value `value` was read back to: its byte in the berth and bytes.
    #[must_use]
    pub fn read_at(&self, value: u32) -> Option<(u64, u64)> {
        self.back
            .iter()
            .zip(&self.read)
            .find(|&(&(laid, _, _), &read)| read && laid == value)
            .map(|(&(_, at, bytes), _)| (at, bytes))
    }
}

/// The most host room one guest pass takes for a lane's whole plane laid as
/// f32: a picture's pixels or a clip's voxels, at the most one lane is
/// admitted with (the load's voxel rows, or less where the program states
/// it), twice over, as a pass both stages it and reads it back (an edit's
/// reference), with its status. Capped at [`GUEST_WHOLE_CAP`], but never under
/// what one of `passes` takes, which a program states it asks for
/// ([`stated_passes`]).
#[must_use]
pub fn guest_whole(
    planes: impl IntoIterator<Item = u64>,
    passes: impl IntoIterator<Item = u64>,
) -> u64 {
    let whole = match planes.into_iter().max() {
        // (and its status, a berth's word)
        Some(plane) if plane > 0 => plane
            .saturating_mul(2)
            .saturating_add(BERTH_ALIGN)
            .min(GUEST_WHOLE_CAP),
        _ => 0,
    };
    passes.into_iter().fold(whole, u64::max)
}

/// The host room of each guest pass a program states a size of, by its input:
/// a tile or a run of a clip (`RowCount::Tiled`, a run a pass), or the most
/// rows a lane brings (`most(n)`, a float lane's, read out whole), staged as
/// f32 and the lane's outputs of those rows read back as f32, its status and
/// each one's alignment beside them. A clip past one such pass is asked for in
/// several, so a load that holds these holds what any request it admits asks.
#[must_use]
pub fn stated_passes(trace: &poem_ir::Trace) -> Vec<(String, u64)> {
    use poem_ir::{Def, InputAxis, Operands as _, RowCount, RuntimeInput, Ty};
    let stated: Vec<_> = (trace.values.iter().enumerate())
        .filter_map(|(at, value)| {
            let Def::Input(RuntimeInput::Guest {
                id, axis, width, ..
            }) = value.def
            else {
                return None;
            };
            let input = &trace.inputs[id as usize];
            let rows = match (axis, input.rows?) {
                (InputAxis::Voxel, RowCount::Tiled { tile, .. }) => tile,
                (InputAxis::Voxel, rows) => rows.run()?,
                (InputAxis::Row, RowCount::Most(most)) => most,
                _ => return None,
            };
            let value = poem_ir::ValueId(at as u32);
            Some((value, input, axis, u64::from(rows), u64::from(width)))
        })
        .collect();
    if stated.is_empty() {
        return Vec::new();
    }
    let words: Vec<u64> = (trace.facts.requests().iter())
        .map(|request| trace.facts.word(request))
        .collect();
    // The lanes a value is read on, or made on, by the nodes that do.
    let on = |touches: &dyn Fn(&poem_ir::Operation, &mut Vec<poem_ir::ValueId>), id| -> Vec<u64> {
        let mut touched = Vec::new();
        let guards: Vec<_> = (trace.nodes.iter())
            .filter(|node| {
                touched.clear();
                touches(&node.op, &mut touched);
                touched.contains(&id)
            })
            .map(|node| &node.guard)
            .collect();
        (words.iter().copied())
            .filter(|&word| guards.iter().any(|guard| guard.holds(word)))
            .collect()
    };
    // Each output a row a voxel, or a row a token: its values for each row
    // read, and the lanes that write it.
    let made: Vec<(InputAxis, u64, u64, Vec<u64>)> = (trace.outputs.iter())
        .filter_map(|output| {
            let Ty::Tensor { shape, .. } = &trace.values[output.value.0 as usize].ty else {
                return None;
            };
            let (axis, (n, d)) = match *shape.first()? {
                poem_ir::Dim::Tokens => (InputAxis::Row, (1, 1)),
                rows => (InputAxis::Voxel, rows.voxel_scale()?),
            };
            let width = match shape.get(1) {
                Some(poem_ir::Dim::Const(width)) => *width,
                _ => 1,
            };
            let lanes = on(&|op, out| op.outputs(out), output.value);
            Some((axis, u64::from(n) * width, u64::from(d), lanes))
        })
        .collect();
    (stated.into_iter())
        .map(|(value, input, axis, rows, width)| {
            let read = on(&|op, read| op.inputs(read), value);
            let staged = berth_bytes(rows * width * 4) + BERTH_ALIGN;
            let read_out: u64 = (made.iter())
                .filter(|(of, .., lanes)| {
                    *of == axis && lanes.iter().any(|lane| read.contains(lane))
                })
                .map(|(_, values, per, _)| berth_bytes((rows * values).div_ceil(*per) * 4))
                .sum();
            (input.name.clone(), staged + read_out)
        })
        .collect()
}

/// The most a load lays for a guest pass's whole plane: 256 MiB. A video's
/// frames, laid whole as f32, reach gigabytes of host memory; a plane past
/// it is refused by name at the request (`serve::GuestRoom::whole`), but one a
/// program states a pass of ([`stated_passes`]) is laid as large as that.
pub const GUEST_WHOLE_CAP: u64 = 256 << 20;

/// The ring a load lays for the guest passes of `seats` frames in flight
/// (each arm's readout and pixel seat) and the one a settle holds beside
/// them, a pool chunk each, and `whole` beside them, what one pass takes of
/// a lane's whole plane ([`guest_whole`]): the frames' passes take that
/// much before one waits on the frames ahead. A stage whose pass could take
/// more than the whole ring ([`stage_need`]) binds no session.
#[must_use]
pub fn ring_bytes(chunk_bytes: u64, seats: usize, whole: u64) -> u64 {
    chunk_bytes
        .saturating_mul(seats as u64 + 1)
        .saturating_add(whole)
}

/// What a pass does with a channel's cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cell {
    Taken,
    Put,
}

/// The layout of a pass of stage `at` of `package` over the stage's roots
/// `roots` and the values `wanted` the host may read back (global ids):
/// each root the host may stage (all but an output's, which the device
/// binds), its status of `status` bytes, and each wanted value, each of the
/// bytes `span` states for the stage's value and each once. A value taken
/// from or put to channels whose cells `stays` on the device (a channel, and
/// the value's bytes) is copied there and takes no span. A fire lays its
/// pass by this, and the bind its most ([`stage_need`]), so the two are one
/// computation.
pub fn pass_layout(
    package: &eta_compiler::codegen::launch::LaunchPackage,
    at: usize,
    roots: &[u32],
    wanted: &[u32],
    status: u64,
    span: impl Fn(u32) -> Option<u64>,
    stays: impl Fn(Cell, u32, u64) -> bool,
) -> Result<PassLayout> {
    use eta_compiler::codegen::launch::ValueOrigin;
    let sized = |local: u32| {
        span(local)
            .map(|bytes| (local, bytes))
            .ok_or_else(|| Fault::Program {
                at: "guest::ring",
                why: format!("value {local} is not stage {at}'s"),
            })
    };
    let mut staged = Vec::new();
    for &global in roots {
        let root = package.values.get(global as usize);
        if root.is_some_and(|root| root.source == ValueOrigin::Output) {
            continue;
        }
        if let Some(local) = super::run::local_of(package, at, global)? {
            let (local, bytes) = sized(local)?;
            let taken = root.is_some_and(|root| {
                matches!(
                    root.source,
                    ValueOrigin::ChannelTake | ValueOrigin::ChannelRead
                ) && stays(Cell::Taken, root.channel, bytes)
            });
            if !taken {
                staged.push((local, bytes));
            }
        }
    }
    let mut read = Vec::new();
    for &global in wanted {
        if let Some(local) = super::run::local_of(package, at, global)? {
            let (local, bytes) = sized(local)?;
            let mut puts = (package.stages.get(at).into_iter())
                .flat_map(|stage| &stage.puts)
                .filter(|put| put.value == global)
                .peekable();
            let kept =
                puts.peek().is_some() && puts.all(|put| stays(Cell::Put, put.channel, bytes));
            if !kept {
                read.push((local, bytes));
            }
        }
    }
    Ok(PassLayout::plan(staged, status, read))
}

/// The most a pass of stage `at` of `package` takes of the ring: the
/// [`pass_layout`] over every root of the stage the host may stage (a
/// constant, a channel's take or read) and every value it puts, as a berth
/// of it is taken, but those of channels only the device touches
/// ([`super::defer::device_alone`]). Known at the bind, so a stage whose
/// pass could outgrow the ring binds no session; every fire's pass lays a
/// part of it, or, where a cell the device alone should hold is missing, the
/// room its value takes from the host, refused by name past the ring.
pub fn stage_need(
    package: &eta_compiler::codegen::launch::LaunchPackage,
    at: usize,
    status: u64,
    span: impl Fn(u32) -> Option<u64>,
) -> Result<u64> {
    use eta_compiler::codegen::launch::ValueOrigin;
    let ours = |global: u32| matches!(package.plan_local(global), Some((stage, _)) if stage == at);
    let roots: Vec<u32> = (0..package.values.len())
        .filter_map(|global| u32::try_from(global).ok())
        .filter(|&global| {
            ours(global)
                && matches!(
                    package.values[global as usize].source,
                    ValueOrigin::Const | ValueOrigin::ChannelTake | ValueOrigin::ChannelRead
                )
        })
        .collect();
    let puts: Vec<u32> = package
        .stages
        .get(at)
        .into_iter()
        .flat_map(|stage| &stage.puts)
        .map(|put| put.value)
        .filter(|&global| ours(global))
        .collect();
    let layout = pass_layout(
        package,
        at,
        &roots,
        &puts,
        status,
        span,
        |_, channel, bytes| super::defer::device_alone(package, channel, bytes),
    )?;
    Ok(berth_bytes(layout.bytes()))
}

/// What a stage whose pass could outgrow the whole ring is refused by.
pub const STAGE_PAST: &str =
    "bytes a pass of one guest stage may take of the guest ring the load laid";

/// Why a guest's device half did not build, as its request is told it: a pass
/// past the ring is the request's to shrink, no wait making room for it; what
/// else the device refuses is not.
#[must_use]
pub fn unbuilt(why: &Fault) -> String {
    let code = match why {
        Fault::Ceiling { what, .. } if *what == STAGE_PAST => {
            format!("[{}] ", engine::REQUEST_REFUSED)
        }
        _ => String::new(),
    };
    format!("{code}its device half did not build: {why}")
}

#[cfg(test)]
mod tests {
    use super::{
        Cell, GUEST_WHOLE_CAP, Ring, guest_whole, pass_layout, ring_bytes, stage_need,
        stated_passes,
    };
    use eta_compiler::codegen::launch::{
        LaunchChannel, LaunchPackage, LaunchPut, LaunchStage, LaunchStagePlan, LaunchValue,
        ValueOrigin,
    };
    use eta_ir::container::HostRole;

    /// An edit's 1024 x 1024 reference, staged and read back in one pass
    /// (25,165,840 bytes with its status), finds room in a ring of two
    /// chunks a seat beside it; a video's frames stop at the cap.
    #[test]
    fn a_ring_holds_twice_a_lanes_whole_plane_beside_its_chunks() {
        let chunk = 2_294_784;
        let reference = 1024 * 1024 * 3 * 4;
        let whole = guest_whole([1_016_064, reference], []);
        assert_eq!(whole, 25_165_840);
        assert_eq!(ring_bytes(chunk, 2, whole), 3 * chunk + whole);
        assert_eq!(guest_whole([4 << 30], []), GUEST_WHOLE_CAP);
        assert_eq!(guest_whole([], []), 0);
        // (a pass the program states is held past the cap)
        assert_eq!(guest_whole([4 << 30], [300 << 20]), 300 << 20);
    }

    /// A clip's decode that a program states in tiles, read out whole a tile,
    /// finds its room past the cap: 768 x 512 pixels, 80 frames, of 3,840
    /// latents, as LTX-2.5 states its own.
    #[test]
    fn a_ring_holds_the_pass_a_program_states() {
        struct Decode;
        impl poem::ForwardHybrid for Decode {
            fn states(&self) -> poem::StateRows {
                poem::StateRows::new()
            }

            fn forward(&self, inputs: poem::Input) {
                let axis = poem::InputAxis::Voxel;
                let x = inputs.input("latents", poem::Dtype::F32, axis, 8192 * 3, None);
                let by = [8, 32, 32];
                let (y, grid) = poem::ops::conv::pixel_shuffle_trimming(&x, &inputs.grid(), by, 7);
                poem::output("pixels", &y, Some(&grid));
            }
        }
        let mut trace = poem::trace_hybrid("decode", &Decode, poem_ir::Platform::Vulkan);
        assert_eq!(stated_passes(&trace), [], "no pass is stated");
        trace.inputs[0].rows = Some(poem_ir::RowCount::Tiled {
            most: 10612,
            tile: 3840,
        });
        let pixels = 80 * 768 * 512 * 3 * 4;
        let stated = stated_passes(&trace);
        // (its latents as wide as the pixels each opens into, here)
        assert_eq!(stated, [("latents".to_string(), 2 * pixels + 16)]);
        let run = 73 * 768 * 512 * 3 * 4;
        assert!(run > GUEST_WHOLE_CAP);
        assert!(guest_whole([2 << 30], stated.into_iter().map(|(_, bytes)| bytes)) > run);
    }

    /// Rows a lane brings at most, each read out whole beside the others: 495
    /// MB of 32,768 cells' Gaussians, as FLiTo states its own.
    #[test]
    fn a_ring_holds_the_rows_a_program_reads_out_whole() {
        struct Cells;
        impl poem::ForwardHybrid for Cells {
            fn states(&self) -> poem::StateRows {
                poem::StateRows::new()
            }

            fn forward(&self, inputs: poem::Input) {
                let (axis, most) = (poem::InputAxis::Row, poem_ir::RowCount::Most(32_768));
                let x = inputs.input("cells", poem::Dtype::F32, axis, 3776, Some(most));
                poem::output("gaussians", &poem::ops::elemwise::add(&x, &x), None);
            }
        }
        let trace = poem::trace_hybrid("cells", &Cells, poem_ir::Platform::Vulkan);
        let cells = 32_768 * 3776 * 4;
        assert_eq!(cells, 494_927_872);
        assert_eq!(
            stated_passes(&trace),
            [("cells".to_string(), 2 * cells + 16)]
        );
    }

    /// A pass past the whole ring is refused by name, never waited for.
    #[test]
    fn a_pass_past_the_ring_is_refused_by_name() {
        let ring = Ring::new((), 256);
        let fault = ring.take(257).expect_err("past the ring").to_string();
        assert!(fault.contains("the guest ring the load laid"), "{fault}");
    }

    /// A pass the passes in flight leave no room for takes its berth once
    /// one of them lands.
    #[test]
    fn a_pass_waits_for_one_in_flight_to_land() {
        let ring = Ring::new((), 256);
        let held = ring.take(200).unwrap();
        let waiter = {
            let ring = std::sync::Arc::clone(&ring);
            std::thread::spawn(move || ring.take(100).map(|berth| berth.at()))
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(!waiter.is_finished(), "no room until the first lands");
        drop(held);
        assert_eq!(waiter.join().unwrap().unwrap(), 0);
    }

    /// A stage that takes value 0 of channel 0 and puts value 1 to channel
    /// 1, each channel of one cell.
    fn hands_on(taken: LaunchChannel, put: LaunchChannel) -> LaunchPackage {
        LaunchPackage {
            channels: vec![taken, put],
            values: vec![
                LaunchValue {
                    source: ValueOrigin::ChannelTake,
                    channel: 0,
                    ..Default::default()
                },
                LaunchValue::default(),
            ],
            stages: vec![LaunchStage {
                puts: vec![LaunchPut {
                    channel: 1,
                    value: 1,
                }],
                ..Default::default()
            }],
            plans: vec![LaunchStagePlan {
                value_map: vec![0, 1],
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// 4,096 text rows of 20,480 columns, as f32, in a ring of 81,591,408
    /// bytes: handed on between channels only the device touches they take
    /// none of it, and a stage of them binds. Where the host reads, writes or
    /// seeds the channel they are reserved for as before.
    #[test]
    fn a_value_only_the_device_touches_takes_no_room_of_the_ring() {
        let (rows, ring) = (4_096 * 20_480 * 4, 81_591_408);
        let cell = one_cell();
        let need = |taken: &LaunchChannel, put: &LaunchChannel| {
            let package = hands_on(taken.clone(), put.clone());
            stage_need(&package, 0, 16, |_| Some(rows)).expect("sized")
        };
        assert!(need(&cell, &cell) <= ring);

        let read = LaunchChannel {
            host_role: HostRole::Reader,
            ..cell.clone()
        };
        let written = LaunchChannel {
            host_role: HostRole::Writer,
            ..cell.clone()
        };
        let seeded = LaunchChannel {
            seeded: true,
            ..cell.clone()
        };
        assert!(need(&cell, &read) > rows);
        assert!(need(&written, &cell) > rows);
        assert!(need(&seeded, &cell) > rows);
        assert!(need(&written, &read) > 2 * rows);
    }

    /// A pass that finds no cell on the device to take such a value from
    /// lays the room it comes from the host through, whatever its bind
    /// reserved: served where the ring holds it, refused by name past it.
    #[test]
    fn a_missing_device_cell_takes_its_room_of_the_ring() {
        let package = hands_on(one_cell(), one_cell());
        let pass = |bytes: u64, live: bool| {
            let stays = |cell, _, _| live || cell == Cell::Put;
            pass_layout(&package, 0, &[0], &[1], 16, |_| Some(bytes), stays).expect("laid")
        };
        let ring = Ring::new((), 1 << 20);
        assert!(ring.take(pass(4 << 20, true).bytes()).is_ok());

        let mut small = pass(1 << 16, false);
        assert_eq!(small.stage(0).expect("a span"), (0, 1 << 16));
        assert!(ring.take(small.bytes()).is_ok());

        let refused = ring.take(pass(4 << 20, false).bytes());
        let refused = refused.expect_err("past the ring").to_string();
        assert!(
            refused.contains("the guest ring the load laid"),
            "{refused}"
        );
    }

    fn one_cell() -> LaunchChannel {
        LaunchChannel {
            capacity: 1,
            ..Default::default()
        }
    }

    /// A pass past the ring is its request's own to change; memory the device
    /// refused as a guest was built is not.
    #[test]
    fn a_pass_past_the_ring_is_the_requests_to_shrink() {
        let (need, have) = (2, 1);
        let what = super::STAGE_PAST;
        let past = super::unbuilt(&super::Fault::Ceiling { what, need, have });
        assert!(past.starts_with("[invalid_request] its device half"));
        let what = "device memory";
        let refused = super::unbuilt(&super::Fault::DeviceMemory { what, need, have });
        assert!(refused.starts_with("its device half"));
    }
}
