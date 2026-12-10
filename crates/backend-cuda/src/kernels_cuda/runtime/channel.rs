use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::jit::{ArgValue, Ctx, Fire, Launch, kernel};

const FILE: &str = "runtime/channel.cu";

pub type DevicePtr = u64;

pub const MAX_RING: u32 = 64;

pub const NO_TICKET: u64 = u64::MAX;

const PULL_BLOCK: u32 = 256;

const BUMP_BLOCK: u32 = 1;

const MASK_BLOCK: u32 = 256;

const SETTLE_BLOCK: u32 = 128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Ticket {
    pub slot: u32,
    pub flags: u32,
    pub expected_head: u64,
    pub expected_tail: u64,
    pub words: DevicePtr,
    pub mirror: DevicePtr,
    pub cells: DevicePtr,
    pub cap1: u32,
    pub wire_bytes: u32,
    pub native_bytes: u32,
}

impl Ticket {
    pub const CONSUME: u32 = 1 << 0;

    pub const PUBLISH: u32 = 1 << 1;

    pub const HOST_WRITER: u32 = 1 << 2;

    pub const PACKED_BOOL: u32 = 1 << 3;

    pub const REQUIRE_INPUT: u32 = 1 << 4;

    pub const HOST_READER: u32 = 1 << 5;

    pub const ADVANCE_HEAD: u32 = 1 << 6;

    pub const ADVANCE_TAIL: u32 = 1 << 7;
    pub const SHADOW: u32 = 1 << 8;
}

const _: () = assert!(
    core::mem::size_of::<Ticket>() == 64,
    "channel::Ticket: sizeof disagrees with `runtime/channel.cu`'s Ticket",
);
const _: () = assert!(
    core::mem::align_of::<Ticket>() == 8,
    "channel::Ticket: alignof disagrees with `runtime/channel.cu`'s Ticket",
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PullLane {
    pub full: DevicePtr,
    pub pass_commit: DevicePtr,
    pub ticket_offset: u32,
    pub ticket_count: u32,
    pub initial_commit: u32,
}

const _: () = assert!(
    core::mem::size_of::<PullLane>() == 32,
    "channel::PullLane: sizeof disagrees with `runtime/channel.cu`'s PullLane",
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct BumpLane {
    pub full: DevicePtr,
    pub head: DevicePtr,
    pub tail: DevicePtr,
    pub cap1: DevicePtr,
    pub taken: DevicePtr,
    pub taken_count: u32,
    pub put: DevicePtr,
    pub put_count: u32,
    pub commit: DevicePtr,
}

const _: () = assert!(
    core::mem::size_of::<BumpLane>() == 72,
    "channel::BumpLane: sizeof disagrees with `runtime/channel.cu`'s BumpLane",
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct PublishLane {
    pub commit: DevicePtr,
    pub ticket_offset: u32,
    pub ticket_count: u32,
}

const _: () = assert!(
    core::mem::size_of::<PublishLane>() == 16,
    "channel::PublishLane: sizeof disagrees with `runtime/channel.cu`'s PublishLane",
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SettleLane {
    pub commit: DevicePtr,
    pub ticket_offset: u32,
    pub ticket_count: u32,
    /// Where the host reads the pass's verdict, which the settle copies
    /// from `commit` (in the wave's device tables).
    pub commit_host: DevicePtr,
}

const _: () = assert!(
    core::mem::size_of::<SettleLane>() == 24,
    "channel::SettleLane: sizeof disagrees with `runtime/channel.cu`'s SettleLane",
);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Rings {
    pub full: DevicePtr,
    pub head: DevicePtr,
    pub tail: DevicePtr,
    pub cap1: DevicePtr,
    pub slots: u32,
    _pad: u32,
}

impl Rings {
    #[must_use]
    pub const fn new(
        full: DevicePtr,
        head: DevicePtr,
        tail: DevicePtr,
        cap1: DevicePtr,
        slots: u32,
    ) -> Self {
        Self {
            full,
            head,
            tail,
            cap1,
            slots,
            _pad: 0,
        }
    }

    #[must_use]
    pub const fn full_at(slot: u32, ring: u32) -> u64 {
        slot as u64 * MAX_RING as u64 + ring as u64
    }

    #[must_use]
    pub const fn bump_lane(
        self,
        taken: DevicePtr,
        taken_count: u32,
        put: DevicePtr,
        put_count: u32,
        commit: DevicePtr,
    ) -> BumpLane {
        BumpLane {
            full: self.full,
            head: self.head,
            tail: self.tail,
            cap1: self.cap1,
            taken,
            taken_count,
            put,
            put_count,
            commit,
        }
    }
}

const _: () = assert!(
    core::mem::size_of::<Rings>() == 40,
    "channel::Rings: a registry is four addresses, a slot count and its padding",
);

/// One run `gather_words` copies: `words` u32 words from `src` to
/// `dst_word` words past the destination.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WordRun {
    pub src: DevicePtr,
    pub dst_word: u32,
    pub words: u32,
}

const _: () = assert!(size_of::<WordRun>() == 16);

const GATHER_BLOCK: u32 = 32;

/// Copies each of `run_count` runs at `runs` into `dst`, a block a run: one
/// launch where a copy a run would be a driver call and a copy node apiece.
pub fn gather_words(
    ctx: &Ctx,
    runs: DevicePtr,
    dst: DevicePtr,
    run_count: u32,
) -> Result<(), Error> {
    const OP: &str = "channel.gather_words";
    if run_count == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::gather_words"))
            .apply(Launch::grid([run_count, 1, 1], [GATHER_BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(runs),
            ArgValue::Ptr(dst),
            ArgValue::U32(run_count),
        ],
    )
}

/// The kernels a guest's wave fires: every load fires them once a program
/// binds.
const WAVE: [&str; 4] = ["pull_validate", "commit_bump", "scatter_publish", "settle"];

/// The kernels a fire's staging fires: a tap's words, a lane's
/// device-carried mask bits, a table of them, and a beam group's step and
/// copies.
const STAGING: [&str; 6] = [
    "gather_words",
    "gather_bits",
    "gather_bit_runs",
    "beam_step",
    "copy_pages",
    "copy_rs_rows",
];

/// The kernel a windowed fire moves its ring's rows with (its pages' fills,
/// its snapshots and its fold).
const RING: [&str; 1] = ["copy_runs"];

/// The kernels an extended recurrent fire lays its window layout and copies
/// rows with (`rs_ext_csr`, `rs_ext_gather`, `rs_ext_land`): preloaded ahead
/// of arming so cold captures record them without an arming warm walk copying
/// synthetic rows.
const RS_EXT: [&str; 3] = ["rs_ext_csr", "rs_ext_gather", "rs_ext_land"];

fn load_all(names: &[&str]) -> Result<(), Error> {
    for name in names {
        kernel(FILE, &format!("::pie::runtime::channel::{name}")).load()?;
    }
    Ok(())
}

/// Loads [`WAVE`] on the current device now: the host fires them, so no
/// walk resolves them, and nothing builds after ready.
pub fn load_wave_kernels() -> Result<(), Error> {
    load_all(&WAVE)
}

/// Loads [`STAGING`], as [`load_wave_kernels`] does its own.
pub fn load_gather_kernels() -> Result<(), Error> {
    load_all(&STAGING)
}

/// Loads [`RING`], as [`load_wave_kernels`] does its own: for a load of
/// windowed layers.
pub fn load_ring_kernels() -> Result<(), Error> {
    load_all(&RING)
}

/// Loads [`RS_EXT`], as [`load_wave_kernels`] does its own: for a load whose
/// recurrent layers buffer rows.
pub fn load_rs_ext_kernels() -> Result<(), Error> {
    load_all(&RS_EXT)
}

pub fn pull_validate(
    ctx: &Ctx,
    tickets: DevicePtr,
    lanes: DevicePtr,
    lane_count: u32,
) -> Result<(), Error> {
    const OP: &str = "channel.pull_validate";
    if lane_count == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::pull_validate"))
            .apply(Launch::grid([lane_count, 1, 1], [PULL_BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(tickets),
            ArgValue::Ptr(lanes),
            ArgValue::U32(lane_count),
        ],
    )
}

pub fn commit_bump(ctx: &Ctx, lanes: DevicePtr, lane_count: u32) -> Result<(), Error> {
    const OP: &str = "channel.commit_bump";
    if lane_count == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::commit_bump"))
            .apply(Launch::grid([lane_count, 1, 1], [BUMP_BLOCK, 1, 1])),
        &[ArgValue::Ptr(lanes), ArgValue::U32(lane_count)],
    )
}

pub fn scatter_publish(
    ctx: &Ctx,
    tickets: DevicePtr,
    lanes: DevicePtr,
    lane_count: u32,
) -> Result<(), Error> {
    const OP: &str = "channel.scatter_publish";
    if lane_count == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::scatter_publish"))
            .apply(Launch::grid([lane_count, 1, 1], [PULL_BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(tickets),
            ArgValue::Ptr(lanes),
            ArgValue::U32(lane_count),
        ],
    )
}

pub fn settle(
    ctx: &Ctx,
    tickets: DevicePtr,
    lanes: DevicePtr,
    lane_count: u32,
) -> Result<(), Error> {
    const OP: &str = "channel.settle";
    if lane_count == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::settle"))
            .apply(Launch::grid([lane_count, 1, 1], [SETTLE_BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(tickets),
            ArgValue::Ptr(lanes),
            ArgValue::U32(lane_count),
        ],
    )
}

pub fn mask_from_commit(
    ctx: &Ctx,
    commits: DevicePtr,
    indptr: DevicePtr,
    mask: DevicePtr,
    lane_count: u32,
) -> Result<(), Error> {
    const OP: &str = "channel.mask_from_commit";
    if lane_count == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::mask_from_commit"))
            .apply(Launch::grid([lane_count, 1, 1], [MASK_BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(commits),
            ArgValue::Ptr(indptr),
            ArgValue::Ptr(mask),
            ArgValue::U32(lane_count),
        ],
    )
}

const BITS_BLOCK: u32 = 128;

/// Packs the `bits` bool bytes at `src` into little-endian bits at `dst`
/// (`dst`'s bits past `bits` in its last byte are cleared).
pub fn gather_bits(ctx: &Ctx, src: DevicePtr, dst: DevicePtr, bits: u32) -> Result<(), Error> {
    const OP: &str = "channel.gather_bits";
    if bits == 0 {
        return Ok(());
    }
    let blocks = bits.div_ceil(8).div_ceil(BITS_BLOCK);
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::gather_bits"))
            .apply(Launch::grid([blocks, 1, 1], [BITS_BLOCK, 1, 1])),
        &[ArgValue::Ptr(src), ArgValue::Ptr(dst), ArgValue::U32(bits)],
    )
}

/// One run of [`gather_bit_runs`]: `bits` bool bytes at `src` packed into
/// bits `dst_byte` bytes past the destination.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitRun {
    pub src: DevicePtr,
    /// Where the run lands in the fire's masks: 64-bit, as their offsets.
    pub dst_byte: u64,
    pub bits: u32,
    pub _pad: u32,
}

const _: () = assert!(size_of::<BitRun>() == 24);

/// Packs each of `run_count` [`BitRun`]s at `runs` into `dst`, a block a run.
pub fn gather_bit_runs(
    ctx: &Ctx,
    runs: DevicePtr,
    dst: DevicePtr,
    run_count: u32,
) -> Result<(), Error> {
    const OP: &str = "channel.gather_bit_runs";
    if run_count == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::gather_bit_runs"))
            .apply(Launch::grid([run_count, 1, 1], [BITS_BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(runs),
            ArgValue::Ptr(dst),
            ArgValue::U32(run_count),
        ],
    )
}

/// A lane of the staged rs tables (`channel.cu`'s `RsLane`): where its rows
/// land in its rs buffer pages and which buffered rows it replays first.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RsLane {
    /// The buffer token its first row lands at; [`RsLane::NONE`]: none.
    pub at: u32,
    /// The buffered rows it replays ahead of its own.
    pub replay: u32,
    /// Where its replayed rows' spans start in the replay table.
    pub replay_off: u32,
    /// Where its pages' slot addresses start in the page table, or with
    /// [`RsLane::ROWS`] its entry of the fire's beam rows.
    pub page_off: u32,
    /// Where its extended rows start in the fire's extended run: past
    /// every earlier lane's replayed and own rows.
    pub ext: u32,
}

const _: () = assert!(size_of::<RsLane>() == 20);

impl RsLane {
    pub const NONE: u32 = u32::MAX;
    /// A [`RsLane::page_off`] with this bit names the lane's entry of the
    /// fire's lane rows ([`RsTables::lane_rows`], [`RsRows`]) in its low bits:
    /// its rows resolve on the device, and it stages no pages.
    pub const ROWS: u32 = 0x8000_0000;

    /// A lane that lands no rows and replays none.
    pub const INERT: RsLane = RsLane {
        at: RsLane::NONE,
        replay: 0,
        replay_off: 0,
        page_off: 0,
        ext: 0,
    };
}

/// The staged rs tables a fire's buffered rows are addressed through: a
/// [`RsLane`] a lane, the slot address of each lane's pages, and each
/// replayed row's buffer token.
#[derive(Clone, Copy, Debug)]
pub struct RsTables {
    pub lanes: DevicePtr,
    pub pages: DevicePtr,
    /// The fire's beams' rows ([`RsRows`]), a fire lane each: a lane whose
    /// [`RsLane::page_off`] carries [`RsLane::ROWS`] reads its rows there.
    pub lane_rows: DevicePtr,
    pub replay_spans: DevicePtr,
    /// The rows a page holds.
    pub page_tokens: u32,
}

/// Where a buffered plane's rows lie in a page's slot: `off` bytes in, a
/// token's row every `stride` bytes.
#[derive(Clone, Copy, Debug)]
pub struct RsPlane {
    pub off: u64,
    pub stride: u64,
}

const RS_BLOCK: u32 = 128;

/// One run of a windowed fire's ring fold: `bytes` from `src` to `dst`
/// (`copy_runs`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CopyRun {
    pub dst: u64,
    pub src: u64,
    pub bytes: u64,
}

/// Copies each of the `count` runs at `runs` (a block a run): a windowed
/// fire's rows folded onto their ring pages.
pub fn copy_runs(ctx: &Ctx, runs: DevicePtr, count: u32) -> Result<(), Error> {
    const OP: &str = "channel.copy_runs";
    if count == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::copy_runs"))
            .apply(Launch::grid([count, 1, 1], [RS_BLOCK, 1, 1])),
        &[ArgValue::Ptr(runs), ArgValue::U32(count)],
    )
}

/// Lands each lane's rows of `src` at its buffer tokens (a block a lane, up
/// to `lanes_stated`; the armed window's live words say how many are live).
pub fn rs_scatter(
    ctx: &Ctx,
    src: DevicePtr,
    row_bytes: u32,
    qo_indptr: DevicePtr,
    lanes_stated: u32,
    tables: RsTables,
    plane: RsPlane,
) -> Result<(), Error> {
    const OP: &str = "channel.rs_scatter";
    if lanes_stated == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::rs_scatter"))
            .apply(Launch::grid([lanes_stated, 1, 1], [RS_BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(src),
            ArgValue::U32(row_bytes),
            ArgValue::Ptr(qo_indptr),
            ctx.stage(),
            ArgValue::U32(lanes_stated),
            ArgValue::Ptr(tables.lanes),
            ArgValue::Ptr(tables.pages),
            ArgValue::Ptr(tables.lane_rows),
            ArgValue::U32(tables.page_tokens),
            ArgValue::Usize(plane.off),
            ArgValue::Usize(plane.stride),
        ],
    )
}

/// The window's extended layout into `csr` (`lanes_cap + 1` words) and the
/// live words the recurrent kernels read the extended rows by (`ext_win`):
/// from the window's place in the fire's extended run, its first lane's
/// [`RsLane::ext`].
pub fn rs_ext_csr(
    ctx: &Ctx,
    qo_indptr: DevicePtr,
    lanes_stated: u32,
    lanes_cap: u32,
    lanes: DevicePtr,
    csr: DevicePtr,
    ext_win: DevicePtr,
) -> Result<(), Error> {
    const OP: &str = "channel.rs_ext_csr";
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::rs_ext_csr"))
            .apply(Launch::grid([1, 1, 1], [1, 1, 1])),
        &[
            ArgValue::Ptr(qo_indptr),
            ctx.stage(),
            ArgValue::U32(lanes_stated),
            ArgValue::U32(lanes_cap),
            ArgValue::Ptr(lanes),
            ArgValue::Ptr(csr),
            ArgValue::Ptr(ext_win),
        ],
    )
}

/// Each lane's extended rows into `ext`: its replayed buffer rows (of
/// `plane`, when the value is one) then its own rows of `own`, which land in
/// its buffer too. With `layout` (`csr`, `ext_win`), it lays the window's
/// extended layout as `rs_ext_csr` does, for the op's later launches.
#[allow(clippy::too_many_arguments)]
pub fn rs_ext_gather(
    ctx: &Ctx,
    own: DevicePtr,
    ext: DevicePtr,
    row_bytes: u32,
    qo_indptr: DevicePtr,
    layout: Option<(DevicePtr, DevicePtr)>,
    lanes_stated: u32,
    tables: RsTables,
    plane: Option<RsPlane>,
) -> Result<(), Error> {
    const OP: &str = "channel.rs_ext_gather";
    if lanes_stated == 0 {
        return Ok(());
    }
    let (pages, at) = match plane {
        Some(plane) => (tables.pages, plane),
        None => (0, RsPlane { off: 0, stride: 0 }),
    };
    let (csr, ext_win) = layout.unwrap_or((0, 0));
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::rs_ext_gather"))
            .apply(Launch::grid([lanes_stated, 1, 1], [RS_BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(own),
            ArgValue::Ptr(ext),
            ArgValue::U32(row_bytes),
            ArgValue::Ptr(qo_indptr),
            ArgValue::Ptr(csr),
            ArgValue::Ptr(ext_win),
            ctx.stage(),
            ArgValue::U32(lanes_stated),
            ArgValue::Ptr(tables.lanes),
            ArgValue::Ptr(pages),
            ArgValue::Ptr(tables.lane_rows),
            ArgValue::Ptr(tables.replay_spans),
            ArgValue::U32(tables.page_tokens.max(1)),
            ArgValue::Usize(at.off),
            ArgValue::Usize(at.stride),
        ],
    )
}

/// Each lane's own rows of the extended `ext` back onto `target`.
#[allow(clippy::too_many_arguments)]
pub fn rs_ext_land(
    ctx: &Ctx,
    ext: DevicePtr,
    target: DevicePtr,
    row_bytes: u32,
    qo_indptr: DevicePtr,
    csr: DevicePtr,
    lanes_stated: u32,
    lanes: DevicePtr,
) -> Result<(), Error> {
    const OP: &str = "channel.rs_ext_land";
    if lanes_stated == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::rs_ext_land"))
            .apply(Launch::grid([lanes_stated, 1, 1], [RS_BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(ext),
            ArgValue::Ptr(target),
            ArgValue::U32(row_bytes),
            ArgValue::Ptr(qo_indptr),
            ArgValue::Ptr(csr),
            ctx.stage(),
            ArgValue::U32(lanes_stated),
            ArgValue::Ptr(lanes),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_every_case() {
        a_slots_full_bytes_are_max_ring_apart_whatever_its_capacity();
        the_ticket_flags_keep_devs_numbering();
        a_bump_lane_carries_the_registrys_own_four_arrays();
    }

    fn a_slots_full_bytes_are_max_ring_apart_whatever_its_capacity() {
        assert_eq!(Rings::full_at(0, 0), 0);
        assert_eq!(Rings::full_at(0, 63), 63);
        assert_eq!(Rings::full_at(1, 0), u64::from(MAX_RING));
        assert_eq!(Rings::full_at(7, 3), 7 * 64 + 3);
    }

    fn the_ticket_flags_keep_devs_numbering() {
        assert_eq!(Ticket::CONSUME, 1);
        assert_eq!(Ticket::PUBLISH, 2);
        assert_eq!(Ticket::HOST_WRITER, 4);
        assert_eq!(Ticket::PACKED_BOOL, 8);
        assert_eq!(Ticket::REQUIRE_INPUT, 16);
        assert_eq!(Ticket::HOST_READER, 32);
    }

    fn a_bump_lane_carries_the_registrys_own_four_arrays() {
        let rings = Rings::new(0x1000, 0x2000, 0x3000, 0x4000, 8);
        let lane = rings.bump_lane(0x5000, 2, 0x6000, 1, 0x7000);
        assert_eq!(
            (lane.full, lane.head, lane.tail, lane.cap1),
            (rings.full, rings.head, rings.tail, rings.cap1),
        );
        assert_eq!((lane.taken_count, lane.put_count), (2, 1));
    }
}

/// A lane's page copy in one page list (`channel.cu`'s `PageCopyRun`):
/// its `[src, dst, tokens]` at `copy`, the reserve pages' base addresses at
/// `base`, its planes `planes` entries of the plane table from `plane_at`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageCopyRun {
    pub copy: DevicePtr,
    pub base: DevicePtr,
    pub fault: DevicePtr,
    pub reserve: u32,
    pub page: u32,
    pub floor_rel: u32,
    pub plane_at: u32,
    pub planes: u32,
    pub _pad: u32,
}

const _: () = assert!(size_of::<PageCopyRun>() == 48);

/// Where a kv plane lies in a page, and the bytes one token holds in it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagePlane {
    pub offset: u64,
    pub cell: u64,
}

const _: () = assert!(size_of::<PagePlane>() == 16);

/// The fault a lane's page list states in its fault word: an entry past its
/// set's reserve, a list shorter than the pages it reads, a row written below
/// the set's frozen slots, a copy out of its bounds (`channel.cu`).
pub const PAGES_PAST_RESERVE: u32 = 1;
pub const PAGES_SHORT: u32 = 2;
pub const PAGES_BELOW_FLOOR: u32 = 3;
pub const PAGES_COPY_BOUNDS: u32 = 4;

const PAGES_BLOCK: u32 = 128;

/// Copies each of `run_count` [`PageCopyRun`]s at `runs` over its planes of
/// `planes`, a block a (run, plane); `max_planes` is the most a run spans.
pub fn copy_pages(
    ctx: &Ctx,
    runs: DevicePtr,
    planes: DevicePtr,
    run_count: u32,
    max_planes: u32,
) -> Result<(), Error> {
    const OP: &str = "channel.copy_pages";
    if run_count == 0 || max_planes == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::copy_pages")).apply(Launch::grid(
            [run_count, max_planes, 1],
            [PAGES_BLOCK, 1, 1],
        )),
        &[
            ArgValue::Ptr(runs),
            ArgValue::Ptr(planes),
            ArgValue::U32(run_count),
        ],
    )
}

/// A lane's staged page table [`beam_step`] resolves over its group's list
/// (`channel.cu`'s `BeamListRun`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BeamListRun {
    pub indices: DevicePtr,
    pub write_page: DevicePtr,
    pub write_offset: DevicePtr,
    pub lane: u32,
    pub entries: u32,
    pub rows: u32,
    pub _pad: u32,
}

const _: () = assert!(size_of::<BeamListRun>() == 40);

/// Where a lane's buffered rows lie (`runtime/rs_rows.cuh`'s `RsRows`), resolved row
/// by row on the device, so a fire stages no entry a row whatever its lanes
/// carry: buffer token `tok` (slot `base + tok`) is the row of slot `σ` on
/// entry `(σ - base) / tokens` of `bases` (`bases_len` of them), row
/// `(σ - base) mod tokens`. A lane alone on its set reads its own pages
/// (`list` 0, `σ` the slot). A beam on a hybrid
/// reads its set's through its row of its group's list, which [`beam_step`]
/// points `list` at (`cap` columns): `σ = (f0 + list[slot / page - f0]) page
/// + slot mod page`, a slot below `f0 page` the set's own.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RsRows {
    pub list: DevicePtr,
    pub bases: DevicePtr,
    pub cap: u32,
    pub f0: u32,
    pub page: u32,
    pub base: u32,
    pub tokens: u32,
    pub bases_len: u32,
}

const _: () = assert!(size_of::<RsRows>() == 40);

/// A beam's rs copy (a fork's rows on a hybrid, `channel.hip`'s
/// `RsCopyRun`): the `[src, dst, tokens]` its group's step left at `copy`,
/// moved row by row of each plane through the set's rs entries (`bases`,
/// as [`RsRows`]'s); slots below the buffer have no row.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RsCopyRun {
    pub copy: DevicePtr,
    pub bases: DevicePtr,
    pub fault: DevicePtr,
    pub reserve: u32,
    pub page: u32,
    pub tokens: u32,
    pub base: u32,
    pub f0: u32,
    pub floor_rel: u32,
    pub plane_at: u32,
    pub planes: u32,
    pub bases_len: u32,
    pub _pad: u32,
}

const _: () = assert!(size_of::<RsCopyRun>() == 64);

/// Copies each of `run_count` [`RsCopyRun`]s at `runs` over its planes of
/// `planes`, a block a (run, plane); `max_planes` is the most a run spans.
pub fn copy_rs_rows(
    ctx: &Ctx,
    runs: DevicePtr,
    planes: DevicePtr,
    run_count: u32,
    max_planes: u32,
) -> Result<(), Error> {
    const OP: &str = "channel.copy_rs_rows";
    if run_count == 0 || max_planes == 0 {
        return Ok(());
    }
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::copy_rs_rows")).apply(Launch::grid(
            [run_count, max_planes, 1],
            [PAGES_BLOCK, 1, 1],
        )),
        &[
            ArgValue::Ptr(runs),
            ArgValue::Ptr(planes),
            ArgValue::U32(run_count),
        ],
    )
}

/// One beam group's step (`channel.cu`'s `BeamStepRun`): its resident state, the parents its
/// last epilogue wrote, its pool's device ids, its lanes' list runs and
/// fault words, and its numbers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BeamStepRun {
    pub state: DevicePtr,
    pub parents: DevicePtr,
    pub trans: DevicePtr,
    pub lists: DevicePtr,
    pub faults: DevicePtr,
    pub lanes: u32,
    /// The list width and pool pages the state is laid for.
    pub cap: u32,
    /// The pool's pages now (`reserved` pages past `f0`).
    pub reserve: u32,
    pub page: u32,
    pub folded: u32,
    /// The slot every beam writes this fire.
    pub slot: u32,
    pub list_count: u32,
    /// The ring of pending pages: a page freed at fire t is handed out from
    /// fire t + frames + 1.
    pub frames: u32,
    /// The pool pages the fire stages, from the first: every page the step
    /// names lies below them (the lowest-free rule), and one that does not
    /// faults its lane.
    pub backed: u32,
    /// Its beams' rs rows on a hybrid ([`RsRows`], a beam each), which the
    /// step points at their lists as it leaves them; 0 off a hybrid.
    pub rows: DevicePtr,
}

const _: () = assert!(size_of::<BeamStepRun>() == 88);

/// A lane's parent past its group (`beam_step`).
pub const PAGES_PARENT: u32 = 5;
/// A fire found fewer free pages than it hands out (exact sizing makes it
/// unreachable: a bug where it happens).
pub const PAGES_EXHAUSTED: u32 = 6;
/// A group wider than its step was laid for (`beam_step`'s `width`).
pub const PAGES_TOO_WIDE: u32 = 7;

/// The u32 words of a group's state header (primed, fires run, the pool's
/// pages at the last fire, the common slot), before its lists
/// (`PIE_BEAM_HEADER`).
pub const BEAM_HEADER: u32 = 4;

/// The u32 words a group of `lanes` beams keeps for lists of `cap` columns
/// over `cap` pool pages and `frames` pending rings
/// (`channel.cu`'s state layout).
#[must_use]
pub const fn beam_state_words(lanes: u32, cap: u32, frames: u32) -> u64 {
    BEAM_HEADER as u64
        + 2 * lanes as u64 * cap as u64
        + cap as u64
        + frames as u64 * cap as u64
        + 3 * lanes as u64
        + lanes as u64 * lanes as u64
}

/// The state words where a group's copies for this fire lie.
#[must_use]
pub const fn beam_copies_word(lanes: u32, cap: u32, frames: u32) -> u64 {
    BEAM_HEADER as u64 + 2 * lanes as u64 * cap as u64 + cap as u64 + frames as u64 * cap as u64
}

const BEAM_BLOCK: u32 = 256;

/// The dynamic shared memory `beam_step` takes for groups of up to `width`
/// beams: five per-lane tables and the lanes' pairwise common slots.
#[must_use]
pub const fn beam_step_shared_bytes(width: u32) -> u32 {
    (5 * width + width * width) * 4
}

/// The shared memory `beam_step` holds beside them: its 256-word count
/// table and three words.
const BEAM_STATIC_SHARED: u32 = (256 + 3) * 4;

/// The widest beam group the device steps: the most beams whose tables fit
/// a block's opt-in shared memory beside the step's own (48 KiB where the
/// device does not say). A bind wider than it is refused by name.
#[must_use]
pub fn beam_max_lanes(ctx: &Ctx) -> u32 {
    let optin = ctx.smem_per_block_optin();
    let room = optin.unwrap_or(48 << 10).saturating_sub(BEAM_STATIC_SHARED);
    let mut width = 1u32;
    while beam_step_shared_bytes(width + 1) <= room {
        width += 1;
    }
    width
}

/// Runs each of `run_count` [`BeamStepRun`]s at `runs`, a block a group, its
/// tables laid for groups of up to `width` beams (a wider one faults its
/// lanes [`PAGES_TOO_WIDE`]).
pub fn beam_step(ctx: &Ctx, runs: DevicePtr, run_count: u32, width: u32) -> Result<(), Error> {
    const OP: &str = "channel.beam_step";
    if run_count == 0 {
        return Ok(());
    }
    let width = width.max(1);
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, "::pie::runtime::channel::beam_step")).apply(
            Launch::grid([run_count, 1, 1], [BEAM_BLOCK, 1, 1]).smem(beam_step_shared_bytes(width)),
        ),
        &[
            ArgValue::Ptr(runs),
            ArgValue::U32(run_count),
            ArgValue::U32(width),
        ],
    )
}

#[cfg(test)]
mod kernel_names {
    /// Every kernel a host wrapper here fires lies under the kernel file's
    /// namespace and is defined there: a name the file does not hold builds
    /// only where it is first fired (NVRTC / comgr at run time), so no check
    /// catches it ("copy_rs_rows" was fired outside the CUDA file's
    /// namespace and NVRTC refused it on the first hybrid beam).
    #[test]
    fn every_fired_kernel_is_defined_in_its_namespace() {
        let wrappers = include_str!("channel.rs");
        let kernels = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../kernels/cuda/runtime/channel.cu"
        ));
        let namespace = "::pie::runtime::channel::";
        assert!(
            kernels.contains("namespace pie::runtime::channel {"),
            "the kernel file states namespace pie::runtime::channel"
        );
        let fired: Vec<&str> = wrappers
            .split("kernel(FILE, \"")
            .skip(1)
            .filter_map(|rest| rest.split('"').next())
            .collect();
        assert!(!fired.is_empty(), "the wrappers fire kernels");
        for name in fired {
            let short = name.strip_prefix(namespace).unwrap_or_else(|| {
                panic!("{name} is fired outside the kernel file's namespace {namespace}")
            });
            let entry = short.split('<').next().unwrap_or(short);
            assert!(
                kernels.contains(&format!("void {entry}(")),
                "{name} is fired and the kernel file defines no {entry}"
            );
        }
    }
}

#[cfg(test)]
mod preloads {
    /// Each kernel a wrapper here fires is either on a list a load resolves
    /// before ready (the host fires it, around a body) or dispatched inside
    /// a body, which the load's walk resolves. One on neither list is built
    /// by the first serving fire that reaches it.
    #[test]
    fn every_fired_kernel_is_preloaded_or_walked() {
        const WALKED: [&str; 2] = ["mask_from_commit", "rs_scatter"];
        let held: Vec<&str> = [
            &super::WAVE[..],
            &super::STAGING,
            &super::RING,
            &super::RS_EXT,
            &WALKED,
        ]
        .concat();
        let mut fired: Vec<&str> = include_str!("channel.rs")
            .split("kernel(FILE, \"::pie::runtime::channel::")
            .skip(1)
            .filter_map(|rest| rest.split(['"', '<']).next())
            .collect();
        fired.sort_unstable();
        fired.dedup();
        let mut listed = held.clone();
        listed.sort_unstable();
        assert_eq!(fired, listed);
    }
}
