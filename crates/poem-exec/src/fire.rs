use std::fmt;

#[cfg(test)]
pub(crate) mod fixture;

pub mod cells;
pub mod clips;
pub mod compose;
pub mod descriptor;
pub mod fallback;
pub mod operand;
pub mod packing;
pub mod pieces;
pub mod reach;
pub mod rings;
pub mod rows;
pub mod sink;
pub mod walk;
pub mod window;

pub use compose::{
    AxisComposition, ClassWindow, Composition, Lane, LaneRow, MaskSpan, WindowTable, compose,
    compose_axes, compose_axes_at, rung_of,
};
pub use descriptor::{
    ABI_VERSION, CLASS_BYTES, FireDescriptor, HEADER_BYTES, LANE_BYTES, MAGIC, PATCH_LANE_BYTES,
    VOXEL_LANE_BYTES,
};
pub use fallback::{Serve, answers as fallback_answers, fragmentable, max_runs};
pub use packing::{
    GroupMask, GuestRows, LaneFacts, LaneMask, Packed, PackingKey, group_mask, group_of_lane,
    groups_of, guest_rows, masked_bytes, pack, widest_masked,
};
pub use sink::{At, Cursor, EagerSink, EventId, Sink};
pub use walk::{Filter, Phases, Regions, Units, walk, walk_nodes, walk_phases, walk_regions};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    UnknownWord {
        lane: u32,
        word: u64,
    },
    EmptyLane {
        lane: u32,
    },
    TooManyLanes {
        lanes: usize,
        max: u32,
    },
    TooManyRows {
        rows: u64,
        max: u32,
    },
    NoBucket {
        rows: u32,
        top: u32,
    },
    ClassTable {
        descriptor: usize,
        compiled: usize,
    },
    PrepareAfterCapture {
        region: u32,
    },
    NoSuchNode {
        node: u32,
        nodes: usize,
    },
    DescriptorShort {
        bytes: usize,
    },
    DescriptorMagic {
        saw: u32,
    },
    DescriptorLength {
        bytes: usize,
        want: u64,
    },
    DescriptorRows {
        counted: u64,
        header: u32,
    },
    DescriptorPatchRows {
        counted: u64,
        header: u32,
    },
    DescriptorAbi {
        saw: u32,
        speaks: u32,
    },
    TooManyPatches {
        patches: u64,
        max: u32,
    },
    TooManyImages {
        images: u64,
        max: u32,
    },
    NoPatchBucket {
        patches: u32,
        top: u32,
    },
    Towerless {
        lane: u32,
    },
    NoPatchLadder {
        lane: u32,
    },
    DescriptorVoxelRows {
        counted: u64,
        header: u32,
    },
    TooManyVoxels {
        voxels: u64,
        max: u32,
    },
    TooManyClips {
        clips: u64,
        max: u32,
    },
    NoVoxelBucket {
        voxels: u32,
        top: u32,
    },
    Vaeless {
        lane: u32,
    },
    NoVoxelLadder {
        lane: u32,
    },
    ClipGeometry {
        lane: u32,
        clips: u32,
        voxels: u32,
    },
    Fragmented {
        region: u32,
        runs: u32,
        bound: u32,
        promised: bool,
    },
    PatchGeometry {
        lane: u32,
        images: u32,
        patches: u32,
    },
    PatchRoute {
        at: u32,
        route: i32,
        rows: u32,
    },
    ScatteredSelection {
        mask: u32,
        value: u32,
        at: u32,
        expected: u32,
    },
    /// A clip whose extent a grid the lane's nodes read group bounds at
    /// leaves a remainder of ([`crate::feeds::Feeds::check_clips`]).
    IndivisibleClip {
        lane: u32,
        extent: [u32; 3],
        down: [u32; 3],
    },
    /// A lane of a selection whose group bounds are read on voxel rows, its
    /// clips not following its group's before it.
    UnlaidSelection {
        mask: u32,
        value: u32,
        lane: u32,
    },
    MaskRows {
        lane: u32,
        stated: usize,
        rows: u64,
    },
    /// A lane that keeps no state states an attention mask, and no attention
    /// of the model reads one ([`crate::feeds::Feeds::check_group_masks`]).
    MaskUnread {
        lane: u32,
    },
    MaskPatches {
        lane: u32,
        tokens: u32,
        clips: u32,
    },
    /// A fire's group masks pass the `int` byte offset a kernel reads a
    /// group's bits from.
    MaskBytes {
        bytes: u64,
    },
}

impl Fault {
    /// The lane of the fire a fault refuses for its own sake, where one
    /// does: what it states (its word, its media, its mask) is what this
    /// fire cannot seat, and every other lane could be.
    #[must_use]
    pub const fn lane(&self) -> Option<u32> {
        match self {
            Self::UnknownWord { lane, .. }
            | Self::EmptyLane { lane }
            | Self::Towerless { lane }
            | Self::NoPatchLadder { lane }
            | Self::Vaeless { lane }
            | Self::NoVoxelLadder { lane }
            | Self::ClipGeometry { lane, .. }
            | Self::PatchGeometry { lane, .. }
            | Self::MaskRows { lane, .. }
            | Self::MaskUnread { lane }
            | Self::MaskPatches { lane, .. }
            | Self::IndivisibleClip { lane, .. } => Some(*lane),
            _ => None,
        }
    }
}

impl Fault {
    /// Whether the fault is a number its lane's request states that the
    /// model cannot take (a clip or patch box its grid does not divide, a
    /// mask past its rows): the request's own to change, where every other
    /// lane fault is this load's.
    #[must_use]
    pub const fn requests_own(&self) -> bool {
        matches!(
            self,
            Self::ClipGeometry { .. }
                | Self::PatchGeometry { .. }
                | Self::MaskRows { .. }
                | Self::MaskPatches { .. }
                | Self::IndivisibleClip { .. }
        )
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownWord { lane, word } => write!(
                f,
                "lane {lane} carries fact word {word:#b}, which is no class of \
                 this model — the runtime and the artifact disagree about what \
                 is loaded"
            ),
            Self::EmptyLane { lane } => write!(
                f,
                "lane {lane} carries no token rows, and a lane is its rows"
            ),
            Self::TooManyLanes { lanes, max } => write!(
                f,
                "this fire assembles {lanes} lanes and the artifact was baked \
                 for {max}"
            ),
            Self::TooManyRows { rows, max } => write!(
                f,
                "this fire carries {rows} token rows and every column was cut \
                 at {max}"
            ),
            Self::NoBucket { rows, top } => write!(
                f,
                "this fire carries {rows} token rows and the largest bucket is \
                 {top} — there is no graph to launch it in"
            ),
            Self::ClassTable {
                descriptor,
                compiled,
            } => write!(
                f,
                "the descriptor carries {descriptor} classes and the artifact \
                 has {compiled} — a region's mask would index the wrong window"
            ),
            Self::PrepareAfterCapture { region } => write!(
                f,
                "region {region} is host prepare work standing after the graph \
                 body, so it would write a descriptor slot the launch already \
                 read"
            ),
            Self::NoSuchNode { node, nodes } => write!(
                f,
                "the template runs node {node} of a plan that has {nodes} — \
                 this artifact was compiled from another plan"
            ),
            Self::DescriptorShort { bytes } => write!(
                f,
                "these bytes are not a fire descriptor: {bytes} of them, shorter \
                 than a header"
            ),
            Self::DescriptorMagic { saw } => write!(
                f,
                "these bytes are not a fire descriptor: {saw:#010x} where the FIRE \
                 magic should stand"
            ),
            Self::DescriptorLength { bytes, want } => write!(
                f,
                "this fire descriptor carries {bytes} bytes and its own header calls \
                 for {want}, so a record would be read half out of the next one"
            ),
            Self::DescriptorRows { counted, header } => write!(
                f,
                "this fire descriptor's class windows add up to {counted} rows and \
                 its header claims {header}"
            ),
            Self::DescriptorPatchRows { counted, header } => write!(
                f,
                "this fire descriptor's patch windows add up to {counted} patch rows \
                 and its header claims {header}"
            ),
            Self::DescriptorAbi { saw, speaks } => write!(
                f,
                "these bytes carry descriptor ABI {saw} and this build speaks {speaks} — \
                 the layout is checked and never negotiated, so the two halves are from \
                 two builds"
            ),
            Self::TooManyPatches { patches, max } => write!(
                f,
                "this fire carries {patches} patch rows and every tower column was cut \
                 at {max}"
            ),
            Self::TooManyImages { images, max } => write!(
                f,
                "this fire assembles {images} images and the artifact was baked for {max}"
            ),
            Self::MaskBytes { bytes } => write!(
                f,
                "a fire's group masks take {bytes} bytes, past the {} a kernel's `int` \
                 byte offset into them (`mask_indptr`) reaches",
                i32::MAX
            ),
            Self::MaskRows { lane, stated, rows } => write!(
                f,
                "lane {lane} states an attention mask of {stated} rows and its group reads \
                 {rows} of its rows; a mask states one row a row (a voxel lane's are its \
                 voxels)"
            ),
            Self::MaskUnread { lane } => write!(
                f,
                "lane {lane} keeps no state and states an attention mask over its group, and \
                 no attention of this model reads one (one whose text gives `mask = True` \
                 would): state none"
            ),
            Self::MaskPatches {
                lane,
                tokens,
                clips,
            } => write!(
                f,
                "lane {lane} states an attention mask over its voxels and attends as {tokens} \
                 token rows, which are not the patches of its {clips} clip(s) under the \
                 model's token grid; a voxel lane's tokens are its patches in (t, h, w) \
                 row-major order"
            ),
            Self::ScatteredSelection {
                mask,
                value,
                at,
                expected,
            } => write!(
                f,
                "the lanes selected by fact mask {mask:#x} = {value:#x} do not stand in one \
                 run of the fire: a selected lane begins at row {at} where the previous one \
                 ended at {expected}, so their packed rectangle would overlap rows another \
                 class owns"
            ),
            Self::IndivisibleClip { lane, extent, down } => write!(
                f,
                "lane {lane}'s {}x{}x{} clip does not divide into the grid its model reads \
                 group bounds at, each extent divided by {down:?}: ask for a size each of whose \
                 extents those divide",
                extent[0], extent[1], extent[2]
            ),
            Self::UnlaidSelection { mask, value, lane } => write!(
                f,
                "lane {lane}, selected by fact mask {mask:#x} = {value:#x}, is read as voxel rows \
                 in its group's order, and its clips do not follow its group's before it"
            ),
            Self::NoPatchBucket { patches, top } => write!(
                f,
                "this fire carries {patches} patch rows and the largest patch rung is \
                 {top} — there is no tower exec to launch it in"
            ),
            Self::Towerless { lane } => write!(
                f,
                "lane {lane} submitted images and this artifact declares no patch axis — \
                 there is no vision tower in it for them to go through"
            ),
            Self::NoPatchLadder { lane } => write!(
                f,
                "lane {lane} submitted images and this deployment stated no patch ladder"
            ),
            Self::DescriptorVoxelRows { counted, header } => write!(
                f,
                "this fire descriptor's voxel windows add up to {counted} voxel rows \
                 and its header claims {header}"
            ),
            Self::TooManyVoxels { voxels, max } => write!(
                f,
                "this fire's widest voxel value holds {voxels} rows and every VAE column was cut at \
                 {max}"
            ),
            Self::TooManyClips { clips, max } => write!(
                f,
                "this fire assembles {clips} clips and the artifact was baked for {max}"
            ),
            Self::NoVoxelBucket { voxels, top } => write!(
                f,
                "this fire carries {voxels} voxel rows and the largest voxel rung is \
                 {top} — there is no VAE exec to launch it in"
            ),
            Self::Vaeless { lane } => write!(
                f,
                "lane {lane} submitted clips and this artifact declares no voxel axis — \
                 there is no VAE in it for them to go through"
            ),
            Self::NoVoxelLadder { lane } => write!(
                f,
                "lane {lane} submitted clips and this deployment stated no voxel ladder"
            ),
            Self::ClipGeometry {
                lane,
                clips,
                voxels,
            } => write!(
                f,
                "lane {lane} declares {clips} clips and {voxels} voxel rows, and a clip \
                 is at least one voxel — its geometry and its payload disagree"
            ),
            Self::Fragmented {
                region,
                runs,
                bound,
                promised,
            } => write!(
                f,
                "region {region} runs as {runs} launches; the bake {} — a mismatched \
                 artifact and class table",
                if *promised {
                    "promised it one interval".to_string()
                } else {
                    format!("bounds it at {bound}")
                }
            ),
            Self::PatchGeometry {
                lane,
                images,
                patches,
            } => write!(
                f,
                "lane {lane} declares {images} images and {patches} patch rows, and an \
                 image is at least one patch row — its geometry and its payload disagree"
            ),
            Self::PatchRoute { at, route, rows } => write!(
                f,
                "patch route {at} lands tower output at token row {route} of a fire with \
                 {rows} rows, and the scatter would write outside the rectangle"
            ),
        }
    }
}

impl std::error::Error for Fault {}
