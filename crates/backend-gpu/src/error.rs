use std::fmt;

use poem_exec::KernelError;

#[derive(Debug)]
pub enum Fault {
    /// The disk tier's slot file is full ([`engine::Error::TierFull`]).
    TierFull(String),

    Deviceless,

    Device {
        call: &'static str,

        why: String,
    },

    Blocking {
        call: &'static str,
    },

    Vulkan {
        what: &'static str,

        code: i32,
    },

    Wgpu {
        what: &'static str,

        why: String,
    },

    /// The device was lost (Vulkan's `VK_ERROR_DEVICE_LOST`; on wgpu its
    /// lost callback, or a mapping refused once a submission faulted):
    /// `what` first saw it, and every call after fails by this name. The
    /// device is not recovered.
    DeviceLost {
        what: &'static str,

        why: String,
    },

    NoDevice {
        detail: String,
    },

    Shader {
        file: &'static str,

        entrypoint: &'static str,

        why: String,
    },

    Ceiling {
        what: &'static str,

        need: u64,

        have: u64,
    },

    /// One dispatch asks more workgroups on an axis than the device takes.
    Workgroups {
        kernel: String,

        axis: char,

        count: u32,

        limit: u32,
    },

    /// A kernel binds more storage buffers in its shader stage than the
    /// device binds one.
    StorageBuffers {
        kernel: String,

        /// The buffers the kernel declares for itself.
        own: u32,

        /// The pool segments it binds beside them.
        pool: u32,

        limit: u32,
    },

    /// A kernel's layout declares more storage buffers than the device
    /// binds a shader stage.
    StageBuffers {
        kernel: String,

        /// The storage buffers its layout declares.
        binds: u32,

        limit: u32,
    },

    PatchPayload {
        lane: u32,

        what: &'static str,

        have: u64,

        want: u64,
    },

    Bake(poem_compiler::Error),

    Load(checkpoint::error::Error),

    Fire(poem_exec::Error),

    Param {
        name: String,

        why: &'static str,
    },

    Fragmented {
        region: u32,

        runs: usize,

        promised: Option<u32>,
    },

    Straddled {
        value: u32,

        node: u32,

        planned: String,

        consumed: String,
    },

    Mask {
        lane: u32,

        stated: u64,

        extent: u64,
    },

    Maskless {
        lane: u32,
    },

    MaskRows {
        lane: u32,

        stated: u64,

        rows: u32,
    },

    Positions {
        lane: u32,

        stated: u64,

        rows: u64,
    },

    MaskUnread {
        lane: u32,
        word: u64,
    },

    Adapterless {
        lane: u32,
    },

    AdapterWord {
        lane: u32,

        word: u64,

        runs_correction: bool,
    },

    /// Two live guest holders' state would overlap, or a member alone would
    /// move its group's pair: a bind or a rebind refused before it wrote
    /// there ([`engine::guest_claims`]).
    Claimed(engine::guest_claims::Refusal),

    Program {
        at: &'static str,

        why: String,
    },

    Adapter {
        bank: String,

        why: String,
    },

    Blob {
        path: String,

        why: String,
    },

    AdapterSlots {
        seats: u32,
    },

    Unaffine {
        slot: u32,

        point: String,

        at: String,

        why: String,
    },

    Unstructured {
        slot: u32,

        why: String,
    },

    Unbound {
        what: String,
    },

    Residency(String),

    Backing {
        step: &'static str,

        bytes: u64,

        why: String,
    },

    Mapped {
        step: &'static str,

        what: String,

        why: String,
    },

    Recipe(String),
}

impl Fault {
    /// The lane of its step a fault refuses for its own sake, where one
    /// does: what the lane states (its word, mask, positions, adapter,
    /// payload) is what this load cannot serve, and every other lane of
    /// the step could be ([`engine::Error::Lanes`]).
    #[must_use]
    pub fn lane(&self) -> Option<u32> {
        match self {
            Self::PatchPayload { lane, .. }
            | Self::Mask { lane, .. }
            | Self::Maskless { lane, .. }
            | Self::MaskRows { lane, .. }
            | Self::Positions { lane, .. }
            | Self::MaskUnread { lane, .. }
            | Self::Adapterless { lane, .. }
            | Self::AdapterWord { lane, .. } => Some(*lane),
            Self::Fire(error) => error.lane(),
            _ => None,
        }
    }

    /// Whether the fault is a number its lane's request states: a mask of
    /// rows its pass does not hold, or a fire fault the request's own
    /// ([`poem_exec::Error::requests_own`]). Every other lane fault is this
    /// load's.
    #[must_use]
    pub fn requests_own(&self) -> bool {
        match self {
            Self::MaskRows { .. } => true,
            Self::Fire(error) => error.requests_own(),
            _ => false,
        }
    }

    /// A mask staging's fault, its lane counted in `rows`' order, named by
    /// the step's lane that row is of.
    #[must_use]
    pub fn of_rows(mut self, rows: &[poem_exec::fire::LaneRow]) -> Fault {
        if let Self::Mask { lane, .. } | Self::MaskRows { lane, .. } = &mut self
            && let Some(row) = rows.get(*lane as usize)
        {
            *lane = row.source;
        }
        self
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Deviceless => write!(
                f,
                "this build has no GPU API in it: the backend's feature (`vulkan` or \
                 `wgpu`) is off, so the device half is its refusing twin"
            ),
            Self::Vulkan { what, code } => {
                write!(f, "`{what}` returned VkResult {code}")
            }
            Self::Wgpu { what, why } => write!(f, "`{what}` refused: {why}"),
            Self::DeviceLost { what, why } => write!(
                f,
                "DeviceLost: the device was lost (seen at `{what}`: {why}); every call on it fails \
                 from here, and it is not recovered"
            ),
            Self::NoDevice { detail } => write!(f, "no GPU device to bind: {detail}"),
            Self::Device { call, why } => write!(f, "`{call}` refused: {why}"),
            Self::TierFull(why) => write!(f, "the disk tier's slot file is full: {why}"),
            Self::Shader {
                file,
                entrypoint,
                why,
            } => write!(f, "`{entrypoint}` of `{file}`: {why}"),
            Self::Ceiling { what, need, have } => write!(
                f,
                "this fire asks for {need} {what} and the load reserved {have}"
            ),
            Self::Workgroups {
                kernel,
                axis,
                count,
                limit,
            } => write!(
                f,
                "`{kernel}` launches {count} workgroups on its {axis} axis and this device \
                 takes {limit} on it (Vulkan's `maxComputeWorkGroupCount`, wgpu's \
                 `max_compute_workgroups_per_dimension`)"
            ),
            Self::StorageBuffers {
                kernel,
                own,
                pool,
                limit,
            } => write!(
                f,
                "`{kernel}` binds {} storage buffers in its shader stage ({own} of its own and \
                 {pool} pool segments) and this adapter binds a stage {limit} \
                 (`maxStorageBuffersPerShaderStage`)",
                own + pool
            ),
            Self::StageBuffers {
                kernel,
                binds,
                limit,
            } => write!(
                f,
                "`{kernel}`'s layout declares {binds} storage buffers and this device binds a \
                 shader stage {limit} (`maxPerStageDescriptorStorageBuffers`)"
            ),
            Self::PatchPayload {
                lane,
                what,
                have,
                want,
            } => write!(
                f,
                "lane {lane}'s media carries {have} {what} and its own geometry owes \
                 {want} — its spans and its payload disagree"
            ),
            Self::Bake(refusal) => write!(f, "the plan does not bake: {refusal}"),
            Self::Load(error) => write!(f, "the checkpoint does not land: {error}"),
            Self::Fire(error) => write!(f, "the fire is refused: {error}"),
            Self::Param { name, why } => write!(f, "param `{name}`: {why}"),
            Self::Fragmented {
                region,
                runs,
                promised,
            } => match promised {
                None => write!(
                    f,
                    "region {region} covers {runs} runs of the fire's rows and P4 wrote \
                     it no fallback row — it seriated so that this mask takes exactly \
                     one encode, and this fire's class order did not come from that \
                     seriation"
                ),
                Some(promised) => write!(
                    f,
                    "region {region} covers {runs} runs of the fire's rows where P4 \
                     counted {promised} on the order it shipped — a fire's order is \
                     that order with the absent classes dropped, and dropping a class \
                     cannot open a gap"
                ),
            },
            Self::Straddled {
                value,
                node,
                planned,
                consumed,
            } => write!(
                f,
                "value {value} is planned for classes {planned} and node {node} reads it \
                 under {consumed}; mint a second schedule"
            ),
            Self::Mask {
                lane,
                stated,
                extent,
            } => write!(
                f,
                "lane {lane} states a mask over {stated} columns and will read {extent} (its \
                 buffer from its committed boundary, then its rows); a mask must REACH the \
                 extent (a longer one is fine and is clipped)"
            ),
            Self::Maskless { lane } => write!(
                f,
                "lane {lane} carries a mask and this artifact bakes no masked class"
            ),
            Self::MaskRows { lane, stated, rows } => write!(
                f,
                "lane {lane} states a per-row attention mask (`Masking::Rows`) of \
                 {stated} rows and feeds {rows}; the form is parallel to the lane's \
                 tokens, and serving a short one as row zero's mask on every row is \
                 the substitution the form exists to end"
            ),
            Self::Positions { lane, stated, rows } => write!(
                f,
                "lane {lane} states {stated} token positions and feeds {rows} tokens; a \
                 stated run is parallel to the lane's tokens or it is not stated at all"
            ),
            Self::MaskUnread { lane, word } => write!(
                f,
                "lane {lane} states an attention mask and its word {word:#x} reads it in no \
                 arm this engine applies a mask in: here a relative bias's and a per-head \
                 selection's arms read no per-lane mask"
            ),
            Self::Adapterless { lane } => write!(
                f,
                "lane {lane} routes to an adapter bank and this load's artifact bakes \
                 no corrected class: an adapter axis is a fact the MODEL declares \
                 and this plan has no `linear.lora_correct` arm for the id \
                 to reach"
            ),
            Self::AdapterWord {
                lane,
                word,
                runs_correction,
            } => {
                if *runs_correction {
                    write!(
                        f,
                        "lane {lane}'s word {word:#x} puts it in a class that runs \
                         `linear.lora_correct`, and it names no adapter for that arm to \
                         route with"
                    )
                } else {
                    write!(
                        f,
                        "lane {lane} routes to an adapter and its word {word:#x} puts \
                         it in a class outside the correction's window, so the id would \
                         be staged and never read and the lane would answer with the \
                         base model"
                    )
                }
            }
            Self::Backing { step, bytes, why } => write!(
                f,
                "this load streams {bytes} bytes of routed experts and the temporary file \
                 that would hold them does not `{step}`: {why}"
            ),
            Self::Mapped { step, what, why } => write!(
                f,
                "the artifact `{what}` is served from its own mapped pages and does not \
                 `{step}`: {why}"
            ),

            Self::Recipe(refusal) => f.write_str(refusal),
            Self::Adapter { bank, why } => write!(f, "adapter bank `{bank}`: {why}"),
            Self::Blob { path, why } => write!(f, "the shared adapter `{path}` {why}"),
            Self::AdapterSlots { seats } => write!(
                f,
                "this load's banks seat {seats} adapters and every slot is pinned by a \
                 live bind; a slot is never taken back from under one, because a fire \
                 reading it would answer another instance's adapter under this one's \
                 name. Close an instance that is done, or state a model text that seats \
                 more"
            ),
            Self::Program { at, why } => write!(f, "`{at}` refused: {why}"),
            Self::Claimed(refusal) => write!(f, "`guest::claims` refused: {refusal}"),
            Self::Unaffine {
                slot,
                point,
                at,
                why,
            } => write!(
                f,
                "slot {slot} ({point}): {at} is not affine in the descriptor — {why}"
            ),
            Self::Unstructured { slot, why } => write!(
                f,
                "two compositions do not walk the same template at slot {slot}: {why}"
            ),
            Self::Unbound { what } => write!(
                f,
                "the plan names {what}, which this shell binds no seat for"
            ),
            Self::Residency(why) => write!(f, "{why}"),
            Self::Blocking { call } => write!(
                f,
                "`{call}` would wait on the GPU, and this host never waits: a browser \
                 answers by callback or not at all"
            ),
        }
    }
}

impl std::error::Error for Fault {}

impl From<poem_compiler::Error> for Fault {
    fn from(refusal: poem_compiler::Error) -> Self {
        Self::Bake(refusal)
    }
}

impl From<checkpoint::error::Error> for Fault {
    fn from(error: checkpoint::error::Error) -> Self {
        Self::Load(error)
    }
}

impl From<poem_exec::Error> for Fault {
    fn from(error: poem_exec::Error) -> Self {
        Self::Fire(error)
    }
}

impl From<poem_exec::KernelError> for Fault {
    fn from(error: poem_exec::KernelError) -> Self {
        Self::Fire(poem_exec::Error::from(error))
    }
}

impl From<poem_exec::fire::rows::Refused> for Fault {
    fn from(refused: poem_exec::fire::rows::Refused) -> Fault {
        use poem_exec::fire::rows::Refused;
        match refused {
            Refused::Positions { lane, stated, rows } => Fault::Positions { lane, stated, rows },
            Refused::Misstated(why) => Fault::Program {
                at: "serve::prepare",
                why,
            },
            Refused::Held(fault) => fault.into(),
        }
    }
}

impl From<poem_exec::store::Fault> for Fault {
    fn from(fault: poem_exec::store::Fault) -> Fault {
        match fault {
            poem_exec::store::Fault::Ceiling { what, need, have } => {
                Fault::Ceiling { what, need, have }
            }
            poem_exec::store::Fault::Unbound { what } => Fault::Unbound { what },
            poem_exec::store::Fault::Straddled {
                value,
                node,
                planned,
                consumed,
            } => Fault::Straddled {
                value,
                node,
                planned,
                consumed,
            },
        }
    }
}

pub type Result<T> = std::result::Result<T, Fault>;

/// The workgroups one dispatch of `kernel` launches on each axis (an axis
/// it does not spread over launches one), checked where the dispatch is
/// emitted against `limit`, what the device reports it takes on each
/// (Vulkan's `maxComputeWorkGroupCount`, wgpu's
/// `max_compute_workgroups_per_dimension` on all three). A count past it
/// is refused by the kernel, the axis and the count: on Vulkan such a
/// dispatch is undefined, not an error the device returns.
pub fn workgroups(kernel: &str, groups: [u32; 3], limit: [u32; 3]) -> Result<[u32; 3]> {
    let launched = groups.map(|count| count.max(1));
    match (0..launched.len()).find(|&axis| launched[axis] > limit[axis]) {
        Some(axis) => Err(Fault::Workgroups {
            kernel: kernel.to_string(),
            axis: ['x', 'y', 'z'][axis],
            count: launched[axis],
            limit: limit[axis],
        }),
        None => Ok(launched),
    }
}

/// The storage buffers `kernel` binds in its shader stage (`own` it
/// declares for itself, `pool` segments beside them, both as its module
/// states them), held to `limit`, what the adapter binds a stage
/// (`maxStorageBuffersPerShaderStage`): a kernel past it is refused by its
/// name, both counts and the limit, where it would otherwise fail as a
/// pipeline the device does not validate.
pub fn storage_buffers(kernel: &str, own: u32, pool: u32, limit: u32) -> Result<()> {
    if own + pool > limit {
        return Err(Fault::StorageBuffers {
            kernel: kernel.to_string(),
            own,
            pool,
            limit,
        });
    }
    Ok(())
}

impl From<crate::kernels_slang::Error> for Fault {
    fn from(error: crate::kernels_slang::Error) -> Self {
        Fault::from(kernel(error))
    }
}

pub fn kernel(error: crate::kernels_slang::Error) -> KernelError {
    match error {
        crate::kernels_slang::Error::Unsupported { op } => KernelError::Unsupported { op },
        crate::kernels_slang::Error::DtypeUnsupported { op, dtype } => {
            KernelError::DtypeUnsupported { op, dtype }
        }
        crate::kernels_slang::Error::Backend { op, detail } => KernelError::Backend { op, detail },
    }
}

impl From<engine::guest_claims::Overlap> for Fault {
    fn from(overlap: engine::guest_claims::Overlap) -> Fault {
        Fault::Claimed(overlap.into())
    }
}

impl From<engine::guest_claims::Refusal> for Fault {
    fn from(refusal: engine::guest_claims::Refusal) -> Fault {
        Fault::Claimed(refusal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dispatch past the device's count on an axis is refused by its
    /// kernel, the axis and the count; one at the count launches, and an
    /// axis a kernel does not spread over launches one group.
    #[test]
    fn a_dispatch_past_the_devices_workgroup_count_is_refused_by_name() {
        let limit = [65_535, 65_535, 64];
        assert_eq!(
            workgroups("gather_embed_bf16", [16, 65_535, 0], limit).unwrap(),
            [16, 65_535, 1]
        );
        let refused = workgroups("gather_embed_bf16", [16, 65_536, 1], limit).unwrap_err();
        assert!(
            matches!(
                &refused,
                Fault::Workgroups { kernel, axis: 'y', count: 65_536, limit: 65_535 }
                    if kernel == "gather_embed_bf16"
            ),
            "{refused:?}"
        );
        assert_eq!(
            refused.to_string(),
            "`gather_embed_bf16` launches 65536 workgroups on its y axis and this device takes \
             65535 on it (Vulkan's `maxComputeWorkGroupCount`, wgpu's \
             `max_compute_workgroups_per_dimension`)"
        );
        // Each axis against its own count: z takes fewer here.
        assert!(matches!(
            workgroups("k", [1, 1, 65], limit),
            Err(Fault::Workgroups {
                axis: 'z',
                count: 65,
                limit: 64,
                ..
            })
        ));
        assert!(matches!(
            workgroups("k", [u32::MAX, 1, 1], limit),
            Err(Fault::Workgroups {
                axis: 'x',
                count: u32::MAX,
                ..
            })
        ));
    }

    /// A kernel binding more storage buffers than the adapter binds a
    /// stage is refused by its name, its own buffers, the pool's and the
    /// limit; one at the limit binds.
    #[test]
    fn a_kernel_past_the_adapters_storage_buffers_is_refused_by_name() {
        storage_buffers("attn_sdpa_decode_bf16_d_64", 8, 4, 12).unwrap();
        let refused = storage_buffers("attn_sdpa_decode_bf16_d_64", 8, 4, 10).unwrap_err();
        assert_eq!(
            refused.to_string(),
            "`attn_sdpa_decode_bf16_d_64` binds 12 storage buffers in its shader stage (8 of \
             its own and 4 pool segments) and this adapter binds a stage 10 \
             (`maxStorageBuffersPerShaderStage`)"
        );
    }
}
