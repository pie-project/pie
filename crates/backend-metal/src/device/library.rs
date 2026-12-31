#![allow(unsafe_code)]
use std::cell::RefCell;
use std::collections::HashMap;

use crate::error::{Fault, Result};

#[cfg(target_vendor = "apple")]
use objc2::rc::Retained;
#[cfg(target_vendor = "apple")]
use objc2::runtime::ProtocolObject;
#[cfg(target_vendor = "apple")]
use objc2_metal::{
    MTLBinaryArchive, MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDevice, MTLLibrary,
};

#[cfg(target_vendor = "apple")]
type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
#[cfg(not(target_vendor = "apple"))]
type Library = ();

#[cfg(target_vendor = "apple")]
pub(crate) type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
#[cfg(not(target_vendor = "apple"))]
pub(crate) type Pipeline = ();

/// A pipeline's file, entrypoint, stamp, page-stride specialization and
/// `[[function_constant(n)]]` specializations (a kernel's own, or `.poem`
/// `configure`'s).
type PipelineKey = (
    &'static str,
    &'static str,
    &'static str,
    Option<[u64; 2]>,
    &'static [(u32, crate::kernels_metal::encode::FunctionConst)],
);

type InternalPipelineKey = PipelineKey;

/// The indices of the function constants `kernels/metal/prim/kv_page.h`
/// declares (`pie_fc_*`).
#[cfg(target_vendor = "apple")]
mod constant {
    pub const K_PAGE: usize = 0;
    pub const V_PAGE: usize = 1;
    pub const POOL_SPLIT: usize = 2;
    pub const PART_SHIFT: usize = 3;
    pub const PART_TABLE: usize = 4;
    pub const PART_BASE: usize = 5;
    pub const SLOT_SPLIT: usize = 6;
    pub const SLOT_SHIFT: usize = 7;
    pub const CHUNK_BYTES: usize = 8;
    pub const PART_1: usize = 9;
    pub const PART_2: usize = 10;
    pub const PART_3: usize = 11;
}

#[derive(Default)]
pub struct Pipelines {
    libraries: RefCell<HashMap<(&'static str, &'static str), Library>>,
    pipelines: RefCell<HashMap<InternalPipelineKey, Pipeline>>,
    compiles: std::cell::Cell<u64>,
    /// Built before ready, then sealed ([`Pipelines::seal`]): a key met
    /// after is refused by name, never compiled in a fire.
    sealed: std::cell::Cell<bool>,
    /// Whether the fire being encoded may still build one
    /// ([`Pipelines::admit_new`]).
    admits_new: std::cell::Cell<bool>,
    /// Fires refused for a key the load did not build.
    unbuilt: std::cell::Cell<u64>,
    /// The binary archive every pipeline is built against and recorded
    /// into ([`Pipelines::use_archive`]): a cache, never needed.
    #[cfg(target_vendor = "apple")]
    archive: RefCell<Option<Retained<ProtocolObject<dyn objc2_metal::MTLBinaryArchive>>>>,
    /// What the device's allocation grew by across every library and
    /// pipeline build: the driver's share of them, measured (an `outside`
    /// line of the ledger).
    built: std::cell::Cell<u64>,
    /// How kernels reach the pool's buffers past the first
    /// ([`PoolParts`]); none where the pool is one buffer. Fixed before the
    /// first pipeline is built.
    pool: std::cell::Cell<Option<PoolParts>>,
    /// How a page id splits its slot in its buffer (`kv_page.h`'s
    /// `pie_fc_slot_shift` and `pie_fc_chunk_bytes`): the bits of a slot's
    /// index in its chunk and a chunk's bytes, where a paged shape's slots
    /// do not tile a chunk; none where they do.
    slots: std::cell::Cell<Option<(u32, u64)>>,
}

/// How a kernel reaches a page in each buffer of a pool that spans more
/// than one (`kv_page.h`'s `pie_page`): through the plane it binds in the
/// first, or a buffer's own GPU address at the plane's place in it. Load
/// constants, so a pool of one buffer compiles as it always has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolParts {
    /// The device address of the table of every buffer's GPU address
    /// (`pie_fc_part_table`) where the pool spans more than
    /// [`PoolParts::NAMED`] buffers; 0 for fewer, which compiles the
    /// table's read away.
    pub table: u64,
    /// The bits of a page id under its buffer (`pie_fc_part_shift`).
    pub shift: u32,
    /// The first buffer's GPU address (`pie_fc_part_base`).
    pub first: u64,
    /// The GPU addresses of buffers 1 to 3 (`pie_fc_part_1` ..
    /// `pie_fc_part_3`), 0 past the pool's last.
    pub next: [u64; 3],
}

impl PoolParts {
    /// The buffers a kernel reaches through constants alone; a pool of
    /// more reads the rest's addresses from the table.
    pub const NAMED: usize = 4;
}

// SAFETY: `MTLLibrary` and `MTLComputePipelineState` are documented
// thread-safe; the `RefCell`s are only ever touched from the lane thread.
unsafe impl Send for Pipelines {}

impl std::fmt::Debug for Pipelines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pipelines")
            .field("libraries", &self.libraries.borrow().len())
            .field("pipelines", &self.pipelines.borrow().len())
            .field("compiles", &self.compiles.get())
            .finish()
    }
}

impl Pipelines {
    #[must_use]
    pub fn new() -> Pipelines {
        Pipelines::default()
    }

    /// States how kernels reach the pool's buffers (`parts`, where the range
    /// spans more than one) and how a page id names its slot (`ids`) for
    /// every pipeline built from now on.
    pub fn set_pool(&self, parts: Option<PoolParts>, ids: crate::store::pool::PageIds) {
        self.pool.set(parts);
        self.slots
            .set(ids.shift.map(|shift| (shift, ids.chunk_bytes)));
    }

    /// The device bytes building this shell's libraries and pipelines took,
    /// measured across each build.
    #[must_use]
    pub fn built_bytes(&self) -> u64 {
        self.built.get()
    }

    #[must_use]
    pub fn compiled(&self) -> u64 {
        self.compiles.get()
    }

    /// Every pipeline this load dispatches is built: a key met from now on
    /// is a fire the load did not prepare for.
    pub fn seal(&self) {
        self.sealed.set(true);
    }

    /// Whether the next fire may build a pipeline past the seal: one whose
    /// clips only its request shapes, which no walk could name.
    pub fn admit_new(&self, admits: bool) {
        self.admits_new.set(admits);
    }

    /// The fires refused for an unbuilt key since the last call.
    pub fn take_unbuilt(&self) -> u64 {
        self.unbuilt.replace(0)
    }

    /// Every key built so far: what a later boot of the same load builds
    /// before ready without walking.
    #[must_use]
    pub fn keys(&self) -> Vec<PipelineKey> {
        let mut keys: Vec<PipelineKey> = self.pipelines.borrow().keys().copied().collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// Builds the pipelines against the binary archive at `path`, or, where
    /// none can be read there, records them into a new one. A missing or
    /// unreadable archive only costs the compiles.
    #[cfg(target_vendor = "apple")]
    pub fn use_archive(&self, device: &ProtocolObject<dyn MTLDevice>, path: &std::path::Path) {
        use objc2_metal::MTLBinaryArchiveDescriptor;
        let open = |url: Option<&objc2_foundation::NSURL>| {
            let descriptor = MTLBinaryArchiveDescriptor::new();
            descriptor.setUrl(url);
            device
                .newBinaryArchiveWithDescriptor_error(&descriptor)
                .ok()
        };
        let url = objc2_foundation::NSURL::fileURLWithPath(&super::ctx::nsstring(
            &path.to_string_lossy(),
        ));
        let archive = if path.exists() {
            open(Some(&url)).or_else(|| open(None))
        } else {
            open(None)
        };
        *self.archive.borrow_mut() = archive;
    }

    /// Writes the archive to `path`; a failed write leaves the next boot to
    /// compile.
    #[cfg(target_vendor = "apple")]
    pub fn save_archive(&self, path: &std::path::Path) -> bool {
        let Some(archive) = self.archive.borrow().clone() else {
            return false;
        };
        let url = objc2_foundation::NSURL::fileURLWithPath(&super::ctx::nsstring(
            &path.to_string_lossy(),
        ));
        archive.serializeToURL_error(&url).is_ok()
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn at(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        fire: crate::kernels_metal::Fire,
    ) -> Result<Pipeline> {
        let key: InternalPipelineKey = (
            fire.file,
            fire.entrypoint,
            fire.stamp,
            fire.page_strides,
            fire.function_constants,
        );
        if let Some(pipeline) = self.pipelines.borrow().get(&key) {
            return Ok(pipeline.clone());
        }
        if self.sealed.get() && !self.admits_new.get() {
            self.unbuilt.set(self.unbuilt.get() + 1);
            return Err(Fault::Unprepared {
                file: fire.file,
                entrypoint: fire.entrypoint,
                stamp: fire.stamp,
            });
        }
        let before = device.currentAllocatedSize() as u64;
        let library = self.library(device, fire)?;
        let name = super::ctx::nsstring(fire.entrypoint);
        // Function constants every library may declare (`kv_page.h`): set
        // where the fire states them, else left undefined.
        let constants = objc2_metal::MTLFunctionConstantValues::new();
        if let Some(strides) = fire.page_strides {
            for (index, stride) in [constant::K_PAGE, constant::V_PAGE]
                .into_iter()
                .zip(&strides)
            {
                // SAFETY: a ulong constant at this index, read from a live u64.
                unsafe {
                    constants.setConstantValue_type_atIndex(
                        std::ptr::NonNull::from(stride).cast(),
                        objc2_metal::MTLDataType::ULong,
                        index,
                    );
                }
            }
        }
        // The pool's buffers (`kv_page.h`): split where there is more than
        // one, a page id's buffer in the bits over the part shift, a page in
        // a buffer past the first reached through that buffer's address.
        let (split, table, part_shift, first, next) = match self.pool.get() {
            Some(parts) => (true, parts.table, parts.shift, parts.first, parts.next),
            None => (false, 0u64, 31u32, 0u64, [0u64; 3]),
        };
        // SAFETY: each constant read from a live value of its type.
        unsafe {
            constants.setConstantValue_type_atIndex(
                std::ptr::NonNull::from(&first).cast(),
                objc2_metal::MTLDataType::ULong,
                constant::PART_BASE,
            );
            for (address, index) in
                next.iter()
                    .zip([constant::PART_1, constant::PART_2, constant::PART_3])
            {
                constants.setConstantValue_type_atIndex(
                    std::ptr::NonNull::from(address).cast(),
                    objc2_metal::MTLDataType::ULong,
                    index,
                );
            }
            constants.setConstantValue_type_atIndex(
                std::ptr::NonNull::from(&split).cast(),
                objc2_metal::MTLDataType::Bool,
                constant::POOL_SPLIT,
            );
            constants.setConstantValue_type_atIndex(
                std::ptr::NonNull::from(&part_shift).cast(),
                objc2_metal::MTLDataType::UInt,
                constant::PART_SHIFT,
            );
            constants.setConstantValue_type_atIndex(
                std::ptr::NonNull::from(&table).cast(),
                objc2_metal::MTLDataType::ULong,
                constant::PART_TABLE,
            );
        }
        // How a page id splits its slot (`kv_page.h`): by chunk and index
        // where the load's paged slots do not tile a chunk.
        let (split, shift, chunk) = match self.slots.get() {
            Some((shift, chunk)) => (true, shift, chunk),
            None => (false, 0u32, 0u64),
        };
        // SAFETY: each constant read from a live value of its type.
        unsafe {
            constants.setConstantValue_type_atIndex(
                std::ptr::NonNull::from(&split).cast(),
                objc2_metal::MTLDataType::Bool,
                constant::SLOT_SPLIT,
            );
            constants.setConstantValue_type_atIndex(
                std::ptr::NonNull::from(&shift).cast(),
                objc2_metal::MTLDataType::UInt,
                constant::SLOT_SHIFT,
            );
            constants.setConstantValue_type_atIndex(
                std::ptr::NonNull::from(&chunk).cast(),
                objc2_metal::MTLDataType::ULong,
                constant::CHUNK_BYTES,
            );
        }
        // Apply `.poem` `configure(call, dev)` `[[function_constant(n)]]` overrides.
        for &(index, val) in fire.function_constants {
            use crate::kernels_metal::encode::FunctionConst;
            // SAFETY: each typed constant points to a live stack value of matching `MTLDataType`.
            unsafe {
                match val {
                    FunctionConst::Bool(b) => constants.setConstantValue_type_atIndex(
                        std::ptr::NonNull::from(&b).cast(),
                        objc2_metal::MTLDataType::Bool,
                        index as usize,
                    ),
                    FunctionConst::U32(u) => constants.setConstantValue_type_atIndex(
                        std::ptr::NonNull::from(&u).cast(),
                        objc2_metal::MTLDataType::UInt,
                        index as usize,
                    ),
                    FunctionConst::I32(i) => constants.setConstantValue_type_atIndex(
                        std::ptr::NonNull::from(&i).cast(),
                        objc2_metal::MTLDataType::Int,
                        index as usize,
                    ),
                    FunctionConst::F32Bits(bits) => {
                        let f = f32::from_bits(bits);
                        constants.setConstantValue_type_atIndex(
                            std::ptr::NonNull::from(&f).cast(),
                            objc2_metal::MTLDataType::Float,
                            index as usize,
                        );
                    }
                    FunctionConst::U64(u) => constants.setConstantValue_type_atIndex(
                        std::ptr::NonNull::from(&u).cast(),
                        objc2_metal::MTLDataType::ULong,
                        index as usize,
                    ),
                }
            }
        }
        let function = library
            .newFunctionWithName_constantValues_error(&name, &constants)
            .ok()
            .ok_or_else(|| Fault::Shader {
                file: fire.file,
                entrypoint: fire.entrypoint,
                why: if fire.stamp.is_empty() {
                    "the compiled library holds no such entrypoint".to_string()
                } else {
                    format!(
                        "the stamp `{}` compiled and minted no entrypoint by that name — \
                         the macro and the symbol the driver composed do not agree",
                        fire.stamp
                    )
                },
            })?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        let archive = self.archive.borrow().clone();
        if let Some(archive) = archive.as_ref() {
            descriptor
                .setBinaryArchives(Some(&objc2_foundation::NSArray::from_slice(&[&**archive])));
        }
        descriptor.setSupportIndirectCommandBuffers(true);
        descriptor.setLabel(Some(&super::ctx::nsstring(fire.entrypoint)));
        crate::diag::made(&format!("pipeline {}", fire.entrypoint), 0);
        let pipeline = device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                objc2_metal::MTLPipelineOption::None,
                None,
            )
            .map_err(|error| Fault::Shader {
                file: fire.file,
                entrypoint: fire.entrypoint,
                why: error.localizedDescription().to_string(),
            })?;
        self.compiles.set(self.compiles.get() + 1);
        if let Some(archive) = archive.as_ref() {
            let _ = archive.addComputePipelineFunctionsWithDescriptor_error(&descriptor);
        }
        self.built.set(
            self.built
                .get()
                .saturating_add((device.currentAllocatedSize() as u64).saturating_sub(before)),
        );
        self.pipelines.borrow_mut().insert(key, pipeline.clone());
        Ok(pipeline)
    }

    pub fn warm(&self, device: &super::Context, fire: crate::kernels_metal::Fire) -> Result<()> {
        #[cfg(target_vendor = "apple")]
        {
            self.at(device.device(), fire).map(|_| ())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (device, fire);
            Err(Fault::Deviceless)
        }
    }

    pub fn entrypoints(&self, device: &super::Context, file: &'static str) -> Result<Vec<String>> {
        #[cfg(target_vendor = "apple")]
        {
            let library =
                self.library(device.device(), crate::kernels_metal::Fire::at(file, ""))?;
            Ok(library
                .functionNames()
                .iter()
                .map(|name| name.to_string())
                .collect())
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            let _ = (device, file);
            Err(Fault::Deviceless)
        }
    }

    #[cfg(target_vendor = "apple")]
    fn library(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        fire: crate::kernels_metal::Fire,
    ) -> Result<Library> {
        let key = (fire.file, fire.stamp);
        if let Some(library) = self.libraries.borrow().get(&key) {
            return Ok(library.clone());
        }
        let mut flat =
            crate::kernels_metal::resolve(fire.file).map_err(|missing| Fault::Shader {
                file: fire.file,
                entrypoint: fire.entrypoint,
                why: format!("includes `{missing}`, which this crate does not ship"),
            })?;
        if !fire.stamp.is_empty() {
            flat.push('\n');
            flat.push_str(fire.stamp);
            flat.push('\n');
        }
        let source = super::ctx::nsstring(&flat);
        let options = super::ctx::compile_options();
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .inspect(|_| crate::diag::made("kernel library", 0))
            .map_err(|error| Fault::Shader {
                file: fire.file,
                entrypoint: fire.entrypoint,
                why: error.localizedDescription().to_string(),
            })?;
        self.libraries.borrow_mut().insert(key, library.clone());
        Ok(library)
    }
}
