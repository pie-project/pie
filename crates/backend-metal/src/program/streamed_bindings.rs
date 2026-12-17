#![allow(unsafe_code)]
use eta_compiler::codegen::metal::STREAMED_BINDINGS_BUFFER;
use eta_exec::Failure;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLDevice, MTLResourceOptions};

use crate::device::alloc::Slab;

#[derive(Debug)]
pub(super) struct Bindings(Slab);

// SAFETY: the contents are immutable after upload. Metal permits buffers to
// be retained, released and bound to encoders on any thread.
unsafe impl Send for Bindings {}
// SAFETY: as above.
unsafe impl Sync for Bindings {}

impl Bindings {
    pub(super) fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        words: &[u32],
    ) -> Result<Option<Self>, Failure> {
        let Some(first) = words.first() else {
            return Ok(None);
        };
        // SAFETY: Metal copies the words during the call.
        let buffer = unsafe {
            device.newBufferWithBytes_length_options(
                std::ptr::NonNull::from(first).cast(),
                std::mem::size_of_val(words),
                MTLResourceOptions::StorageModeShared,
            )
        };
        buffer
            .map(|buffer| Some(Self(buffer)))
            .ok_or_else(|| Failure::Retryable {
                reason: "could not allocate a streamed region's binding table".into(),
            })
    }

    pub(super) fn bind(
        binding: Option<&Self>,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    ) {
        // SAFETY: the command buffer retains buffers used by its commands.
        unsafe {
            encoder.setBuffer_offset_atIndex(
                binding.map(|table| &*table.0),
                0,
                STREAMED_BINDINGS_BUFFER,
            )
        };
    }
}
