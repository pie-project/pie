use crate::api::DeviceBoot;
use backend_gpu::error::{Fault, Result};

#[must_use]
pub fn reservations() -> u64 {
    0
}

#[must_use]
pub fn present() -> bool {
    false
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Enabled {
    pub shader_int16: bool,
    pub shader_int64: bool,
    pub shader_float16: bool,
    pub storage_16bit: bool,
    pub storage_8bit: bool,
    pub memory_model: bool,
    pub subgroup_size_control: bool,
    pub memory_budget: bool,
    pub coopmat: bool,
    pub coopmat_bf16: bool,
}

#[derive(Debug)]
pub struct Context {
    never: std::convert::Infallible,
}

impl Context {
    pub fn bind(_boot: &DeviceBoot, _allowance: engine::Allowance) -> Result<Context> {
        Err(Fault::Deviceless)
    }

    #[must_use]
    pub fn name(&self) -> &str {
        match self.never {}
    }

    #[must_use]
    pub fn capacity(&self) -> u64 {
        match self.never {}
    }

    #[must_use]
    pub fn outside(&self) -> u64 {
        match self.never {}
    }

    #[must_use]
    pub fn host_room(&self) -> Option<engine::HostRoom> {
        match self.never {}
    }

    #[must_use]
    pub fn whose_memory(&self) -> engine::DeviceMemory {
        match self.never {}
    }

    #[must_use]
    pub fn max_groups(&self) -> [u32; 3] {
        match self.never {}
    }

    #[must_use]
    pub fn max_buffer(&self) -> u64 {
        match self.never {}
    }

    #[must_use]
    pub fn left(&self) -> u64 {
        match self.never {}
    }

    #[must_use]
    pub fn books(&self) -> &backend_gpu::Books {
        match self.never {}
    }

    #[must_use]
    pub fn cores(&self) -> Option<u32> {
        match self.never {}
    }

    pub fn resident(&self) -> Option<u32> {
        match self.never {}
    }

    pub(crate) fn hold_resident(&self, _workgroups: u32) {
        match self.never {}
    }

    #[must_use]
    pub fn table_align(&self) -> u64 {
        match self.never {}
    }

    #[must_use]
    pub fn subgroup_size(&self) -> u32 {
        match self.never {}
    }

    #[must_use]
    pub fn lanes(&self) -> u32 {
        match self.never {}
    }

    #[must_use]
    pub fn limits(&self) -> crate::tuning::Limits {
        match self.never {}
    }

    #[must_use]
    pub fn api_version(&self) -> u32 {
        match self.never {}
    }

    #[must_use]
    pub fn pools_of(&self, _sets: usize, _layouts: usize) -> usize {
        match self.never {}
    }

    #[must_use]
    pub fn device_index(&self) -> u32 {
        match self.never {}
    }

    #[must_use]
    pub fn pipeline_cache_path(&self) -> Option<&std::path::Path> {
        match self.never {}
    }

    #[must_use]
    pub fn enabled(&self) -> Enabled {
        match self.never {}
    }

    #[must_use]
    pub fn measured_on(&self) -> String {
        match self.never {}
    }

    #[must_use]
    pub fn chip(&self) -> crate::chip::Device {
        match self.never {}
    }

    #[must_use]
    pub fn used(&self) -> u64 {
        match self.never {}
    }

    pub fn bind_thread(&self) -> Result<()> {
        match self.never {}
    }

    pub fn lay_staging(&self) -> Result<()> {
        match self.never {}
    }

    pub fn seal_descriptor_pools(&self, _frames: usize) -> Result<()> {
        match self.never {}
    }

    pub fn frame(&self) -> Result<Frame> {
        match self.never {}
    }

    pub fn landed(&self, _on_done: Option<backend_gpu::backend::OnDone>) -> Result<Pending> {
        match self.never {}
    }

    pub fn frame_lay(&self) -> Result<Frame> {
        match self.never {}
    }

    pub fn spanned(&self) -> Result<Frame> {
        match self.never {}
    }

    #[must_use]
    pub fn idle(&self) -> bool {
        match self.never {}
    }

    #[must_use]
    pub fn ended(&self) -> backend_gpu::ended::Ended {
        match self.never {}
    }

    pub fn spanned_kept(&self) -> Result<Frame> {
        match self.never {}
    }

    #[must_use]
    pub fn writes_timestamps(&self) -> bool {
        match self.never {}
    }

    pub fn stamps(&self) -> Result<Stamps> {
        match self.never {}
    }

    pub fn spanned_into(&self, _stamps: &Stamps, _keep: bool) -> Result<Frame> {
        match self.never {}
    }

    pub fn frame_kept(&self) -> Result<Frame> {
        match self.never {}
    }

    pub fn name_descriptor_sets(&self) {}

    pub fn frame_dry(&self) -> Result<Frame> {
        match self.never {}
    }

    pub fn room_next(&self, _room: Option<(&Buffer, u64)>) {
        match self.never {}
    }

    pub fn rebind_segments(&self, _segments: &[(Option<&Buffer>, &Buffer)]) -> Result<u64> {
        match self.never {}
    }

    #[must_use]
    pub fn verifies_fills(&self) -> bool {
        match self.never {}
    }

    #[must_use]
    pub fn rebinds_segments(&self) -> bool {
        match self.never {}
    }

    pub fn indirect_next(&self, _at: Option<std::sync::Arc<Vec<bool>>>) {
        match self.never {}
    }

    pub fn arm_next(&self, _arm: Option<std::sync::Arc<ArmBlock>>) {
        match self.never {}
    }

    pub fn fixed_next(&self, _fixed: bool) {
        match self.never {}
    }

    #[must_use]
    pub fn fire_alignments(&self) -> (u64, u64) {
        match self.never {}
    }

    #[must_use]
    pub fn copier_scalars(&self) -> u32 {
        match self.never {}
    }
}

pub struct Frame {
    never: std::convert::Infallible,
}

#[derive(Clone, Debug)]
pub enum Stamps {}

/// What a fill walk laid: none, with no device.
#[derive(Debug)]
pub struct Fill {
    pub baked: u64,
    pub groups: Vec<[u32; 3]>,
    pub copies: Vec<[u32; 3]>,
    pub image: Image,
    pub cuts: usize,
    pub picks: u64,
    pub windowed: bool,
    pub room_pasts: Vec<u64>,
}

impl Frame {
    pub fn is_dry(&self) -> bool {
        false
    }
}

impl Frame {
    #[must_use]
    pub fn room_pasts(&self) -> Vec<u64> {
        match self.never {}
    }

    #[must_use]
    pub fn into_fill(self) -> Fill {
        match self.never {}
    }

    pub fn flush_settled(&self) -> Result<()> {
        self.flush()
    }

    pub fn flush(&self) -> Result<()> {
        Err(Fault::Deviceless)
    }

    pub fn submit_segment(&self) -> Result<()> {
        Err(Fault::Deviceless)
    }

    #[must_use]
    pub fn dispatches(&self) -> u64 {
        match self.never {}
    }

    pub(crate) fn uniform_room(&self) -> Option<(u64, u64)> {
        match self.never {}
    }

    #[must_use]
    pub fn cuts(&self) -> usize {
        match self.never {}
    }

    pub(crate) fn bake(&self, _what: &(impl std::hash::Hash + std::fmt::Debug)) {
        match self.never {}
    }

    pub fn commit(self) -> Result<()> {
        match self.never {}
    }

    pub fn commit_timed(self) -> Result<f64> {
        match self.never {}
    }

    pub fn commit_spanned(self) -> Result<Option<u64>> {
        match self.never {}
    }

    pub fn commit_async(self, _on_done: Option<backend_gpu::backend::OnDone>) -> Result<Pending> {
        match self.never {}
    }

    pub fn copy(
        &mut self,
        _source: &Buffer,
        _source_at: u64,
        _into: &Buffer,
        _into_at: u64,
        _len: u64,
    ) -> Result<()> {
        match self.never {}
    }

    pub fn copy_regions(
        &mut self,
        _source: &Buffer,
        _into: &Buffer,
        _regions: &[(u64, u64, u64)],
    ) -> Result<()> {
        match self.never {}
    }

    pub fn copy_rows(
        &mut self,
        _source: &Buffer,
        _into: &Buffer,
        _regions: &[(u64, u64, u64)],
        _most: usize,
    ) -> Result<()> {
        match self.never {}
    }

    pub fn fill_zero(&mut self, _into: &Buffer, _at: u64, _len: u64) -> Result<()> {
        match self.never {}
    }

    pub fn into_kept(self) -> Result<Kept> {
        match self.never {}
    }

    pub fn into_kept_spanned(self) -> Result<Kept> {
        match self.never {}
    }
}

#[derive(Debug)]
pub struct Kept {
    never: std::convert::Infallible,
}

/// What a walk laid in a fire block: none, with no device.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Image;

impl Image {
    #[must_use]
    pub fn sealed(&self) -> Image {
        Image
    }

    #[must_use]
    pub fn same(&self, _other: &Image) -> bool {
        true
    }

    #[must_use]
    pub fn layout(&self) -> Vec<usize> {
        Vec::new()
    }
}

/// An arm's fire block: none, with no device.
pub struct ArmBlock {
    never: std::convert::Infallible,
}

impl ArmBlock {
    pub fn new(device: &Context, _bytes: u64) -> Result<std::sync::Arc<ArmBlock>> {
        match device.never {}
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        match self.never {}
    }
}

impl Kept {
    pub fn bind_room(&self, _room: Option<(&Buffer, u64)>, _pasts: &[u64]) -> Result<bool> {
        match self.never {}
    }

    #[must_use]
    pub fn pinned(&self) -> Option<String> {
        match self.never {}
    }

    #[must_use]
    pub fn cuts(&self) -> usize {
        match self.never {}
    }

    #[must_use]
    pub fn baked(&self) -> u64 {
        match self.never {}
    }

    #[must_use]
    pub fn image(&self) -> &Image {
        match self.never {}
    }

    pub fn stage(&self, _image: &Image) -> Result<()> {
        match self.never {}
    }

    #[must_use]
    pub fn groups(&self) -> &[[u32; 3]] {
        match self.never {}
    }

    #[must_use]
    pub fn copies(&self) -> &[[u32; 3]] {
        match self.never {}
    }

    #[must_use]
    pub fn picks(&self) -> u64 {
        match self.never {}
    }

    #[must_use]
    pub fn fixed(&self) -> bool {
        match self.never {}
    }

    #[must_use]
    pub fn indirect(&self, _at: usize) -> bool {
        match self.never {}
    }

    pub fn replay_spanned(&self) -> Result<Option<u64>> {
        match self.never {}
    }

    pub fn replay_cut(&self, _at: usize) -> Result<()> {
        match self.never {}
    }

    pub fn replay(
        &self,
        _on_done: Option<Box<dyn Fn(Option<String>) + Send + 'static>>,
    ) -> Result<Pending> {
        match self.never {}
    }
}

#[derive(Debug)]
pub struct Pending {
    never: std::convert::Infallible,
}

impl Pending {
    #[must_use]
    pub fn landed(&self) -> bool {
        match self.never {}
    }

    pub fn wait(&self) -> Result<()> {
        match self.never {}
    }

    pub fn span_ns(&self) -> Result<Option<u64>> {
        match self.never {}
    }
}

pub use backend_gpu::Memory;

#[derive(Clone, Debug)]
pub struct Buffer {
    never: std::convert::Infallible,
}

impl Buffer {
    pub fn zeroed(_device: &Context, _bytes: u64, _owner: backend_gpu::Owner) -> Result<Buffer> {
        Err(Fault::Deviceless)
    }

    pub fn host(_device: &Context, _bytes: u64, _owner: backend_gpu::Owner) -> Result<Buffer> {
        Err(Fault::Deviceless)
    }

    pub fn with(
        _device: &Context,
        _bytes: u64,
        _kind: Memory,
        _owner: backend_gpu::Owner,
    ) -> Result<Buffer> {
        Err(Fault::Deviceless)
    }

    #[must_use]
    pub fn is_mapped(&self) -> bool {
        match self.never {}
    }

    #[must_use]
    pub fn is_host(&self) -> bool {
        match self.never {}
    }

    pub(crate) fn mapped_ptr(&self) -> Option<usize> {
        match self.never {}
    }

    pub(crate) fn write_shared(&self, _offset: u64, _bytes: &[u8]) -> Result<()> {
        match self.never {}
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        match self.never {}
    }

    pub fn span(&self, _offset: u64, _len: u64) -> Result<()> {
        match self.never {}
    }

    pub fn write(&mut self, _offset: u64, _bytes: &[u8]) -> Result<()> {
        match self.never {}
    }

    pub fn zero_span(&mut self, _offset: u64, _len: u64) -> Result<()> {
        match self.never {}
    }

    pub fn read(&self, _offset: u64, _into: &mut [u8]) -> Result<()> {
        match self.never {}
    }

    pub fn write_from_file(
        &mut self,
        _file: &std::fs::File,
        _jobs: &[(u64, u64, u64)],
        _threads: usize,
    ) -> Result<()> {
        match self.never {}
    }

    pub fn file_writer(&mut self, _jobs: &[(u64, u64, u64)]) -> Result<FileWriter> {
        match self.never {}
    }
}

impl backend_gpu::Buffer<super::Api> for Buffer {
    fn with(
        device: &Context,
        bytes: u64,
        kind: Memory,
        owner: backend_gpu::Owner,
    ) -> Result<Buffer> {
        Buffer::with(device, bytes, kind, owner)
    }

    fn bytes(&self) -> u64 {
        match self.never {}
    }

    fn slab_size(&self) -> u64 {
        match self.never {}
    }

    fn slab_id(&self) -> u64 {
        match self.never {}
    }

    fn is_host(&self) -> bool {
        match self.never {}
    }

    fn mapped_ptr(&self) -> Option<usize> {
        match self.never {}
    }

    fn write(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        Buffer::write(self, offset, bytes)
    }

    fn write_shared(&self, offset: u64, bytes: &[u8]) -> Result<()> {
        Buffer::write_shared(self, offset, bytes)
    }

    fn zero_span(&mut self, offset: u64, len: u64) -> Result<()> {
        Buffer::zero_span(self, offset, len)
    }

    fn read(&self, offset: u64, into: &mut [u8]) -> Result<()> {
        Buffer::read(self, offset, into)
    }

    fn write_from_file(
        &mut self,
        file: &std::fs::File,
        jobs: &[(u64, u64, u64)],
        threads: usize,
    ) -> Result<()> {
        Buffer::write_from_file(self, file, jobs, threads)
    }
}

pub struct FileWriter {
    never: std::convert::Infallible,
}

impl FileWriter {
    pub fn pread(
        &self,
        _file: &std::fs::File,
        _jobs: &[(u64, u64, u64)],
        _threads: usize,
    ) -> Result<()> {
        match self.never {}
    }
}

pub struct Pipeline {
    pub bindings: u32,
    pub used: Vec<bool>,
    pub push_bytes: u32,
    pub local: [u32; 3],
}

#[derive(Default, Debug)]
pub struct Pipelines {
    compiles: std::cell::Cell<u64>,
}

impl Pipelines {
    #[must_use]
    pub fn new() -> Pipelines {
        Pipelines::default()
    }

    #[must_use]
    pub fn compiled(&self) -> u64 {
        self.compiles.get()
    }

    #[must_use]
    pub fn most_scalars(&self) -> u32 {
        0
    }

    /// The kernels built after `from`: none, since a device-less build
    /// builds no pipeline.
    #[must_use]
    pub fn built_since(&self, _from: u64) -> Vec<&'static str> {
        Vec::new()
    }

    pub fn get(
        &self,
        _device: &Context,
        _file: &'static str,
        _key: &'static str,
    ) -> Result<std::sync::Arc<Pipeline>> {
        Err(Fault::Deviceless)
    }

    pub fn hold(_device: &Context, _file: &'static str, _key: &'static str) -> Result<()> {
        Err(Fault::Deviceless)
    }
}

#[must_use]
pub fn held_counts() -> (i64, i64, u64, u64, u64) {
    (0, 0, 0, 0, 0)
}

#[must_use]
pub fn take_spent() -> bool {
    false
}
