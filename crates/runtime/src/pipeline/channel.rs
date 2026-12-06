use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::engine::channel::Cells;
use crate::engine::{ChannelBinding, ChannelEndpoint};
use eta_ir::container::{self, ChanDType, ChannelDecl, ExternDir, HostRole};
use eta_ir::types::Dtype;

static NEXT_CHANNEL_ID: AtomicU64 = AtomicU64::new(1);

pub fn next_channel_id() -> engine::ChannelId {
    engine::ChannelId(NEXT_CHANNEL_ID.fetch_add(1, Ordering::Relaxed))
}

#[derive(Clone, Debug)]
pub struct ChannelCell {
    pub global_id: engine::ChannelId,
    pub shape: Vec<u32>,
    pub dtype: Dtype,
    pub capacity: u32,
    pub role: Option<HostRole>,
    pub seeded: bool,
    /// Bound to a program as a row-extent channel: its engine cells are as
    /// wide as the program's row bound, and a host write lands its own rows
    /// there cut or padded with `ROW_PAD` bytes to it.
    pub row_extent: bool,
    taken_seed: Option<Vec<u8>>,
    endpoint: Option<Arc<ChannelEndpoint>>,
    declared_dtype: Option<ChanDType>,
    extern_name: Option<String>,
    attachments: Vec<ChannelAttachment>,
    staged: VecDeque<Vec<u8>>,
    ring_host_copies: VecDeque<Vec<u8>>,
    writer_tail: u64,
    produced: VecDeque<Vec<u8>>,
    device_reserved_head: u64,
    device_reserved_tail: u64,
    reader: Option<ReaderMirror>,
    poisoned: Option<String>,
    front_override: Option<Vec<u8>>,
    /// The cells the host has taken.
    taken: u64,
    /// Sealed against post-seed host `put`/`set` once a read-only seeded
    /// channel has committed its seed or been shared across pipelines/instances.
    readonly_sealed: bool,
}

#[derive(Clone, Debug)]
struct ReaderMirror {
    memory: Arc<dyn engine::channel::MirrorMemory>,
    cell_bytes: usize,
    cap1: u64,
    head_word_index: usize,
    tail_word_index: usize,
    poison_word_index: usize,
    closed_word_index: usize,
    copied_tail: u64,
}

#[derive(Clone, Debug)]
struct ChannelAttachment {
    instance_id: u64,
    writes: bool,
    extern_dir: Option<ExternDir>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChannelError {
    WrongRole { role: HostRole, op: &'static str },
    Empty,
    Poisoned(String),
    BadLength { expected: usize, got: usize },
    MissingSeed,
    SeedAlreadyStaged,
    Full,
    InFlight,
    Closed,
}

impl std::fmt::Display for ChannelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use ChannelError::*;
        match self {
            WrongRole { role, op } => write!(f, "{op} is illegal on a {role:?} channel"),
            Empty => write!(f, "no cell available"),
            Poisoned(reason) => write!(f, "channel is poisoned: {reason}"),
            BadLength { expected, got } => {
                write!(f, "{got} bytes, expected {expected} (shape×dtype)")
            }
            MissingSeed => write!(f, "seeded but no seed was put before the first fire"),
            SeedAlreadyStaged => write!(f, "a seed is already staged (a seed is exactly one put)"),
            Full => write!(f, "channel is full"),
            InFlight => write!(f, "channel front is in use by an in-flight fire"),
            Closed => write!(f, "channel is closed"),
        }
    }
}
impl std::error::Error for ChannelError {}

impl ChannelCell {
    pub fn new(shape: Vec<u32>, dtype: Dtype, capacity: u32) -> Self {
        ChannelCell {
            global_id: next_channel_id(),
            shape,
            dtype,
            capacity,
            role: None,
            seeded: false,
            row_extent: false,
            taken_seed: None,
            endpoint: None,
            declared_dtype: None,
            extern_name: None,
            attachments: Vec::new(),
            staged: VecDeque::new(),
            ring_host_copies: VecDeque::new(),
            writer_tail: 0,
            produced: VecDeque::new(),
            device_reserved_head: 0,
            device_reserved_tail: 0,
            reader: None,
            poisoned: None,
            front_override: None,
            taken: 0,
            readonly_sealed: false,
        }
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().map(|&d| d as usize).product()
    }

    pub fn native_len(&self) -> usize {
        self.numel() * container::const_elem_size(self.dtype)
    }

    #[cfg(test)]
    pub fn matches_decl(&self, decl: &ChannelDecl) -> Result<(), String> {
        self.validate_attachment(decl, false, None)
    }

    /// A channel no attached pass writes is read-only on the device, so passes may share it.
    pub fn validate_attachment(
        &self,
        decl: &ChannelDecl,
        writes: bool,
        extern_binding: Option<(&str, ExternDir)>,
    ) -> Result<(), String> {
        let decl_dims = decl.shape.dims().to_vec();
        if self.shape != decl_dims {
            return Err(format!(
                "shape {:?} != declared {:?}",
                self.shape, decl_dims
            ));
        }
        let decl_dtype = decl.dtype.program_dtype();
        if self.dtype != decl_dtype {
            return Err(format!("dtype {:?} != declared {decl_dtype:?}", self.dtype));
        }
        if self.capacity != decl.capacity {
            return Err(format!(
                "capacity {} != declared {}",
                self.capacity, decl.capacity
            ));
        }
        if let Some(dtype) = self.declared_dtype
            && dtype != decl.dtype
        {
            return Err(format!(
                "declared dtype {:?} conflicts with prior {dtype:?}",
                decl.dtype
            ));
        }
        if !self.attachments.is_empty() {
            let Some((name, dir)) = extern_binding else {
                let host_written = decl.host_role != HostRole::None
                    || decl.seeded
                    || self.role != Some(HostRole::None)
                    || self.seeded;
                if !host_written {
                    return Ok(());
                }
                if writes || self.attachments.iter().any(|attachment| attachment.writes) {
                    return Err("a host-visible or seeded channel a pass takes or puts may \
                                attach to only one pass"
                        .into());
                }
                if self.role != Some(decl.host_role) || self.seeded != decl.seeded {
                    return Err(format!(
                        "declared {:?}{} conflicts with prior {:?}{}",
                        decl.host_role,
                        if decl.seeded { " seeded" } else { "" },
                        self.role.unwrap_or(HostRole::None),
                        if self.seeded { " seeded" } else { "" },
                    ));
                }
                return Ok(());
            };
            if decl.host_role != HostRole::None || decl.seeded {
                return Err("shared extern channels cannot have a host role or seed".into());
            }
            if self.extern_name.as_deref() != Some(name) {
                return Err(format!(
                    "extern binding name {name:?} conflicts with prior {:?}",
                    self.extern_name
                ));
            }
            if self
                .attachments
                .iter()
                .any(|attachment| attachment.extern_dir == Some(dir))
            {
                return Err(format!("extern {dir:?} endpoint is already claimed"));
            }
        } else if extern_binding.is_some() && (decl.host_role != HostRole::None || decl.seeded) {
            return Err("extern channels cannot have a host role or seed".into());
        }
        Ok(())
    }

    pub fn bind(&mut self, decl: &ChannelDecl) {
        if self.attachments.is_empty() {
            if let Some(endpoint) = &self.endpoint {
                let binding = &endpoint.registered().binding;
                let words = binding.memory.words();
                self.device_reserved_head = load_word(words, binding.head_word_index as usize);
                self.device_reserved_tail = load_word(words, binding.tail_word_index as usize);
                if decl.host_role == HostRole::Writer {
                    self.writer_tail = self.writer_tail.max(self.device_reserved_tail);
                }
            } else {
                self.device_reserved_head = 0;
                self.device_reserved_tail = u64::from(decl.seeded);
            }
            if decl.seeded && decl.host_role == HostRole::Writer {
                self.writer_tail = self.writer_tail.max(1);
            }
        }
        self.role = Some(decl.host_role);
        self.seeded = decl.seeded;
        self.declared_dtype = Some(decl.dtype);
    }

    pub fn attach(
        &mut self,
        instance_id: u64,
        decl: &ChannelDecl,
        writes: bool,
        extern_binding: Option<(&str, ExternDir)>,
    ) -> Result<(), String> {
        self.validate_attachment(decl, writes, extern_binding)?;
        self.bind(decl);
        if let Some((name, _)) = extern_binding {
            self.extern_name = Some(name.to_string());
        }
        self.attachments.push(ChannelAttachment {
            instance_id,
            writes,
            extern_dir: extern_binding.map(|(_, dir)| dir),
        });
        if self.is_readonly_seeded_device()
            && (self.taken_seed.is_some() || self.attachments.len() > 1)
        {
            self.readonly_sealed = true;
        }
        Ok(())
    }

    pub fn detach(&mut self, instance_id: u64) {
        self.attachments
            .retain(|attachment| attachment.instance_id != instance_id);
    }

    pub fn endpoint(&self) -> Option<Arc<ChannelEndpoint>> {
        self.endpoint.clone()
    }

    /// Whether this channel is an immutable read-only device-only seeded channel
    /// (e.g., persistent LoRA weight planes declared `HostRole::None, seeded: true`
    /// with zero pass writes) that may safely be shared across concurrent
    /// `Pipeline`s without host-mirror polling or writer races. Value-holding
    /// `HostRole::Writer` channels are never included so host `set()` /
    /// `front_override` updates and single-pipeline checks remain intact.
    pub fn is_readonly_seeded_device(&self) -> bool {
        self.seeded
            && self.role == Some(HostRole::None)
            && !self.attachments.iter().any(|a| a.writes)
    }

    /// Permanently seals a read-only seeded channel against any post-seed host
    /// `put` or `set`, preventing cross-pipeline races or stale cached adapter
    /// landings.
    pub fn seal_readonly_seeded(&mut self) {
        if self.is_readonly_seeded_device() {
            self.readonly_sealed = true;
        }
    }

    /// A fire that will move this device ring counts its moves here; the
    /// engine, not the runtime, picks the cell each one touches.
    pub fn reserve_device_moves(&mut self, consume: bool, publish: bool) {
        self.device_reserved_head += u64::from(consume);
        self.device_reserved_tail += u64::from(publish);
    }

    /// A fire that never reached the engine gives its moves back, whichever
    /// fire reserved after it.
    pub fn release_device_moves(&mut self, consume: bool, publish: bool) {
        self.device_reserved_head -= u64::from(consume);
        self.device_reserved_tail -= u64::from(publish);
    }

    /// The cells the host has taken.
    #[must_use]
    pub fn taken(&self) -> u64 {
        self.taken
    }

    #[cfg(test)]
    pub(crate) fn set_taken(&mut self, taken: u64) {
        self.taken = taken;
    }

    /// The cell the newest fire reserved to publish, counted from the
    /// ring's first (`None`: none has).
    #[must_use]
    pub fn last_published(&self) -> Option<u64> {
        self.device_reserved_tail.checked_sub(1)
    }

    pub fn reader_wait_state(&self) -> Option<(Arc<ChannelEndpoint>, u64)> {
        Some((self.endpoint.clone()?, self.reader.as_ref()?.copied_tail))
    }

    pub fn writer_wait_state(&self) -> Option<(Arc<ChannelEndpoint>, u64)> {
        let endpoint = self.endpoint.clone()?;
        let binding = &endpoint.registered().binding;
        let head = load_word(binding.memory.words(), binding.head_word_index as usize);
        Some((endpoint, head))
    }

    pub fn attach_endpoint(&mut self, endpoint: Arc<ChannelEndpoint>) -> Result<(), String> {
        let binding = &endpoint.registered().binding;
        if binding.channel_id != self.global_id {
            return Err(format!(
                "channel {} received endpoint {}",
                self.global_id, binding.channel_id
            ));
        }
        if let Some(existing) = &self.endpoint {
            if !Arc::ptr_eq(existing, &endpoint) {
                return Err(format!(
                    "channel {} endpoint already registered",
                    self.global_id
                ));
            }
            return Ok(());
        }
        if self.role == Some(HostRole::Reader) {
            self.attach_reader_mirror(
                0,
                Arc::clone(&binding.memory),
                binding.cell_bytes,
                binding.capacity,
                0,
                binding.head_word_index,
                binding.tail_word_index,
                binding.poison_word_index,
                binding.closed_word_index,
            )?;
        }
        self.endpoint = Some(endpoint);
        if self.role == Some(HostRole::Writer)
            && let Err(error) = self.flush_writer_staging()
        {
            return Err(format!(
                "channel {}: staging flush: {error}",
                self.global_id
            ));
        }
        Ok(())
    }

    pub fn put_ref(&mut self, native: &[u8]) -> Result<(), ChannelError> {
        let expected = self.native_len();
        if native.len() != expected {
            return Err(ChannelError::BadLength {
                expected,
                got: native.len(),
            });
        }
        if self.readonly_sealed
            || (self.is_readonly_seeded_device() && self.taken_seed.is_some())
        {
            return Err(ChannelError::WrongRole {
                role: self.role.unwrap_or(HostRole::None),
                op: "put",
            });
        }
        if self.is_readonly_seeded_device() && !self.staged.is_empty() {
            return Err(ChannelError::SeedAlreadyStaged);
        }
        match self.role {
            None | Some(HostRole::Writer) => {}
            Some(role) => {
                if !(self.seeded && self.taken_seed.is_none()) {
                    return Err(ChannelError::WrongRole { role, op: "put" });
                }
                if !self.staged.is_empty() {
                    return Err(ChannelError::SeedAlreadyStaged);
                }
            }
        }
        if self.role == Some(HostRole::Writer)
            && !(self.seeded && self.taken_seed.is_none())
            && let Some(endpoint) = self.endpoint.clone()
        {
            debug_assert!(
                self.staged.is_empty(),
                "writer staging must flush when the endpoint attaches"
            );
            return self.write_writer_ring(&endpoint.registered().binding, native);
        }
        let consumed = self
            .endpoint
            .as_ref()
            .map(|endpoint| {
                let binding = &endpoint.registered().binding;
                load_word(binding.memory.words(), binding.head_word_index as usize)
            })
            .unwrap_or(0);
        let in_flight = self.writer_tail.saturating_sub(consumed);
        if in_flight.saturating_add(self.staged.len() as u64) >= u64::from(self.capacity) {
            return Err(ChannelError::Full);
        }
        self.staged.push_back(native.to_vec());
        Ok(())
    }

    pub fn set(&mut self, native: Vec<u8>) -> Result<(), ChannelError> {
        self.set_ref(&native)
    }

    pub fn set_ref(&mut self, native: &[u8]) -> Result<(), ChannelError> {
        let expected = self.native_len();
        if native.len() != expected {
            return Err(ChannelError::BadLength {
                expected,
                got: native.len(),
            });
        }
        if let Some(reason) = &self.poisoned {
            return Err(ChannelError::Poisoned(reason.clone()));
        }
        if self.readonly_sealed || self.role == Some(HostRole::None) {
            return Err(ChannelError::WrongRole {
                role: self.role.unwrap_or(HostRole::None),
                op: "set",
            });
        }

        if let Some(endpoint) = self.endpoint.clone() {
            let binding = &endpoint.registered().binding;
            let words = binding.memory.words();
            let poison = load_word(words, binding.poison_word_index as usize);
            if poison != 0 {
                return Err(ChannelError::Poisoned(format!(
                    "engine published poison epoch {poison}"
                )));
            }
            if load_word(words, binding.closed_word_index as usize) != 0 {
                return Err(ChannelError::Closed);
            }

            if self.role == Some(HostRole::Reader) {
                self.refresh_reader_mirrors()?;
            }
            let head = load_word(words, binding.head_word_index as usize);
            let tail = load_word(words, binding.tail_word_index as usize);
            let committed_tail = if self.role == Some(HostRole::Writer) {
                tail.saturating_sub(self.ring_host_copies.len() as u64)
            } else {
                tail
            };
            if committed_tail <= head {
                if self.role == Some(HostRole::Writer)
                    && self.seeded
                    && self.taken_seed.is_some()
                    && head == tail
                    && self.ring_host_copies.is_empty()
                {
                    if self.device_reserved_head >= self.writer_tail {
                        return Err(ChannelError::InFlight);
                    }
                    self.front_override = Some(native.to_vec());
                    return Ok(());
                }
                return Err(ChannelError::Empty);
            }
            if self.device_reserved_head > head {
                return Err(ChannelError::InFlight);
            }

            self.replace_ring_cell(binding, head, native)?;
            if self.role == Some(HostRole::Reader) {
                let front = self.produced.front_mut().ok_or(ChannelError::Empty)?;
                *front = native.to_vec();
            }
            self.front_override = Some(native.to_vec());
            return Ok(());
        }

        Err(ChannelError::Empty)
    }

    fn replace_ring_cell(
        &self,
        binding: &ChannelBinding,
        sequence: u64,
        native: &[u8],
    ) -> Result<(), ChannelError> {
        let cell_bytes = binding.cell_bytes as usize;
        let wire_len = if self.dtype == Dtype::Bool {
            native.len().div_ceil(8)
        } else {
            native.len()
        };
        if wire_len != cell_bytes && !self.row_extent {
            return Err(ChannelError::BadLength {
                expected: cell_bytes,
                got: wire_len,
            });
        }
        let cap1 = u64::from(binding.capacity).saturating_add(1);
        let offset = ((sequence % cap1) * cell_bytes as u64) as usize;
        store_wire(
            Cells::of(&*binding.memory),
            offset,
            cell_bytes,
            self.dtype,
            native,
            wire_len,
        );
        let words = binding.memory.words();
        let tail = load_word(words, binding.tail_word_index as usize);
        store_word(words, binding.tail_word_index as usize, tail);
        Ok(())
    }

    pub fn front_override(&self) -> Option<Vec<u8>> {
        self.front_override.clone()
    }

    pub fn consume_front_override(&mut self) {
        self.front_override = None;
    }

    fn write_writer_ring(
        &mut self,
        binding: &ChannelBinding,
        native: &[u8],
    ) -> Result<(), ChannelError> {
        let words = binding.memory.words();
        let poison = load_word(words, binding.poison_word_index as usize);
        if poison != 0 {
            return Err(ChannelError::Poisoned(format!(
                "engine published poison epoch {poison}"
            )));
        }
        if load_word(words, binding.closed_word_index as usize) != 0 {
            return Err(ChannelError::Closed);
        }
        let head = load_word(words, binding.head_word_index as usize);
        if self.writer_tail.saturating_sub(head) >= u64::from(self.capacity) {
            return Err(ChannelError::Full);
        }
        let cell_bytes = binding.cell_bytes as usize;
        let wire_len = if self.dtype == Dtype::Bool {
            native.len().div_ceil(8)
        } else {
            native.len()
        };
        if wire_len != cell_bytes && !self.row_extent {
            return Err(ChannelError::BadLength {
                expected: cell_bytes,
                got: wire_len,
            });
        }
        let cap1 = u64::from(binding.capacity).saturating_add(1);
        let offset = ((self.writer_tail % cap1) * cell_bytes as u64) as usize;
        store_wire(
            Cells::of(&*binding.memory),
            offset,
            cell_bytes,
            self.dtype,
            native,
            wire_len,
        );
        self.writer_tail += 1;
        store_word(words, binding.tail_word_index as usize, self.writer_tail);
        self.ring_host_copies.push_back(native.to_vec());
        Ok(())
    }

    pub fn flush_writer_staging(&mut self) -> Result<(), ChannelError> {
        if self.role != Some(HostRole::Writer) || (self.seeded && self.taken_seed.is_none()) {
            return Ok(());
        }
        let Some(endpoint) = self.endpoint.clone() else {
            return Ok(());
        };
        let binding = &endpoint.registered().binding;
        while let Some(native) = self.staged.pop_front() {
            if let Err(error) = self.write_writer_ring(binding, &native) {
                self.staged.push_front(native);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Cells the device has published that the host has not taken, as of
    /// the last `read` or `take`.
    pub fn unread_len(&self) -> usize {
        self.produced.len()
    }

    pub fn staged_len(&self) -> usize {
        self.staged.len()
    }

    pub fn writer_available_cells(&self) -> u64 {
        self.writer_tail
            .saturating_add(self.staged.len() as u64)
            .saturating_sub(self.device_reserved_head)
    }

    pub fn reader_ring_pressure(&self) -> (u64, u64) {
        let consumed = self
            .reader
            .as_ref()
            .map(|reader| load_word(reader.memory.words(), reader.head_word_index))
            .unwrap_or(0);
        (self.device_reserved_tail, consumed)
    }

    pub fn device_ring_backlog(&self) -> u64 {
        self.device_reserved_tail
            .saturating_sub(self.device_reserved_head)
    }

    pub fn has_committed_front(&self) -> bool {
        self.seeded
            || !self.staged.is_empty()
            || !self.ring_host_copies.is_empty()
            || self.front_override.is_some()
            || self.device_reserved_tail > 0
    }

    pub fn take(&mut self) -> Result<Vec<u8>, ChannelError> {
        self.refresh_reader_mirrors()?;
        if let Some(reason) = &self.poisoned {
            return Err(ChannelError::Poisoned(reason.clone()));
        }
        if let Some(role) = self.role
            && role != HostRole::Reader
        {
            return Err(ChannelError::WrongRole { role, op: "take" });
        }
        let value = self.produced.pop_front().ok_or(ChannelError::Empty)?;
        self.taken += 1;
        self.front_override = None;
        if let Some(reader) = &self.reader {
            let words = reader.memory.words();
            let head = load_word(words, reader.head_word_index);
            store_word(words, reader.head_word_index, head + 1);
        }
        Ok(value)
    }

    pub fn read(&mut self) -> Result<Vec<u8>, ChannelError> {
        self.refresh_reader_mirrors()?;
        if let Some(reason) = &self.poisoned {
            return Err(ChannelError::Poisoned(reason.clone()));
        }
        if let Some(role) = self.role
            && role != HostRole::Reader
        {
            return Err(ChannelError::WrongRole { role, op: "read" });
        }
        self.produced.front().cloned().ok_or(ChannelError::Empty)
    }

    pub fn poison(&mut self, reason: &str) {
        if self.poisoned.is_none() {
            self.poisoned = Some(reason.to_string());
        }
    }

    #[cfg(test)]
    pub fn take_seed(&mut self) -> Result<Vec<u8>, ChannelError> {
        let seed = self.staged.pop_front().ok_or(ChannelError::MissingSeed)?;
        self.taken_seed = Some(seed.clone());
        if self.is_readonly_seeded_device() {
            self.readonly_sealed = true;
        }
        Ok(seed)
    }

    /// The seed every bound pass starts from, kept once committed so later sharers bind the same.
    pub fn peek_seed(&self) -> Result<Vec<u8>, ChannelError> {
        self.taken_seed
            .clone()
            .or_else(|| self.staged.front().cloned())
            .ok_or(ChannelError::MissingSeed)
    }

    pub fn commit_seed(&mut self) {
        if self.taken_seed.is_some() {
            if self.is_readonly_seeded_device() {
                self.readonly_sealed = true;
            }
            return;
        }
        self.taken_seed = self.staged.pop_front();
        if self.is_readonly_seeded_device() {
            self.readonly_sealed = true;
        }
        if self.role != Some(HostRole::Writer) {
            return;
        }
        let Some(endpoint) = self.endpoint.clone() else {
            return;
        };
        if endpoint.registered().adopted() {
            return;
        }
        let binding = &endpoint.registered().binding;
        let words = binding.memory.words();
        if load_word(words, binding.tail_word_index as usize) == 0
            && load_word(words, binding.head_word_index as usize) == 0
        {
            store_word(words, binding.tail_word_index as usize, self.writer_tail);
            store_word(words, binding.head_word_index as usize, self.writer_tail);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_reader_mirror(
        &mut self,
        _instance_id: u64,
        memory: Arc<dyn engine::channel::MirrorMemory>,
        cell_bytes: u32,
        capacity: u32,
        _mirror_offset: u64,
        head_word_index: u32,
        tail_word_index: u32,
        poison_word_index: u32,
        closed_word_index: u32,
    ) -> Result<(), String> {
        if self.role != Some(HostRole::Reader) {
            return Err(format!(
                "channel {}: engine mirror bound to {:?}, expected Reader",
                self.global_id, self.role
            ));
        }
        if memory.words().is_empty() || Cells::of(&*memory).len() == 0 || cell_bytes == 0 {
            return Err(format!(
                "channel {}: engine returned an invalid mirror binding",
                self.global_id
            ));
        }
        if self.reader.is_some() {
            return Err(format!(
                "channel {}: endpoint mirror already attached",
                self.global_id
            ));
        }
        let native_len = self.native_len();
        let packed_bool_len = self.numel().div_ceil(8);
        let cell_bytes = cell_bytes as usize;
        if cell_bytes != native_len && !(self.dtype == Dtype::Bool && cell_bytes == packed_bool_len)
        {
            return Err(format!(
                "channel {}: mirror cell has {cell_bytes} bytes, expected {native_len}",
                self.global_id
            ));
        }
        self.reader = Some(ReaderMirror {
            memory,
            cell_bytes,
            cap1: u64::from(capacity).saturating_add(1),
            head_word_index: head_word_index as usize,
            tail_word_index: tail_word_index as usize,
            poison_word_index: poison_word_index as usize,
            closed_word_index: closed_word_index as usize,
            copied_tail: 0,
        });
        Ok(())
    }

    fn refresh_reader_mirrors(&mut self) -> Result<(), ChannelError> {
        let dtype = self.dtype;
        let numel = self.numel();
        let native_len = self.native_len();
        let mut poison_reason = None;
        let mut closed = false;
        let mut visible_tail = 0;
        if let Some(reader) = self.reader.as_ref() {
            let words = reader.memory.words();
            let poison = load_word(words, reader.poison_word_index);
            if poison != 0 {
                poison_reason = Some(format!("engine published poison epoch {poison}"));
            } else if load_word(words, reader.closed_word_index) != 0 {
                closed = true;
            } else {
                let tail = load_word(words, reader.tail_word_index);
                if tail.saturating_sub(reader.copied_tail) >= reader.cap1 {
                    poison_reason = Some(format!(
                        "channel mirror overrun (tail {tail}, copied {}, capacity {})",
                        reader.copied_tail, reader.cap1
                    ));
                } else if tail > reader.copied_tail {
                    visible_tail = tail;
                }
            }
        }
        if let Some(reason) = poison_reason {
            self.poison(&reason);
        }
        let (reader, produced) = (&mut self.reader, &mut self.produced);
        if let Some(reader) = reader {
            while reader.copied_tail < visible_tail {
                let wire = read_mirror_cell(reader, reader.copied_tail);
                produced.push_back(decode_reader_cell(dtype, numel, native_len, wire)?);
                reader.copied_tail += 1;
            }
        }
        if closed && self.produced.is_empty() && self.poisoned.is_none() {
            return Err(ChannelError::Closed);
        }
        Ok(())
    }
}

pub type BoundCells = Vec<Arc<Mutex<ChannelCell>>>;

pub struct Channel {
    pub cell: Arc<Mutex<ChannelCell>>,
    pub fires: Option<crate::pipeline::fire::PendingFires>,
}

pub fn detach_channel_close_notifications(
    resources: &mut wasmtime::component::ResourceTable,
) -> Vec<(usize, Vec<engine::ChannelId>)> {
    let mut by_engine: std::collections::BTreeMap<usize, Vec<engine::ChannelId>> =
        std::collections::BTreeMap::new();
    for entry in resources.iter_mut() {
        let Some(channel) = entry.downcast_ref::<Channel>() else {
            continue;
        };
        let Some(endpoint) = channel.cell.lock().unwrap().endpoint() else {
            continue;
        };
        let Some(channel_id) = endpoint.detach_close_notification() else {
            continue;
        };
        by_engine
            .entry(endpoint.registered().engine_id)
            .or_default()
            .push(channel_id);
    }
    by_engine.into_iter().collect()
}

pub fn staged_put_bytes(cell: &Arc<Mutex<ChannelCell>>) -> Option<Vec<u8>> {
    let c = cell.lock().unwrap();
    if c.role != Some(HostRole::Writer) {
        return None;
    }
    c.staged
        .front()
        .cloned()
        .or_else(|| c.ring_host_copies.front().cloned())
}

pub fn consume_writer_host_copy(cell: &Arc<Mutex<ChannelCell>>) {
    let mut c = cell.lock().unwrap();
    c.consume_front_override();
    if c.role != Some(HostRole::Writer) {
        return;
    }
    c.ring_host_copies.pop_front();
}

fn load_word(words: &[AtomicU64], index: usize) -> u64 {
    words[index].load(Ordering::Acquire)
}

fn store_word(words: &[AtomicU64], index: usize, value: u64) {
    words[index].store(value, Ordering::Release);
}

fn read_mirror_cell(reader: &ReaderMirror, sequence: u64) -> Vec<u8> {
    let slot = ((sequence % reader.cap1) * reader.cell_bytes as u64) as usize;
    let mut wire = vec![0; reader.cell_bytes];
    Cells::of(&*reader.memory).load(slot, &mut wire);
    wire
}

/// Writes `native` into the cell at `offset` as the wire carries it.
/// Lands `native` in the `cell_bytes` cell at `offset`: bools packed, and
/// a row-extent cell the program's row bound wide, the instance's rows cut
/// or padded to it (the host keeps them all).
fn store_wire(
    cells: Cells<'_>,
    offset: usize,
    cell_bytes: usize,
    dtype: Dtype,
    native: &[u8],
    wire_len: usize,
) {
    if dtype != Dtype::Bool {
        let rows = wire_len.min(cell_bytes);
        cells.store(offset, &native[..rows]);
        if rows < cell_bytes {
            let pad = vec![crate::pipeline::program::ROW_PAD; cell_bytes - rows];
            cells.store(offset + rows, &pad);
        }
        return;
    }
    let mut packed = [0u8; 4096];
    for (at, bits) in (offset..)
        .step_by(packed.len())
        .zip(native.chunks(8 * packed.len()))
    {
        let packed = &mut packed[..bits.len().div_ceil(8)];
        pack_bool_into(bits, packed);
        cells.store(at, packed);
    }
}

fn decode_reader_cell(
    dtype: Dtype,
    numel: usize,
    native_len: usize,
    wire: Vec<u8>,
) -> Result<Vec<u8>, ChannelError> {
    let native = if dtype == Dtype::Bool {
        if wire.len() == native_len {
            wire.into_iter().map(|byte| u8::from(byte != 0)).collect()
        } else {
            unpack_bool(&wire, numel)
        }
    } else {
        wire
    };
    if native.len() != native_len {
        return Err(ChannelError::BadLength {
            expected: native_len,
            got: native.len(),
        });
    }
    Ok(native)
}

#[cfg(test)]
pub fn pack_bool(native: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; native.len().div_ceil(8)];
    pack_bool_into(native, &mut out);
    out
}

pub fn pack_bool_into(native: &[u8], out: &mut [u8]) {
    out.fill(0);
    for (i, &b) in native.iter().enumerate() {
        if b != 0 {
            out[i / 8] |= 1 << (i % 8);
        }
    }
}

pub fn unpack_bool(wire: &[u8], numel: usize) -> Vec<u8> {
    (0..numel)
        .map(|i| {
            let byte = wire.get(i / 8).copied().unwrap_or(0);
            (byte >> (i % 8)) & 1
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use eta_ir::container::{ChanDType, ChannelDecl};
    use eta_ir::types::{Dtype, Shape};

    fn decl(shape: Shape, dtype: Dtype, role: HostRole, seeded: bool) -> ChannelDecl {
        ChannelDecl {
            shape,
            dtype: ChanDType::Concrete(dtype),
            capacity: 1,
            host_role: role,
            seeded,
        }
    }

    fn bound() -> BoundCells {
        let mk = |shape: Vec<u32>, dtype, d: &ChannelDecl| {
            let mut c = ChannelCell::new(shape, dtype, 1);
            c.matches_decl(d).unwrap();
            c.bind(d);
            Arc::new(Mutex::new(c))
        };
        vec![
            mk(
                vec![8],
                Dtype::Bool,
                &decl(Shape::vector(8), Dtype::Bool, HostRole::Writer, false),
            ),
            mk(
                vec![1],
                Dtype::I32,
                &decl(Shape::vector(1), Dtype::I32, HostRole::Reader, false),
            ),
            mk(
                vec![1],
                Dtype::I32,
                &decl(Shape::vector(1), Dtype::I32, HostRole::None, true),
            ),
        ]
    }

    fn publish_wire(cell: &Arc<Mutex<ChannelCell>>, wire: &[u8]) {
        let capacity = cell.lock().unwrap().capacity;
        let mirror = crate::engine::channel::HostRing::new(wire.len() as u32, capacity)
            .binding(engine::ChannelId(0))
            .memory;
        Cells::of(&*mirror).store(0, wire);
        let words = mirror.words();
        cell.lock()
            .unwrap()
            .attach_reader_mirror(
                0,
                Arc::clone(&mirror),
                wire.len() as u32,
                capacity,
                0,
                0,
                1,
                2,
                3,
            )
            .unwrap();
        words[1].store(1, Ordering::Release);
    }

    #[test]
    fn channel_every_case() {
        prebind_put_stages_and_seed_pops();
        set_empty_and_errors_without_changing_staging();
        bind_validates_constructor_geometry();
        writer_put_reader_take_roundtrip();
        packed_bool_mirror_decodes_to_native_bytes();
        passes_share_a_seeded_channel_none_writes();
    }

    fn passes_share_a_seeded_channel_none_writes() {
        let seeded = decl(Shape::vector(1), Dtype::I32, HostRole::None, true);
        let mut c = ChannelCell::new(vec![1], Dtype::I32, 1);
        c.put_ref(&7i32.to_le_bytes()).unwrap();
        c.attach(1, &seeded, false, None).unwrap();
        c.commit_seed();
        c.attach(2, &seeded, false, None).unwrap();
        assert_eq!(
            c.peek_seed().unwrap(),
            7i32.to_le_bytes().to_vec(),
            "a later pass binds the committed seed"
        );
        assert!(
            c.validate_attachment(&seeded, true, None).is_err(),
            "a pass that takes or puts it does not join"
        );
        let writer = decl(Shape::vector(1), Dtype::I32, HostRole::Writer, true);
        assert!(
            c.validate_attachment(&writer, false, None).is_err(),
            "every pass declares the same host role"
        );

        let mut w = ChannelCell::new(vec![1], Dtype::I32, 1);
        w.attach(1, &seeded, true, None).unwrap();
        assert!(
            w.validate_attachment(&seeded, false, None).is_err(),
            "a pass already writes it"
        );
        w.detach(1);
        assert!(w.validate_attachment(&seeded, true, None).is_ok());
    }

    fn prebind_put_stages_and_seed_pops() {
        let mut c = ChannelCell::new(vec![1], Dtype::I32, 1);
        c.put_ref(&7i32.to_le_bytes()).unwrap();
        c.bind(&decl(Shape::vector(1), Dtype::I32, HostRole::None, true));
        assert_eq!(c.take_seed().unwrap(), 7i32.to_le_bytes().to_vec());
        assert!(c.taken_seed.is_some());
        assert_eq!(
            c.put_ref(&9i32.to_le_bytes()).unwrap_err(),
            ChannelError::WrongRole {
                role: HostRole::None,
                op: "put"
            }
        );
        let mut m = ChannelCell::new(vec![1], Dtype::I32, 1);
        m.bind(&decl(Shape::vector(1), Dtype::I32, HostRole::None, true));
        assert_eq!(m.take_seed().unwrap_err(), ChannelError::MissingSeed);
    }

    fn set_empty_and_errors_without_changing_staging() {
        let mut cell = ChannelCell::new(vec![1], Dtype::I32, 2);
        assert_eq!(
            cell.set(1i32.to_le_bytes().to_vec()).unwrap_err(),
            ChannelError::Empty
        );

        cell.put_ref(&1i32.to_le_bytes()).unwrap();
        cell.put_ref(&2i32.to_le_bytes()).unwrap();
        assert_eq!(
            cell.put_ref(&3i32.to_le_bytes()).unwrap_err(),
            ChannelError::Full
        );
        assert_eq!(
            cell.set(7i32.to_le_bytes().to_vec()).unwrap_err(),
            ChannelError::Empty,
            "pre-bind puts are staged, not a committed front"
        );
        assert_eq!(cell.staged.len(), 2, "set never changes staged occupancy");
        assert_eq!(cell.staged[0], 1i32.to_le_bytes());
        assert_eq!(cell.staged[1], 2i32.to_le_bytes());
        assert_eq!(
            cell.set(vec![0]).unwrap_err(),
            ChannelError::BadLength {
                expected: 4,
                got: 1
            }
        );
        cell.poison("test failure");
        assert_eq!(
            cell.set(3i32.to_le_bytes().to_vec()).unwrap_err(),
            ChannelError::Poisoned("test failure".into())
        );
    }

    fn bind_validates_constructor_geometry() {
        let c = ChannelCell::new(vec![2, 3], Dtype::U32, 1);
        assert!(
            c.matches_decl(&decl(
                Shape::matrix(2, 3),
                Dtype::U32,
                HostRole::None,
                false
            ))
            .is_ok()
        );
        assert!(
            c.matches_decl(&decl(Shape::vector(6), Dtype::U32, HostRole::None, false))
                .is_err()
        );
        assert!(
            c.matches_decl(&decl(
                Shape::matrix(2, 3),
                Dtype::I32,
                HostRole::None,
                false
            ))
            .is_err()
        );
    }

    fn writer_put_reader_take_roundtrip() {
        let cells = bound();
        assert_eq!(
            cells[1].lock().unwrap().take().unwrap_err(),
            ChannelError::Empty
        );
        publish_wire(&cells[1], &5i32.to_le_bytes());
        assert_eq!(
            cells[1].lock().unwrap().read().unwrap(),
            5i32.to_le_bytes().to_vec(),
            "read peeks"
        );
        assert_eq!(
            cells[1].lock().unwrap().take().unwrap(),
            5i32.to_le_bytes().to_vec(),
            "take consumes"
        );
        assert_eq!(cells[1].lock().unwrap().taken(), 1, "and counts the take");
        assert_eq!(
            cells[1].lock().unwrap().take().unwrap_err(),
            ChannelError::Empty
        );
    }

    fn packed_bool_mirror_decodes_to_native_bytes() {
        let mut cell = ChannelCell::new(vec![10], Dtype::Bool, 1);
        cell.bind(&decl(
            Shape::vector(10),
            Dtype::Bool,
            HostRole::Reader,
            false,
        ));
        let cell = Arc::new(Mutex::new(cell));
        let native = vec![1, 0, 0, 1, 1, 0, 1, 0, 1, 1];
        publish_wire(&cell, &pack_bool(&native));
        assert_eq!(cell.lock().unwrap().take().unwrap(), native);
    }

    #[test]
    fn only_device_only_seeded_channels_are_readonly_shareable() {
        // Pure adapter planes declared `seeded: true, host_role: HostRole::None`
        // with `writes = false` are shareable across pipelines.
        let mut dev_cell = ChannelCell::new(vec![4], Dtype::F32, 1);
        let dev_d = decl(Shape::vector(4), Dtype::F32, HostRole::None, true);
        dev_cell.attach(1, &dev_d, false, None).unwrap();
        assert!(dev_cell.is_readonly_seeded_device());
        dev_cell.attach(2, &dev_d, false, None).unwrap();
        assert!(dev_cell.is_readonly_seeded_device());

        // Value-holding seeded `HostRole::Writer` channels are NOT device-only
        // shareable (they stay single-pipeline and host-updatable via `set()`).
        let mut writer_cell = ChannelCell::new(vec![4], Dtype::F32, 1);
        let writer_d = decl(Shape::vector(4), Dtype::F32, HostRole::Writer, true);
        writer_cell.attach(1, &writer_d, false, None).unwrap();
        assert!(!writer_cell.is_readonly_seeded_device());

        // A pass-written or host-reader channel must NOT bypass pipeline wiring.
        let mut rw_cell = ChannelCell::new(vec![4], Dtype::F32, 1);
        rw_cell.attach(1, &dev_d, true, None).unwrap();
        assert!(!rw_cell.is_readonly_seeded_device());

        let mut reader_cell = ChannelCell::new(vec![4], Dtype::F32, 1);
        let r_d = decl(Shape::vector(4), Dtype::F32, HostRole::Reader, true);
        reader_cell.attach(1, &r_d, false, None).unwrap();
        assert!(!reader_cell.is_readonly_seeded_device());
    }

    #[test]
    fn readonly_seeded_device_channel_rejects_put_and_set_after_seed() {
        let mut cell = ChannelCell::new(vec![1], Dtype::I32, 1);
        let d = decl(Shape::vector(1), Dtype::I32, HostRole::None, true);
        // Initial pre-bind seed put succeeds.
        cell.put_ref(&7i32.to_le_bytes()).unwrap();
        cell.attach(1, &d, false, None).unwrap();
        assert!(cell.is_readonly_seeded_device());
        // Even before commit_seed, a second put onto a read-only seeded device channel is rejected.
        assert_eq!(
            cell.put_ref(&8i32.to_le_bytes()).unwrap_err(),
            ChannelError::SeedAlreadyStaged
        );
        // After commit_seed, both put_ref and set_ref are permanently rejected.
        cell.commit_seed();
        assert_eq!(
            cell.put_ref(&9i32.to_le_bytes()).unwrap_err(),
            ChannelError::WrongRole {
                role: HostRole::None,
                op: "put"
            }
        );
        assert_eq!(
            cell.set_ref(&9i32.to_le_bytes()).unwrap_err(),
            ChannelError::WrongRole {
                role: HostRole::None,
                op: "set"
            }
        );
    }

    #[test]
    fn single_pipeline_seeded_writer_channel_still_allows_set_front_override() {
        // Value-holding seeded `HostRole::Writer` channel (e.g. a runtime-updated
        // temperature/control channel) must NOT be sealed and must keep `set()`'s
        // `front_override` path working after `commit_seed()`.
        let mut cell = ChannelCell::new(vec![1], Dtype::I32, 1);
        let d = decl(Shape::vector(1), Dtype::I32, HostRole::Writer, true);
        cell.put_ref(&7i32.to_le_bytes()).unwrap();
        cell.attach(1, &d, false, None).unwrap();
        assert!(!cell.is_readonly_seeded_device());

        let endpoint = Arc::new(crate::engine::channel::ChannelEndpoint::new(
            crate::engine::channel::RegisteredChannel::new(0, cell.global_id, 4, 1, 0, 0),
        ));
        cell.attach_endpoint(endpoint).unwrap();
        cell.commit_seed();

        // Engine ring has head == tail == 0 and no pending host copies: `set()` takes
        // the `front_override` path at `channel.rs:488-500`.
        cell.set(42i32.to_le_bytes().to_vec())
            .expect("host set() on value-holding seeded Writer channel must succeed");
        assert_eq!(cell.front_override(), Some(42i32.to_le_bytes().to_vec()));
    }
}
