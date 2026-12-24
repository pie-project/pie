//! Host-interpreted Eta guest plane for `backend-cpu` (Stage `P-1`, TP Rank 0 only).
//!
//! Uses `eta-exec`'s deterministic host interpreter (`eta_exec::Interpreted`) so
//! `backend-cpu` can execute real Inferlets (standard samplers, the drivers,
//! `text-completion`, `chat`) across `PP x TP` shard meshes without a GPU.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use engine::channel::{ChannelId, ChannelRegistration, HostMirror, RegisteredChannel};
use engine::error::{Error, Result};
use engine::program::{BoundInstance, InstanceBinding, InstanceId, ProgramId, ProgramRegistration};
use eta_exec::{
    ChannelState, ExecPlan, HostOp, InterpInstance, Interpreted, PassInputs, StepOutcome, Value,
};
use eta_ir::registry::{GeometryClass, Port, Stage};

struct Instance {
    program: ProgramId,
    geometry: GeometryClass,
    plan: Arc<ExecPlan>,
    inst: InterpInstance,
    poisoned: Arc<AtomicBool>,
}

impl Instance {
    fn host(&mut self) -> &InterpInstance {
        if self.poisoned.load(Ordering::Acquire) {
            self.inst.poisoned = true;
        }
        &self.inst
    }
}

/// Host Eta program & channel plane owned solely by Stage `P-1` Rank 0 (`owns_eta`).
#[derive(Default)]
pub(crate) struct GuestPlane {
    programs: BTreeMap<ProgramId, Arc<ExecPlan>>,
    channels: BTreeMap<ChannelId, Arc<ChannelState>>,
    instances: BTreeMap<InstanceId, Instance>,
    next_program: u64,
    next_instance: u64,
    live: engine::live::Live,
}

impl GuestPlane {
    pub(crate) fn register(&mut self, registration: &ProgramRegistration) -> Result<ProgramId> {
        let hash = registration.program_hash;
        let plan =
            eta_exec::adopt_launch_package(registration.launch.clone()).map_err(|error| {
                Error::Program(format!("program 0x{hash:016x} does not adopt: {error}"))
            })?;
        if !plan.executable {
            return Err(Error::Program(format!(
                "program 0x{hash:016x} calls a semantic boundary cpu backend does not implement: {}",
                plan.reject_reason.as_deref().unwrap_or("no reason given")
            )));
        }
        self.next_program += 1;
        let id = ProgramId(self.next_program);
        self.programs.insert(id, Arc::new(plan));
        Ok(id)
    }

    pub(crate) fn prewarm(&mut self, registrations: &[ProgramRegistration]) -> Result<()> {
        for reg in registrations {
            let _ = eta_exec::adopt_launch_package(reg.launch.clone()).map_err(|error| {
                Error::Program(format!(
                    "prewarm program 0x{:016x}: {error}",
                    reg.program_hash
                ))
            })?;
        }
        Ok(())
    }

    pub(crate) fn close_program(&mut self, id: ProgramId) -> Result<()> {
        if self.instances.values().any(|inst| inst.program == id) {
            return Err(Error::Program(format!(
                "program {id} still has an instance bound"
            )));
        }
        self.programs.remove(&id).ok_or(Error::Closed {
            what: "program",
            id: id.0,
        })?;
        Ok(())
    }

    pub(crate) fn open_channel(
        &mut self,
        registration: &ChannelRegistration,
    ) -> Result<RegisteredChannel> {
        if self.channels.contains_key(&registration.id) {
            return Err(Error::Program(format!(
                "channel {} is already registered",
                registration.id
            )));
        }
        let numel = numel_of(&registration.shape);
        let ring = Arc::new(ChannelState::host(
            eta_exec::concrete_dtype(registration.dtype),
            numel,
            registration.capacity.max(1) as usize,
        ));
        let mirror = (registration.host_role != eta_ir::container::HostRole::None
            && registration.capacity > 0)
            .then(|| HostMirror {
                memory: ring.clone(),
                cell_bytes: u32::try_from(ring.cell_bytes()).unwrap_or(u32::MAX),
                capacity: registration.capacity,
            });
        self.channels.insert(registration.id, ring);
        Ok(RegisteredChannel {
            id: registration.id,
            reader_wait_id: 0,
            writer_wait_id: 0,
            mirror,
        })
    }

    pub(crate) fn close_channel(&mut self, id: ChannelId) -> Result<()> {
        self.channels.remove(&id).ok_or(Error::Closed {
            what: "channel",
            id: id.0,
        })?;
        Ok(())
    }

    pub(crate) fn bind(&mut self, binding: &InstanceBinding) -> Result<BoundInstance> {
        let plan = self
            .programs
            .get(&binding.program)
            .cloned()
            .ok_or(Error::Closed {
                what: "program",
                id: binding.program.0,
            })?;
        if !matches!(
            binding.geometry,
            GeometryClass::Host | GeometryClass::DecodeEnvelope
        ) {
            return Err(Error::Program(format!(
                "cpu backend binds Host or DecodeEnvelope, not {:?}",
                binding.geometry
            )));
        }
        let declared = plan.package.channels.len();
        if binding.channels.len() != declared {
            return Err(Error::Program(format!(
                "program {} declares {declared} channel(s); bind names {}",
                binding.program,
                binding.channels.len()
            )));
        }
        let mut externs = BTreeMap::new();
        for (dense, id) in binding.channels.iter().enumerate() {
            if let Some(ring) = self.channels.get(id) {
                externs.insert(dense as u32, Arc::clone(ring));
            }
        }
        let mut seeds = BTreeMap::new();
        for seed in &binding.seeds {
            let decl = plan
                .package
                .channels
                .get(seed.channel as usize)
                .ok_or_else(|| {
                    Error::Program(format!(
                        "seed names channel {}, past {declared} declared",
                        seed.channel
                    ))
                })?;
            let value = decode(&seed.bytes, decl.dtype, &decl.shape).ok_or_else(|| {
                Error::Program(format!(
                    "seed for channel {} is {} byte(s), not one cell of {:?}{:?}",
                    seed.channel,
                    seed.bytes.len(),
                    decl.dtype,
                    decl.shape
                ))
            })?;
            seeds.insert(seed.channel, value);
        }
        let inst = eta_exec::make_host_instance(&plan, &externs, &seeds);
        self.next_instance += 1;
        let id = InstanceId(self.next_instance);
        self.instances.insert(
            id,
            Instance {
                program: binding.program,
                geometry: binding.geometry,
                plan,
                inst,
                poisoned: Arc::new(AtomicBool::new(false)),
            },
        );
        Ok(BoundInstance {
            id,
            program: binding.program,
            geometry: binding.geometry,
            standing_guest_bytes: 0,
        })
    }

    pub(crate) fn close_instance(&mut self, id: InstanceId) -> Result<u64> {
        self.instances.remove(&id).ok_or(Error::Closed {
            what: "instance",
            id: id.0,
        })?;
        Ok(0)
    }

    pub(crate) fn publish(
        &mut self,
        instance: InstanceId,
        channel: u32,
        cell: &[u8],
    ) -> Result<bool> {
        let seat = self.instances.get_mut(&instance).ok_or(Error::Closed {
            what: "instance",
            id: instance.0,
        })?;
        let decl = seat
            .plan
            .package
            .channels
            .get(channel as usize)
            .ok_or_else(|| {
                Error::Program(format!("instance {instance} carries no channel {channel}"))
            })?;
        let value = decode(cell, decl.dtype, &decl.shape).ok_or_else(|| {
            Error::Program(format!(
                "channel {channel}: {}-byte cell for {:?}{:?}",
                cell.len(),
                decl.dtype,
                decl.shape
            ))
        })?;
        let plan = Arc::clone(&seat.plan);
        match eta_exec::host_put(seat.host(), &plan, channel, &value) {
            HostOp::Ok => Ok(true),
            HostOp::WouldBlock => Ok(false),
            HostOp::Poisoned => Err(Error::Program(format!("instance {instance} is poisoned"))),
            HostOp::WrongRole => Err(Error::Program(format!(
                "channel {channel} of instance {instance} is not host-written"
            ))),
            HostOp::TypeMismatch => Err(Error::Program(format!(
                "channel {channel} of instance {instance}: cell dtype or shape mismatch"
            ))),
        }
    }

    /// The oldest cell guest input channel `id` holds, as `f32`s: what a
    /// lane feeding it reads at this fire.
    pub(crate) fn input_values(&self, id: ChannelId) -> Result<Vec<f32>> {
        let ring = self.channels.get(&id).ok_or_else(|| {
            Error::Program(format!(
                "a guest input feed names channel {id}, which no instance here carries"
            ))
        })?;
        if ring.is_empty() {
            return Err(Error::Program(format!(
                "guest input channel {id} holds no cell; publish one before the fire that \
                 reads it"
            )));
        }
        Ok(match ring.front() {
            Value::F32(v) => v,
            Value::Bf16(v) => v
                .into_iter()
                .map(|bits| f32::from_bits(u32::from(bits) << 16))
                .collect(),
            Value::I32(v) => v.into_iter().map(|x| x as f32).collect(),
            Value::U32(v) => v.into_iter().map(|x| x as f32).collect(),
            Value::Bool(v) => v.into_iter().map(|x| f32::from(u8::from(x))).collect(),
        })
    }

    pub(crate) fn take(&mut self, instance: InstanceId, channel: u32) -> Result<Option<Vec<u8>>> {
        let seat = self.instances.get_mut(&instance).ok_or(Error::Closed {
            what: "instance",
            id: instance.0,
        })?;
        if channel as usize >= seat.plan.package.channels.len() {
            return Err(Error::Program(format!(
                "instance {instance} carries no channel {channel}"
            )));
        }
        let plan = Arc::clone(&seat.plan);
        match eta_exec::host_take(seat.host(), &plan, channel) {
            (HostOp::Ok, Some(value)) => {
                let mut bytes = vec![0u8; eta_exec::wire_cell_bytes(value.dtype(), value.len())];
                eta_exec::encode_wire(&value, &mut bytes);
                Ok(Some(bytes))
            }
            (HostOp::Ok, None) | (HostOp::WouldBlock, _) => Ok(None),
            (HostOp::Poisoned, _) => {
                Err(Error::Program(format!("instance {instance} is poisoned")))
            }
            (HostOp::WrongRole, _) => Err(Error::Program(format!(
                "channel {channel} of instance {instance} is not host-read"
            ))),
            (HostOp::TypeMismatch, _) => Err(Error::Program(format!(
                "channel {channel} of instance {instance}: cell dtype mismatch"
            ))),
        }
    }

    pub(crate) fn envelope_tokens(
        &self,
        instance: InstanceId,
        rows: usize,
        lane_at: usize,
    ) -> Result<Option<Vec<u32>>> {
        let seat = self.instances.get(&instance).ok_or(Error::Closed {
            what: "instance",
            id: instance.0,
        })?;
        if !seat.geometry.ports().contains(Port::EmbedTokens) {
            return Ok(None);
        }
        let binding = seat
            .plan
            .package
            .ports
            .iter()
            .find(|b| b.port == Port::EmbedTokens && !b.is_const)
            .ok_or_else(|| {
                Error::Program(format!(
                    "instance {instance} is bound in {:?} with no `embed_tokens` channel",
                    seat.geometry
                ))
            })?;
        let ring = &seat.inst.channels[binding.channel as usize];
        if ring.is_empty() {
            return Err(Error::Program(format!(
                "instance {instance}: `embed_tokens` ring is empty at fire"
            )));
        }
        let ids: Vec<u32> = match ring.front() {
            Value::U32(ids) => ids,
            Value::I32(ids) => ids.into_iter().map(|id| id as u32).collect(),
            other => {
                return Err(Error::Program(format!(
                    "instance {instance}: `embed_tokens` holds {:?}, not integer tokens",
                    other.dtype()
                )));
            }
        };
        let start = lane_at.saturating_mul(rows);
        let end = start.saturating_add(rows);
        if end > ids.len() {
            return Err(Error::Program(format!(
                "instance {instance}: `embed_tokens` has {} token(s), need {end}",
                ids.len()
            )));
        }
        Ok(Some(ids[start..end].to_vec()))
    }

    pub(crate) fn prologue_runs(&self, instance: InstanceId) -> bool {
        self.instances
            .get(&instance)
            .is_some_and(|seat| seat.plan.prologue_runs())
    }

    pub(crate) fn outputs_of(&self, instance: InstanceId) -> Vec<(String, u32)> {
        self.instances.get(&instance).map_or_else(Vec::new, |seat| {
            seat.plan
                .outputs()
                .into_iter()
                .map(|(name, lane)| (name.to_string(), lane))
                .collect()
        })
    }

    pub(crate) fn fire_interpreted(
        &mut self,
        instance: InstanceId,
        outputs: &[(String, u32, Value)],
        at: Stage,
    ) -> Result<()> {
        let seat = self.instances.get_mut(&instance).ok_or(Error::Closed {
            what: "instance",
            id: instance.0,
        })?;
        let inputs = PassInputs { outputs };
        let outcome =
            eta_exec::step_with(&mut seat.inst, &seat.plan, &inputs, &mut Interpreted, at);
        self.live.tally(engine::live::Tally::Fallback, 1);
        let program = seat.program;
        match outcome {
            StepOutcome::Committed => Ok(()),
            StepOutcome::Blocked(channel) => {
                seat.poisoned.store(true, Ordering::Release);
                Err(Error::Program(format!(
                    "instance {instance} (program {program}) blocked on channel {channel}"
                )))
            }
            StepOutcome::Faulted(why) => {
                seat.poisoned.store(true, Ordering::Release);
                Err(Error::Program(format!(
                    "instance {instance} (program {program}) faulted: {why}"
                )))
            }
        }
    }

    #[must_use]
    pub(crate) fn live(&self) -> engine::live::Live {
        self.live.clone()
    }
}

fn numel_of(shape: &[u32]) -> usize {
    shape.iter().map(|&d| d as usize).product::<usize>().max(1)
}

fn decode(bytes: &[u8], dtype: eta_ir::container::ChanDType, shape: &[u32]) -> Option<Value> {
    use eta_ir::types::Dtype;
    let dtype = eta_exec::concrete_dtype(dtype);
    let numel = numel_of(shape);
    if bytes.len() != eta_exec::wire_cell_bytes(dtype, numel) {
        return None;
    }
    let words = || {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| [c[0], c[1], c[2], c[3]])
    };
    Some(match dtype {
        Dtype::Bool => Value::Bool(
            (0..numel)
                .map(|j| (bytes[j / 8] >> (j % 8)) & 1 != 0)
                .collect(),
        ),
        Dtype::I32 => Value::I32(words().map(i32::from_le_bytes).collect()),
        Dtype::U32 => Value::U32(words().map(u32::from_le_bytes).collect()),
        Dtype::F32 => Value::F32(words().map(f32::from_le_bytes).collect()),
        _ => return None,
    })
}
