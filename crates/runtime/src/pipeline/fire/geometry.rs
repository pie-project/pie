use eta_compiler::eval::pareval::GeometryTaint;
use eta_ir::container::{ChanDType, PortSource, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{Port, PortMask};
use eta_ir::types::Dtype;
use grammar::brle::RunMask;

#[cfg(test)]
pub fn classify_decode_envelope(
    container: &TraceContainer,
    taint: &GeometryTaint,
) -> Result<Option<PortMask>, String> {
    classify_decode_envelope_why(container, taint, &mut String::new())
}

/// Tokens (and mask, fold and positions) are the device's; where rows land
/// stays the host's.
pub fn classify_decode_envelope_why(
    container: &TraceContainer,
    taint: &GeometryTaint,
    why: &mut String,
) -> Result<Option<PortMask>, String> {
    let mut decline = |reason: String| -> Result<Option<PortMask>, String> {
        *why = reason;
        Ok(None)
    };
    if !container.externs.is_empty() {
        return decline(format!(
            "the trace has {} extern(s); the class is closed traces only",
            container.externs.len()
        ));
    }
    let channel_for = |port| {
        container
            .ports
            .iter()
            .find_map(|binding| (binding.port == port).then_some(&binding.source))
    };
    let channel_index = |port| match channel_for(port) {
        Some(PortSource::Channel(channel)) => Some(*channel as usize),
        _ => None,
    };
    let device = |port| taint.device_dependent_ports.contains(&port);
    if device(Port::Slots) || device(Port::KvLen) {
        return decline(
            "where its rows land or what they read is computed on the device".to_string(),
        );
    }
    if channel_for(Port::KvLen).is_some() && channel_for(Port::AttnMask).is_some() {
        return decline(
            "it states a read extent beside an attention mask; a lane the host places reads \
             up to its last row"
                .to_string(),
        );
    }
    let Some(token_channel) = channel_index(Port::EmbedTokens) else {
        return decline("EmbedTokens is not bound to a channel".to_string());
    };
    let puts_channel = |channel: usize| {
        container.stages.iter().any(|stage| {
            stage
                .ops
                .iter()
                .any(|op| matches!(op, Op::ChanPut { chan, .. } if *chan as usize == channel))
        })
    };
    let loop_carried = puts_channel(token_channel);
    let token = container
        .channels
        .get(token_channel)
        .ok_or_else(|| "decode envelope token channel is out of range".to_string())?;
    if !token.seeded && !loop_carried {
        return decline("the token channel is neither seeded nor loop-carried".to_string());
    }
    let token_dims = token.shape.dims();
    if token_dims.len() != 1
        || token_dims[0] == 0
        || !matches!(
            token.dtype,
            ChanDType::Concrete(Dtype::I32) | ChanDType::Concrete(Dtype::U32)
        )
    {
        return Err("decode envelope tokens must be a non-empty i32/u32 vector".to_string());
    }
    let token_count = token_dims[0];
    let qo_indptr = match channel_for(Port::EmbedIndptr) {
        None => vec![0, token_count],
        Some(PortSource::Const { dtype, shape, data })
            if *dtype == Dtype::U32 && shape.dims().len() == 1 =>
        {
            if data.len() % 4 != 0 {
                return Err("decode envelope EmbedIndptr has a partial u32".to_string());
            }
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| u32::from_le_bytes(*bytes))
                .collect()
        }
        Some(PortSource::Channel(channel)) => {
            let declaration = container
                .channels
                .get(*channel as usize)
                .ok_or_else(|| "decode envelope EmbedIndptr channel is out of range".to_string())?;
            let dims = declaration.shape.dims();
            if dims.len() != 1
                || dims[0] < 2
                || dims[0] > token_count + 1
                || !matches!(declaration.dtype, ChanDType::Concrete(Dtype::U32))
            {
                return Err(format!(
                    "decode envelope EmbedIndptr channel must be a [lanes + 1] u32 vector with \
                     at most {token_count} lane(s)"
                ));
            }
            if dims[0] == token_count + 1 {
                (0..=token_count).collect()
            } else if declaration.seeded && !puts_channel(*channel as usize) {
                if dims[0] == 2 {
                    vec![0, token_count]
                } else {
                    Vec::new()
                }
            } else {
                return Err(
                    "decode envelope EmbedIndptr put by a stage must declare one token per lane"
                        .to_string(),
                );
            }
        }
        Some(_) => {
            return Err("decode envelope EmbedIndptr must be a u32 vector".to_string());
        }
    };
    if !qo_indptr.is_empty()
        && (qo_indptr.len() < 2
            || qo_indptr[0] != 0
            || qo_indptr.last().copied() != Some(token_count)
            || qo_indptr.windows(2).any(|pair| pair[1] <= pair[0]))
    {
        return Err(
            "decode envelope EmbedIndptr must cut the tokens into non-empty lanes, in order"
                .to_string(),
        );
    }
    let lane_count = match channel_for(Port::EmbedIndptr) {
        Some(PortSource::Channel(channel)) => {
            container.channels[*channel as usize].shape.dims()[0] - 1
        }
        _ => (qo_indptr.len() - 1) as u32,
    };
    let device_positions = device(Port::Positions);
    if device_positions {
        if channel_for(Port::Slots).is_none() {
            return decline(
                "its positions are computed on the device and it states no slots, so they \
                 are where its rows land"
                    .to_string(),
            );
        }
        let declaration = container
            .channels
            .get(channel_index(Port::Positions).unwrap_or(usize::MAX))
            .ok_or_else(|| "decode envelope position channel is out of range".to_string())?;
        if declaration.shape.dims() != [token_count]
            || !matches!(declaration.dtype, ChanDType::Concrete(Dtype::U32))
        {
            return Err(format!(
                "device-carried positions must be a [{token_count}] u32 vector"
            ));
        }
    }
    let device_fold = device(Port::Fold);
    if device_fold {
        let declaration = container
            .channels
            .get(channel_index(Port::Fold).unwrap_or(usize::MAX))
            .ok_or_else(|| "decode envelope fold channel is out of range".to_string())?;
        let dims = declaration.shape.dims();
        if !(dims == [lane_count] || dims == [1])
            || !matches!(
                declaration.dtype,
                ChanDType::Concrete(Dtype::U32) | ChanDType::Concrete(Dtype::I32)
            )
        {
            return Err(format!(
                "a fold computed on the device must be a [{lane_count}] (or [1]) u32/i32 vector"
            ));
        }
    }
    let device_mask = device(Port::AttnMask);
    if device_mask {
        let declaration = container
            .channels
            .get(channel_index(Port::AttnMask).unwrap_or(usize::MAX))
            .ok_or_else(|| "decode envelope mask channel is out of range".to_string())?;
        if !matches!(declaration.dtype, ChanDType::Concrete(Dtype::Bool)) {
            return Err("device attention mask must be a bool channel".to_string());
        }
        let dims = declaration.shape.dims();
        let rows_per_fire = match dims {
            [rows, keys] if *keys > 0 => *rows,
            [keys] if *keys > 0 => 1,
            _ => {
                return decline(format!(
                    "a device attention mask is a [tokens, keys] (or [keys]) bool channel; \
                     this one is {dims:?}"
                ));
            }
        };
        if rows_per_fire != token_count {
            return decline(format!(
                "the device attention mask holds {rows_per_fire} row(s) and the fire embeds \
                 {token_count} token(s); one row per token"
            ));
        }
    }
    // Each beam's parent (beam search): device data beside slots the host
    // places, over which the engine keeps the beams' own page lists.
    let device_parents = device(Port::Parents);
    if device_parents {
        let declaration = container
            .channels
            .get(channel_index(Port::Parents).unwrap_or(usize::MAX))
            .ok_or_else(|| "decode envelope parents channel is out of range".to_string())?;
        if declaration.shape.dims() != [lane_count]
            || !matches!(declaration.dtype, ChanDType::Concrete(Dtype::U32))
        {
            return Err(format!(
                "a device parents channel must be a [{lane_count}] u32 vector; this one is {:?}",
                declaration.shape.dims()
            ));
        }
    } else if channel_for(Port::Parents).is_some() {
        return decline(
            "it binds parents the host derives; a beam's parent is picked on the device"
                .to_string(),
        );
    }
    if let Some(port) = taint.device_dependent_ports.iter().find(|port| {
        !matches!(
            port,
            Port::EmbedTokens | Port::Positions | Port::Fold | Port::AttnMask | Port::Parents
        )
    }) {
        return decline(format!("{port:?} is computed on the device"));
    }
    let mut required = PortMask::of(&[Port::EmbedTokens]);
    if device_positions {
        required = required.with(Port::Positions);
    }
    if device_fold {
        required = required.with(Port::Fold);
    }
    if device_mask {
        required = required.with(Port::AttnMask);
    }
    if device_parents {
        required = required.with(Port::Parents);
    }
    Ok(Some(required))
}

/// A pass whose program re-publishes its tokens and where they land in a stage.
pub fn detect_pooled_device_geometry(container: &TraceContainer) -> Option<Vec<u32>> {
    let channel_of = |port: Port| {
        container
            .ports
            .iter()
            .find_map(|binding| match &binding.source {
                PortSource::Channel(channel) if binding.port == port => Some(*channel as usize),
                _ => None,
            })
    };
    let republished = |channel: usize| {
        container.stages.iter().any(|stage| {
            stage
                .ops
                .iter()
                .any(|op| matches!(op, Op::ChanPut { chan, .. } if *chan as usize == channel))
        })
    };

    if let Some(mask) = channel_of(Port::AttnMask) {
        if !matches!(
            container.channels.get(mask)?.dtype,
            ChanDType::Concrete(Dtype::Bool)
        ) {
            return None;
        }
        if !republished(mask) {
            return None;
        }
    }
    // A port the pass's own epilogue re-publishes, or one no host can write
    // and no seed fills (unseeded, host role none): another pass of the
    // same program puts it on the device (a queue between passes).
    let device_fed = |channel: usize| {
        republished(channel)
            || container.channels.get(channel).is_some_and(|declared| {
                declared.host_role == eta_ir::container::HostRole::None && !declared.seeded
            })
    };
    let lands = channel_of(Port::Slots).or_else(|| channel_of(Port::Positions))?;
    if !device_fed(lands) || !device_fed(channel_of(Port::EmbedTokens)?) {
        return None;
    }
    for port in [Port::Positions, Port::Slots, Port::KvLen] {
        if let Some(channel) = channel_of(port)
            && !device_fed(channel)
        {
            return None;
        }
    }

    let tokens = container.channels.get(channel_of(Port::EmbedTokens)?)?;
    let dims = tokens.shape.dims();
    if dims.len() != 1 || dims[0] == 0 {
        return None;
    }
    if !matches!(
        tokens.dtype,
        ChanDType::Concrete(Dtype::I32) | ChanDType::Concrete(Dtype::U32)
    ) {
        return None;
    }
    let count = dims[0];
    match channel_of(Port::EmbedIndptr) {
        Some(split) if !republished(split) => {
            let declaration = container.channels.get(split)?;
            if !declaration.seeded || !matches!(declaration.dtype, ChanDType::Concrete(Dtype::U32))
            {
                return None;
            }
            match declaration.shape.dims() {
                [2] => Some(vec![0, count]),
                [bounds] if *bounds == count + 1 => Some((0..=count).collect()),
                _ => None,
            }
        }
        _ => Some((0..=count).collect()),
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReqGeometry {
    pub token_ids: Vec<u32>,
    pub qo_indptr: Vec<u32>,
    pub positions: Option<Vec<u32>>,
    pub slots: Option<Vec<u32>>,
    pub kv_len: Option<Vec<u32>>,
    pub fold: Fold,
    pub sampling_indices: Vec<u32>,
    pub sampling_indptr: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Fold {
    #[default]
    None,
    Host(Vec<u32>),
    Device,
}

impl Fold {
    /// Lane `lane`'s fold as the host states it, `None` where the device
    /// counts it. A list of one entry states every lane's fold, a longer
    /// one a fold a lane: a lane never takes another lane's count, and a
    /// list that leaves a lane without one never comes this far
    /// ([`Fold::states`]).
    pub fn of(&self, lane: usize) -> Option<u32> {
        match self {
            Fold::None => Some(0),
            Fold::Host(counts) => match counts.as_slice() {
                [every] => Some(*every),
                counts => counts.get(lane).copied(),
            },
            Fold::Device => None,
        }
    }

    /// Refuses the list the host states that leaves one of `lanes` lanes
    /// without a fold: one of several entries and fewer than the lanes, or
    /// of none. Such a lane has no count of its own, and a lane with none
    /// reads as one the device counts.
    pub fn states(&self, lanes: usize) -> Result<(), EvaluatedGeometryError> {
        match self {
            Fold::Host(counts) if counts.len() != 1 && counts.len() < lanes => {
                Err(EvaluatedGeometryError::BadValue {
                    port: Port::Fold,
                    reason: format!(
                        "it states {} fold(s) for {lanes} lanes; a list of one entry states \
                         every lane's fold and a longer one a fold a lane, and a lane past it \
                         takes no other lane's",
                        counts.len()
                    ),
                })
            }
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Place {
    pub folded: u32,
    pub folded_exact: bool,
    pub tail: Option<u32>,
    pub shared: bool,
    pub spans: Vec<(u32, u32, u32)>,
    /// One past the slots the set holds written without a gap
    /// ([`crate::inferlet::host::working_set::Cursor::readable`]).
    pub readable: u32,
    /// Whether the host knows that end: no fire whose rows the device
    /// places is still to settle on the set. Where one is, its engine
    /// holds the lane to what the set wrote ([`engine::extent`]).
    pub readable_known: bool,
    /// The set, as its lanes name it to the engine ([`engine::KvDelta::set`]).
    pub set: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Landing {
    pub start: u32,
    pub rows: u32,
}

impl Landing {
    pub fn end(self) -> u32 {
        self.start + self.rows
    }
}

impl ReqGeometry {
    /// A lane reads every slot of its set before its last row, so the rows
    /// a set's lanes write in a fire run on from what the set holds written
    /// without a gap: a page holds what its last owner left until its set
    /// writes it. The lanes of one set in one fire read each other's rows
    /// (each row's keys land before any row reads), so their writes count
    /// together. A set a device-placed fire is still to settle on is held
    /// to this by its engine, which knows where that fire's rows landed.
    fn check_readable(places: &[Place], landings: &[Landing]) -> Result<(), String> {
        let mut seen: Vec<u64> = Vec::new();
        for (first, place) in places.iter().enumerate() {
            if !place.readable_known || seen.contains(&place.set) {
                continue;
            }
            seen.push(place.set);
            let mut spans: Vec<(usize, Landing)> = places
                .iter()
                .zip(landings)
                .enumerate()
                .skip(first)
                .filter(|(_, (other, _))| other.set == place.set)
                .map(|(lane, (_, &landing))| (lane, landing))
                .collect();
            spans.sort_by_key(|(_, landing)| landing.start);
            let mut end = place.readable;
            for (lane, landing) in spans {
                if landing.start > end {
                    return Err(format!(
                        "lane {lane} writes slots {}..{} of a working set that holds slots \
                         0..{end} written; a lane reads every slot before its last row, and \
                         the slots between were never written by its set. Write them first",
                        landing.start,
                        landing.end()
                    ));
                }
                end = end.max(landing.end());
            }
        }
        Ok(())
    }

    /// Rows land at their slots or after the last slot written, and read every
    /// slot before their last.
    pub fn lanes(
        &self,
        places: &[Place],
        page: u32,
    ) -> Result<(Vec<crate::engine::FireLane>, Vec<Landing>), String> {
        let cut_by = |values: &[u32], indptr: &[u32], lane: usize| -> Vec<u32> {
            let (Some(&start), Some(&end)) = (indptr.get(lane), indptr.get(lane + 1)) else {
                return Vec::new();
            };
            values
                .get(start as usize..end as usize)
                .unwrap_or_default()
                .to_vec()
        };
        let cut = |values: &[u32], lane: usize| cut_by(values, &self.qo_indptr, lane);
        let count = self.qo_indptr.len().saturating_sub(1);
        if places.len() != count {
            return Err(format!(
                "the pass binds {} working set(s) for its {count} lane(s); give one per lane",
                places.len()
            ));
        }
        let page = page.max(1);
        let mut lanes = Vec::with_capacity(count);
        let mut landings = Vec::with_capacity(count);
        for (lane, place) in places.iter().enumerate() {
            let tokens = cut(&self.token_ids, lane);
            let rows = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
            let start = match &self.slots {
                Some(slots) => {
                    let slots = cut(slots, lane);
                    let Some(&first) = slots.first() else {
                        return Err(format!("lane {lane} states no slot for its rows"));
                    };
                    if slots
                        .iter()
                        .enumerate()
                        .any(|(at, &slot)| slot != first + at as u32)
                    {
                        return Err(format!(
                            "lane {lane} writes slots {slots:?}; a lane's rows write \
                             consecutive slots"
                        ));
                    }
                    first
                }
                None if place.shared => {
                    return Err(format!(
                        "lane {lane} shares its working set with another lane and states no \
                         slots; lanes that share a working set state where their rows land"
                    ));
                }
                None => place.tail.ok_or_else(|| {
                    format!(
                        "lane {lane} appends, but where its working set's last write ended was \
                         computed on the device; state its slots"
                    )
                })?,
            };
            if place.folded_exact && start < place.folded {
                return Err(format!(
                    "lane {lane} writes slot {start}, inside the frozen prefix (0..{}); write \
                     at or after it",
                    place.folded
                ));
            }
            let end = start + rows;
            let kv_len = match &self.kv_len {
                Some(lens) => {
                    let len = lens.get(lane).copied().ok_or_else(|| {
                        format!("kv-len states {} length(s) for {count} lane(s)", lens.len())
                    })?;
                    if len != end {
                        return Err(format!(
                            "lane {lane} reads {len} slot(s) but its last row is slot {}; a lane \
                             the host places reads up to its last row",
                            end.saturating_sub(1)
                        ));
                    }
                    len
                }
                None => end,
            };
            // Unstated, a row rotates the working set's lag behind its slot.
            let lag = crate::inferlet::host::working_set::lag(&place.spans, start);
            let positions = match &self.positions {
                Some(positions) => cut(positions, lane),
                None if lag == 0 => Vec::new(),
                None => (start - lag..end - lag).collect(),
            };
            let positions = if positions
                .iter()
                .enumerate()
                .all(|(at, &position)| position == start + at as u32)
            {
                Vec::new()
            } else {
                positions
            };
            let readout = cut_by(&self.sampling_indices, &self.sampling_indptr, lane);
            lanes.push(crate::engine::FireLane {
                pages: (0..kv_len.div_ceil(page)).collect(),
                ..crate::engine::FireLane::from(::engine::Lane {
                    tokens,
                    positions,
                    kv: ::engine::KvDelta {
                        held: start,
                        // Where the set's commit stands as the pass is staged;
                        // a piece of a cut pass restates it as it is prepared.
                        folded: place.folded.min(start),
                        // The host places these rows: no program does.
                        write_end: 0,
                        readable: place.readable,
                        set: place.set,
                    },
                    rs: ::engine::RsVerb::Fold,
                    rs_reset: ::engine::RsReset::Inferred,
                    readout: match readout.as_slice() {
                        [] => ::engine::Readout::None,
                        [only] if *only + 1 == rows => ::engine::Readout::Last,
                        rows => ::engine::Readout::Rows(rows.to_vec()),
                    },
                    ..::engine::Lane::default()
                })
            });
            landings.push(Landing { start, rows });
        }
        Self::check_readable(places, &landings)?;
        Ok((lanes, landings))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FireAttnMask {
    Omitted,
    Host {
        masks: Vec<::engine::Mask>,
        mask_indptr: Vec<u32>,
    },
    Device,
}

impl FireAttnMask {
    pub(crate) fn apply_to(self, request: &mut crate::engine::FireRequest) -> Result<(), String> {
        match self {
            FireAttnMask::Omitted => {}
            FireAttnMask::Host { masks, mask_indptr } => {
                for (lane, request_lane) in request.lanes.iter_mut().enumerate() {
                    let (Some(&start), Some(&end)) =
                        (mask_indptr.get(lane), mask_indptr.get(lane + 1))
                    else {
                        continue;
                    };
                    let Some(rows) = masks.get(start as usize..end as usize) else {
                        return Err(format!(
                            "lane {lane}'s attention mask CSR names rows {start}..{end} \
                             of the {} the fire carries",
                            masks.len()
                        ));
                    };
                    request_lane.mask = match rows {
                        [] => None,
                        [only] => Some(::engine::Masking::Extent(only.clone())),
                        rows => Some(::engine::Masking::Rows(rows.to_vec())),
                    };
                }
                request.has_user_mask = true;
                request.single_token_mode = false;
            }
            FireAttnMask::Device => {
                request.has_user_mask = true;
            }
        }
        Ok(())
    }
}

pub(crate) fn lower_attn_mask_evaluated(
    container: &TraceContainer,
    qo_indptr: &[u32],
    evaluated: &[(Port, Result<eta_compiler::eval::interp::Value, String>)],
) -> Result<FireAttnMask, String> {
    let Some(binding) = container
        .ports
        .iter()
        .find(|binding| binding.port == Port::AttnMask)
    else {
        return Ok(FireAttnMask::Omitted);
    };
    let value = evaluated
        .iter()
        .find_map(|(port, value)| (*port == Port::AttnMask).then_some(value))
        .ok_or_else(|| "attention-mask port was not evaluated".to_string())?;
    let value = match value {
        Ok(value) => value,
        Err(_) if matches!(binding.source, PortSource::Channel(_)) => {
            return Ok(FireAttnMask::Device);
        }
        Err(error) => {
            return Err(format!(
                "attention-mask constant could not be evaluated: {error}"
            ));
        }
    };
    let eta_compiler::eval::interp::Value::Bool(dense) = value else {
        return Err(format!(
            "attention-mask evaluated as {:?}, expected bool",
            value.dtype()
        ));
    };
    if qo_indptr.len() < 2
        || qo_indptr.first().copied() != Some(0)
        || qo_indptr.windows(2).any(|pair| pair[1] < pair[0])
    {
        return Err("attention-mask query CSR is malformed".to_string());
    }
    let query_rows = qo_indptr.last().copied().unwrap_or_default() as usize;
    if query_rows == 0 {
        return Err("attention-mask requires at least one query row".to_string());
    }
    if dense.len() % query_rows != 0 {
        return Err(format!(
            "attention-mask has {} cells for {query_rows} query rows",
            dense.len()
        ));
    }
    let stride = dense.len() / query_rows;
    if stride == 0 {
        return Err("attention-mask key stride is empty".to_string());
    }
    let masks = dense
        .chunks_exact(stride)
        .map(|row| {
            let mask = RunMask::from_slice(row);
            ::engine::Mask::new(mask.buffer, mask.total_size)
        })
        .collect();
    Ok(FireAttnMask::Host {
        masks,
        mask_indptr: qo_indptr.to_vec(),
    })
}

pub(crate) fn evaluate_attn_mask(
    bound: &eta_ir::validate::BoundTrace,
    known: &mut dyn FnMut(u32) -> Option<eta_compiler::eval::interp::Value>,
    qo_indptr: &[u32],
) -> Result<FireAttnMask, String> {
    if !bound
        .container
        .ports
        .iter()
        .any(|binding| binding.port == Port::AttnMask)
    {
        return Ok(FireAttnMask::Omitted);
    }
    let evaluated = eta_compiler::eval::pareval::eval_descriptor_ports(bound, known)
        .map_err(|blocker| format!("attention-mask evaluation failed: {blocker}"))?
        .into_iter()
        .map(|(port, value)| (port, value.map_err(|blocker| blocker.to_string())))
        .collect::<Vec<_>>();
    lower_attn_mask_evaluated(&bound.container, qo_indptr, &evaluated)
}

pub type PortEvaluations = Vec<(Port, Result<eta_compiler::eval::interp::Value, String>)>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvaluatedGeometryError {
    NotDerivable { port: Port, blocker: String },
    BadValue { port: Port, reason: String },
}

impl std::fmt::Display for EvaluatedGeometryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvaluatedGeometryError::NotDerivable { port, blocker } => {
                write!(f, "{port:?} is not host-derivable: {blocker}")
            }
            EvaluatedGeometryError::BadValue { port, reason } => {
                write!(f, "{port:?} evaluated to an invalid value: {reason}")
            }
        }
    }
}

pub fn map_geometry_evaluated_with(
    bound: &eta_ir::validate::BoundTrace,
    known: &mut dyn FnMut(u32) -> Option<eta_compiler::eval::interp::Value>,
    device_resolved: PortMask,
) -> Result<(ReqGeometry, PortEvaluations), EvaluatedGeometryError> {
    use eta_compiler::eval::interp::Value;

    let ports =
        eta_compiler::eval::pareval::eval_descriptor_ports(bound, known).map_err(|blocker| {
            EvaluatedGeometryError::BadValue {
                port: Port::EmbedTokens,
                reason: blocker.to_string(),
            }
        })?;
    let port_value = |port: Port| -> Option<Result<Value, String>> {
        ports.iter().find_map(|(p, slot)| {
            (*p == port).then(|| slot.clone().map_err(|blocker| blocker.to_string()))
        })
    };
    let optional_u32 = |port: Port| -> Result<Option<Vec<u32>>, EvaluatedGeometryError> {
        match port_value(port) {
            Some(Ok(value)) => Ok(Some(value_as_u32(&value))),
            Some(Err(blocker)) => Err(EvaluatedGeometryError::NotDerivable { port, blocker }),
            None => Ok(None),
        }
    };
    let required_u32 = |port: Port| -> Result<Vec<u32>, EvaluatedGeometryError> {
        optional_u32(port)?.ok_or_else(|| EvaluatedGeometryError::BadValue {
            port,
            reason: "port is not bound".to_string(),
        })
    };

    let qo_indptr = required_u32(Port::EmbedIndptr)?;
    let spanned = qo_indptr.last().copied().unwrap_or(0) as usize;
    let lanes = qo_indptr.len().saturating_sub(1);
    let token_ids = match required_u32(Port::EmbedTokens) {
        Ok(ids) => ids,
        Err(EvaluatedGeometryError::NotDerivable { .. })
            if device_resolved.contains(Port::EmbedTokens) =>
        {
            vec![0; spanned]
        }
        Err(error) => return Err(error),
    };
    // A port the program computes on the device is the engine's to resolve,
    // even where the seeds let the host evaluate it: one source a port.
    let positions = match optional_u32(Port::Positions) {
        Ok(_) if device_resolved.contains(Port::Positions) => None,
        Ok(positions) => positions,
        Err(EvaluatedGeometryError::NotDerivable { .. })
            if device_resolved.contains(Port::Positions) =>
        {
            None
        }
        Err(error) => return Err(error),
    };
    let fold = match optional_u32(Port::Fold) {
        Ok(Some(_)) if device_resolved.contains(Port::Fold) => Fold::Device,
        Ok(Some(counts)) => Fold::Host(counts),
        Ok(None) => Fold::None,
        Err(EvaluatedGeometryError::NotDerivable { .. })
            if device_resolved.contains(Port::Fold) =>
        {
            Fold::Device
        }
        Err(error) => return Err(error),
    };
    let mut g = ReqGeometry {
        token_ids,
        qo_indptr,
        positions,
        slots: optional_u32(Port::Slots)?,
        kv_len: optional_u32(Port::KvLen)?,
        fold,
        ..ReqGeometry::default()
    };
    for (port, rows) in [
        (Port::EmbedTokens, Some(&mut g.token_ids)),
        (Port::Positions, g.positions.as_mut()),
        (Port::Slots, g.slots.as_mut()),
    ] {
        let Some(rows) = rows else { continue };
        if spanned == 0 {
            rows.clear();
        } else if rows.len() != spanned {
            return Err(EvaluatedGeometryError::BadValue {
                port,
                reason: format!(
                    "the token CSR spans {spanned} rows but {} were supplied",
                    rows.len()
                ),
            });
        }
    }
    g.fold.states(lanes)?;
    if let Some(kv_len) = &g.kv_len
        && kv_len.len() != lanes
    {
        return Err(EvaluatedGeometryError::BadValue {
            port: Port::KvLen,
            reason: format!(
                "expected one length for each of {lanes} lanes, got {}",
                kv_len.len()
            ),
        });
    }

    let readout = match optional_u32(Port::Readout)? {
        Some(readout) => readout,
        None => g
            .qo_indptr
            .windows(2)
            .filter(|lane| lane[1] > lane[0])
            .map(|lane| lane[1] - 1)
            .collect(),
    };
    let by_lane = readout_by_lane(&readout, &g.qo_indptr).map_err(|reason| {
        EvaluatedGeometryError::BadValue {
            port: Port::Readout,
            reason,
        }
    })?;
    let mut sampling_indices = Vec::with_capacity(readout.len());
    let mut sampling_indptr = Vec::with_capacity(g.qo_indptr.len());
    sampling_indptr.push(0);
    for rows in by_lane {
        sampling_indices.extend(rows);
        sampling_indptr.push(sampling_indices.len() as u32);
    }
    g.sampling_indices = sampling_indices;
    g.sampling_indptr = sampling_indptr;

    let evaluated = ports
        .into_iter()
        .map(|(port, slot)| (port, slot.map_err(|blocker| blocker.to_string())))
        .collect();
    Ok((g, evaluated))
}

/// The rows each lane reads out, its own counted from 0, of those `readout`
/// states over all the pass's rows, which `bounds` splits into lanes. A
/// lane's own rows keep the order stated. A row of no lane is refused, and
/// one stated after a later lane's: the rows land lane by lane, so a pass
/// reading them all from its first lane would read them in another order
/// than it stated.
pub(crate) fn readout_by_lane(readout: &[u32], bounds: &[u32]) -> Result<Vec<Vec<u32>>, String> {
    let mut by_lane = vec![Vec::new(); bounds.len().saturating_sub(1)];
    let mut last: Option<(usize, u32)> = None;
    for &row in readout {
        let Some(lane) = bounds
            .windows(2)
            .position(|span| (span[0]..span[1]).contains(&row))
        else {
            return Err("read-out rows do not partition into the lane CSR".to_string());
        };
        if let Some((later, before)) = last.filter(|&(later, _)| lane < later) {
            return Err(format!(
                "row {row} of lane {lane} is stated after row {before} of lane {later}; state \
                 each lane's rows together, in lane order"
            ));
        }
        last = Some((lane, row));
        by_lane[lane].push(row - bounds[lane]);
    }
    Ok(by_lane)
}

pub(crate) fn value_as_u32(value: &eta_compiler::eval::interp::Value) -> Vec<u32> {
    use eta_compiler::eval::interp::Value;
    match value {
        Value::U32(v) => v.clone(),
        Value::I32(v) => v.iter().map(|&x| x as u32).collect(),
        Value::F32(v) => v.iter().map(|&x| x as u32).collect(),
        Value::Bool(v) => v.iter().map(|&b| b as u32).collect(),
        Value::Bf16(v) => v
            .iter()
            .map(|&b| eta_ir::types::bf16_to_f32(b) as u32)
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eta_ir::container::{ChannelDecl, HostRole, PortBinding, StageProgram};
    use eta_ir::registry::Stage;
    use eta_ir::types::Shape;
    use std::collections::BTreeSet;

    fn chan(shape: Shape, dtype: Dtype) -> ChannelDecl {
        ChannelDecl {
            shape,
            dtype: ChanDType::Concrete(dtype),
            capacity: 1,
            host_role: HostRole::None,
            seeded: true,
        }
    }

    fn decode(lanes: u32, extra: &[(Port, Shape, Dtype)]) -> TraceContainer {
        let mut container = TraceContainer {
            names: vec![],
            externs: vec![],
            inputs: Vec::new(),
            channels: vec![chan(Shape::vector(lanes), Dtype::I32)],
            ports: vec![PortBinding {
                port: Port::EmbedTokens,
                source: PortSource::Channel(0),
            }],
            stages: vec![StageProgram {
                stage: Stage::Epilogue,
                ops: vec![Op::ChanPut { chan: 0, value: 0 }],
            }],
        };
        for (port, shape, dtype) in extra {
            let index = container.channels.len() as u32;
            container.channels.push(chan(*shape, *dtype));
            container.ports.push(PortBinding {
                port: *port,
                source: PortSource::Channel(index),
            });
        }
        container
    }

    fn taint(ports: &[Port]) -> GeometryTaint {
        GeometryTaint {
            device_decided: BTreeSet::new(),
            device_dependent_ports: ports.iter().copied().collect(),
        }
    }

    fn place(tail: u32) -> Place {
        Place {
            folded: 0,
            folded_exact: true,
            tail: Some(tail),
            shared: false,
            spans: Vec::new(),
            readable: tail,
            readable_known: true,
            // Each place its own set; a clone names the same one.
            set: {
                static SETS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                SETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
        }
    }

    fn geometry(rows: &[u32]) -> ReqGeometry {
        let mut qo_indptr = vec![0];
        for &n in rows {
            qo_indptr.push(qo_indptr.last().unwrap() + n);
        }
        let total = *qo_indptr.last().unwrap();
        ReqGeometry {
            token_ids: (0..total).collect(),
            sampling_indices: rows.iter().map(|&n| n - 1).collect(),
            sampling_indptr: (0..=rows.len() as u32).collect(),
            qo_indptr,
            ..ReqGeometry::default()
        }
    }

    fn masked_decode(lanes: u32, pool: u32) -> TraceContainer {
        let decls = [
            (Port::EmbedTokens, Shape::vector(lanes), Dtype::I32),
            (Port::Positions, Shape::vector(lanes), Dtype::U32),
            (Port::KvLen, Shape::vector(lanes), Dtype::U32),
            (Port::AttnMask, Shape::matrix(lanes, pool), Dtype::Bool),
            (Port::Slots, Shape::vector(lanes), Dtype::U32),
        ];
        let mut container = TraceContainer {
            names: vec![],
            externs: vec![],
            inputs: Vec::new(),
            channels: vec![],
            ports: vec![],
            stages: vec![StageProgram {
                stage: Stage::Epilogue,
                ops: vec![],
            }],
        };
        for (port, shape, dtype) in decls {
            let index = container.channels.len() as u32;
            container.channels.push(chan(shape, dtype));
            container.ports.push(PortBinding {
                port,
                source: PortSource::Channel(index),
            });
            container.stages[0].ops.push(Op::ChanPut {
                chan: index,
                value: 0,
            });
        }
        container
    }

    fn channel_of(container: &TraceContainer, port: Port) -> u32 {
        container
            .ports
            .iter()
            .find_map(|binding| match (&binding.port, &binding.source) {
                (bound, PortSource::Channel(channel)) if *bound == port => Some(*channel),
                _ => None,
            })
            .expect("port bound")
    }

    #[test]
    fn geometry_every_case() {
        a_decode_that_states_nothing_rides_the_envelope();
        a_port_the_device_computes_is_never_stated_by_the_host();
        a_device_mask_and_fold_ride_the_envelope();
        slots_computed_on_the_device_leave_the_envelope();
        a_read_extent_beside_a_mask_leaves_the_envelope();
        device_positions_ride_only_beside_stated_slots();
        a_lane_appends_after_its_tail();
        rows_past_a_span_rotate_behind_their_slots();
        stated_slots_land_where_they_say();
        a_write_inside_the_frozen_prefix_is_refused();
        a_lane_reads_no_slot_its_set_has_not_written();
        lanes_sharing_a_working_set_state_their_slots();
        a_host_lane_reads_up_to_its_last_row();
        masked_loop_carried_decode_is_pooled_device_geometry();
        a_mask_free_decode_that_republishes_every_port_is_pooled_too();
        a_decode_whose_slots_the_host_states_keeps_the_envelope_path();
        a_decode_stating_no_slots_is_not_pooled();
        a_decode_another_pass_lays_out_is_pooled_device_geometry();
        a_fold_list_states_every_lanes_fold_or_a_fold_a_lane();
        a_readout_out_of_lane_order_is_refused();
    }

    /// Lanes of 2, 1 and 2 rows: their readout evaluated as a fire does.
    fn a_readout_out_of_lane_order_is_refused() {
        use eta_compiler::eval::interp::Value;
        use eta_ir::registry::EngineCaps;

        let mapped = |readout: Vec<u32>| {
            let mut container = decode(
                3,
                &[
                    (Port::EmbedIndptr, Shape::vector(4), Dtype::U32),
                    (
                        Port::Readout,
                        Shape::vector(readout.len() as u32),
                        Dtype::U32,
                    ),
                ],
            );
            container.channels[0].shape = Shape::vector(5);
            container.stages[0].ops.clear();
            let bound = eta_ir::validate::bind(container, vec![vec![]; 3], EngineCaps::default())
                .expect("the pass binds");
            let mut known = |channel: u32| {
                Some(match channel {
                    0 => Value::I32(vec![5, 6, 7, 8, 9]),
                    1 => Value::U32(vec![0, 2, 3, 5]),
                    _ => Value::U32(readout.clone()),
                })
            };
            map_geometry_evaluated_with(&bound, &mut known, PortMask::NONE)
                .map(|(geometry, _)| (geometry.sampling_indices, geometry.sampling_indptr))
        };
        assert_eq!(
            mapped(vec![1, 2, 4]).ok(),
            Some((vec![1, 0, 1], vec![0, 1, 2, 3]))
        );
        assert_eq!(
            mapped(vec![1, 0, 4]).ok(),
            Some((vec![1, 0, 1], vec![0, 2, 2, 3])),
            "a lane's own rows keep the order stated"
        );
        // What the device route splits its rows by, the same spans.
        let split = |readout: &[u32]| readout_by_lane(readout, &[0, 2, 3, 5]);
        assert_eq!(split(&[1, 0, 4]), Ok(vec![vec![1, 0], vec![], vec![1]]));
        // A lane of no rows reads out none.
        assert_eq!(
            readout_by_lane(&[1, 2], &[0, 2, 2, 3]),
            Ok(vec![vec![1], vec![], vec![0]])
        );
        let why = split(&[4, 1]).unwrap_err();
        assert!(
            why.contains("state each lane's rows together, in lane order"),
            "{why}"
        );
        let why = split(&[1, 5]).unwrap_err();
        assert!(why.contains("do not partition into the lane CSR"), "{why}");
        match mapped(vec![4, 1]) {
            Err(EvaluatedGeometryError::BadValue {
                port: Port::Readout,
                reason,
            }) => assert!(
                reason.contains("row 1 of lane 0 is stated after row 4 of lane 2"),
                "{reason}"
            ),
            other => panic!("a readout out of lane order maps: {other:?}"),
        }
    }

    /// A fold list of one entry is every lane's fold and a longer one a
    /// fold a lane. One that leaves a lane without a count is refused by
    /// name where the fire's geometry is evaluated: the lane takes neither
    /// the first lane's count nor the device's.
    fn a_fold_list_states_every_lanes_fold_or_a_fold_a_lane() {
        use eta_compiler::eval::interp::Value;
        use eta_ir::registry::EngineCaps;

        let every = Fold::Host(vec![3]);
        assert_eq!((every.of(0), every.of(5)), (Some(3), Some(3)));
        assert!(every.states(6).is_ok());
        let each = Fold::Host(vec![3, 4, 5]);
        assert_eq!(
            (each.of(0), each.of(2), each.of(3)),
            (Some(3), Some(5), None),
            "a lane past the list takes no other lane's count"
        );
        assert!(each.states(3).is_ok());
        assert!(
            each.states(2).is_ok(),
            "a list past the lanes is left alone"
        );
        for (short, lanes) in [(vec![3, 4], 3), (Vec::new(), 1)] {
            let stated = short.len();
            let refused = Fold::Host(short).states(lanes).unwrap_err().to_string();
            assert!(
                refused.contains(&format!("it states {stated} fold(s) for {lanes} lanes")),
                "{refused}"
            );
        }
        assert!(Fold::Host(Vec::new()).states(0).is_ok());
        assert!(Fold::None.states(3).is_ok() && Fold::Device.states(3).is_ok());

        // Three lanes of a row each, their fold a list the host evaluates.
        let mut container = decode(
            3,
            &[
                (Port::EmbedIndptr, Shape::vector(4), Dtype::U32),
                (Port::Fold, Shape::vector(3), Dtype::U32),
            ],
        );
        container.stages[0].ops = vec![Op::ChanTake(0), Op::ChanPut { chan: 0, value: 0 }];
        let logits = eta_ir::registry::OutputDecl {
            name: "logits".into(),
            axis: eta_ir::registry::Axis::Row,
            width: 16,
            dtype: Dtype::F32,
            layers: 0,
            readout: true,
        };
        let bound = eta_ir::validate::bind(container, vec![vec![logits]], EngineCaps::default())
            .expect("the decode binds");
        let mapped = |fold: Vec<u32>| {
            let mut known = |channel: u32| {
                Some(match channel {
                    0 => Value::I32(vec![7, 8, 9]),
                    1 => Value::U32(vec![0, 1, 2, 3]),
                    _ => Value::U32(fold.clone()),
                })
            };
            map_geometry_evaluated_with(&bound, &mut known, PortMask::NONE)
                .map(|(geometry, _)| geometry.fold)
        };
        assert_eq!(mapped(vec![2]).ok(), Some(Fold::Host(vec![2])));
        assert_eq!(mapped(vec![2, 0, 1]).ok(), Some(Fold::Host(vec![2, 0, 1])));
        for short in [vec![2, 1], Vec::new()] {
            let stated = short.len();
            match mapped(short) {
                Err(EvaluatedGeometryError::BadValue {
                    port: Port::Fold,
                    reason,
                }) => assert!(
                    reason.contains(&format!("it states {stated} fold(s) for 3 lanes")),
                    "{reason}"
                ),
                other => panic!("a fold list short of its lanes maps: {other:?}"),
            }
        }
    }

    fn a_decode_another_pass_lays_out_is_pooled_device_geometry() {
        // A block drafter's loop: the verify lays out the draft's geometry,
        // so the draft's ports are unseeded, host-blind and never put by
        // the draft itself.
        let mut container = masked_decode(1, 128);
        container
            .ports
            .retain(|binding| binding.port != Port::AttnMask);
        container.stages[0].ops.clear();
        for declared in &mut container.channels {
            declared.seeded = false;
        }
        assert_eq!(
            detect_pooled_device_geometry(&container),
            Some(vec![0, 1]),
            "a port another pass of the program puts is device-resolvable"
        );
        container.channels[0].host_role = HostRole::Writer;
        assert_eq!(
            detect_pooled_device_geometry(&container),
            None,
            "a port the host writes is not"
        );
    }

    /// The seeds let the host evaluate a decode's first positions; when the
    /// program computes them on the device they stay the engine's, so the
    /// lanes state none. Host-derivable, the host states them.
    fn a_port_the_device_computes_is_never_stated_by_the_host() {
        use eta_compiler::eval::interp::Value;
        use eta_ir::registry::EngineCaps;
        let mut container = decode(
            1,
            &[
                (Port::EmbedIndptr, Shape::vector(2), Dtype::U32),
                (Port::Positions, Shape::vector(1), Dtype::U32),
                (Port::Slots, Shape::vector(1), Dtype::U32),
            ],
        );
        container.stages[0].ops = vec![Op::ChanTake(0), Op::ChanPut { chan: 0, value: 0 }];
        let logits = eta_ir::registry::OutputDecl {
            name: "logits".into(),
            axis: eta_ir::registry::Axis::Row,
            width: 16,
            dtype: Dtype::F32,
            layers: 0,
            readout: true,
        };
        let bound = eta_ir::validate::bind(container, vec![vec![logits]], EngineCaps::default())
            .expect("the decode binds");
        let mut known = |channel: u32| {
            Some(match channel {
                0 => Value::I32(vec![7]),
                1 => Value::U32(vec![0, 1]),
                2 => Value::U32(vec![5]),
                _ => Value::U32(vec![9]),
            })
        };
        let device = PortMask::of(&[Port::EmbedTokens, Port::Positions]);
        let (geometry, _) =
            map_geometry_evaluated_with(&bound, &mut known, device).expect("the geometry maps");
        assert_eq!(
            geometry.positions, None,
            "the device's positions are not the lane's"
        );
        let (geometry, _) =
            map_geometry_evaluated_with(&bound, &mut known, PortMask::of(&[Port::EmbedTokens]))
                .expect("the geometry maps");
        assert_eq!(geometry.positions, Some(vec![5]));
    }

    fn a_decode_that_states_nothing_rides_the_envelope() {
        assert_eq!(
            classify_decode_envelope(&decode(1, &[]), &taint(&[Port::EmbedTokens])),
            Ok(Some(PortMask::of(&[Port::EmbedTokens]))),
            "an appending decode is the envelope's"
        );
    }

    fn a_device_mask_and_fold_ride_the_envelope() {
        let container = decode(
            1,
            &[
                (Port::AttnMask, Shape::matrix(1, 64), Dtype::Bool),
                (Port::Fold, Shape::vector(1), Dtype::U32),
            ],
        );
        assert_eq!(
            classify_decode_envelope(
                &container,
                &taint(&[Port::EmbedTokens, Port::AttnMask, Port::Fold]),
            ),
            Ok(Some(PortMask::of(&[
                Port::EmbedTokens,
                Port::AttnMask,
                Port::Fold
            ]))),
            "mask and fold may come from the device"
        );
    }

    fn slots_computed_on_the_device_leave_the_envelope() {
        let container = decode(2, &[(Port::Slots, Shape::vector(2), Dtype::U32)]);
        assert_eq!(
            classify_decode_envelope(&container, &taint(&[Port::EmbedTokens, Port::Slots])),
            Ok(None)
        );
    }

    fn a_read_extent_beside_a_mask_leaves_the_envelope() {
        assert_eq!(
            classify_decode_envelope(
                &masked_decode(2, 128),
                &taint(&[Port::EmbedTokens, Port::AttnMask])
            ),
            Ok(None)
        );
    }

    fn device_positions_ride_only_beside_stated_slots() {
        let alone = decode(1, &[(Port::Positions, Shape::vector(1), Dtype::U32)]);
        let device = taint(&[Port::EmbedTokens, Port::Positions]);
        assert_eq!(classify_decode_envelope(&alone, &device), Ok(None));
        let beside = decode(
            1,
            &[
                (Port::Positions, Shape::vector(1), Dtype::U32),
                (Port::Slots, Shape::vector(1), Dtype::U32),
            ],
        );
        assert_eq!(
            classify_decode_envelope(&beside, &device),
            Ok(Some(PortMask::of(&[Port::EmbedTokens, Port::Positions]))),
            "RoPE from the device, slots from the host"
        );
    }

    fn a_lane_appends_after_its_tail() {
        let (lanes, landings) = geometry(&[3]).lanes(&[place(40)], 16).unwrap();
        assert_eq!(landings, vec![Landing { start: 40, rows: 3 }]);
        assert_eq!(lanes[0].kv.held, 40);
        assert_eq!(
            lanes[0].pages,
            vec![0, 1, 2],
            "slots 0..43 span three pages"
        );
        assert!(lanes[0].positions.is_empty(), "positions follow the slots");
        assert_eq!(lanes[0].readout, ::engine::Readout::Last);
    }

    fn rows_past_a_span_rotate_behind_their_slots() {
        // A span over slots 10..30 rotates them as 4: the rows after lag 16.
        let past = Place {
            spans: vec![(10, 30, 16)],
            ..place(40)
        };
        let (lanes, _) = geometry(&[3])
            .lanes(std::slice::from_ref(&past), 16)
            .unwrap();
        assert_eq!(lanes[0].positions, vec![24, 25, 26]);
        let mut g = geometry(&[2]);
        g.slots = Some(vec![20, 21]);
        let (lanes, _) = g.lanes(std::slice::from_ref(&past), 16).unwrap();
        assert!(
            lanes[0].positions.is_empty(),
            "a row inside the span is not past it"
        );
        let mut g = geometry(&[1]);
        g.positions = Some(vec![40]);
        let (lanes, _) = g.lanes(&[past], 16).unwrap();
        assert!(lanes[0].positions.is_empty(), "stated positions win");
    }

    fn stated_slots_land_where_they_say() {
        let mut g = geometry(&[2, 1]);
        g.slots = Some(vec![5, 6, 9]);
        g.positions = Some(vec![5, 6, 2]);
        let (lanes, landings) = g.lanes(&[place(7), place(9)], 4).unwrap();
        assert_eq!(
            landings,
            vec![Landing { start: 5, rows: 2 }, Landing { start: 9, rows: 1 }]
        );
        assert!(lanes[0].positions.is_empty());
        assert_eq!(
            lanes[1].positions,
            vec![2],
            "a RoPE position apart from its slot"
        );
        g.slots = Some(vec![5, 7, 9]);
        assert!(
            g.lanes(&[place(7), place(9)], 4)
                .unwrap_err()
                .contains("consecutive")
        );
    }

    fn a_lane_reads_no_slot_its_set_has_not_written() {
        // Pages a set takes hold what their last owner left: a lane whose
        // rows start past what its set wrote would read the slots between.
        let mut g = geometry(&[2]);
        g.slots = Some(vec![20, 21]);
        let refused = g.lanes(&[place(8)], 16).unwrap_err();
        assert!(refused.contains("slots 20..22") && refused.contains("0..8 written"));
        g.slots = Some(vec![8, 9]);
        assert!(g.lanes(&[place(8)], 16).is_ok(), "an append");
        g.slots = Some(vec![3, 4]);
        assert!(g.lanes(&[place(8)], 16).is_ok(), "a rewrite inside it");
        // Lanes of one set write together: one fills what the other reads.
        let shared = Place {
            shared: true,
            ..place(8)
        };
        let mut g = geometry(&[2, 2]);
        g.slots = Some(vec![10, 11, 8, 9]);
        assert!(g.lanes(&[shared.clone(), shared.clone()], 16).is_ok());
        g.slots = Some(vec![10, 11, 12, 13]);
        assert!(g.lanes(&[shared.clone(), shared.clone()], 16).is_err());
        // A device-placed fire still to settle: its engine holds the lane.
        let unknown = Place {
            readable_known: false,
            ..place(8)
        };
        let mut g = geometry(&[1]);
        g.slots = Some(vec![20]);
        assert!(g.lanes(&[unknown], 16).is_ok());
    }

    fn a_write_inside_the_frozen_prefix_is_refused() {
        let mut g = geometry(&[1]);
        g.slots = Some(vec![3]);
        let frozen = Place {
            folded: 4,
            ..place(8)
        };
        assert!(
            g.lanes(std::slice::from_ref(&frozen), 16)
                .unwrap_err()
                .contains("frozen prefix")
        );
        let unsure = Place {
            folded_exact: false,
            ..frozen
        };
        assert!(
            g.lanes(&[unsure], 16).is_ok(),
            "past a fold on the device the host cannot tell"
        );
    }

    fn lanes_sharing_a_working_set_state_their_slots() {
        let shared = Place {
            shared: true,
            ..place(0)
        };
        assert!(
            geometry(&[1, 1])
                .lanes(&[shared.clone(), shared], 16)
                .unwrap_err()
                .contains("state where their rows land")
        );
    }

    fn a_host_lane_reads_up_to_its_last_row() {
        let mut g = geometry(&[2]);
        g.kv_len = Some(vec![12]);
        assert!(g.lanes(&[place(10)], 16).is_ok());
        g.kv_len = Some(vec![20]);
        assert!(g.lanes(&[place(10)], 16).unwrap_err().contains("last row"));
    }

    fn masked_loop_carried_decode_is_pooled_device_geometry() {
        assert_eq!(
            detect_pooled_device_geometry(&masked_decode(1, 128)),
            Some(vec![0, 1])
        );
        assert_eq!(
            detect_pooled_device_geometry(&masked_decode(2, 128)),
            Some(vec![0, 1, 2])
        );
    }

    fn a_mask_free_decode_that_republishes_every_port_is_pooled_too() {
        let mut container = masked_decode(2, 128);
        container
            .ports
            .retain(|binding| binding.port != Port::AttnMask);
        assert_eq!(
            detect_pooled_device_geometry(&container),
            Some(vec![0, 1, 2])
        );
    }

    fn a_decode_whose_slots_the_host_states_keeps_the_envelope_path() {
        let mut container = masked_decode(1, 128);
        let slots = channel_of(&container, Port::Slots);
        container.stages[0]
            .ops
            .retain(|op| !matches!(op, Op::ChanPut { chan, .. } if *chan == slots));
        assert_eq!(
            detect_pooled_device_geometry(&container),
            None,
            "slots the program never re-publishes are the host's"
        );
    }

    fn a_decode_stating_no_slots_is_not_pooled() {
        let mut container = masked_decode(1, 128);
        container
            .ports
            .retain(|binding| !matches!(binding.port, Port::Slots | Port::Positions));
        assert_eq!(
            detect_pooled_device_geometry(&container),
            None,
            "a decode that appends is the host's to place"
        );
    }
}
