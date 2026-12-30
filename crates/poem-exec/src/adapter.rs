//! Shared pure-CPU adapter (LoRA) bank resolution, sink parsing, and plane
//! encoding — reused across CUDA, Metal, and WebGPU engines.

use std::fmt;

use engine::REQUEST_REFUSED;
use eta_compiler::codegen::launch::{LaunchPackage, ValueOrigin};
use eta_ir::op::tags;

pub const LORA: &str = "lora";

/// Compacted active segments for a single `Def::Bank` adapter site produced by
/// the step prologue (Poem v3.5 §3.2).
///
/// Dispatch MUST check [`ActiveSiteSegments::should_launch`] and skip the site
/// completely (`0` empty kernel launches) whenever `active_tokens == 0` or
/// `active_rank == 0`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ActiveSiteSegments {
    pub site_name: String,
    /// Distinct active bundle/slot ids present at this site in the current fire.
    pub slot_ids: Vec<i32>,
    /// Maximum active adapter rank across active slots at this site (`0` = inactive).
    pub active_rank: u32,
    /// Compacted token row indices belonging to active slots.
    pub token_indices: Vec<u32>,
    /// CSR indptr (`len == slot_ids.len() + 1`) partitioning `token_indices` per slot.
    pub seg_indptr: Vec<u32>,
}

impl ActiveSiteSegments {
    /// Returns `true` iff at least one active token targets a nonzero-rank slot
    /// at this site; `false` triggers an unconditional 0-launch skip.
    #[must_use]
    pub fn should_launch(&self) -> bool {
        !self.token_indices.is_empty() && self.active_rank > 0
    }

    /// Compacts per-token `token_slot_ids` (`< 0` = unadapted trunk lane) and
    /// per-slot `slot_rank` lookup into CSR active segments for one site.
    #[must_use]
    pub fn compact(
        site_name: impl Into<String>,
        token_slot_ids: &[i32],
        slot_rank: impl Fn(i32) -> u32,
    ) -> Self {
        let mut by_slot: std::collections::BTreeMap<i32, Vec<u32>> =
            std::collections::BTreeMap::new();
        let mut active_rank = 0u32;
        for (tok, &slot) in token_slot_ids.iter().enumerate() {
            if slot < 0 {
                continue;
            }
            let r = slot_rank(slot);
            if r == 0 {
                continue;
            }
            active_rank = active_rank.max(r);
            by_slot.entry(slot).or_default().push(tok as u32);
        }
        let mut slot_ids = Vec::with_capacity(by_slot.len());
        let mut token_indices = Vec::new();
        let mut seg_indptr = Vec::with_capacity(by_slot.len() + 1);
        seg_indptr.push(0);
        for (slot, toks) in by_slot {
            slot_ids.push(slot);
            token_indices.extend(toks);
            seg_indptr.push(token_indices.len() as u32);
        }
        Self {
            site_name: site_name.into(),
            slot_ids,
            active_rank,
            token_indices,
            seg_indptr,
        }
    }
}

/// A bank seat declared by a model's adapter banks (`Trace::banks` with
/// `BankKind::Adapter`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankSeat {
    pub name: String,
    pub adapters: u32,
    pub slot: u64,
    pub rows: u64,
    pub cols: u64,
    pub elem: u64,
}

/// Extract all adapter [`BankSeat`]s from `trace.banks` (`BankKind::Adapter`,
/// dynamic capacity `u32::MAX`).
#[must_use]
pub fn bank_seats_of(trace: &poem_ir::Trace) -> Vec<BankSeat> {
    trace
        .banks
        .iter()
        .filter(|bank| bank.kind == poem_ir::BankKind::Adapter)
        .map(|bank| {
            let elem = poem_compiler::arena::elem_bytes(bank.dtype).unwrap_or(0);
            let (rows, cols) = match bank.shape.as_slice() {
                [dim] => (1, *dim),
                [r, c] => (*r, *c),
                [lead @ .., c] => (lead.iter().copied().product::<u64>(), *c),
                [] => (0, 0),
            };
            BankSeat {
                name: bank.name.clone(),
                adapters: u32::MAX,
                slot: rows.saturating_mul(cols).saturating_mul(elem),
                rows,
                cols,
                elem,
            }
        })
        .collect()
}

/// An error resolving an adapter sink or encoding its wire planes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterError {
    pub bank: String,
    pub why: String,
}

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "adapter bank `{}`: {}", self.bank, self.why)
    }
}

impl std::error::Error for AdapterError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Site {
    Q,
    K,
    V,
    O,
    GateUp,
    Down,
}

impl Site {
    pub const ALL: [Site; 6] = [Site::Q, Site::K, Site::V, Site::O, Site::GateUp, Site::Down];

    #[must_use]
    pub const fn spelled(self) -> &'static str {
        match self {
            Site::Q => "q",
            Site::K => "k",
            Site::V => "v",
            Site::O => "o",
            Site::GateUp => "gate_up",
            Site::Down => "down",
        }
    }

    #[must_use]
    pub const fn bit(self) -> u32 {
        match self {
            Site::Q => 1 << 0,
            Site::K => 1 << 1,
            Site::V => 1 << 2,
            Site::O => 1 << 3,
            Site::GateUp => 1 << 4,
            Site::Down => 1 << 5,
        }
    }

    #[must_use]
    pub fn parse(word: &str) -> Option<Site> {
        match word {
            "q" | "q_proj" => Some(Site::Q),
            "k" | "k_proj" => Some(Site::K),
            "v" | "v_proj" => Some(Site::V),
            "o" | "o_proj" => Some(Site::O),
            "gate_up" => Some(Site::GateUp),
            "down" | "down_proj" => Some(Site::Down),
            _ => None,
        }
    }

    #[must_use]
    pub fn vocabulary() -> String {
        Site::ALL
            .iter()
            .map(|site| format!("`{}`", site.spelled()))
            .collect::<Vec<_>>()
            .join(", ")
    }

    #[must_use]
    pub fn stated(site: Option<Site>) -> String {
        match site {
            Some(site) => format!("at site `{}`", site.spelled()),
            None => "at no stated site".to_string(),
        }
    }
}

#[must_use]
pub fn role_of(bank: &str) -> &str {
    parsed(bank).map_or(bank, |(_, _, role)| role)
}

#[must_use]
pub fn layer_of(bank: &str) -> u64 {
    parsed(bank).map_or(0, |(layer, _, _)| layer)
}

#[must_use]
pub fn site_of(bank: &str) -> Option<Site> {
    parsed(bank).and_then(|(_, site, _)| site)
}

fn parsed(bank: &str) -> Option<(u64, Option<Site>, &str)> {
    let (head, role) = bank.rsplit_once('.')?;
    let last = head.rsplit('.').next()?;
    if let Some(layer) = numbered(last) {
        return Some((layer, None, role));
    }
    if let Some(site) = Site::parse(last) {
        let (rest, _) = head.rsplit_once('.')?;
        let layer = rest.rsplit('.').find_map(numbered)?;
        return Some((layer, Some(site), role));
    }
    if last == "lora" {
        let (rest, _) = head.rsplit_once('.')?;
        let layer = rest.rsplit('.').find_map(numbered)?;
        return Some((layer, None, role));
    }
    None
}

fn numbered(part: &str) -> Option<u64> {
    match !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()) {
        true => part.parse().ok(),
        false => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    A,
    B,
    Scale,
}

impl Role {
    #[must_use]
    pub const fn bank(self) -> &'static str {
        match self {
            Role::A => "lora_a",
            Role::B => "lora_b",
            Role::Scale => "scale",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sink {
    pub stage: usize,
    pub planes: Vec<(Role, u32)>,
    pub sites: u32,
    /// The rank its planes are stated at; 0 of a scale's.
    pub rank: u32,
}

impl Sink {
    pub fn site(&self) -> Result<Option<Site>, AdapterError> {
        match self.sites {
            0 => Ok(None),
            bits => Site::ALL
                .into_iter()
                .find(|site| site.bit() == bits)
                .map(Some)
                .ok_or_else(|| AdapterError {
                    bank: LORA.to_string(),
                    why: format!(
                        "carries placement constant {bits:#08b} and one sink corrects \
                         ONE site of {}: the surface emits one `lora` per \
                         `Pass::adapter` call with that site's single bit beside it, so \
                         a constant naming none of them — or several — is a program \
                         this shell did not compile against",
                        Site::vocabulary()
                    ),
                }),
        }
    }
}

pub fn sink_of(package: &LaunchPackage) -> Result<Option<Sink>, AdapterError> {
    let Some(stage) = package.plans.iter().position(|plan| plan.needs.lora) else {
        return Ok(None);
    };
    let refuse = |why: String| AdapterError {
        bank: LORA.to_string(),
        why,
    };
    let body = package.stages.get(stage).ok_or_else(|| {
        refuse(format!(
            "is declared by stage {stage}'s plan and this package has {} stage bodies; \
             the plans and the bodies are parallel by construction, so a package where \
             they are not is one this shell cannot read",
            package.stages.len()
        ))
    })?;
    let call = body
        .ops
        .iter()
        .find(|op| {
            op.tag == tags::SINK_CALL
                && package
                    .names
                    .get(op.name_index as usize)
                    .map(String::as_str)
                    == Some(LORA)
        })
        .ok_or_else(|| {
            refuse(format!(
                "is what stage {stage}'s plan declares it needs, and no `sink_call` in \
                 that stage's body names it"
            ))
        })?;
    let (weights, sites_arg) = match call.args.as_slice() {
        [a, b, sites] => (vec![(Role::A, *a), (Role::B, *b)], *sites),
        [scale, sites] => (vec![(Role::Scale, *scale)], *sites),
        args => {
            return Err(refuse(format!(
                "takes {} arguments and the closed language has two spellings: \
                 `lora(a, b, sites)` and `adapter_scale(l, sites)`",
                args.len()
            )));
        }
    };
    let rank = match weights[..] {
        [(_, a), (_, b)] => stated_rank(package, a, b).map_err(refuse)?,
        _ => 0,
    };
    let mut planes = Vec::with_capacity(weights.len());
    for (role, value) in weights {
        let source = package
            .values
            .iter()
            .find(|declared| declared.id == value)
            .ok_or_else(|| {
                refuse(format!(
                    "names value {value} as its `{}` plane and the package's value \
                     table does not declare it",
                    role.bank()
                ))
            })?;
        if !matches!(
            source.source,
            ValueOrigin::ChannelRead | ValueOrigin::ChannelTake
        ) {
            return Err(refuse(format!(
                "names a computed value as its `{}` plane, and an adapter's weights \
                 are channel contents: the closed language builds the sink's operands \
                 out of `chan_read`, so a value with any other origin is a program \
                 this shell did not compile against",
                role.bank()
            )));
        }
        planes.push((role, source.channel));
    }
    let sites = package
        .values
        .iter()
        .find(|declared| declared.id == sites_arg)
        .filter(|declared| declared.source == ValueOrigin::Const)
        .map_or(0, |declared| declared.literal_bits);
    Ok(Some(Sink {
        stage,
        planes,
        sites,
        rank,
    }))
}

/// The rank `package` states its planes `a` (`[layers, rank, in]`) and `b`
/// (`[layers, out, rank]`) at: what an engine reads them at, where they fit
/// its banks.
pub fn stated_rank(package: &LaunchPackage, a: u32, b: u32) -> Result<u32, String> {
    let shape = |value: u32| {
        let declared = package.values.iter().find(|declared| declared.id == value);
        declared.map_or(&[][..], |declared| &declared.shape)
    };
    match (shape(a), shape(b)) {
        (&[layers, rank, _], &[as_many, _, same]) if (layers, rank) == (as_many, same) => Ok(rank),
        (a, b) => Err(format!(
            "reads planes of {a:?} and {b:?}: they are `[layers, rank, in]` and \
             `[layers, out, rank]`, of one count of layers and one rank"
        )),
    }
}

/// The banks a plane of `role` for `site` fills, one a layer in layer order:
/// refused where the load declares none of them.
pub fn banks_for(
    role: Role,
    site: Option<Site>,
    seats: &[BankSeat],
) -> Result<Vec<&BankSeat>, AdapterError> {
    let refuse = |why: String| AdapterError {
        bank: role.bank().to_string(),
        why,
    };
    let of_role: Vec<&BankSeat> = seats
        .iter()
        .filter(|seat| role_of(&seat.name) == role.bank())
        .collect();
    let sited = of_role.iter().any(|seat| site_of(&seat.name).is_some());
    let want = match sited {
        true => site,
        false => None,
    };
    let mut banks: Vec<&BankSeat> = of_role
        .iter()
        .copied()
        .filter(|seat| site_of(&seat.name) == want)
        .collect();
    banks.sort_by_key(|seat| layer_of(&seat.name));
    banks.first().ok_or_else(|| {
        let declared = {
            let mut seen: Vec<String> = Vec::new();
            for seat in &of_role {
                let spelled = match site_of(&seat.name) {
                    Some(site) => format!("`{}`", site.spelled()),
                    None => "the text's own unstated one".to_string(),
                };
                if !seen.contains(&spelled) {
                    seen.push(spelled);
                }
            }
            seen.join(", ")
        };
        match of_role.is_empty() {
            true => refuse(format!(
                "is a plane of the `lora` sink and this load keeps no place of that role; \
                 its places are {:?}. A configuration states them: \
                 `[[adapters]]`, `linears = [\"attn.q\", \"attn.v\"]`, `rank = 16`",
                seats.iter().map(|seat| &seat.name).collect::<Vec<_>>()
            )),
            false => refuse(format!(
                "is a plane of the `lora` sink asked for {}, and this load's banks of \
                 that role correct {} — so the correction the guest asked for is not \
                 one this model text carries. A site nobody declared is refused rather \
                 than served from whichever site the text does correct, because an \
                 adapter that answered the wrong projection would answer it silently",
                Site::stated(want),
                declared
            )),
        }
    })?;
    Ok(banks)
}

/// Refuses an adapter that leaves a bank of `banks` unfilled which is not
/// LoRA's: a lane's adapter that says nothing of a place reads zeros there,
/// which LoRA adds and another method, scaling by them, would silence the
/// place with.
pub fn complete<'a>(
    banks: impl IntoIterator<Item = &'a str>,
    filled: impl Fn(&str) -> bool,
) -> Result<(), String> {
    let left = (banks.into_iter())
        .filter(|bank| {
            ![Role::A, Role::B]
                .iter()
                .any(|role| role_of(bank) == role.bank())
        })
        .find(|bank| !filled(bank));
    match left {
        None => Ok(()),
        Some(bank) => Err(format!(
            "[{REQUEST_REFUSED}] the adapter fills no `{bank}`, which this load's method keeps \
             there: every adapter it serves holds one"
        )),
    }
}

/// Whether an uploaded `plane` stated of rank `stated`, of `bytes`, is one the
/// place kept in `bank` takes: f32 `[layers, rank, width]`, its rank at most
/// the place's. The request's own fault where it is not.
pub fn fits(
    plane: &str,
    stated: u32,
    bytes: u64,
    bank: &str,
    [layers, rank, width]: [u64; 3],
) -> Result<(), String> {
    let stated = u64::from(stated);
    let takes = [layers, stated, width]
        .iter()
        .try_fold(4u64, |n, &d| n.checked_mul(d));
    if stated == 0 || stated > rank {
        return Err(format!(
            "[{REQUEST_REFUSED}] the adapter's `{plane}` is of shape [{layers}, {stated}, \
             {width}], and the place kept in `{bank}` takes [{layers}, {rank}, {width}] at most"
        ));
    }
    if takes != Some(bytes) {
        return Err(format!(
            "[{REQUEST_REFUSED}] the adapter's `{plane}` is {bytes} bytes, and f32 of the shape \
             [{layers}, {stated}, {width}] that the place kept in `{bank}` takes at its rank is {}",
            takes.unwrap_or(u64::MAX)
        ));
    }
    Ok(())
}

/// The bytes of each bank `wire`, the plane of `role` stated of rank `stated`
/// ([`Sink::rank`]), fills.
pub fn planes_of(
    role: Role,
    stated: u32,
    site: Option<Site>,
    wire: &[u8],
    seats: &[BankSeat],
) -> Result<Vec<(String, Vec<u8>)>, AdapterError> {
    let refuse = |why: String| AdapterError {
        bank: role.bank().to_string(),
        why,
    };
    let banks = banks_for(role, site, seats)?;
    let seat = banks[0];
    if let Some(odd) = banks
        .iter()
        .find(|bank| bank.slot != seat.slot || bank.rows != seat.rows)
    {
        return Err(refuse(format!(
            "is filled across {} banks and they are not one shape: `{}` seats {} bytes \
             and `{}` seats {}; a `[layers, ...]` source is L contiguous slices of ONE \
             rectangle",
            banks.len(),
            seat.name,
            seat.slot,
            odd.name,
            odd.slot
        )));
    }
    if seat.elem != 2 && seat.elem != 4 {
        return Err(refuse(format!(
            "seats {}-byte elements in `{}` and this resolver encodes 2-byte bf16 or \
             4-byte f32 cells; a bank of another width needs its own conversion",
            seat.elem, seat.name
        )));
    }
    let elem = usize::try_from(seat.elem).unwrap_or(usize::MAX);
    let write_cell = |plane: &mut [u8], idx: usize, value: f32| {
        let at = idx * elem;
        if elem == 2 {
            plane[at..at + 2].copy_from_slice(&bf16_bits(value).to_le_bytes());
        } else {
            plane[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    };
    let layers = banks.len() as u64;
    let elems = wire.len() as u64 / 4;
    let slot = usize::try_from(seat.slot).unwrap_or(usize::MAX);
    if role == Role::Scale {
        if seat.rows.min(seat.cols) != 1 {
            return Err(refuse(format!(
                "seats a {}x{} matrix in `{}` where a 1D scale vector was expected",
                seat.rows, seat.cols, seat.name
            )));
        }
        let dim = seat.rows.max(seat.cols);
        if !(wire.len() as u64).is_multiple_of(4) || elems != layers.saturating_mul(dim) {
            return Err(refuse(format!(
                "was seeded {} bytes, which is not {layers} layers x {dim} f32 elements \
                 for a `[layers, dim]` adapter_scale plane",
                wire.len()
            )));
        }
        let dim = usize::try_from(dim).unwrap_or(usize::MAX);
        let mut out = Vec::with_capacity(banks.len());
        for (layer, bank) in banks.iter().enumerate() {
            let source = &wire[layer * dim * 4..(layer + 1) * dim * 4];
            let mut plane = vec![0u8; slot];
            for at in 0..dim {
                write_cell(&mut plane, at, f32_at(source, at));
            }
            out.push((bank.name.clone(), plane));
        }
        return Ok(out);
    }
    let (bank_rank, hidden) = match role {
        Role::A => (seat.rows, seat.cols),
        Role::B => (seat.cols, seat.rows),
        Role::Scale => unreachable!(),
    };
    let shape = [layers, bank_rank, hidden];
    fits(role.bank(), stated, wire.len() as u64, &seat.name, shape).map_err(refuse)?;
    let rank = u64::from(stated);
    let hidden = usize::try_from(hidden).unwrap_or(usize::MAX);
    let rank = usize::try_from(rank).unwrap_or(usize::MAX);
    let bank_rank = usize::try_from(bank_rank).unwrap_or(usize::MAX);
    let stride = rank * hidden;
    let mut out = Vec::with_capacity(banks.len());
    for (layer, bank) in banks.iter().enumerate() {
        let source = &wire[layer * stride * 4..(layer + 1) * stride * 4];
        let mut plane = vec![0u8; slot];
        match role {
            Role::A => {
                for at in 0..stride {
                    write_cell(&mut plane, at, f32_at(source, at));
                }
            }
            Role::B => {
                for row in 0..hidden {
                    for at in 0..rank {
                        let value = f32_at(source, row * rank + at);
                        write_cell(&mut plane, row * bank_rank + at, value);
                    }
                }
            }
            Role::Scale => unreachable!(),
        }
        out.push((bank.name.clone(), plane));
    }
    Ok(out)
}

fn f32_at(wire: &[u8], at: usize) -> f32 {
    let bytes = [
        wire[at * 4],
        wire[at * 4 + 1],
        wire[at * 4 + 2],
        wire[at * 4 + 3],
    ];
    f32::from_le_bytes(bytes)
}

#[must_use]
pub fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    ((bits + rounding) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use eta_compiler::codegen::launch::{LaunchOp, LaunchStage, LaunchStagePlan, LaunchValue};

    fn seat(name: &str, rows: u64, cols: u64) -> BankSeat {
        BankSeat {
            name: name.to_string(),
            adapters: 8,
            slot: rows * cols * 2,
            rows,
            cols,
            elem: 2,
        }
    }

    fn wire(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bf16(value: f32) -> [u8; 2] {
        bf16_bits(value).to_le_bytes()
    }

    #[test]
    fn adapter_planes_and_sink_resolution() {
        let seats = vec![seat("layer.0.lora_a", 2, 3), seat("layer.1.lora_a", 2, 3)];
        let cell = wire(&[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ]);
        let planes = planes_of(Role::A, 2, None, &cell, &seats).expect("a full-rank A");
        // Its bytes read as half the width of twice the rank.
        let half = planes_of(Role::A, 1, None, &cell, &seats).unwrap_err();
        assert!(
            half.why
                .starts_with("[invalid_request] the adapter's `lora_a` is ")
        );
        assert_eq!(planes.len(), 2);
        assert_eq!(planes[0].0, "layer.0.lora_a");
        assert_eq!(planes[1].0, "layer.1.lora_a");
        assert_eq!(&planes[0].1[..2], &bf16(1.0));
        assert_eq!(&planes[1].1[..2], &bf16(7.0));

        let mut package = LaunchPackage {
            names: vec![LORA.to_string()],
            plans: vec![LaunchStagePlan {
                needs: eta_compiler::codegen::launch::StageNeeds {
                    lora: true,
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..LaunchPackage::default()
        };
        package.values = vec![
            LaunchValue {
                id: 0,
                source: ValueOrigin::ChannelRead,
                channel: 4,
                shape: vec![2, 8, 3],
                ..LaunchValue::default()
            },
            LaunchValue {
                id: 1,
                source: ValueOrigin::ChannelRead,
                channel: 5,
                shape: vec![2, 3, 8],
                ..LaunchValue::default()
            },
            LaunchValue {
                id: 2,
                source: ValueOrigin::Const,
                literal_bits: Site::O.bit(),
                ..LaunchValue::default()
            },
        ];
        package.stages = vec![LaunchStage {
            ops: vec![LaunchOp {
                tag: tags::SINK_CALL,
                name_index: 0,
                args: vec![0, 1, 2],
                ..LaunchOp::default()
            }],
            ..LaunchStage::default()
        }];
        let sink = sink_of(&package).unwrap().unwrap();
        assert_eq!(sink.site().unwrap(), Some(Site::O));
        assert_eq!(sink.planes, vec![(Role::A, 4), (Role::B, 5)]);
        assert_eq!(sink.rank, 8);
        package.values[1].shape = vec![2, 3, 4];
        assert!(sink_of(&package).is_err());
    }
}
