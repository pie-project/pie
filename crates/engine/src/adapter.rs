use poem_ir::{BankKind, Split, Trace};
use serde::{Deserialize, Serialize};

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterPlane {
    pub bank: String,
    pub bytes: Vec<u8>,
}

impl std::fmt::Debug for AdapterPlane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({} bytes)", self.bank, self.bytes.len())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterRegistration {
    pub id: u32,
    pub planes: Vec<AdapterPlane>,
}

/// The adapters a load seats at its trace's banks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Adapters {
    /// Those it serves for its life, by the ids their lanes carry (`0..`),
    /// each plane whole: a rank lands its share ([`Adapters::shares`]).
    pub served: Vec<AdapterRegistration>,
    /// Whether programs bring adapters of their own beside them.
    pub brought: bool,
}

impl Adapters {
    /// The planes rank `rank` of `world` holds of each served adapter at the
    /// banks of `trace`, which is lowered for that many ranks.
    ///
    /// # Errors
    ///
    /// A plane of another size than its bank.
    pub fn shares(
        &self,
        trace: &Trace,
        rank: u32,
        world: u32,
    ) -> crate::Result<Vec<AdapterRegistration>> {
        let share = |plane: &AdapterPlane| {
            let bank = (trace.banks.iter())
                .find(|bank| bank.kind == BankKind::Adapter && bank.name == plane.bank)?;
            Some(
                share(bank, &plane.bytes, rank, world).map(|bytes| AdapterPlane {
                    bank: plane.bank.clone(),
                    bytes,
                }),
            )
        };
        (self.served.iter())
            .map(|adapter| {
                let planes = adapter.planes.iter().filter_map(share);
                Ok(AdapterRegistration {
                    id: adapter.id,
                    planes: planes
                        .collect::<Result<_, _>>()
                        .map_err(crate::Error::Load)?,
                })
            })
            .collect()
    }

    /// Refuses a load that serves any, on an engine that seats none.
    ///
    /// # Errors
    ///
    /// Any served.
    pub fn refuse(&self, kind: &'static str) -> crate::Result<()> {
        if self.served.is_empty() {
            return Ok(());
        }
        Err(crate::Error::unsupported(kind, "[[adapters]]"))
    }
}

/// Rank `rank`'s share of the whole plane `whole` of `bank`, the ranks' cut of
/// it already in its shape.
fn share(bank: &poem_ir::BankDecl, whole: &[u8], rank: u32, world: u32) -> Result<Vec<u8>, String> {
    let said = |why: String| format!("adapter bank `{}`: {why}", bank.name);
    let row = |shape: &[u64]| shape.iter().product::<u64>();
    let element = bank
        .dtype
        .row_bytes(1)
        .ok_or_else(|| said("its dtype has no element size".to_string()))?;
    let (axis, segments, parts) = match &bank.shard {
        Split::Cut {
            axis,
            segments,
            heads,
        } if world > 1 => {
            let parts = (0..segments.len())
                .map(|i| Split::parts(heads.get(i).copied(), u64::from(world)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(said)?;
            (*axis as usize, segments.clone(), parts)
        }
        _ => (0, vec![bank.shape[0]], vec![1]),
    };
    let inner = row(&bank.shape[axis + 1..]) * element;
    let outer = row(&bank.shape[..axis]);
    let extent: u64 = segments.iter().zip(&parts).map(|(s, p)| s * p).sum();
    if outer * extent * inner != whole.len() as u64 {
        return Err(said(format!(
            "its whole plane is {} bytes, and it was given {}",
            outer * extent * inner,
            whole.len()
        )));
    }
    let mut out = Vec::with_capacity(whole.len());
    for o in 0..outer {
        let mut at = o * extent;
        for (s, p) in segments.iter().zip(&parts) {
            let from = (at + u64::from(rank) * p / u64::from(world) * s) * inner;
            out.extend_from_slice(&whole[from as usize..(from + s * inner) as usize]);
            at += s * p;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::share;
    use poem_ir::{BankDecl, BankKind, Dtype, Split};

    /// The ranks hold a plane between them, each its part along the axis its
    /// bank is cut by; a plane of another size is refused.
    #[test]
    fn a_rank_lands_its_share_of_a_whole_plane() {
        let whole: Vec<u8> = (0u8..4 * 6).flat_map(|i| [i, 0]).collect();
        let bank = |shape: [u64; 2], axis| BankDecl {
            name: "o.lora_a".to_string(),
            shape: shape.to_vec(),
            dtype: Dtype::Bf16,
            shard: Split::Cut {
                axis,
                segments: vec![shape[axis as usize]],
                heads: Vec::new(),
            },
            kind: BankKind::Adapter,
        };
        let first = |bytes: Vec<u8>| bytes.chunks(2).map(|x| x[0]).collect::<Vec<_>>();
        let rows = bank([2, 6], 0);
        let second = share(&rows, &whole, 1, 2).unwrap();
        assert_eq!(first(second), (12..24).collect::<Vec<_>>());
        let cols = bank([4, 3], 1);
        let second = share(&cols, &whole, 1, 2).unwrap();
        assert_eq!(first(second), [3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23]);
        assert!(share(&cols, &whole[2..], 0, 2).is_err());
    }
}
