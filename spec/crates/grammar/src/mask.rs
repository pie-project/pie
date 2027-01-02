use crate::Error;

/// Bit i%32 of word i/32 denotes ID i. No set bits means no legal candidate.
pub struct Mask(Vec<u32>);

impl Mask {
    /// The matcher supplies only checked IDs. Output projection belongs to the caller.
    pub fn pack(
        span: u64,
        allowed: impl IntoIterator<Item = u32>,
        byte_limit: usize,
    ) -> Result<Self, Error> {
        if span > u64::from(u32::MAX) + 1 {
            return Err(Error::Invalid("ID span".into()));
        }
        let words = usize::try_from(span.div_ceil(32)).map_err(|_| Error::Limit)?;
        if words > byte_limit / 4 {
            return Err(Error::Limit);
        }
        let mut bits = vec![0; words];
        for id in allowed {
            if u64::from(id) >= span {
                return Err(Error::Invalid("ID outside span".into()));
            }
            bits[(id / 32) as usize] |= 1 << (id % 32);
        }
        Ok(Self(bits))
    }

    pub fn words(&self) -> &[u32] {
        &self.0
    }
    pub fn allows(&self, id: u32) -> bool {
        self.0
            .get((id / 32) as usize)
            .is_some_and(|w| w & (1 << (id % 32)) != 0)
    }
}
