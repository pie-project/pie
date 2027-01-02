//! A successful delivery completes a private byte image. The shard still
//! waits for all submitted device work before publishing or reusing it.
use crate::{Error, Reader};
use spec_macros::{sketch, spec};
use tensor::parameter::ParameterSlice;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[spec(
    "Destination bytes describe the exact exclusive window relative to its base. Alignment constrains the base only. Temporary bytes bound peak additional storage for one delivery, excluding the destination, persistent caches and device work owned by the caller."
)]
pub struct Cost {
    pub destination_bytes: u64,
    pub temporary_bytes: u64,
}

#[spec(
    "The caller checks slot ownership and lends an exclusive window for one slice. Its capacity and guaranteed base alignment stay fixed. Offsets are relative to that window, even for a slice of a larger allocation.",
    "Accept a whole write or return an error. Copy or take independent ownership before returning. Never retain the borrowed bytes for later DMA. Keep partial results invisible, including after a failed write or dropped future.",
    "Success covers each byte of the requested span exactly once, including zeroed gaps. Leave all bytes beyond the span untouched. No particular order of writes is promised."
)]
pub trait Destination {
    fn capacity_bytes(&self) -> u64;
    fn alignment_bytes(&self) -> u64;
    fn write(&mut self, offset_bytes: u64, verified: &[u8]) -> Result<(), Error>;
}

fn check_window(cost: Cost, alignment: u64, destination: &dyn Destination) -> Result<(), Error> {
    let actual = destination.alignment_bytes();
    if cost.destination_bytes > destination.capacity_bytes()
        || !actual.is_power_of_two()
        || actual < alignment
    {
        return Err(Error::Destination);
    }
    Ok(())
}

impl Reader {
    #[spec(
        "Check the same request and mapping as delivery without loading payloads, resolving shards, allocating a destination or changing residency. The bound holds on a cache miss. It cannot guarantee availability or valid contents."
    )]
    pub fn cost(&self, request: &ParameterSlice) -> Result<Cost, Error> {
        let mapping = self.mapping(request)?;
        mapping.check_mapping()?;
        Ok(mapping.cost)
    }

    #[spec(
        "Return a verified, stable borrow only when the complete requested image is one contiguous raw interval with the exact layout, factor positions, length and actual base alignment.",
        "Return None when copying, decompression, repacking or asynchronous access would be needed. Never allocate a substitute. Propagate request, source and integrity errors. The reader pins this generation for the borrow."
    )]
    pub fn borrow(&self, request: &ParameterSlice) -> Result<Option<&[u8]>, Error> {
        let mapping = self.mapping(request)?;
        let checked = mapping.check_mapping()?;
        sketch!(
            "Prove the mapping, verify through the pinned tensor and check the actual subrange. A location or a contiguous prefix is insufficient."
        )
    }

    #[spec(
        "Use the checked plan within its cost. Reject mismatched requests and undersized or underaligned windows before writing. Deliver the complete verified image or return the first failure and stop writing.",
        "An error can leave a private prefix or scattered writes. No successful delivery, reusable partial cache entry or resident copy may be inferred from these writes. A retry must establish complete coverage again."
    )]
    pub fn deliver(
        &self,
        request: &ParameterSlice,
        destination: &mut dyn Destination,
    ) -> Result<(), Error> {
        let checked = self.prepare(request, destination)?;
        sketch!(
            "Read through the pinned tensor or a revalidated cache entry. Gather verified fields into bounded writes. Stop on any failure, including the last factor or sink write. Check final coverage before returning success."
        )
    }

    #[spec(
        "Apply the same mapping, cost, verification, write and error rules as deliver. Await asynchronous sources without blocking the caller's executor. Never require synchronous reads on a browser source.",
        "Dropping the future stops further destination writes and abandons incomplete cache publication. No late completion can write through the cancelled borrow. Independently submitted uploads retain their own storage until safe."
    )]
    pub async fn deliver_async(
        &self,
        request: &ParameterSlice,
        destination: &mut dyn Destination,
    ) -> Result<(), Error> {
        let checked = self.prepare(request, destination)?;
        sketch!(
            "Await each required verified range, sharing the same projection as synchronous delivery. Discard incomplete state on cancellation."
        )
    }

    fn prepare(
        &self,
        request: &ParameterSlice,
        destination: &dyn Destination,
    ) -> Result<crate::VerifiedPlan, Error> {
        let plan = self.mapping(request)?;
        check_window(plan.cost, request.layout.alignment_bytes, destination)?;
        plan.check_mapping()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Window(u64, u64);
    impl Destination for Window {
        fn capacity_bytes(&self) -> u64 {
            self.0
        }
        fn alignment_bytes(&self) -> u64 {
            self.1
        }
        fn write(&mut self, _: u64, _: &[u8]) -> Result<(), Error> {
            panic!("checking a window must never write")
        }
    }

    #[test]
    fn a_window_requires_real_capacity_and_base_alignment() {
        let cost = Cost {
            destination_bytes: 37,
            temporary_bytes: 128,
        };
        for window in [Window(36, 64), Window(40, 8), Window(37, 24)] {
            assert_eq!(check_window(cost, 16, &window), Err(Error::Destination));
        }
        assert_eq!(check_window(cost, 16, &Window(37, 32)), Ok(()));
    }
}
