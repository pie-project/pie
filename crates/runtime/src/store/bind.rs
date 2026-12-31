//! A bind short of room for its guest state waits in the planner and is sent
//! again.
//!
//! The shard's pool lays a bind's tables, rings, adapter and scratch itself,
//! at the bind. One it has no room for registers nothing and is answered
//! [`::engine::Error::GuestShort`], in the shape the takes lay it.

use crate::planner::{BindRoomWait, ProcessId};

/// The engine found no room for a bind's guest state now.
#[derive(Debug, thiserror::Error)]
#[error("{0}, so the bind waits for room")]
pub struct BindShort(::engine::Error);

impl BindShort {
    /// The refusal in `error`'s chain, where it is one.
    pub(crate) fn of(error: &anyhow::Error) -> Option<Self> {
        error
            .chain()
            .find_map(|cause| match cause.downcast_ref::<::engine::Error>() {
                Some(::engine::Error::GuestShort {
                    runs,
                    singles,
                    free,
                    lacks,
                }) => Some(Self(::engine::Error::GuestShort {
                    runs: runs.clone(),
                    singles: *singles,
                    free: *free,
                    lacks: *lacks,
                })),
                _ => None,
            })
    }

    /// The room it waits for, `(run, pieces, singles)`: `pieces` free runs
    /// of `run` adjacent chunks and `singles` chunks beside them.
    ///
    /// Its runs are read as long as the longest of them: room for a run of
    /// that length holds a shorter one, so where it stands each part lands.
    /// Its single chunks beside, and as many more as the free ones lacked,
    /// whatever they came to by count: counted alone, chunks in pieces stood
    /// for the bind and nobody was moved for it.
    #[must_use]
    pub fn room(&self) -> (u32, u32, u32) {
        let ::engine::Error::GuestShort {
            runs,
            singles,
            free,
            lacks,
        } = &self.0
        else {
            unreachable!("made of a guest short of room")
        };
        let run = runs.iter().map(|&(run, _)| run).max().unwrap_or(1);
        let pieces = (runs.iter().map(|&(_, pieces)| pieces)).fold(0, u32::saturating_add);
        let asked = run.saturating_mul(pieces).saturating_add(*singles);
        let more = free.saturating_add(*lacks).saturating_sub(asked);
        (run, pieces, singles.saturating_add(more))
    }
}

/// `error` led by its code ([`crate::planner::NEVER_FITS`]) where the engine
/// refuses the bind whatever else it serves ([`::engine::Error::Impossible`]: a
/// program's step past what the device gives one): the request's to shrink. Any
/// other error as it is.
fn never_binds(error: anyhow::Error) -> anyhow::Error {
    let never = error
        .chain()
        .find_map(|cause| match cause.downcast_ref::<::engine::Error>() {
            Some(::engine::Error::Impossible(why)) => Some(why.clone()),
            _ => None,
        });
    match never {
        Some(why) => anyhow::anyhow!(crate::planner::lead_code(crate::planner::NEVER_FITS, why)),
        None => error,
    }
}

/// Runs `bind`, a register+bind of process `pid`'s, until it lands or is
/// refused by name. Short of room for its guest state ([`BindShort`]) it
/// waits by `planned(run, pieces, singles)`, queued in the planner as an
/// admission is (idle cache dropped first, then a resident parked), and binds
/// again once served; only a need past the whole device is refused, by the
/// planner. Where its process is evicted under that wait
/// ([`BindRoomWait::Withdrawn`]) it waits by `resident` for the restore, as a
/// fire does.
///
/// Before it waits, its process's fires already submitted are settled
/// (`settle`): their leases on its working sets go back as they land.
/// Waiting with them unsettled, the process was held between an eviction
/// that waits for those leases and a bind that waits on that eviction.
/// Waiting, the process yields to the planner as an idle one does
/// (`waiting`); past the wait, however it ends, it no longer does.
pub async fn bind_when_resident<T, E, B, W, P, S>(
    pid: ProcessId,
    mut bind: impl FnMut() -> B,
    resident: impl Fn() -> W,
    planned: impl Fn(u32, u32, u32) -> P,
    waiting: impl Fn(bool),
    settle: impl Fn() -> S,
) -> anyhow::Result<T>
where
    E: std::fmt::Display,
    B: std::future::Future<Output = anyhow::Result<T>>,
    W: std::future::Future<Output = Result<(), E>>,
    P: std::future::Future<Output = Result<BindRoomWait, String>>,
    S: std::future::Future<Output = ()>,
{
    struct Ends<'a, F: Fn(bool)>(&'a F);
    impl<F: Fn(bool)> Drop for Ends<'_, F> {
        fn drop(&mut self) {
            (self.0)(false);
        }
    }
    let _ends = Ends(&waiting);
    loop {
        // Binding again, it is no victim while the bind is under way.
        waiting(false);
        let short = match bind().await {
            Ok(bound) => return Ok(bound),
            Err(error) => match BindShort::of(&error) {
                Some(short) => short,
                None => return Err(never_binds(error)),
            },
        };
        settle().await;
        tracing::debug!(%pid, error = %short, "a bind waits in the planner for room");
        waiting(true);
        let (run, pieces, singles) = short.room();
        match planned(run, pieces, singles).await {
            Err(why) => {
                return Err(
                    anyhow::Error::new(short).context(format!("its wait for room ended: {why}"))
                );
            }
            Ok(BindRoomWait::Served) => {}
            Ok(BindRoomWait::Withdrawn) => {
                tracing::debug!(%pid, "a bind's wait for room ends with its eviction");
                waiting(false);
                if let Err(why) = resident().await {
                    return Err(anyhow::Error::new(short).context(format!(
                        "its process was evicted and is not resident again: {why}"
                    )));
                }
            }
        }
    }
}
