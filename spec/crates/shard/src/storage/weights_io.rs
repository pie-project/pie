//! The only adapter between weight execution and the Pie device protocol.
use device::{Device, SubmissionError};
use spec_macros::spec;
use std::{future::poll_fn, sync::Arc};
use weights::{Dispatch, Error, Resources, VerifiedPlan};

pub(super) async fn load<R: Reservation>(
    device: Arc<dyn Device>,
    plan: Arc<VerifiedPlan>,
    resources: Arc<R>,
) -> Result<(), Error> {
    weights::execute(plan, resources, |batch| issue(device.as_ref(), batch)).await
}

#[spec(
    "Bind exactly the supplied slots. Transfer strong leases into the live bindings before submitting. The device keeps them even when the shard drops its wait. Never reselect kernels or rebuild a schedule."
)]
pub(super) trait Reservation: Resources {
    /// Resolve host bytes and resident windows. Check rights, readiness, generations and actual overlap.
    fn bind(&self, bindings: Vec<weights::Bound>) -> Result<Vec<device::Bound>, Error>;
}

fn failure(error: device::Error) -> Error {
    match error {
        device::Error::NeedBytes(_) => Error::InsufficientMemory,
        device::Error::Busy => Error::Unavailable("device busy".into()),
        device::Error::Unsupported {
            operation, target, ..
        } => Error::Unsupported(format!("{operation} on {target}")),
        device::Error::UnsupportedTransform(id) => {
            Error::Unsupported(format!("weight transform {id:?}"))
        }
        device::Error::Invalid(reason) | device::Error::Build(reason) => Error::Unavailable(reason),
        device::Error::Failed(reason) => Error::Unavailable(reason),
        device::Error::CapabilityLost => Error::Unavailable("device lost".into()),
        device::Error::InvalidBinding => Error::Destination,
    }
}

/// Start now. Only the completion wait is lazy.
fn issue<R: Reservation>(
    device: &dyn Device,
    batch: Dispatch<R>,
) -> Result<impl Future<Output = Result<(), Error>> + use<R>, Error> {
    let (plan, bindings, resources) = batch.into_parts();
    let revisions = plan
        .transforms
        .iter()
        .map(|t| program::Revision {
            name: t.implementation.name.clone(),
            revision: t.implementation.revision.clone(),
        })
        .collect();
    wait(device.submit_load(plan.graph.clone(), revisions, resources.bind(bindings)?))
}

fn wait(
    result: Result<device::Submission, SubmissionError>,
) -> Result<impl Future<Output = Result<(), Error>>, Error> {
    let (mut submission, failed) = match result {
        Ok(work) => (work, None),
        Err(SubmissionError::NeverStarted(e)) => return Err(failure(e)),
        Err(SubmissionError::MayHaveStarted { error, submission }) => {
            (submission, Some(failure(*error)))
        }
    };
    Ok(async move {
        let done = poll_fn(|cx| submission.progress.poll(cx)).await;
        if !done.stopped
            || done
                .writes
                .iter()
                .any(|w| !matches!(w, device::Write::Finished(_)))
        {
            return Err(Error::Destination);
        }
        failed.map_or_else(|| done.status.map_err(failure), Err)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::task::{Context, Poll, Waker};

    struct PendingOnce(bool, Option<device::Completion>);
    impl device::Flight for PendingOnce {
        fn cancel(&self) {}
        fn poll(&mut self, cx: &mut Context<'_>) -> Poll<device::Completion> {
            if std::mem::take(&mut self.0) {
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            Poll::Ready(self.1.take().unwrap())
        }
    }

    fn work(stopped: bool, writes: Vec<device::Write>) -> device::Submission {
        device::Submission {
            available: vec![],
            progress: Box::new(PendingOnce(
                true,
                Some(device::Completion {
                    status: Ok(()),
                    writes,
                    outputs: vec![],
                    stopped,
                }),
            )),
        }
    }

    #[test]
    fn only_a_definite_refusal_skips_the_wait() {
        assert!(matches!(
            wait(Err(SubmissionError::NeverStarted(
                device::Error::NeedBytes(1)
            ))),
            Err(Error::InsufficientMemory)
        ));
        let result = Err(SubmissionError::MayHaveStarted {
            error: Box::new(device::Error::Busy),
            submission: work(true, vec![]),
        });
        let mut done = std::pin::pin!(wait(result).unwrap());
        let mut cx = Context::from_waker(Waker::noop());
        assert!(done.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            done.as_mut().poll(&mut cx),
            Poll::Ready(Err(Error::Unavailable("device busy".into())))
        );
    }

    #[test]
    fn success_requires_stopped_work_and_complete_writes() {
        let effect = command::Operand::Write(command::View::Range(command::Region {
            slot: command::Slot(0),
            bytes: 0..4,
        }));
        for (submission, expected) in [
            (work(false, vec![]), Err(Error::Destination)),
            (
                work(
                    true,
                    vec![device::Write::Uncertain(device::Destination::Transfer(
                        effect.clone(),
                    ))],
                ),
                Err(Error::Destination),
            ),
            (
                work(
                    true,
                    vec![device::Write::Untouched(device::Destination::Transfer(
                        effect.clone(),
                    ))],
                ),
                Err(Error::Destination),
            ),
            (
                work(
                    true,
                    vec![device::Write::Finished(device::Destination::Transfer(
                        effect,
                    ))],
                ),
                Ok(()),
            ),
        ] {
            let mut done = std::pin::pin!(wait(Ok(submission)).unwrap());
            let mut cx = Context::from_waker(Waker::noop());
            assert!(done.as_mut().poll(&mut cx).is_pending());
            assert_eq!(done.as_mut().poll(&mut cx), Poll::Ready(expected));
        }
    }
}
