/// Runs `futures` side by side to their ends, their outputs in order: the
/// `n` choices of one request, each its own generation, fly together.
pub async fn join_all<F: std::future::Future>(
    futures: impl IntoIterator<Item = F>,
) -> Vec<F::Output> {
    let mut futures: Vec<_> = futures.into_iter().map(|f| Some(Box::pin(f))).collect();
    let mut outputs: Vec<Option<F::Output>> = futures.iter().map(|_| None).collect();
    std::future::poll_fn(|cx| {
        let mut pending = false;
        for (slot, out) in futures.iter_mut().zip(outputs.iter_mut()) {
            if let Some(future) = slot {
                match future.as_mut().poll(cx) {
                    std::task::Poll::Ready(value) => {
                        *out = Some(value);
                        *slot = None;
                    }
                    std::task::Poll::Pending => pending = true,
                }
            }
        }
        if pending {
            std::task::Poll::Pending
        } else {
            std::task::Poll::Ready(())
        }
    })
    .await;
    outputs.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::future::poll_fn;
    use std::task::{Context, Poll, Waker};

    #[test]
    fn futures_run_side_by_side_and_answer_in_order() {
        // Each waits for all to have started, so none can be run to its end
        // before the next begins.
        let started = Cell::new(0);
        let work = |n: u32| {
            let started = &started;
            let mut counted = false;
            async move {
                poll_fn(|_| {
                    if !std::mem::replace(&mut counted, true) {
                        started.set(started.get() + 1);
                    }
                    if started.get() == 3 {
                        Poll::Ready(())
                    } else {
                        Poll::Pending
                    }
                })
                .await;
                n * 10
            }
        };
        let mut all = std::pin::pin!(join_all([work(1), work(2), work(3)]));
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(all.as_mut().poll(&mut cx), Poll::Pending);
        assert_eq!(all.as_mut().poll(&mut cx), Poll::Ready(vec![10, 20, 30]));
    }
}
