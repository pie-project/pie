use spec_macros::spec;
use std::task::{Context, Poll, Waker};

#[spec("Wait for the reply.")]
#[ensures(|out| *out == Ok(7))]
async fn reply() -> Result<u8, ()> {
    let value = std::future::ready(Ok(7)).await?;
    Ok(value)
}

#[test]
fn a_postcondition_can_follow_an_await() {
    let mut future = std::pin::pin!(reply());
    assert_eq!(
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(Ok(7))
    );
}

#[test]
fn dropping_a_pending_future_skips_the_return_check() {
    #[spec("Wait indefinitely.")]
    #[ensures(|_| false)]
    async fn wait() {
        std::future::pending::<()>().await;
    }

    let mut future = Box::pin(wait());
    assert!(
        future
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending()
    );
    drop(future);
}

#[test]
#[should_panic(expected = "postcondition failed")]
fn an_early_error_still_runs_the_return_check() {
    #[spec("This deliberately violates the contract.")]
    #[ensures(|result| result.is_ok())]
    async fn fail() -> Result<(), ()> {
        std::future::ready(Err(())).await?;
        Ok(())
    }

    let _ = std::pin::pin!(fail()).poll(&mut Context::from_waker(Waker::noop()));
}
