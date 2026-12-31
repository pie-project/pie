use super::*;
use crate::store::kv::page_table::WorkingSetId;
use crate::store::registry::Stores;

fn stores_of(seats: usize) -> Stores {
    let model = crate::store::registry::register_model(16, &[64], &[seats]);
    crate::store::registry::get(model, 0)
}

fn set(stores: &Stores) -> WorkingSetId {
    stores.kv.lock().create_working_set()
}

/// Seats a fire of one lane on each of `sets`; none where it still waits
/// once everything else has run.
async fn seat(
    stores: &Stores,
    sets: &[WorkingSetId],
) -> Option<Result<impl Sized + use<>, String>> {
    let mut req = crate::engine::FireRequest {
        lanes: (sets.iter())
            .map(|_| ::engine::Lane::default().into())
            .collect(),
        ..crate::engine::FireRequest::default()
    };
    let groups: LaneGroups = (sets.iter().enumerate())
        .map(|(lane, &ws)| (ws, vec![lane]))
        .collect();
    let wait = std::time::Duration::from_millis(200);
    tokio::time::timeout(wait, seat_lane_slots(&mut req, stores, &groups))
        .await
        .ok()
}

/// A program that opens more sets than there are seats, and fires them one
/// after another, waits for none of its own: the sets no fire rides give
/// theirs up.
#[tokio::test(flavor = "current_thread")]
async fn a_program_of_more_sets_than_seats_fires_them_all() {
    let stores = stores_of(2);
    let sets: Vec<_> = (0..5).map(|_| set(&stores)).collect();
    for ws in sets.iter().chain(&sets) {
        let seated = seat(&stores, &[*ws]).await;
        assert!(seated.is_some_and(|seated| seated.is_ok()), "{ws:?}");
    }
}

/// A fire takes all the seats it lacks or none, so two that each lack some
/// never wait on one another; it waits for fires on their way alone, and
/// one of more lanes than there are seats is refused by name.
#[tokio::test(flavor = "current_thread")]
async fn a_fire_short_of_seats_holds_none_and_goes_as_they_settle() {
    let stores = stores_of(3);
    let [a, b, c, d] = std::array::from_fn(|_| set(&stores));
    let first = seat(&stores, &[a, b]).await.expect("free").unwrap();
    assert!(seat(&stores, &[c, d]).await.is_none(), "one seat is free");
    let lone = seat(&stores, &[c]).await.expect("still free").unwrap();
    assert!(seat(&stores, &[c, d]).await.is_none());
    let wanted = [c, d];
    let (second, ()) = tokio::join!(seat(&stores, &wanted), async {
        tokio::task::yield_now().await;
        drop(first);
    });
    assert!(second.is_some_and(|second| second.is_ok()), "a's settled");
    drop(lone);
    let refused = seat(&stores, &[a, b, c, d]).await.expect("at once");
    assert!(refused.is_err_and(|why| why.contains(crate::planner::NEVER_FITS)));
}
