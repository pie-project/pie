//! Which classes a load's lattice names and arms before ready, and the room
//! arming lends a scored fire's capture rows: one rule every engine that
//! records bodies follows: every body is captured before ready, and nothing
//! is built eagerly after it.
//!
//! A class is armed when a plain request lands in it, when a request plain
//! but for capturing scores does (a scored class: an eviction guest's
//! lanes), or when a request plain but for reading the drafts does and the
//! class writes a drafter's output (a drafter's verify). A scored fire's
//! body reads where its lanes' score rows lie through a table the fire
//! stages, so it is the same body wherever the rows lie; at arm time no
//! reader is bound, and arming lends the rows from room the load holds for
//! its synthetic fires, sized by the widest scored fire
//! ([`arming_capture_room`]). A scored class is armed at the lattice's
//! octaves alone ([`scored_buckets`]), beside every plain bucket: its fires
//! pad up to the next and replay there.

use poem_ir::{ClassSet, Request};

/// Whether only its query length and its capturing scores set `request`
/// apart.
#[must_use]
pub fn scores_only(request: &Request) -> bool {
    request.captures_scores() && request.departures() == usize::from(request.query_len() != 1) + 1
}

/// Whether only its query length and its reading the pass's drafts set
/// `request` apart.
#[must_use]
pub fn drafts_only(request: &Request) -> bool {
    request.drafts() && request.departures() == usize::from(request.query_len() != 1) + 1
}

/// Whether only its query length and carrying media set `request` apart.
#[must_use]
pub fn media_only(request: &Request) -> bool {
    request.has_media() && request.departures() == usize::from(request.query_len() != 1) + 1
}

/// Whether only its query length and carrying an adapter set `request` apart.
#[must_use]
pub fn adapter_only(request: &Request) -> bool {
    request.has_adapter() && request.departures() == usize::from(request.query_len() != 1) + 1
}

/// The classes a lattice names and arms, of `landing` (each class's
/// requests): a plain request's, a scored one's ([`scores_only`]), a plain
/// media request's ([`media_only`]), a pure adapted request's
/// ([`adapter_only`]), and a drafter's verify's ([`drafts_only`], where
/// `drafter` says the class writes an output only drafting classes write).
#[must_use]
pub fn lattice_classes(landing: &[Vec<Request>], drafter: impl Fn(usize) -> bool) -> ClassSet {
    ClassSet::of((0..landing.len()).filter(|&class| {
        let requests = &landing[class];
        requests.iter().any(Request::plain)
            || requests.iter().any(scores_only)
            || requests.iter().any(media_only)
            || requests.iter().any(adapter_only)
            || (requests.iter().any(drafts_only) && drafter(class))
    }))
}

/// The pure-adapted classes of `landing`: those a request plain but for
/// carrying an adapter lands in, excluding plain classes.
#[must_use]
pub fn adapted_classes(landing: &[Vec<Request>]) -> ClassSet {
    ClassSet::of((0..landing.len()).filter(|&class| {
        let requests = &landing[class];
        !requests.iter().any(Request::plain) && requests.iter().any(adapter_only)
    }))
}

/// The scored classes of `landing`: those a request plain but for capturing
/// scores lands in, excluding plain classes (traces that do not branch on
/// `Builtin::Scores` collapse scored and plain requests into the same class,
/// which must still arm at every plain bucket).
#[must_use]
pub fn scored_classes(landing: &[Vec<Request>]) -> ClassSet {
    ClassSet::of((0..landing.len()).filter(|&class| {
        let requests = &landing[class];
        !requests.iter().any(Request::plain) && requests.iter().any(scores_only)
    }))
}

/// The buckets a scored class is armed at, of a lattice's `buckets`
/// (ascending): its octaves, the power-of-two points, and its top where that
/// is none, so every fire the lattice holds has one. A structural subset of
/// the plain lattice, never a tuned count: a scored fire pads up to the next
/// of them ([`scored_bucket`]) and replays its body there.
#[must_use]
pub fn scored_buckets(buckets: &[u32]) -> Vec<u32> {
    let mut octaves: Vec<u32> = buckets
        .iter()
        .copied()
        .filter(|bucket| bucket.is_power_of_two())
        .collect();
    if let Some(&top) = buckets.last()
        && octaves.last() != Some(&top)
    {
        octaves.push(top);
    }
    octaves
}

/// The bucket a fire of `rows` rows holding a scored lane pads to: the
/// first of [`scored_buckets`] that holds it; none past the lattice's top.
#[must_use]
pub fn scored_bucket(buckets: &[u32], rows: u32) -> Option<u32> {
    scored_buckets(buckets)
        .into_iter()
        .find(|&bucket| bucket >= rows)
}

/// The bytes of a capturing lane's score rows: a key row of the load's
/// `context` and the page row of its pages of `page_size` right after it,
/// f32.
#[must_use]
pub fn capture_row_bytes(context: u32, page_size: u32) -> u64 {
    let pages = context.div_ceil(page_size.max(1));
    (u64::from(context) + u64::from(pages)) * size_of::<f32>() as u64
}

/// The room arming lends a scored fire's capture rows: a lane's rows for
/// each of the widest fire's `lanes`, where the lattice arms a scored class;
/// none where it arms none. The load holds it beside its synthetic fires'
/// state, counted before ready.
#[must_use]
pub fn arming_capture_room(scored: bool, lanes: u32, context: u32, page_size: u32) -> u64 {
    if scored {
        u64::from(lanes).saturating_mul(capture_row_bytes(context, page_size))
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scored_class_is_armed_beside_the_plain_ones() {
        let plain = Request::new(1, false);
        let scored = Request::new(1, false).capturing_scores(true);
        let both = Request::new(1, false).capturing_scores(true).adapted(true);
        let landing = vec![vec![plain], vec![scored], vec![both]];
        let armed = lattice_classes(&landing, |_| false);
        assert!(armed.contains(0) && armed.contains(1));
        assert!(
            !armed.contains(2),
            "a scored lane with an adapter is not plain but for scores"
        );
        assert_eq!(scored_classes(&landing), ClassSet::of([1usize]));
    }

    #[test]
    fn collapsed_plain_and_scored_requests_stay_plain() {
        let plain = Request::new(24, false);
        let scored = Request::new(24, false).capturing_scores(true);
        let landing = vec![vec![plain, scored]];
        assert!(
            scored_classes(&landing).is_empty(),
            "a class that also serves plain requests must not be restricted to sparse scored buckets"
        );
    }

    #[test]
    fn a_plain_media_class_is_armed_while_adapted_media_stays_eager() {
        let plain = Request::new(24, false);
        let media = Request::new(24, false).with_media(true);
        let adapted_media = Request::new(24, false).with_media(true).adapted(true);
        let landing = vec![vec![plain], vec![media], vec![adapted_media]];
        let armed = lattice_classes(&landing, |_| false);
        assert!(armed.contains(0) && armed.contains(1));
        assert!(
            !armed.contains(2),
            "a media lane with an adapter is not plain media"
        );
    }

    #[test]
    fn a_pure_adapted_class_is_armed_while_compound_adapted_stays_eager() {
        let plain_dec = Request::new(1, false);
        let adapted_dec = Request::new(1, false).adapted(true);
        let adapted_pre = Request::new(24, false).adapted(true);
        let adapted_scored = Request::new(1, false).adapted(true).capturing_scores(true);
        let landing = vec![
            vec![plain_dec],
            vec![adapted_dec],
            vec![adapted_pre],
            vec![adapted_scored],
        ];
        let armed = lattice_classes(&landing, |_| false);
        assert!(armed.contains(0));
        assert!(armed.contains(1), "pure adapted decode must be armed");
        assert!(armed.contains(2), "pure adapted prefill must be armed");
        assert!(
            !armed.contains(3),
            "compound adapted+scored must remain outside plain lattice"
        );
        assert_eq!(adapted_classes(&landing), ClassSet::of([1usize, 2usize]));
    }
}
