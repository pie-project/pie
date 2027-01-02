use tokenizer::canonical::check_scores;

#[test]
fn preserving_scores_prevents_an_accidental_tie() {
    // IDs 5 and 6 spell a, b. The alternative piece ab has ID 7.
    let scores = [-1.0_f64, -1.0, -2.00000001];
    let narrowed = scores.map(|v| f64::from(v as f32));
    let best = |[a, b, ab]: [f64; 3]| {
        if a + b > ab {
            vec![4, 5, 6]
        } else {
            vec![4, 7]
        }
    };
    assert_eq!(best(scores), [4, 5, 6]);
    assert_eq!(best(narrowed), [4, 7]);
    assert!(check_scores(&scores, &narrowed).is_err());
    assert!(check_scores(&scores, &scores[..2]).is_err());
    check_scores(&scores, &scores).unwrap();
}
