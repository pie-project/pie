use std::sync::Arc;
use std::time::Duration;

use ::grammar::compiler::{GrammarCompiler, GrammarLimits};
use tokenizer::Tokenizer;

type Set = fn(&mut GrammarLimits);

/// Each limit alone refuses a grammar the others let through.
#[test]
fn compiler_enforces_resource_limits() {
    let tokenizer = Arc::new(Tokenizer::from_vocab(&["a", "b", "c"].map(String::from)));
    let limited = |set: Set| {
        let mut limits = GrammarLimits::default();
        set(&mut limits);
        GrammarCompiler::with_limits(tokenizer.clone(), limits)
    };
    let cases: [(&str, Set, &str); 7] = [
        (
            "source",
            |l| l.max_source_bytes = 8,
            r#"root ::= "too long""#,
        ),
        ("repetition", |l| l.max_repetition = 3, r#"root ::= "a"{4}"#),
        (
            "rules",
            |l| l.max_rules = 1,
            "root ::= other\nother ::= \"a\"",
        ),
        (
            "nfa",
            |l| l.max_nfa_states_per_rule = 2,
            r#"root ::= "abc""#,
        ),
        (
            "dfa",
            |l| l.max_dfa_states_per_rule = 2,
            r#"root ::= "abc""#,
        ),
        ("mask", |l| l.max_token_mask_bytes = 1, r"root ::= [a-z]+"),
        (
            "time",
            |l| l.max_compile_duration = Duration::ZERO,
            r#"root ::= "a""#,
        ),
    ];
    for (limit, set, source) in cases {
        assert!(
            limited(|_| ()).compile_ebnf(source, "root").is_ok(),
            "{limit}: none set"
        );
        assert!(
            limited(set).compile_ebnf(source, "root").is_err(),
            "{limit}"
        );
    }
}
