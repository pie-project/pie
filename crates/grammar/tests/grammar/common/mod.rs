use std::borrow::Borrow;
use std::sync::Arc;

use ::grammar::grammar::Grammar;
use ::grammar::matcher::GrammarMatcher;
use tokenizer::Tokenizer;

pub fn grammar_accepts(grammar: impl Borrow<Grammar>, input: &str) -> bool {
    let tokenizer = Arc::new(Tokenizer::from_vocab(&["dummy".to_string()]));
    let mut matcher = GrammarMatcher::new(
        Arc::new(grammar.borrow().clone()),
        tokenizer,
        Vec::new(),
        10,
    );
    (input.is_empty() || matcher.accept_string(input)) && matcher.can_terminate()
}

/// A matcher of `grammar` over the tokens `vocab`, none of which ends it.
pub fn matcher_over(grammar: Grammar, vocab: &[&str]) -> GrammarMatcher {
    let vocab: Vec<String> = vocab.iter().map(|token| (*token).to_string()).collect();
    let tokenizer = Arc::new(Tokenizer::from_vocab(&vocab));
    GrammarMatcher::new(Arc::new(grammar), tokenizer, Vec::new(), 10)
}
