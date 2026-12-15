use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use anyhow::{Result, bail};
use grammar::compiled_grammar::CompiledGrammar;
use grammar::compiler::GrammarCompiler;
use grammar::json_schema::JsonSchemaOptions;
use grammar::matcher::GrammarMatcher;
use std::sync::{Arc, OnceLock};
use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

impl pie::inferlet::grammar::Host for ProcessCtx {}

pub struct Grammar {
    pub(crate) compiled: Arc<CompiledGrammar>,
}

impl std::fmt::Debug for Grammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grammar").finish()
    }
}

/// The compiler of grammars over the model's only tokenizer. One of none or
/// of several is refused.
pub(crate) fn grammar_compiler() -> Result<&'static GrammarCompiler> {
    static COMPILER: OnceLock<GrammarCompiler> = OnceLock::new();
    if let Some(compiler) = COMPILER.get() {
        return Ok(compiler);
    }
    let model = crate::model::model();
    let tokenizer = model.tokenizer()?.tokenizer().clone();
    Ok(COMPILER.get_or_init(|| GrammarCompiler::new(tokenizer)))
}

impl pie::inferlet::grammar::HostGrammar for ProcessCtx {
    async fn from_json_schema(
        &mut self,
        schema: String,
    ) -> Result<Result<Resource<Grammar>, String>> {
        match grammar_compiler()?.compile_json_schema(&schema, &JsonSchemaOptions::default()) {
            Ok(compiled) => {
                let grammar = Grammar { compiled };
                Ok(Ok(self.ctx().table.push(grammar)?))
            }
            Err(e) => Ok(Err(e.to_string())),
        }
    }

    async fn json(&mut self) -> Result<Resource<Grammar>> {
        let grammar = Grammar {
            compiled: grammar_compiler()?.compile_builtin_json()?,
        };
        Ok(self.ctx().table.push(grammar)?)
    }

    async fn from_regex(&mut self, pattern: String) -> Result<Result<Resource<Grammar>, String>> {
        match grammar_compiler()?.compile_regex(&pattern) {
            Ok(compiled) => {
                let grammar = Grammar { compiled };
                Ok(Ok(self.ctx().table.push(grammar)?))
            }
            Err(e) => Ok(Err(e.to_string())),
        }
    }

    async fn from_ebnf(&mut self, ebnf: String) -> Result<Result<Resource<Grammar>, String>> {
        match grammar_compiler()?.compile_ebnf(&ebnf, "root") {
            Ok(compiled) => {
                let grammar = Grammar { compiled };
                Ok(Ok(self.ctx().table.push(grammar)?))
            }
            Err(e) => Ok(Err(e.to_string())),
        }
    }

    async fn to_string(&mut self, this: Resource<Grammar>) -> Result<String> {
        let g = self.ctx().table.get(&this)?;
        Ok(g.compiled.grammar().to_string())
    }

    async fn drop(&mut self, this: Resource<Grammar>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

const MAX_ROLLBACK_TOKENS: usize = 64;

pub struct Matcher {
    pub(crate) inner: GrammarMatcher,
}

impl std::fmt::Debug for Matcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Matcher").finish()
    }
}

/// A matcher of `compiled`, which `stop_tokens` end. An id past the
/// vocabulary its mask covers is refused.
fn matcher_of(compiled: Arc<CompiledGrammar>, stop_tokens: Vec<u32>) -> Result<Matcher> {
    let vocab = compiled.vocab_size();
    if let Some(id) = stop_tokens.iter().find(|&&id| id as usize >= vocab) {
        bail!("matcher: stop token {id} is past the tokenizer's vocabulary of {vocab}");
    }
    Ok(Matcher {
        inner: GrammarMatcher::with_compiled(compiled, stop_tokens, MAX_ROLLBACK_TOKENS),
    })
}

/// The stop tokens of a matcher a client opened, whose message states none
/// and whose guest is not there yet: its template's seal where the model has
/// one, and none where it does not (a program's).
///
/// TRANSITIONAL: the grammar host's one read of the template. Once the
/// packages go, no such matcher would have stops (Phase 4: the guest that
/// binds it states them, or the client's message does).
fn sealed_by(template: Option<&dyn chat_template::Instruct>) -> Vec<u32> {
    template.map(|t| t.seal()).unwrap_or_default()
}

/// A matcher at the start of what a client wrote.
pub(crate) fn compile_matcher(source: &client::GrammarSource) -> Result<Matcher> {
    use client::GrammarSource;
    let compiler = grammar_compiler()?;
    let compiled = match source {
        GrammarSource::JsonSchema(schema) => {
            compiler.compile_json_schema(schema, &JsonSchemaOptions::default())?
        }
        GrammarSource::Regex(pattern) => compiler.compile_regex(pattern)?,
        GrammarSource::Ebnf(ebnf) => compiler.compile_ebnf(ebnf, "root")?,
        GrammarSource::Json => compiler.compile_builtin_json()?,
    };
    matcher_of(compiled, sealed_by(crate::model::model().instruct()))
}

impl Matcher {
    /// An independent matcher where this one stands.
    pub(crate) fn fork(&self) -> Matcher {
        Matcher {
            inner: self.inner.fork(),
        }
    }

    /// The tokens allowed next. A complete grammar that nothing may follow
    /// allows its stop tokens and nothing else; with none stated it would
    /// allow no token at all, which a sampler answers with an arbitrary one,
    /// so it is refused.
    fn mask(&mut self) -> Result<Vec<u32>> {
        let mask = self.inner.fill_next_token_mask();
        if self.inner.stop_token_ids().is_empty() && mask.iter().all(|&word| word == 0) {
            bail!(
                "matcher: no token may come next and no stop token was stated to end the \
                 output; check `is-terminated` before asking for a mask"
            );
        }
        Ok(mask)
    }

    /// Whether the output could end here: a guest's `is-terminated`.
    fn could_end(&self) -> bool {
        self.inner.can_terminate()
    }

    /// Whether a stop token ended the match, never so without one stated.
    pub(crate) fn is_terminated(&self) -> bool {
        self.inner.is_terminated()
    }
}

impl pie::inferlet::grammar::HostMatcher for ProcessCtx {
    async fn new(
        &mut self,
        grammar: Resource<Grammar>,
        stop_tokens: Vec<u32>,
    ) -> Result<Resource<Matcher>> {
        let compiled = self.ctx().table.get(&grammar)?.compiled.clone();
        Ok(self.ctx().table.push(matcher_of(compiled, stop_tokens)?)?)
    }

    async fn accept_tokens(
        &mut self,
        this: Resource<Matcher>,
        token_ids: Vec<u32>,
    ) -> Result<Result<(), String>> {
        let matcher = self.ctx().table.get_mut(&this)?;
        for &id in &token_ids {
            if !matcher.inner.accept_token(id) {
                return Ok(Err(format!("token {} rejected by grammar", id)));
            }
        }
        Ok(Ok(()))
    }

    async fn mask(&mut self, this: Resource<Matcher>) -> Result<Vec<u32>> {
        let matcher = self.ctx().table.get_mut(&this)?;
        matcher.mask()
    }

    async fn is_terminated(&mut self, this: Resource<Matcher>) -> Result<bool> {
        let matcher = self.ctx().table.get(&this)?;
        Ok(matcher.could_end())
    }

    async fn reset(&mut self, this: Resource<Matcher>) -> Result<()> {
        let matcher = self.ctx().table.get_mut(&this)?;
        matcher.inner.reset();
        Ok(())
    }

    async fn fork(&mut self, this: Resource<Matcher>) -> Result<Resource<Matcher>> {
        let inner = self.ctx().table.get(&this)?.inner.fork();
        Ok(self.ctx().table.push(Matcher { inner })?)
    }

    async fn rollback(&mut self, this: Resource<Matcher>, num_tokens: u32) -> Result<()> {
        let matcher = self.ctx().table.get_mut(&this)?;
        matcher.inner.rollback(num_tokens as usize);
        Ok(())
    }

    async fn rollback_capacity(&mut self, this: Resource<Matcher>) -> Result<u32> {
        let matcher = self.ctx().table.get(&this)?;
        Ok(matcher.inner.rollback_capacity() as u32)
    }

    async fn drop(&mut self, this: Resource<Matcher>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chat_template::{Instruct, Spec};
    use tokenizer::Tokenizer;

    const IM_START: u32 = 256;
    const IM_END: u32 = 257;
    const END_OF_TEXT: u32 = 258;

    /// Bytes are their own tokens, then ChatML's markers.
    fn vocabulary() -> Arc<Tokenizer> {
        let mut vocab: Vec<String> = (0..=255u8).map(|b| format!("<0x{b:02X}>")).collect();
        for (id, text) in vocab.iter_mut().enumerate().take(127).skip(32) {
            *text = (id as u8 as char).to_string();
        }
        vocab.extend(
            [
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<think>",
                "</think>",
            ]
            .map(String::from),
        );
        Arc::new(Tokenizer::from_vocab(&vocab))
    }

    fn json() -> Arc<CompiledGrammar> {
        GrammarCompiler::new(vocabulary())
            .compile_builtin_json()
            .unwrap()
    }

    fn after(stops: &[u32], text: &str) -> Matcher {
        let mut matcher = matcher_of(json(), stops.to_vec()).unwrap();
        for byte in text.bytes() {
            assert!(
                matcher.inner.accept_token(byte.into()),
                "{text:?} at {byte}"
            );
        }
        matcher
    }

    fn allowed(mask: &[u32]) -> Vec<u32> {
        (0..mask.len() as u32 * 32)
            .filter(|j| (mask[*j as usize / 32] >> (j % 32)) & 1 == 1)
            .collect()
    }

    #[test]
    fn a_matcher_ends_on_any_stop_its_caller_states_and_only_where_the_grammar_could() {
        let stops = [IM_END, END_OF_TEXT];
        let open = after(&stops, "{").mask().unwrap();
        assert!(allowed(&open).contains(&u32::from(b'}')));
        assert!(!stops.iter().any(|stop| allowed(&open).contains(stop)));
        assert!(!after(&stops, "{").inner.accept_token(IM_END));

        for stop in stops {
            let mut done = after(&stops, "{}");
            assert_eq!(allowed(&done.mask().unwrap()), stops);
            assert!(done.inner.accept_token(stop));
            assert!(done.is_terminated());
            assert!(allowed(&done.mask().unwrap()).is_empty());
        }
    }

    #[test]
    fn a_complete_grammar_with_no_stop_tokens_refuses_a_mask() {
        let mut open = after(&[], "{");
        assert!(!open.could_end());
        assert!(!allowed(&open.mask().unwrap()).is_empty());

        let mut done = after(&[], "{}");
        assert!(done.could_end());
        let why = done.mask().unwrap_err().to_string();
        assert!(why.contains("check `is-terminated`"), "{why}");

        // A number could end and could go on: its mask says how.
        let mut number = after(&[], "1");
        assert!(number.could_end());
        assert!(allowed(&number.mask().unwrap()).contains(&u32::from(b'2')));
    }

    #[test]
    fn a_stop_token_past_the_vocabulary_is_refused_by_name() {
        let past = vocabulary().vocab_size() as u32;
        let why = matcher_of(json(), vec![IM_END, past])
            .unwrap_err()
            .to_string();
        assert!(why.contains(&format!("stop token {past}")), "{why}");
    }

    #[test]
    fn a_client_s_matcher_ends_as_its_template_seals_and_a_program_s_by_nothing() {
        let template: Arc<dyn Instruct> = chat_template::build(
            &Spec {
                stop: vec!["<|im_end|>".into(), "<|endoftext|>".into()],
                ..Spec::of("chatml")
            },
            vocabulary(),
        )
        .unwrap();
        // What a package's matcher read itself before its callers stated it.
        assert_eq!(sealed_by(Some(&*template)), [IM_END, END_OF_TEXT]);
        assert!(!sealed_by(Some(&*template)).contains(&IM_START));
        assert!(sealed_by(None).is_empty());
    }
}
