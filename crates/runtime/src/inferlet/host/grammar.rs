use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use anyhow::Result;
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

pub(crate) fn grammar_compiler() -> &'static GrammarCompiler {
    static COMPILER: OnceLock<GrammarCompiler> = OnceLock::new();
    COMPILER.get_or_init(|| GrammarCompiler::new(crate::model::model().tokenizer().clone()))
}

impl pie::inferlet::grammar::HostGrammar for ProcessCtx {
    async fn from_json_schema(
        &mut self,
        schema: String,
    ) -> Result<Result<Resource<Grammar>, String>> {
        match grammar_compiler().compile_json_schema(&schema, &JsonSchemaOptions::default()) {
            Ok(compiled) => {
                let grammar = Grammar { compiled };
                Ok(Ok(self.ctx().table.push(grammar)?))
            }
            Err(e) => Ok(Err(e.to_string())),
        }
    }

    async fn json(&mut self) -> Result<Resource<Grammar>> {
        let grammar = Grammar {
            compiled: grammar_compiler().compile_builtin_json()?,
        };
        Ok(self.ctx().table.push(grammar)?)
    }

    async fn from_regex(&mut self, pattern: String) -> Result<Result<Resource<Grammar>, String>> {
        match grammar_compiler().compile_regex(&pattern) {
            Ok(compiled) => {
                let grammar = Grammar { compiled };
                Ok(Ok(self.ctx().table.push(grammar)?))
            }
            Err(e) => Ok(Err(e.to_string())),
        }
    }

    async fn from_ebnf(&mut self, ebnf: String) -> Result<Result<Resource<Grammar>, String>> {
        match grammar_compiler().compile_ebnf(&ebnf, "root") {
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

/// A matcher of `compiled`, ending at the stop tokens the model's template
/// seals a turn by: refused for a model stating none (a program's, whose
/// driver assembles its turns).
fn matcher_of(compiled: Arc<CompiledGrammar>) -> Result<Matcher> {
    let stop_tokens = crate::model::model().templated()?.seal();
    Ok(Matcher {
        inner: GrammarMatcher::with_compiled(compiled, stop_tokens, MAX_ROLLBACK_TOKENS),
    })
}

/// A matcher at the start of what a client wrote.
pub(crate) fn compile_matcher(source: &client::GrammarSource) -> Result<Matcher> {
    use client::GrammarSource;
    let compiler = grammar_compiler();
    matcher_of(match source {
        GrammarSource::JsonSchema(schema) => {
            compiler.compile_json_schema(schema, &JsonSchemaOptions::default())?
        }
        GrammarSource::Regex(pattern) => compiler.compile_regex(pattern)?,
        GrammarSource::Ebnf(ebnf) => compiler.compile_ebnf(ebnf, "root")?,
        GrammarSource::Json => compiler.compile_builtin_json()?,
    })
}

impl Matcher {
    /// An independent matcher where this one stands.
    pub(crate) fn fork(&self) -> Matcher {
        Matcher {
            inner: self.inner.fork(),
        }
    }

    pub(crate) fn is_terminated(&self) -> bool {
        self.inner.is_terminated()
    }
}

impl pie::inferlet::grammar::HostMatcher for ProcessCtx {
    async fn new(&mut self, grammar: Resource<Grammar>) -> Result<Resource<Matcher>> {
        let compiled = self.ctx().table.get(&grammar)?.compiled.clone();
        Ok(self.ctx().table.push(matcher_of(compiled)?)?)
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
        Ok(matcher.inner.fill_next_token_mask())
    }

    async fn is_terminated(&mut self, this: Resource<Matcher>) -> Result<bool> {
        let matcher = self.ctx().table.get(&this)?;
        Ok(matcher.inner.can_terminate())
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
