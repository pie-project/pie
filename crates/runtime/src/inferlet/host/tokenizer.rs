use std::sync::Arc;

use anyhow::Result;
use tokenizer::Mark;
use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use crate::model;
use crate::model::tokenizers::Named;
use pie::inferlet::tokenizer as wit;

/// A guest's hold on one of the model's tokenizers.
pub struct Handle(pub(crate) Arc<Named>);

fn token_table<'a>(tokens: impl Iterator<Item = (u32, &'a [u8])>) -> Vec<wit::Token> {
    tokens
        .map(|(id, bytes)| wit::Token {
            id,
            bytes: bytes.to_vec(),
        })
        .collect()
}

const TOKENIZER_OFFLOAD_THRESHOLD: usize = 64;

/// The model's only tokenizer, which the functions off a handle answer for.
fn only() -> Result<Arc<Named>> {
    model::model().tokenizer().cloned()
}

async fn encode(named: Arc<Named>, text: String) -> Result<Vec<u32>> {
    if text.len() < TOKENIZER_OFFLOAD_THRESHOLD * 4 {
        return Ok(named.tokenizer().encode(&text));
    }
    Ok(crate::rt::spawn_blocking(move || named.tokenizer().encode(&text)).await?)
}

async fn encode_marked(named: Arc<Named>, run: Vec<wit::Piece>) -> Result<Vec<u32>> {
    let size: usize = run.iter().map(|piece| piece.text.len()).sum();
    let encode = move || {
        let mark = |mark| match mark {
            wit::Mark::Control => Mark::Control,
            wit::Mark::Data => Mark::Data,
        };
        let run: Vec<_> = (run.iter())
            .map(|piece| (mark(piece.mark), piece.text.as_str()))
            .collect();
        named.tokenizer().encode_marked(&run)
    };
    if size < TOKENIZER_OFFLOAD_THRESHOLD * 4 {
        return Ok(encode());
    }
    Ok(crate::rt::spawn_blocking(encode).await?)
}

async fn decode(named: Arc<Named>, tokens: Vec<u32>) -> Result<String> {
    if tokens.len() < TOKENIZER_OFFLOAD_THRESHOLD {
        return Ok(named.decode(&tokens));
    }
    Ok(crate::rt::spawn_blocking(move || named.decode(&tokens)).await?)
}

async fn tokens_with_prefix(named: Arc<Named>, prefix: Vec<u8>) -> Result<Vec<u32>> {
    let scan = move || named.tokenizer().ids_with_prefix(&prefix);
    Ok(crate::rt::spawn_blocking(scan).await?)
}

impl ProcessCtx {
    fn named(&mut self, this: &Resource<Handle>) -> Result<Arc<Named>> {
        Ok(self.ctx().table.get(this)?.0.clone())
    }
}

impl wit::Host for ProcessCtx {
    async fn get(&mut self, name: String) -> Result<Option<Resource<Handle>>> {
        let model = model::model();
        let Some(named) = model.tokenizer_named(&name)? else {
            return Ok(None);
        };
        Ok(Some(self.ctx().table.push(Handle(named.clone()))?))
    }

    async fn list(&mut self) -> Result<Vec<String>> {
        let mut names: Vec<String> = model::model().tokenizer_names().cloned().collect();
        names.sort();
        Ok(names)
    }

    async fn encode(&mut self, text: String) -> Result<Vec<u32>> {
        encode(only()?, text).await
    }

    async fn decode(&mut self, tokens: Vec<u32>) -> Result<Result<String, String>> {
        decode(only()?, tokens).await.map(Ok)
    }

    async fn vocabs(&mut self) -> Result<Vec<wit::Token>> {
        let named = only()?;
        Ok(crate::rt::spawn_blocking(move || token_table(named.vocabs())).await?)
    }

    async fn token_bytes(&mut self, tokens: Vec<u32>) -> Result<Vec<Vec<u8>>> {
        Ok(only()?.token_bytes(&tokens))
    }

    async fn tokens_with_prefix(&mut self, prefix: Vec<u8>) -> Result<Vec<u32>> {
        tokens_with_prefix(only()?, prefix).await
    }

    async fn split_regex(&mut self) -> Result<String> {
        // a guest reads "no single regex" as the empty string
        Ok((only()?.tokenizer().split_regex())
            .unwrap_or_default()
            .to_owned())
    }

    async fn special_tokens(&mut self) -> Result<Vec<wit::Token>> {
        Ok(token_table(only()?.tokenizer().special_tokens()))
    }

    async fn role(&mut self, name: String) -> Result<Option<u32>> {
        Ok(only()?.role(&name))
    }
}

impl wit::HostHandle for ProcessCtx {
    async fn encode(&mut self, this: Resource<Handle>, text: String) -> Result<Vec<u32>> {
        encode(self.named(&this)?, text).await
    }

    async fn encode_marked(
        &mut self,
        this: Resource<Handle>,
        run: Vec<wit::Piece>,
    ) -> Result<Vec<u32>> {
        encode_marked(self.named(&this)?, run).await
    }

    async fn decode(
        &mut self,
        this: Resource<Handle>,
        tokens: Vec<u32>,
    ) -> Result<Result<String, String>> {
        decode(self.named(&this)?, tokens).await.map(Ok)
    }

    async fn token_id(&mut self, this: Resource<Handle>, literal: String) -> Result<Option<u32>> {
        Ok(self.named(&this)?.tokenizer().token_to_id(&literal))
    }

    async fn token_bytes(
        &mut self,
        this: Resource<Handle>,
        tokens: Vec<u32>,
    ) -> Result<Vec<Vec<u8>>> {
        Ok(self.named(&this)?.token_bytes(&tokens))
    }

    async fn tokens_with_prefix(
        &mut self,
        this: Resource<Handle>,
        prefix: Vec<u8>,
    ) -> Result<Vec<u32>> {
        tokens_with_prefix(self.named(&this)?, prefix).await
    }

    async fn special_tokens(&mut self, this: Resource<Handle>) -> Result<Vec<wit::Token>> {
        Ok(token_table(self.named(&this)?.tokenizer().special_tokens()))
    }

    async fn vocab_size(&mut self, this: Resource<Handle>) -> Result<u32> {
        Ok(self.named(&this)?.tokenizer().vocab_size() as u32)
    }

    async fn role(&mut self, this: Resource<Handle>, name: String) -> Result<Option<u32>> {
        Ok(self.named(&this)?.role(&name))
    }

    async fn drop(&mut self, this: Resource<Handle>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}
