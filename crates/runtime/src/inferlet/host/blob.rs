//! `blob`: bytes the host holds, read by a guest only where it asks. A slice
//! shares its parent's bytes.

use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use anyhow::Result;
use bytes::Bytes;
use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

/// Never written once made, so a slice or a clone shares it.
#[derive(Clone, Debug)]
pub struct Blob {
    pub data: Bytes,
    pub content_type: String,
}

impl Blob {
    #[must_use]
    pub fn new(data: impl Into<Bytes>, content_type: impl Into<String>) -> Self {
        Self {
            data: data.into(),
            content_type: content_type.into(),
        }
    }
}

impl pie::inferlet::blob::Host for ProcessCtx {}

impl pie::inferlet::blob::HostBlob for ProcessCtx {
    async fn from_bytes(&mut self, data: Vec<u8>, content_type: String) -> Result<Resource<Blob>> {
        Ok(self.ctx().table.push(Blob::new(data, content_type))?)
    }

    async fn len(&mut self, this: Resource<Blob>) -> Result<u64> {
        Ok(self.ctx().table.get(&this)?.data.len() as u64)
    }

    async fn content_type(&mut self, this: Resource<Blob>) -> Result<String> {
        Ok(self.ctx().table.get(&this)?.content_type.clone())
    }

    async fn slice(
        &mut self,
        this: Resource<Blob>,
        offset: u64,
        len: u64,
        content_type: String,
    ) -> Result<Result<Resource<Blob>, String>> {
        let data = &self.ctx().table.get(&this)?.data;
        let end = offset.checked_add(len);
        let Some(end) = end.filter(|end| *end <= data.len() as u64) else {
            return Ok(Err(format!(
                "a slice of {len} bytes at {offset} runs past the blob's {} bytes",
                data.len()
            )));
        };
        let part = data.slice(offset as usize..end as usize);
        Ok(Ok(self.ctx().table.push(Blob::new(part, content_type))?))
    }

    async fn read(&mut self, this: Resource<Blob>, offset: u64, max_len: u32) -> Result<Vec<u8>> {
        let data = &self.ctx().table.get(&this)?.data;
        let start = (offset.min(data.len() as u64)) as usize;
        let end = start.saturating_add(max_len as usize).min(data.len());
        Ok(data[start..end].to_vec())
    }

    async fn bytes(&mut self, this: Resource<Blob>) -> Result<Vec<u8>> {
        Ok(self.ctx().table.get(&this)?.data.to_vec())
    }

    async fn drop(&mut self, this: Resource<Blob>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}
