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

    /// `len` bytes at `offset`, sharing these bytes: O(1). A range past the
    /// end is refused with both figures.
    pub fn slice(&self, offset: u64, len: u64, content_type: String) -> Result<Self, String> {
        let Some(end) = offset
            .checked_add(len)
            .filter(|end| *end <= self.data.len() as u64)
        else {
            return Err(format!(
                "a slice of {len} bytes at {offset} runs past the blob's {} bytes",
                self.data.len()
            ));
        };
        // within `data.len()`, a `usize`
        Ok(Self::new(
            self.data.slice(offset as usize..end as usize),
            content_type,
        ))
    }

    /// Where `needle` first starts at or after `start`.
    #[must_use]
    pub fn find(&self, needle: &[u8], start: u64) -> Option<u64> {
        let start = usize::try_from(start).ok()?;
        if needle.is_empty() || start > self.data.len() {
            return None;
        }
        self.data[start..]
            .windows(needle.len())
            .position(|w| w == needle)
            .map(|at| (start + at) as u64)
    }

    /// At most `max_len` bytes at `offset`; none past the end.
    #[must_use]
    pub fn window(&self, offset: u64, max_len: u32) -> &[u8] {
        let start = offset.min(self.data.len() as u64) as usize;
        let end = start.saturating_add(max_len as usize).min(self.data.len());
        &self.data[start..end]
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
        match self
            .ctx()
            .table
            .get(&this)?
            .slice(offset, len, content_type)
        {
            Ok(part) => Ok(Ok(self.ctx().table.push(part)?)),
            Err(why) => Ok(Err(why)),
        }
    }

    async fn read(&mut self, this: Resource<Blob>, offset: u64, max_len: u32) -> Result<Vec<u8>> {
        Ok(self
            .ctx()
            .table
            .get(&this)?
            .window(offset, max_len)
            .to_vec())
    }

    async fn find(
        &mut self,
        this: Resource<Blob>,
        needle: Vec<u8>,
        start: u64,
    ) -> Result<Option<u64>> {
        Ok(self.ctx().table.get(&this)?.find(&needle, start))
    }

    async fn bytes(&mut self, this: Resource<Blob>) -> Result<Vec<u8>> {
        Ok(self.ctx().table.get(&this)?.data.to_vec())
    }

    async fn drop(&mut self, this: Resource<Blob>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Blob;

    #[test]
    fn a_slice_is_a_view_of_the_same_bytes() {
        let blob = Blob::new(
            b"--b\r\nhello world\r\n--b--".to_vec(),
            "multipart/form-data",
        );
        let part = blob.slice(5, 11, "text/plain".into()).unwrap();
        assert_eq!(&part.data[..], b"hello world");
        assert_eq!(part.content_type, "text/plain");
        assert_eq!(part.data.as_ptr(), blob.data[5..].as_ptr(), "no copy");
        let word = part.slice(6, 5, "text/plain".into()).unwrap();
        assert_eq!(&word.data[..], b"world");
        assert_eq!(word.data.as_ptr(), blob.data[11..].as_ptr(), "no copy");
    }

    #[test]
    fn a_slice_past_the_end_is_refused() {
        let blob = Blob::new(vec![0u8; 8], "");
        assert!(blob.slice(8, 0, String::new()).unwrap().data.is_empty());
        assert_eq!(
            blob.slice(4, 5, String::new()).unwrap_err(),
            "a slice of 5 bytes at 4 runs past the blob's 8 bytes"
        );
        assert!(blob.slice(u64::MAX, 2, String::new()).is_err());
    }

    #[test]
    fn a_needle_is_found_from_where_it_is_asked() {
        let blob = Blob::new(b"--b\r\nx\r\n--b--".to_vec(), "");
        assert_eq!(blob.find(b"--b", 0), Some(0));
        assert_eq!(blob.find(b"\r\n--b", 1), Some(6));
        assert_eq!(blob.find(b"--b", 99), None);
        assert_eq!(blob.find(b"zz", 0), None);
    }

    #[test]
    fn a_window_stops_at_the_end() {
        let blob = Blob::new(b"0123456789".to_vec(), "");
        assert_eq!(blob.window(2, 3), b"234");
        assert_eq!(blob.window(8, 100), b"89");
        assert!(blob.window(20, 4).is_empty());
    }
}
