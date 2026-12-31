use std::fs::File;

use crate::backend::{Buffer as _, GpuApi, Memory};
use crate::error::{Fault, Result};
use crate::handles::Handles;

type Job = (u64, u64, u64);

type ChunkJobs = (usize, Vec<Job>);

#[derive(Debug)]
struct Chunk<B: GpuApi> {
    start: u64,
    buffer: B::Buffer,
}

impl<B: GpuApi> Clone for Chunk<B> {
    fn clone(&self) -> Self {
        Chunk {
            start: self.start,
            buffer: self.buffer.clone(),
        }
    }
}

#[derive(Debug)]
pub struct Store<B: GpuApi> {
    chunks: Vec<Chunk<B>>,
    bytes: u64,
}

impl<B: GpuApi> Clone for Store<B> {
    fn clone(&self) -> Self {
        Store {
            chunks: self.chunks.clone(),
            bytes: self.bytes,
        }
    }
}

impl<B: GpuApi> Store<B> {
    pub fn zeroed(device: &B::Context, spans: &[(u64, u64)], ceiling: u64) -> Result<Store<B>> {
        Store::with(device, spans, ceiling, Memory::Device)
    }

    pub fn with(
        device: &B::Context,
        spans: &[(u64, u64)],
        ceiling: u64,
        kind: Memory,
    ) -> Result<Store<B>> {
        let mut chunks: Vec<Chunk<B>> = Vec::new();
        let mut start = 0u64;
        let mut held = 0u64;
        let total = spans
            .last()
            .map_or(0, |&(offset, reserved)| offset + reserved);
        for &(offset, reserved) in spans {
            debug_assert_eq!(
                offset,
                start + held,
                "the spans are packed from zero, in order"
            );
            // (a plane past one binding comes as a span a run of its rows)
            if held > 0 && held + reserved > ceiling {
                chunks.push(Chunk {
                    start,
                    buffer: B::Buffer::with(device, held, kind, crate::books::owners::WEIGHTS)?,
                });
                start += held;
                held = 0;
            }
            held += reserved;
        }

        chunks.push(Chunk {
            start,
            buffer: B::Buffer::with(device, held, kind, crate::books::owners::WEIGHTS)?,
        });
        Ok(Store {
            chunks,
            bytes: total,
        })
    }

    fn locate(&self, offset: u64, len: u64) -> Result<(usize, u64)> {
        let end = offset.checked_add(len).ok_or(Fault::Ceiling {
            what: "bytes of the weight store",
            need: u64::MAX,
            have: self.bytes,
        })?;
        let at = self
            .chunks
            .partition_point(|chunk| chunk.start <= offset)
            .saturating_sub(1);
        let chunk = &self.chunks[at];
        if offset < chunk.start || end > chunk.start + chunk.buffer.bytes() {
            return Err(Fault::Ceiling {
                what: "bytes of one chunk of the weight store",
                need: end,
                have: chunk.start + chunk.buffer.bytes(),
            });
        }
        Ok((at, offset - chunk.start))
    }

    pub fn bind(&self, handles: &Handles<B>, offset: u64, len: u64) -> Result<u32> {
        let (at, local) = self.locate(offset, len)?;
        handles.bind(&self.chunks[at].buffer, local, len)
    }

    /// The bytes from `offset` as the chunks hold them, `(chunk, its byte,
    /// how many)` in order: a plane cut by its rows lies in several.
    fn runs(&self, offset: u64, len: u64) -> Result<Vec<(usize, u64, u64)>> {
        let mut runs = Vec::new();
        let mut done = 0u64;
        loop {
            let (at, local) = self.locate(offset + done, 0)?;
            let here = (self.chunks[at].buffer.bytes() - local).min(len - done);
            if here == 0 && done < len {
                return Err(Fault::Ceiling {
                    what: "bytes of the weight store",
                    need: offset + len,
                    have: self.bytes,
                });
            }
            runs.push((at, local, here));
            done += here;
            if done == len {
                return Ok(runs);
            }
        }
    }

    pub fn write(&mut self, offset: u64, mut bytes: &[u8]) -> Result<()> {
        for (at, local, len) in self.runs(offset, bytes.len() as u64)? {
            let (here, rest) = bytes.split_at(len as usize);
            self.chunks[at].buffer.write(local, here)?;
            bytes = rest;
        }
        Ok(())
    }

    pub fn zero_span(&mut self, offset: u64, len: u64) -> Result<()> {
        for (at, local, len) in self.runs(offset, len)? {
            self.chunks[at].buffer.zero_span(local, len)?;
        }
        Ok(())
    }

    pub fn read(&self, offset: u64, mut into: &mut [u8]) -> Result<()> {
        for (at, local, len) in self.runs(offset, into.len() as u64)? {
            let (here, rest) = into.split_at_mut(len as usize);
            self.chunks[at].buffer.read(local, here)?;
            into = rest;
        }
        Ok(())
    }

    fn group(&self, jobs: &[Job]) -> Result<Vec<ChunkJobs>> {
        let mut groups: Vec<ChunkJobs> = Vec::new();
        for &(into, mut from, len) in jobs {
            for (at, local, len) in self.runs(into, len)? {
                match groups.iter_mut().find(|(chunk, _)| *chunk == at) {
                    Some((_, list)) => list.push((local, from, len)),
                    None => groups.push((at, vec![(local, from, len)])),
                }
                from += len;
            }
        }
        Ok(groups)
    }

    pub fn write_from_file(&mut self, file: &File, jobs: &[Job], threads: usize) -> Result<()> {
        for (at, local) in self.group(jobs)? {
            self.chunks[at]
                .buffer
                .write_from_file(file, &local, threads)?;
        }
        Ok(())
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub fn chunks(&self) -> usize {
        self.chunks.len()
    }
}
