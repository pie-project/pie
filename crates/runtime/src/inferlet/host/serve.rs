//! `serve`: the response a driver builds for the request its route handed
//! it. The host owns it: a driver makes one only through these
//! constructors, and only the host writes it to the client, as
//! [`ServeEvent`]s on the sink its launch was given.
#![allow(dead_code, reason = "the worker's serve launch comes next")]

use crate::inferlet::ProcessCtx;
use crate::inferlet::host::blob::Blob;
use crate::inferlet::host::pie;
use anyhow::Result;
use bytes::Bytes;
use tokio::sync::mpsc::UnboundedSender;
use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

/// What a served request's client is sent, in order: one head, its body's
/// chunks, and the end, or an abort where the body is cut short.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeEvent {
    Head {
        status: u16,
        headers: Vec<(String, String)>,
    },
    Chunk(Bytes),
    End,
    Abort,
}

/// Where a served launch's response goes.
pub type ServeSink = UnboundedSender<ServeEvent>;

/// A whole response, or the end of a streamed one.
#[derive(Debug)]
pub enum Response {
    Whole {
        status: u16,
        headers: Vec<(String, String)>,
        body: Bytes,
    },
    /// Its head and body went out through a body stream already.
    Streamed,
}

/// A body sent as it is written. Dropped unfinished, it aborts the client's
/// stream.
#[derive(Debug)]
pub struct BodyStream {
    finished: bool,
}

impl Response {
    /// Sends this response to `sink`, its head and body where it is whole.
    pub fn send(self, sink: &ServeSink) {
        if let Response::Whole {
            status,
            headers,
            body,
        } = self
        {
            let _ = sink.send(ServeEvent::Head { status, headers });
            if !body.is_empty() {
                let _ = sink.send(ServeEvent::Chunk(body));
            }
        }
        let _ = sink.send(ServeEvent::End);
    }
}

impl ProcessCtx {
    fn send_served(&self, event: ServeEvent) {
        if let Some(sink) = self.serve_sink() {
            let _ = sink.send(event);
        }
    }
}

impl pie::inferlet::serve::Host for ProcessCtx {}

impl pie::inferlet::serve::HostResponse for ProcessCtx {
    async fn bytes(
        &mut self,
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    ) -> Result<Resource<Response>> {
        Ok(self.ctx().table.push(Response::Whole {
            status,
            headers,
            body: Bytes::from(body),
        })?)
    }

    async fn blob(
        &mut self,
        status: u16,
        headers: Vec<(String, String)>,
        body: Resource<Blob>,
    ) -> Result<Resource<Response>> {
        let body = self.ctx().table.get(&body)?.data.clone();
        Ok(self.ctx().table.push(Response::Whole {
            status,
            headers,
            body,
        })?)
    }

    async fn drop(&mut self, this: Resource<Response>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

impl pie::inferlet::serve::HostBodyStream for ProcessCtx {
    async fn open(
        &mut self,
        status: u16,
        headers: Vec<(String, String)>,
    ) -> Result<Result<Resource<BodyStream>, String>> {
        if self.serve_sink().is_none() {
            return Ok(Err(
                "a body stream answers a served request, and this launch serves none".into(),
            ));
        }
        if !self.open_serve_stream() {
            return Ok(Err("this request's response is opened already".into()));
        }
        self.send_served(ServeEvent::Head { status, headers });
        Ok(Ok(self.ctx().table.push(BodyStream { finished: false })?))
    }

    async fn write(&mut self, this: Resource<BodyStream>, chunk: Vec<u8>) -> Result<()> {
        self.ctx().table.get(&this)?;
        if !chunk.is_empty() {
            self.send_served(ServeEvent::Chunk(Bytes::from(chunk)));
        }
        Ok(())
    }

    async fn write_blob(
        &mut self,
        this: Resource<BodyStream>,
        chunk: Resource<Blob>,
    ) -> Result<()> {
        self.ctx().table.get(&this)?;
        let data = self.ctx().table.get(&chunk)?.data.clone();
        if !data.is_empty() {
            self.send_served(ServeEvent::Chunk(data));
        }
        Ok(())
    }

    async fn finish(&mut self, this: Resource<BodyStream>) -> Result<Resource<Response>> {
        self.ctx().table.delete(this)?;
        Ok(self.ctx().table.push(Response::Streamed)?)
    }

    async fn drop(&mut self, this: Resource<BodyStream>) -> Result<()> {
        let stream = self.ctx().table.delete(this)?;
        if !stream.finished {
            self.send_served(ServeEvent::Abort);
        }
        Ok(())
    }
}
