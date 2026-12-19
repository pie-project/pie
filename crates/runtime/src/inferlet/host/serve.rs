//! `serve`: the response a driver builds for the request its route handed
//! it. The host owns it: a driver makes one only through these
//! constructors, and only the host writes it to the client, as
//! [`ServeEvent`]s on the sink its launch was given.

use crate::inferlet::ProcessCtx;
use crate::inferlet::host::blob::Blob;
use crate::inferlet::host::pie;
use anyhow::Result;
use bytes::Bytes;
use tokio::sync::mpsc::Sender;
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

/// Where a served launch's response goes. Bounded: a driver writing faster
/// than its client reads waits for room.
pub type ServeSink = Sender<ServeEvent>;

/// How many events a served response holds unsent before its driver waits.
pub const SERVE_EVENTS_HELD: usize = 16;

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
pub struct BodyStream;

impl Response {
    /// Sends this response to `sink`, its head and body where it is whole.
    pub async fn send(self, sink: &ServeSink) {
        if let Response::Whole {
            status,
            headers,
            body,
        } = self
        {
            let _ = sink.send(ServeEvent::Head { status, headers }).await;
            if !body.is_empty() {
                let _ = sink.send(ServeEvent::Chunk(body)).await;
            }
        }
        let _ = sink.send(ServeEvent::End).await;
    }
}

/// Sends `event` to a launch's client through `sink`, once it has room;
/// fails where the client is gone, which ends the driver.
async fn send_served(sink: Option<ServeSink>, event: ServeEvent) -> Result<()> {
    if let Some(sink) = sink
        && sink.send(event).await.is_err()
    {
        anyhow::bail!("the served request's client is gone");
    }
    Ok(())
}

/// A whole response is refused once a body stream opened: the client has
/// its head already, and the stream's cut short.
fn refuse_whole_after_stream(ctx: &ProcessCtx) -> Result<()> {
    if ctx.serve_opened() {
        anyhow::bail!("the driver made a whole response after opening a body stream");
    }
    Ok(())
}

impl pie::inferlet::serve::Host for ProcessCtx {}

impl pie::inferlet::serve::HostResponse for ProcessCtx {
    async fn bytes(
        &mut self,
        status: u16,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    ) -> Result<Resource<Response>> {
        refuse_whole_after_stream(self)?;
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
        refuse_whole_after_stream(self)?;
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
        send_served(
            self.serve_sink().cloned(),
            ServeEvent::Head { status, headers },
        )
        .await?;
        Ok(Ok(self.ctx().table.push(BodyStream)?))
    }

    async fn write(&mut self, this: Resource<BodyStream>, chunk: Vec<u8>) -> Result<()> {
        self.ctx().table.get(&this)?;
        if !chunk.is_empty() {
            send_served(
                self.serve_sink().cloned(),
                ServeEvent::Chunk(Bytes::from(chunk)),
            )
            .await?;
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
            send_served(self.serve_sink().cloned(), ServeEvent::Chunk(data)).await?;
        }
        Ok(())
    }

    async fn finish(&mut self, this: Resource<BodyStream>) -> Result<Resource<Response>> {
        self.ctx().table.delete(this)?;
        self.finish_serve_stream();
        Ok(self.ctx().table.push(Response::Streamed)?)
    }

    async fn drop(&mut self, this: Resource<BodyStream>) -> Result<()> {
        self.ctx().table.delete(this)?;
        // The client's stream ends cut short; one already gone needs no word.
        let _ = send_served(self.serve_sink().cloned(), ServeEvent::Abort).await;
        Ok(())
    }
}
