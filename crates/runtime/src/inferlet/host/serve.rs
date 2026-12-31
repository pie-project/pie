//! `serve`: the response a driver builds for the request its route handed
//! it. The host owns it: a driver makes one only through these
//! constructors, and only the host writes it to the client, as
//! [`ServeEvent`]s on the sink its launch was given.

use crate::inferlet::ProcessCtx;
use crate::inferlet::host::blob::Blob;
use crate::inferlet::host::pie;
use crate::inferlet::host::session::idle_while;
use crate::server::body::BodyOut;
use anyhow::Result;
use bytes::Bytes;
use client::message::BodyPart;
use pie::inferlet::serve::Message;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::sync::mpsc::Sender;
use wasmtime::component::{Accessor, HasSelf, Resource};
use wasmtime_wasi::WasiView;

/// What a served request's client is sent, in order: one head, its body's
/// chunks, and the end, or an abort where the body is cut short.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeEvent {
    Head {
        status: u16,
        headers: Vec<(String, String)>,
    },
    Chunk {
        data: Bytes,
        text: bool,
    },
    End,
    Abort,
}

/// Where a served launch's response goes. Bounded: a driver writing faster
/// than its client reads waits for room.
pub type ServeSink = Sender<ServeEvent>;

/// How many events a served response holds unsent before its driver waits.
pub const SERVE_EVENTS_HELD: usize = 16;

/// A request's body as the driver is handed it: here already, or to come.
pub(crate) enum Arriving {
    Whole(Bytes),
    Open(BodyOut),
}

/// A request's body, read by its driver.
pub struct Body {
    left: Arc<Mutex<Arriving>>,
    content_type: String,
}

impl Body {
    pub(crate) fn new(body: Arriving, content_type: String) -> Body {
        Body {
            left: Arc::new(Mutex::new(body)),
            content_type,
        }
    }
}

impl Arriving {
    async fn next(&mut self) -> Option<Message> {
        match self {
            Arriving::Whole(bytes) => {
                let bytes = std::mem::take(bytes);
                (!bytes.is_empty()).then(|| Message::Binary(bytes.to_vec()))
            }
            Arriving::Open(body) => body.next().await.map(|part| match part {
                BodyPart::Text(text) => Message::Text(text),
                BodyPart::Binary(bytes) => Message::Binary(bytes.into_vec()),
                BodyPart::End => Message::Binary(Vec::new()),
            }),
        }
    }

    async fn whole(&mut self) -> Result<Bytes, String> {
        match self {
            Arriving::Whole(bytes) => Ok(std::mem::take(bytes)),
            Arriving::Open(body) => body.whole(crate::server::max_upload()).await,
        }
    }
}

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
                let _ = sink
                    .send(ServeEvent::Chunk {
                        data: body,
                        text: false,
                    })
                    .await;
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

impl pie::inferlet::serve::HostBody for ProcessCtx {
    async fn drop(&mut self, this: Resource<Body>) -> Result<()> {
        self.ctx().table.delete(this)?;
        Ok(())
    }
}

impl pie::inferlet::serve::HostBodyWithStore<ProcessCtx> for HasSelf<ProcessCtx> {
    async fn next(
        accessor: &Accessor<ProcessCtx, Self>,
        this: Resource<Body>,
    ) -> Result<Option<Message>> {
        let (pid, waits, left) = accessor.with(|mut access| {
            let ctx = access.get();
            let left = ctx.ctx().table.get(&this)?.left.clone();
            anyhow::Ok((ctx.id(), ctx.guest_waits(), left))
        })?;
        Ok(idle_while(pid, &waits, async { left.lock().await.next().await }).await)
    }

    async fn whole(
        accessor: &Accessor<ProcessCtx, Self>,
        this: Resource<Body>,
    ) -> Result<Result<Resource<Blob>, String>> {
        let (pid, waits, left, content_type) = accessor.with(|mut access| {
            let ctx = access.get();
            let body = ctx.ctx().table.get(&this)?;
            let (left, content_type) = (body.left.clone(), body.content_type.clone());
            anyhow::Ok((ctx.id(), ctx.guest_waits(), left, content_type))
        })?;
        match idle_while(pid, &waits, async { left.lock().await.whole().await }).await {
            Ok(bytes) => Ok(Ok(accessor.with(|mut access| {
                (access.get().ctx().table).push(Blob::new(bytes, content_type))
            })?)),
            Err(why) => Ok(Err(why)),
        }
    }
}

impl pie::inferlet::serve::HostBodyStreamWithStore<ProcessCtx> for HasSelf<ProcessCtx> {
    async fn ready(accessor: &Accessor<ProcessCtx, Self>, _: Resource<BodyStream>) -> Result<()> {
        let (waits, sink) = accessor.with(|mut access| {
            let ctx = access.get();
            (ctx.guest_waits(), ctx.serve_sink().cloned())
        });
        if let Some(sink) = sink
            && waits.outside(sink.reserve()).await.is_err()
        {
            anyhow::bail!("the served request's client is gone");
        }
        Ok(())
    }
}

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

    async fn write(&mut self, this: Resource<BodyStream>, message: Message) -> Result<()> {
        self.ctx().table.get(&this)?;
        let (data, text) = match message {
            Message::Text(text) => (Bytes::from(text), true),
            Message::Binary(bytes) => (Bytes::from(bytes), false),
        };
        if !data.is_empty() {
            let chunk = ServeEvent::Chunk { data, text };
            let sent = send_served(self.serve_sink().cloned(), chunk);
            self.guest_waits().outside(sent).await?;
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
            let chunk = ServeEvent::Chunk { data, text: false };
            let sent = send_served(self.serve_sink().cloned(), chunk);
            self.guest_waits().outside(sent).await?;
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
