use std::io;

use futures::{
    Sink, SinkExt, Stream, StreamExt,
    stream::{AbortHandle, Abortable},
};
use serde::{Deserialize, Serialize};
use tarpc::transport::channel::{ChannelError, UnboundedChannel};
use tokio_serde::formats::MessagePack;

use super::{
    GatewayInboundClient, GatewayInboundRequest, GatewayInboundResponse, WorkerControlClient,
    WorkerControlRequest, WorkerControlResponse,
};

/// The largest frame either end of a worker–gateway link reads or writes:
/// both ends set it, so a frame one end writes the other can read.
pub const LINK_MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// A call that waits as long as its link lives: it fails when the link goes,
/// never on a timer.
pub fn until_link_lost() -> tarpc::context::Context {
    let mut ctx = tarpc::context::current();
    ctx.deadline = std::time::Instant::now() + std::time::Duration::from_secs(365 * 24 * 60 * 60);
    ctx
}

#[derive(Serialize, Deserialize)]
pub enum TwoWayMessage<Req, Resp> {
    Request(tarpc::ClientMessage<Req>),
    Response(tarpc::Response<Resp>),
}

pub fn dispatch_codec<Item, SinkItem>() -> MessagePack<Item, SinkItem> {
    MessagePack::default()
}

#[derive(thiserror::Error, Debug)]
pub enum ChannelOrIoError {
    #[error(transparent)]
    Channel(#[from] ChannelError),
    #[error(transparent)]
    Io(#[from] io::Error),
}

#[allow(clippy::type_complexity)]
pub fn spawn_twoway<Req1, Resp1, Req2, Resp2, T>(
    transport: T,
) -> (
    UnboundedChannel<tarpc::ClientMessage<Req1>, tarpc::Response<Resp1>>,
    UnboundedChannel<tarpc::Response<Resp2>, tarpc::ClientMessage<Req2>>,
)
where
    T: Stream<Item = Result<TwoWayMessage<Req1, Resp2>, io::Error>>,
    T: Sink<TwoWayMessage<Req2, Resp1>, Error = io::Error>,
    T: Unpin + Send + 'static,
    Req1: Send + 'static,
    Resp1: Send + 'static,
    Req2: Send + 'static,
    Resp2: Send + 'static,
{
    let (server, server_ret) = tarpc::transport::channel::unbounded();
    let (client, client_ret) = tarpc::transport::channel::unbounded();
    let (mut server_sink, mut server_stream) = server.split();
    let (mut client_sink, mut client_stream) = client.split();
    let (mut transport_sink, transport_stream) = transport.split();
    let (outbound_abort, outbound_reg) = AbortHandle::new_pair();
    let (inbound_abort, inbound_reg) = AbortHandle::new_pair();

    tokio::spawn(async move {
        let mut transport_stream = Abortable::new(transport_stream, inbound_reg);
        let res: Result<(), ChannelOrIoError> = async {
            while let Some(msg) = transport_stream.next().await {
                match msg? {
                    TwoWayMessage::Request(req) => server_sink.send(req).await?,
                    TwoWayMessage::Response(rsp) => client_sink.send(rsp).await?,
                }
            }
            Ok(())
        }
        .await;
        drop(server_sink);
        drop(client_sink);
        match res {
            Ok(()) => tracing::debug!("the link's peer closed it"),
            Err(ChannelOrIoError::Channel(e)) => {
                tracing::debug!("mux half closed, tearing the link down: {e}");
            }
            Err(ChannelOrIoError::Io(e)) => tracing::warn!("inbound mux error: {e}"),
        }
        outbound_abort.abort();
    });

    tokio::spawn(async move {
        let _ = futures::future::Abortable::new(
            async move {
                loop {
                    let msg = tokio::select! {
                        item = server_stream.next() => match item {
                            Some(Ok(rsp)) => TwoWayMessage::Response(rsp),
                            _ => break,
                        },
                        item = client_stream.next() => match item {
                            Some(Ok(req)) => TwoWayMessage::Request(req),
                            _ => break,
                        },
                    };
                    if transport_sink.send(msg).await.is_err() {
                        break;
                    }
                }
                let _ = transport_sink.close().await;
            },
            outbound_reg,
        )
        .await;
        // Drop the peer read half too so closing either local end tears down
        // the underlying socket even if another task still holds a client clone.
        inbound_abort.abort();
    });

    (server_ret, client_ret)
}

#[allow(clippy::type_complexity)]
pub fn accept_gateway_link<T>(
    transport: T,
) -> (
    UnboundedChannel<
        tarpc::ClientMessage<GatewayInboundRequest>,
        tarpc::Response<GatewayInboundResponse>,
    >,
    WorkerControlClient,
)
where
    T: Stream<
        Item = Result<TwoWayMessage<GatewayInboundRequest, WorkerControlResponse>, io::Error>,
    >,
    T: Sink<TwoWayMessage<WorkerControlRequest, GatewayInboundResponse>, Error = io::Error>,
    T: Unpin + Send + 'static,
{
    let (server, client) = spawn_twoway::<
        GatewayInboundRequest,
        GatewayInboundResponse,
        WorkerControlRequest,
        WorkerControlResponse,
        _,
    >(transport);
    (
        server,
        WorkerControlClient::new(tarpc::client::Config::default(), client).spawn(),
    )
}

#[allow(clippy::type_complexity)]
pub fn connect_gateway_link<T>(
    transport: T,
) -> (
    UnboundedChannel<
        tarpc::ClientMessage<WorkerControlRequest>,
        tarpc::Response<WorkerControlResponse>,
    >,
    GatewayInboundClient,
)
where
    T: Stream<
        Item = Result<TwoWayMessage<WorkerControlRequest, GatewayInboundResponse>, io::Error>,
    >,
    T: Sink<TwoWayMessage<GatewayInboundRequest, WorkerControlResponse>, Error = io::Error>,
    T: Unpin + Send + 'static,
{
    let (server, client) = spawn_twoway::<
        WorkerControlRequest,
        WorkerControlResponse,
        GatewayInboundRequest,
        GatewayInboundResponse,
        _,
    >(transport);
    (
        server,
        GatewayInboundClient::new(tarpc::client::Config::default(), client).spawn(),
    )
}

pub type GatewayInboundServerChannel = UnboundedChannel<
    tarpc::ClientMessage<GatewayInboundRequest>,
    tarpc::Response<GatewayInboundResponse>,
>;

pub type WorkerControlServerChannel = UnboundedChannel<
    tarpc::ClientMessage<WorkerControlRequest>,
    tarpc::Response<WorkerControlResponse>,
>;

/// Bidirectional in-process gateway <-> worker link backed directly by
/// `tarpc`'s unbounded in-memory channels (no TCP syscalls, no MessagePack
/// serialization, and no two-way mux tasks).
#[allow(clippy::type_complexity)]
pub fn inproc_gateway_link() -> (
    (GatewayInboundServerChannel, WorkerControlClient),
    (WorkerControlServerChannel, GatewayInboundClient),
) {
    let (gw_inbound_srv, gw_inbound_cli) = tarpc::transport::channel::unbounded();
    let (wk_control_srv, wk_control_cli) = tarpc::transport::channel::unbounded();
    let wc_client =
        WorkerControlClient::new(tarpc::client::Config::default(), wk_control_cli).spawn();
    let gw_client =
        GatewayInboundClient::new(tarpc::client::Config::default(), gw_inbound_cli).spawn();
    ((gw_inbound_srv, wc_client), (wk_control_srv, gw_client))
}
