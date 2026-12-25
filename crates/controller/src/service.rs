use std::io;

use futures::{Stream, StreamExt, future};
use tarpc::serde_transport::tcp;
#[cfg(unix)]
use tarpc::serde_transport::unix;
use tarpc::server::{BaseChannel, Channel};
use tarpc::tokio_serde::formats::Bincode;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use fabric::control::{
    Ack, Control, ControlRequest, ControlResponse, GatewayInfo, Neighbors, PoolInfo, PoolOrders,
    RoutingTable, WorkerInfo, WorkerStatus,
};
use ids::{GatewayId, MemberId, PoolId, WorkerId};

use crate::Handle;

#[derive(Clone)]
struct ControlServer {
    handle: Handle,
}

impl Control for ControlServer {
    async fn register_worker(self, _: tarpc::context::Context, info: WorkerInfo) -> WorkerId {
        self.handle.register_worker(info).await
    }

    async fn register_gateway(self, _: tarpc::context::Context, info: GatewayInfo) -> GatewayId {
        self.handle.register_gateway(info).await
    }

    async fn register_pool(self, _: tarpc::context::Context, info: PoolInfo) -> PoolId {
        self.handle.register_pool(info).await
    }

    async fn deregister_worker(self, _: tarpc::context::Context, id: WorkerId) {
        self.handle.deregister_worker(id).await;
    }

    async fn deregister_pool(self, _: tarpc::context::Context, id: PoolId) {
        self.handle.deregister_pool(id).await;
    }

    async fn heartbeat(self, _: tarpc::context::Context, id: MemberId) -> Ack {
        self.handle.heartbeat(id).await
    }

    async fn report_worker(self, _: tarpc::context::Context, id: WorkerId, status: WorkerStatus) {
        self.handle.report_worker(id, status).await;
    }

    async fn watch_worker(self, _: tarpc::context::Context, id: WorkerId, since: u64) -> Neighbors {
        self.handle.watch_worker_poll(id, since).await
    }

    async fn watch_gateway(self, _: tarpc::context::Context, since: u64) -> RoutingTable {
        self.handle.watch_gateway_poll(since).await
    }

    async fn watch_pool(self, _: tarpc::context::Context, id: PoolId, since: u64) -> PoolOrders {
        self.handle.watch_pool_poll(id, since).await
    }

    async fn report_state(
        self,
        _: tarpc::context::Context,
        worker: WorkerId,
        report: fabric::control::StateReport,
    ) {
        self.handle.report_state(worker, report);
    }

    async fn locate(
        self,
        _: tarpc::context::Context,
        asker: WorkerId,
        keys: Vec<fabric::control::Key>,
    ) -> Vec<(WorkerId, String, u32)> {
        self.handle.locate(asker, &keys)
    }

    async fn link(self, _: tarpc::context::Context, worker: WorkerId) -> Option<String> {
        self.handle.link(worker)
    }

    async fn watch_directory(
        self,
        _: tarpc::context::Context,
        since: u64,
    ) -> fabric::control::DirectoryView {
        self.handle.watch_directory_poll(since).await
    }

    async fn cluster_events(
        self,
        _: tarpc::context::Context,
        gateway: GatewayId,
        events: Vec<fabric::control::ProcessEvent>,
    ) {
        self.handle.cluster_events(gateway, events);
    }

    async fn watch_decisions(
        self,
        _: tarpc::context::Context,
        gateway: GatewayId,
        since: u64,
    ) -> fabric::control::GatewayDecisions {
        self.handle.watch_decisions_poll(gateway, since).await
    }
}

pub(crate) async fn serve(
    listen_addr: &str,
    handle: Handle,
    cancel: CancellationToken,
) -> io::Result<(String, JoinHandle<()>)> {
    let server = ControlServer { handle };
    if let Some(path) = listen_addr
        .strip_prefix("unix://")
        .or_else(|| listen_addr.strip_prefix("unix:"))
    {
        #[cfg(unix)]
        {
            let incoming = unix::listen(path, Bincode::default).await?;
            let bound = listen_addr.to_string();
            tracing::info!(listen = %bound, "controller serving Control (tarpc/uds)");
            Ok((
                bound,
                tokio::spawn(async move {
                    tokio::select! {
                        _ = serve_loop(incoming, server) => {}
                        _ = cancel.cancelled() => {}
                    }
                }),
            ))
        }
        #[cfg(not(unix))]
        {
            let _ = (path, server, cancel);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "{listen_addr}: a `unix://` control address requires a unix-domain socket; this platform speaks `tcp://`"
                ),
            ))
        }
    } else {
        let tcp_addr = listen_addr.strip_prefix("tcp://").unwrap_or(listen_addr);
        let incoming = tcp::listen(tcp_addr, Bincode::default).await?;
        let bound = incoming.local_addr().to_string();
        let incoming = incoming.inspect(no_nagle);
        tracing::info!(listen = %bound, "controller serving Control (tarpc/tcp)");
        Ok((
            bound,
            tokio::spawn(async move {
                tokio::select! {
                    _ = serve_loop(incoming, server) => {}
                    _ = cancel.cancelled() => {}
                }
            }),
        ))
    }
}

/// An accepted connection's small replies go out at once: with Nagle's
/// algorithm on, one sent before the last is acknowledged waits out the
/// peer's delayed ACK (40 ms on Linux), as a gateway's view update did
/// behind the reply before it.
fn no_nagle<Item, SinkItem, Codec>(
    conn: &io::Result<
        tarpc::serde_transport::Transport<tokio::net::TcpStream, Item, SinkItem, Codec>,
    >,
) {
    if let Ok(conn) = conn {
        let _ = conn.get_ref().set_nodelay(true);
    }
}

async fn serve_loop<T>(incoming: impl Stream<Item = io::Result<T>>, server: ControlServer)
where
    T: tarpc::Transport<tarpc::Response<ControlResponse>, tarpc::ClientMessage<ControlRequest>>
        + Send
        + 'static,
{
    incoming
        .filter_map(|conn| future::ready(conn.ok()))
        .map(BaseChannel::with_defaults)
        .for_each_concurrent(None, |channel| {
            let server = server.clone();
            channel
                .execute(server.serve())
                .for_each_concurrent(None, |request| async move {
                    tokio::spawn(request);
                })
        })
        .await;
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;
    use tarpc::serde_transport::tcp;
    use tarpc::tokio_serde::formats::Bincode;

    use fabric::control::{ControlRequest, ControlResponse};

    /// A connection the listener accepts has Nagle's algorithm off.
    #[tokio::test]
    async fn an_accepted_connection_sends_without_delay() {
        let incoming = tcp::listen("127.0.0.1:0", Bincode::<
            tarpc::ClientMessage<ControlRequest>,
            tarpc::Response<ControlResponse>,
        >::default)
        .await
        .expect("a loopback listener");
        let at = incoming.local_addr();
        let mut incoming = incoming.inspect(super::no_nagle);
        let _client = tcp::connect(at, Bincode::<
            tarpc::Response<ControlResponse>,
            tarpc::ClientMessage<ControlRequest>,
        >::default)
        .await
        .expect("it connects");
        let accepted = incoming
            .next()
            .await
            .expect("a connection")
            .expect("accepted");
        assert!(accepted.get_ref().nodelay().expect("its option reads"));
    }
}
