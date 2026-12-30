//! A guest's outbound `wasi:http` request, sent to the addresses its host
//! name resolved to when `network_allowed_hosts` checked them, and to no
//! other: the name is resolved once, so a DNS answer that changes between
//! the check and the connection (rebinding) never reaches an address the
//! policy refuses. The name still goes out as the request's `Host` and as
//! its TLS server name.

use core::future::poll_fn;
use core::pin::{Pin, pin};
use core::task::{Context, Poll, ready};
use std::future::Future;
use std::net::SocketAddr;
use std::time::Duration;

use bytes::Bytes;
use http::uri::Scheme;
use http::{Request, Response};
use http_body::Body;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use wasmtime_wasi_http::io::TokioIo;
use wasmtime_wasi_http::{Error, RequestOptions};

use crate::inferlet::sandbox::NetworkPolicy;

/// The host's wait on each step where the request's options name none.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

trait Stream: AsyncRead + AsyncWrite + Send + Sync + Unpin + 'static {}
impl<T: AsyncRead + AsyncWrite + Send + Sync + Unpin + 'static> Stream for T {}

/// `req` sent to what `lookup` resolves its host to, every address held to
/// `network` first; the response, and the connection's own work to drive.
pub(super) async fn send<L, F>(
    network: NetworkPolicy,
    lookup: L,
    mut req: Request<impl Body<Data = Bytes, Error = Error> + Send + 'static>,
    options: Option<RequestOptions>,
) -> Result<
    (
        Response<impl Body<Data = Bytes, Error = Error>>,
        impl Future<Output = Result<(), Error>> + Send,
    ),
    Error,
>
where
    L: FnOnce(String, u16) -> F,
    F: Future<Output = std::io::Result<Vec<SocketAddr>>>,
{
    // With no network at all the name is not looked up either: a lookup is
    // itself a message out.
    if !network.allow {
        return Err(Error::DestinationIpProhibited);
    }
    let uri = req.uri();
    let authority = uri.authority().ok_or(Error::HttpRequestUriInvalid)?.clone();
    let tls = uri.scheme() == Some(&Scheme::HTTPS);
    let port = authority.port_u16().unwrap_or(if tls { 443 } else { 80 });
    let host = authority
        .host()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string();

    let addrs = lookup(host.clone(), port)
        .await
        .map_err(|_| Error::DestinationNotFound)?;
    if addrs.is_empty() || !addrs.iter().all(|addr| network.check(addr)) {
        return Err(Error::DestinationIpProhibited);
    }

    let connect_timeout = options
        .and_then(|o| o.connect_timeout)
        .unwrap_or(DEFAULT_TIMEOUT);
    let first_byte_timeout = options
        .and_then(|o| o.first_byte_timeout)
        .unwrap_or(DEFAULT_TIMEOUT);
    let between_bytes_timeout = options
        .and_then(|o| o.between_bytes_timeout)
        .unwrap_or(DEFAULT_TIMEOUT);

    let stream = match tokio::time::timeout(connect_timeout, TcpStream::connect(&addrs[..])).await {
        Ok(stream) => stream.map_err(Error::Connect)?,
        Err(..) => return Err(Error::ConnectionTimeout),
    };
    let stream: Box<dyn Stream> = if tls {
        let roots = rustls::RootCertStore {
            roots: webpki_roots::TLS_SERVER_ROOTS.into(),
        };
        let config = rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth();
        let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(config));
        let name = match host.parse::<std::net::IpAddr>() {
            Ok(ip) => rustls::pki_types::ServerName::from(ip),
            Err(_) => rustls::pki_types::ServerName::try_from(host)?,
        };
        Box::new(connector.connect(name, stream).await.map_err(Error::Tls)?)
    } else {
        Box::new(stream)
    };
    let (mut sender, conn) = tokio::time::timeout(
        connect_timeout,
        hyper::client::conn::http1::Builder::new().handshake(TokioIo::new(stream)),
    )
    .await
    .map_err(|_| Error::ConnectionTimeout)??;

    if !req.headers().contains_key(http::header::HOST) {
        let value = http::HeaderValue::from_str(authority.as_str())
            .map_err(|_| Error::HttpRequestUriInvalid)?;
        req.headers_mut().insert(http::header::HOST, value);
    }
    // The request line names only the path: scheme and authority go to a proxy.
    *req.uri_mut() = http::Uri::builder()
        .path_and_query(
            req.uri()
                .path_and_query()
                .map(|p| p.as_str())
                .unwrap_or("/"),
        )
        .build()
        .expect("comes from a valid request");

    let send = async move {
        let res = tokio::time::timeout(first_byte_timeout, sender.send_request(req))
            .await
            .map_err(|_| Error::ConnectionReadTimeout)?
            .map_err(Error::from)?;
        // Tokio panics on an `interval` of zero.
        let between = between_bytes_timeout.max(Duration::new(0, 1));
        let mut timeout = tokio::time::interval(between);
        timeout.reset();
        Ok::<_, Error>(res.map(|incoming| Incoming { incoming, timeout }))
    };
    let mut send = pin!(send);
    let mut conn = Some(conn);
    // The response awaited while the connection's I/O is driven.
    let res = poll_fn(|cx| match send.as_mut().poll(cx) {
        Poll::Ready(res) => Poll::Ready(res),
        Poll::Pending => {
            let Some(fut) = conn.as_mut() else {
                return Poll::Pending;
            };
            let res = ready!(Pin::new(fut).poll(cx));
            conn = None;
            match res {
                Ok(()) => send.as_mut().poll(cx),
                Err(err) => Poll::Ready(Err(Error::from(err))),
            }
        }
    })
    .await?;
    Ok((res, async move {
        let Some(conn) = conn.take() else {
            return Ok(());
        };
        conn.await.map_err(|err| {
            if err.is_timeout() {
                Error::HttpResponseTimeout
            } else {
                err.into()
            }
        })
    }))
}

/// A response body that fails where no byte comes for its between-bytes
/// timeout.
struct Incoming {
    incoming: hyper::body::Incoming,
    timeout: tokio::time::Interval,
}

impl Body for Incoming {
    type Data = Bytes;
    type Error = Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, Error>>> {
        match Pin::new(&mut self.incoming).poll_frame(cx) {
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Ready(Some(Err(err))) => Poll::Ready(Some(Err(if err.is_timeout() {
                Error::HttpResponseTimeout
            } else {
                Error::from(err)
            }))),
            Poll::Ready(Some(Ok(frame))) => {
                self.timeout.reset();
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Pending => {
                ready!(self.timeout.poll_tick(cx));
                Poll::Ready(Some(Err(Error::ConnectionReadTimeout)))
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.incoming.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.incoming.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// A name that answers the allowed loopback first and a refused address
    /// after: the request reaches the loopback, its `Host` the name, and the
    /// name is asked once.
    #[tokio::test]
    async fn a_name_answering_otherwise_later_is_connected_where_it_was_checked() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut head = Vec::new();
            let mut buf = [0u8; 1024];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = sock.read(&mut buf).await.unwrap();
                assert!(n > 0, "the request ended early");
                head.extend_from_slice(&buf[..n]);
            }
            sock.write_all(b"HTTP/1.1 204 No Content\r\ncontent-length: 0\r\n\r\n")
                .await
                .unwrap();
            String::from_utf8(head).unwrap()
        });

        let network = NetworkPolicy::parse(true, &["127.0.0.1/32".into()]).unwrap();
        let asked = AtomicUsize::new(0);
        let lookup = |host: String, port: u16| {
            assert_eq!(host, "rebind.invalid");
            let n = asked.fetch_add(1, Ordering::SeqCst);
            let ip = if n == 0 {
                [127, 0, 0, 1]
            } else {
                [10, 0, 0, 1]
            };
            async move { Ok(vec![SocketAddr::from((ip, port))]) }
        };
        let req = Request::get(format!("http://rebind.invalid:{port}/x"))
            .body(
                http_body_util::Empty::<Bytes>::new()
                    .map_err(|never: std::convert::Infallible| match never {}),
            )
            .unwrap();
        use http_body_util::BodyExt;
        let (res, io) = send(network, lookup, req, None).await.unwrap();
        assert_eq!(res.status(), 204);
        drop(res);
        _ = io.await;
        let head = server.await.unwrap().to_ascii_lowercase();
        assert!(head.starts_with("get /x http/1.1"), "{head}");
        assert!(
            head.contains(&format!("host: rebind.invalid:{port}")),
            "{head}"
        );
        assert_eq!(asked.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_name_resolving_to_a_refused_address_is_refused() {
        let network = NetworkPolicy::parse(true, &["127.0.0.1/32".into()]).unwrap();
        let lookup = |_: String, port: u16| async move {
            Ok(vec![
                SocketAddr::from(([127, 0, 0, 1], port)),
                SocketAddr::from(([10, 0, 0, 1], port)),
            ])
        };
        let req = Request::get("http://mixed.invalid/")
            .body(
                http_body_util::Empty::<Bytes>::new()
                    .map_err(|never: std::convert::Infallible| match never {}),
            )
            .unwrap();
        use http_body_util::BodyExt;
        let err = send(network, lookup, req, None).await.err().unwrap();
        assert!(matches!(err, Error::DestinationIpProhibited), "{err:?}");
    }

    #[tokio::test]
    async fn with_no_network_no_name_is_looked_up() {
        let network = NetworkPolicy::parse(false, &[]).unwrap();
        let lookup = |host: String, _: u16| async move { panic!("{host} is looked up") };
        let req = Request::get("http://named.invalid/")
            .body(
                http_body_util::Empty::<Bytes>::new()
                    .map_err(|never: std::convert::Infallible| match never {}),
            )
            .unwrap();
        use http_body_util::BodyExt;
        let err = send(network, lookup, req, None).await.err().unwrap();
        assert!(matches!(err, Error::DestinationIpProhibited), "{err:?}");
    }
}
