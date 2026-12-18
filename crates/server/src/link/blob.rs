use anyhow::{Context, Result, bail};
use bytes::Bytes;
use client::route::BLOBS_PATH;
use fabric::gateway::BlobRef;

/// The bytes of `blob` from the gateway replica holding it, asked for once:
/// any answer but the blob fails by the blob and the status, a 502 as any
/// other. A request's body is held only while its exchange lasts, so this
/// is fetched as the request is admitted.
pub async fn fetch(blob: &BlobRef) -> Result<Bytes> {
    let url = format!(
        "{}{BLOBS_PATH}/{}",
        blob.origin.trim_end_matches('/'),
        blob.hash
    );

    let client = crate::http::builder()?
        .build()
        .context("building HTTP client")?;
    let resp = client
        .get(url.as_str())
        .send()
        .await
        .with_context(|| format!("GET {url}"))?;
    let bytes = match resp.status().as_u16() {
        200 => resp.bytes().await.context("reading blob body")?,
        404 => bail!("blob {} not found at {} (404)", blob.hash, blob.origin),
        other => bail!(
            "blob {} was not fetched from {}: status {other}",
            blob.hash,
            blob.origin
        ),
    };

    if bytes.len() as u64 != blob.size {
        bail!(
            "blob {} size mismatch: got {}, expected {}",
            blob.hash,
            bytes.len(),
            blob.size
        );
    }
    let got = blake3::hash(bytes.as_ref()).to_hex().to_string();
    if got != blob.hash {
        bail!("blob {} integrity check failed (got {got})", blob.hash);
    }
    Ok(bytes)
}
