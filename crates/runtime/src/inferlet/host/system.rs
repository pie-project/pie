use crate::inferlet::ProcessCtx;
use crate::inferlet::host::blob::Blob;
use crate::inferlet::host::pie;
use crate::inferlet::shared;

use anyhow::Result;
use wasmtime::component::{Accessor, HasSelf, Resource};
use wasmtime_wasi::WasiView;

/// What `ctx`'s program asks of the file `name` it ships, on its way: its
/// guest waits on the outside until it is here.
fn asked(
    ctx: &ProcessCtx,
    name: String,
) -> impl Future<Output = Result<Option<Vec<u8>>, String>> + Send + use<> {
    let waits = ctx.guest_waits();
    let files = ctx.program().and_then(shared::of);
    async move {
        match files {
            Some(files) => waits.outside(files.read(name)).await,
            None => Ok(None),
        }
    }
}

/// `read` as `ctx`'s guest holds it.
fn held(
    ctx: &mut ProcessCtx,
    read: Result<Option<Vec<u8>>, String>,
) -> Result<Result<Option<Resource<Blob>>, String>> {
    Ok(match read {
        Ok(Some(bytes)) => Ok(Some(ctx.ctx().table.push(Blob::new(bytes, ""))?)),
        Ok(None) => Ok(None),
        Err(why) => Err(why),
    })
}

impl pie::inferlet::system::Host for ProcessCtx {
    async fn instance_id(&mut self) -> Result<String> {
        Ok(self.id().to_string())
    }

    async fn declare_restartable(&mut self) -> Result<()> {
        // Run again from its input, it would find its handles spent.
        if self.handles().is_none() {
            crate::inferlet::process::declare_restartable(self.id());
        }
        Ok(())
    }

    async fn shared_blocking(
        &mut self,
        name: String,
    ) -> Result<Result<Option<Resource<Blob>>, String>> {
        let read = asked(self, name).await;
        held(self, read)
    }
}

impl pie::inferlet::system::HostWithStore<ProcessCtx> for HasSelf<ProcessCtx> {
    async fn shared(
        accessor: &Accessor<ProcessCtx, Self>,
        name: String,
    ) -> Result<Result<Option<Resource<Blob>>, String>> {
        let read = accessor.with(|mut access| asked(access.get(), name));
        let read = read.await;
        accessor.with(|mut access| held(access.get(), read))
    }
}
