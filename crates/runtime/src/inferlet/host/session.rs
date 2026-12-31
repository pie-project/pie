use crate::handle::{Kind, Moved};
use crate::inferlet::host::blob::Blob;
use crate::inferlet::host::frames::{Frames, Pcm, audio_extension, image_extension};
use crate::inferlet::host::pie;
use crate::inferlet::host::pie::inferlet::frames::{AudioFormat, ImageFormat};
use crate::inferlet::host::pie::inferlet::session::{Handle, HandleKind};
use crate::inferlet::process;
use crate::inferlet::{ProcessCtx, ProcessEvent};
use crate::server;
use anyhow::{Context, Result};
use wasmtime::component::{Accessor, HasSelf, Resource};
use wasmtime_wasi::WasiView;

/// Runs `wait` with the process marked idle: a process waiting on its client
/// is the one whose KV the planner may move off the device first.
/// A wait its guest gives up leaves the process idle no more.
pub(super) async fn idle_while<T>(
    pid: crate::inferlet::ProcessId,
    waits: &process::GuestWaits,
    wait: impl Future<Output = T>,
) -> T {
    struct Idle(crate::inferlet::ProcessId);
    impl Idle {
        fn set(&self, idle: bool) {
            if let Some(planner) = crate::planner::planner_of(self.0) {
                planner.set_idle(self.0, idle);
            }
            crate::policy::report(crate::policy::Event::Idle(self.0, idle));
        }
    }
    impl Drop for Idle {
        fn drop(&mut self) {
            self.set(false);
        }
    }
    let idle = Idle(pid);
    idle.set(true);
    waits.outside(wait).await
}

impl ProcessCtx {
    /// Whether the launch expected `name`, which then lands with it at exit.
    fn gave(&mut self, name: &str, kind: Kind, rep: u32) -> bool {
        match self.handles() {
            Some(handles) if handles.expects(name) => {
                handles.give(name.to_string(), Moved { kind, rep });
                true
            }
            _ => false,
        }
    }
}

fn suggested_name(name: &str, extension: &str) -> String {
    let base = name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches('.');
    let base = if base.is_empty() { "output" } else { base };
    if std::path::Path::new(base)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(extension))
    {
        base.to_string()
    } else {
        format!("{base}.{extension}")
    }
}

fn bare_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or("").trim();
    let base = base.trim_matches('.');
    if base.is_empty() {
        "output".to_string()
    } else {
        base.to_string()
    }
}

async fn resolve_client_id(ctx: &mut ProcessCtx) -> Option<server::ClientId> {
    if let Some(cached) = ctx.client_id_fast() {
        return cached;
    }
    process::get_client_id(ctx.id()).await.ok().flatten()
}

async fn stream_out(ctx: &mut ProcessCtx, bytes: Vec<u8>, name: String) -> Result<()> {
    let process_id = ctx.id();
    if let Some(client_id) = resolve_client_id(ctx).await {
        server::send_file(client_id, process_id, bytes.into(), Some(name))?;
    }
    Ok(())
}

/// `event` to process `ctx`'s client, if it has one.
async fn deliver(ctx: &mut ProcessCtx, event: &ProcessEvent, what: &str) {
    let process_id = ctx.id();
    if let Some(client_id) = resolve_client_id(ctx).await
        && let Err(err) = server::send_event(client_id, process_id, event)
    {
        if server::session_closed(client_id) {
            // Its client left (a disconnect, a cancel): no one to tell.
            tracing::debug!(client_id, process_id = %process_id, error = %err, "{what} delivery failed");
        } else {
            tracing::warn!(client_id, process_id = %process_id, error = %err, "{what} delivery failed");
        }
    }
}

impl pie::inferlet::session::Host for ProcessCtx {
    async fn set_props(&mut self, props: String) -> Result<Result<(), String>> {
        let changes: client::Props = match serde_json::from_str(&props) {
            Ok(changes) => changes,
            Err(e) => return Ok(Err(format!("set-props: not a JSON object: {e}"))),
        };
        let (merged, changed) = match client::props::merge(self.props(), changes) {
            Ok(merged) => merged,
            Err(why) => return Ok(Err(format!("set-props: {why}"))),
        };
        if !changed.is_empty() {
            self.set_props(merged.clone());
            crate::policy::report(crate::policy::Event::PropsChanged(
                self.id(),
                merged,
                changed,
            ));
        }
        Ok(Ok(()))
    }

    async fn cached_tokens(&mut self) -> Result<u32> {
        Ok(u32::try_from(self.tokens_cached()).unwrap_or(u32::MAX))
    }

    async fn send(&mut self, message: String) -> Result<()> {
        crate::inferlet::process::gate::giving_back(self).await?;
        deliver(self, &ProcessEvent::Message(message), "session.send").await;
        Ok(())
    }

    async fn send_file(&mut self, data: Resource<Blob>, name: Option<String>) -> Result<()> {
        crate::inferlet::process::gate::giving_back(self).await?;
        let data = self.ctx().table.get(&data)?.data.clone();
        let process_id = self.id();
        if let Some(client_id) = resolve_client_id(self).await {
            let name = name.as_deref().map(bare_name);
            server::send_file(client_id, process_id, data, name)?;
        }
        Ok(())
    }

    async fn send_frames(
        &mut self,
        f: Resource<Frames>,
        format: ImageFormat,
        sound: Option<Resource<Pcm>>,
        name: String,
    ) -> Result<Result<(), String>> {
        crate::inferlet::process::gate::giving_back(self).await?;
        let table = &self.ctx().table;
        let sound = match &sound {
            Some(pcm) => Some(table.get(pcm)?),
            None => None,
        };
        let encoded = match table.get(&f)?.encode(format, sound) {
            Ok(bytes) => bytes,
            Err(e) => return Ok(Err(e)),
        };
        let name = suggested_name(&name, image_extension(format));
        stream_out(self, encoded, name).await?;
        Ok(Ok(()))
    }

    async fn send_pcm(
        &mut self,
        p: Resource<Pcm>,
        format: AudioFormat,
        name: String,
    ) -> Result<Result<(), String>> {
        crate::inferlet::process::gate::giving_back(self).await?;
        let encoded = self.ctx().table.get(&p)?.encode(format);
        let name = suggested_name(&name, audio_extension(format));
        stream_out(self, encoded, name).await?;
        Ok(Ok(()))
    }

    async fn file(&mut self, name: String) -> Result<Option<Resource<Blob>>> {
        match ProcessCtx::file(self, &name) {
            Some(bytes) => Ok(Some(self.ctx().table.push(Blob::new(bytes, ""))?)),
            None => Ok(None),
        }
    }

    async fn take(&mut self, name: String, kind: HandleKind) -> Result<Option<Handle>> {
        let moved = match kind {
            HandleKind::WorkingSet => Kind::WorkingSet,
            HandleKind::Matcher => Kind::Matcher,
            HandleKind::Frames => Kind::Frames,
            HandleKind::Pcm => Kind::Pcm,
        };
        let Some(rep) = self
            .handles()
            .and_then(|handles| handles.take(&name, moved))
        else {
            return Ok(None);
        };
        Ok(Some(match kind {
            HandleKind::WorkingSet => Handle::WorkingSet(Resource::new_own(rep)),
            HandleKind::Matcher => Handle::Matcher(Resource::new_own(rep)),
            HandleKind::Frames => Handle::Frames(Resource::new_own(rep)),
            HandleKind::Pcm => Handle::Pcm(Resource::new_own(rep)),
        }))
    }

    async fn give(&mut self, name: String, h: Handle) -> Result<Result<(), String>> {
        let (kind, rep, what) = match &h {
            Handle::WorkingSet(ws) => (Kind::WorkingSet, ws.rep(), "working set"),
            Handle::Matcher(matcher) => (Kind::Matcher, matcher.rep(), "matcher"),
            Handle::Frames(f) => (Kind::Frames, f.rep(), "frames"),
            Handle::Pcm(p) => (Kind::Pcm, p.rep(), "pcm"),
        };
        if self.gave(&name, kind, rep) {
            return Ok(Ok(()));
        }
        match h {
            Handle::WorkingSet(ws) => {
                pie::inferlet::working_set::HostWorkingSet::drop(self, ws).await?
            }
            Handle::Matcher(matcher) => {
                pie::inferlet::grammar::HostMatcher::drop(self, matcher).await?
            }
            Handle::Frames(f) => pie::inferlet::frames::HostFrames::drop(self, f).await?,
            Handle::Pcm(p) => pie::inferlet::frames::HostPcm::drop(self, p).await?,
        }
        Ok(Err(format!("this launch expects no {what} `{name}`")))
    }

    async fn receive_blocking(&mut self) -> Result<Option<String>> {
        let (process_id, waits) = (self.id(), self.guest_waits());
        let message = idle_while(
            process_id,
            &waits,
            crate::server::inbox::receive(process_id.to_string()),
        )
        .await;
        message
            .with_context(|| format!("session.receive-blocking failed for process {process_id}"))
            .map(Some)
    }

    async fn receive_file_blocking(&mut self) -> Result<Option<Resource<Blob>>> {
        let (process_id, waits) = (self.id(), self.guest_waits());
        let Some(client_id) = process::get_client_id(process_id).await.ok().flatten() else {
            return Ok(None);
        };
        match waits
            .outside(crate::server::receive_file(client_id, process_id))
            .await
        {
            Ok(data) => Ok(Some(self.ctx().table.push(Blob::new(data, ""))?)),
            Err(error) => {
                tracing::warn!(
                    client_id,
                    process_id = %process_id,
                    %error,
                    "session.receive_file_blocking delivery failed"
                );
                Ok(None)
            }
        }
    }
}

impl pie::inferlet::session::HostWithStore<ProcessCtx> for HasSelf<ProcessCtx> {
    async fn receive(accessor: &Accessor<ProcessCtx, Self>) -> Result<Option<String>> {
        let (process_id, waits) = accessor.with(|mut access| {
            let ctx = access.get();
            (ctx.id(), ctx.guest_waits())
        });
        let message = idle_while(
            process_id,
            &waits,
            crate::server::inbox::receive(process_id.to_string()),
        )
        .await;
        message
            .with_context(|| format!("session.receive failed for process {process_id}"))
            .map(Some)
    }

    async fn receive_file(accessor: &Accessor<ProcessCtx, Self>) -> Result<Option<Resource<Blob>>> {
        let (process_id, waits) = accessor.with(|mut access| {
            let ctx = access.get();
            (ctx.id(), ctx.guest_waits())
        });
        let Some(client_id) = process::get_client_id(process_id).await.ok().flatten() else {
            return Ok(None);
        };
        match waits
            .outside(crate::server::receive_file(client_id, process_id))
            .await
        {
            Ok(data) => Ok(Some(accessor.with(|mut access| {
                access.get().ctx().table.push(Blob::new(data, ""))
            })?)),
            Err(error) => {
                tracing::warn!(
                    client_id,
                    process_id = %process_id,
                    %error,
                    "session.receive_file delivery failed"
                );
                Ok(None)
            }
        }
    }
}
