use super::*;
use ::engine::{ChannelId, ChannelRegistration, Error, InstanceId};
use eta_ir::container::HostRole;
use std::sync::atomic::{AtomicBool, Ordering};

/// Closes channel `.0` alone, saying so in `.1`, and refuses any other.
struct ClosesOne(ChannelId, Arc<AtomicBool>);

impl ::engine::Engine for ClosesOne {
    fn committed_covers(&self) -> &'static [&'static str] {
        &[]
    }

    fn measured_at_load(&self) -> Vec<String> {
        Vec::new()
    }

    fn skips_measuring(&self) -> bool {
        false
    }

    fn kind(&self) -> &'static str {
        "closes-one"
    }

    fn load(&mut self, _: ::engine::LoadRequest) -> ::engine::Result<::engine::Loaded> {
        Err(Error::Load("no model".into()))
    }

    fn submit(&mut self, _: &::engine::FrameSubmission) -> ::engine::Result<::engine::FrameTicket> {
        Err(Error::unsupported("closes-one", "submit"))
    }

    fn settle_frame(&mut self, _: &mut ::engine::FrameTicket) -> ::engine::Result<()> {
        Ok(())
    }

    fn channels(&mut self) -> Option<&mut dyn ::engine::Channels> {
        Some(self)
    }
}

impl ::engine::Channels for ClosesOne {
    fn open(&mut self, _: &ChannelRegistration) -> ::engine::Result<::engine::RegisteredChannel> {
        Err(Error::unsupported("closes-one", "register_channel"))
    }

    fn close(&mut self, id: ChannelId) -> ::engine::Result<()> {
        if id != self.0 {
            return Err(Error::Closed {
                what: "channel",
                id: id.0,
            });
        }
        self.1.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn publish(&mut self, _: InstanceId, _: u32, _: &[u8]) -> ::engine::Result<bool> {
        Ok(false)
    }

    fn take(&mut self, _: InstanceId, _: u32) -> ::engine::Result<Option<Vec<u8>>> {
        Ok(None)
    }
}

#[test]
fn mixed_close_batch_releases_device_channel() {
    let (host, device) = (ChannelId(1), ChannelId(2));
    let released = Arc::new(AtomicBool::new(false));
    let backend = ClosesOne(device, Arc::clone(&released));
    let mut engine = Some(crate::engine::backend::wrap_test_engine(backend));
    let mut channels = ChannelJoin::new();
    let engine_id = usize::MAX;
    let mut host_channel = RegisteredChannel::new(engine_id, host, 4, 1, 0, 0);
    host_channel.engine_registered = false;
    channels.insert(host_channel, HostRole::Writer);
    channels.insert(
        RegisteredChannel::new(engine_id, device, 4, 1, 0, 0),
        HostRole::None,
    );
    Lane::execute_control(
        engine_id,
        &mut engine,
        &mut channels,
        QueuedItem::CloseChannels {
            ids: vec![host, device],
        },
        false,
    );
    assert!(released.load(Ordering::Relaxed));
    assert!(channels.is_empty());
}
