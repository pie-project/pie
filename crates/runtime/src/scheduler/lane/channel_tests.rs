use super::*;
use crate::store::roles::tests::FakeEngine;
use ::engine::ChannelId;
use eta_ir::container::HostRole;
use std::sync::atomic::{AtomicBool, Ordering};

#[test]
fn mixed_close_batch_releases_device_channel() {
    let (host, device) = (ChannelId(1), ChannelId(2));
    let released = Arc::new(AtomicBool::new(false));
    let mut backend = FakeEngine::default();
    backend.close_refuses_all_but = Some((device, Arc::clone(&released)));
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
        &crate::engine::CompletionBroker::new(),
        QueuedItem::CloseChannels {
            ids: vec![host, device],
        },
        false,
    );
    assert!(released.load(Ordering::Relaxed));
    assert!(channels.is_empty());
}
