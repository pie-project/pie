use super::*;

#[tokio::test(flavor = "current_thread")]
async fn reported_image_rows_cannot_seal_token_keys() -> anyhow::Result<()> {
    // Model registration is global. Isolate it from the other runtime tests.
    const CHILD: &str = "PIE_REPORTED_MEDIA_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = concat!(
            module_path!(),
            "::reported_image_rows_cannot_seal_token_keys"
        );
        let (_, name) = name.split_once("::").unwrap();
        let output = std::process::Command::new(std::env::current_exe()?)
            .env(CHILD, "1")
            .args(["--exact", name])
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        return Ok(());
    }
    use super::super::lifecycle_tests::{TestContext, resolve_test_completion};
    use crate::inferlet::host::working_set::WorkingSet;
    use crate::pipeline::instance::{BoundForwardPass, ChannelSeed, Instance};
    use crate::scheduler::worker::test_lane::TestLane;
    use crate::store::kv::write::PageCommit;
    use eta_ir::container::{ChanDType, ChannelDecl, PortBinding, PortSource, TraceContainer};
    use eta_ir::registry::{Port, PortMask};
    use eta_ir::types::{Dtype, Shape};

    let budget = eta_ir::validate::Budget {
        room_bytes: 4096,
        submit: None,
    };
    crate::model::register(
        "test".into(),
        "convnext-tiny-bf16-kv-bf16",
        Default::default(),
        Vec::new(),
        Default::default(),
        16,
        crate::model::RsCaps {
            state_size: 0,
            buffer_page_size: 0,
            window_state: false,
        },
        crate::model::EtaCaps {
            draft_block: 0,
            draft_mask_token: 0,
            draft_proposals_from: 0,
            has_attn_page_mask: false,
            pages_per_lane: false,
            hold_for_arrivals: false,
            has_lora: false,
            adapter_attachments: false,
            rs_snapshots: 0,
            step_snapshots: 0,
            budget,
        },
        Default::default(),
        &crate::model::ModelMetadata {
            tokenizer: None,
            config: Vec::new(),
        },
    )?;
    let model = crate::store::registry::register_model(16, &[4], &[1]);
    let stores = crate::store::registry::get(model, 0);
    let _lane = TestLane::install(0);
    let constant = |port, values: &[u32]| PortBinding {
        port,
        source: PortSource::Const {
            dtype: Dtype::U32,
            shape: Shape::vector(values.len() as u32),
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        },
    };
    let trace = TraceContainer {
        channels: vec![ChannelDecl {
            shape: Shape::vector(16),
            dtype: ChanDType::Concrete(Dtype::U32),
            capacity: 1,
            host_role: HostRole::None,
            seeded: true,
        }],
        ports: vec![
            PortBinding {
                port: Port::EmbedTokens,
                source: PortSource::Channel(0),
            },
            constant(Port::EmbedIndptr, &[0, 16]),
            constant(Port::Fold, &[16]),
        ],
        ..Default::default()
    };
    let program = crate::pipeline::program::register(trace.encode(), vec![vec![]], None, None)?;
    let tokens = vec![100u32; 16];
    let mut saved_images = Vec::new();
    for patch in [1u8, 2] {
        let (ws, page) = {
            let mut kv = stores.kv.lock();
            kv.set_keeps(true);
            let ws = kv.create_shared_working_set();
            kv.reserve(ws, 2)?;
            let mut grant = kv.reserve_device_pages(2).expect("two free KV pages");
            let write = kv.prepare_write_reserved(ws, &[0, 1], &mut grant)?;
            let page = write.targets()[0].dst().0;
            let commits = [(); 2].map(|()| PageCommit {
                token_hashes: Vec::new(),
                page_hash: None,
            });
            let epoch = kv.publish_prepared(write, &commits)?;
            kv.settle(epoch);
            (ws, page)
        };
        let mut ctx = TestContext {
            id: uuid::Uuid::new_v4(),
            resources: Default::default(),
        };
        let kv = ctx
            .resources
            .push(KvWorkingSet::new(model, 0, ws, 16))?
            .rep();
        let working_set = ctx
            .resources
            .push(WorkingSet {
                kv,
                rs: None,
                cursor: Default::default(),
            })?
            .rep();
        let mut pass = ForwardPass::default();
        pass.bindings
            .lane_mut(0)
            .media
            .push(Arc::new(media::front::EncodedSpan {
                token_count: 16,
                position_span: 16,
                rows: 16,
                placeholder: tokens[0],
                payload: vec![patch; 16],
                ..Default::default()
            }));
        let seeds = vec![ChannelSeed {
            channel: 0,
            data: tokens.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }];
        let host_shadow = shadow::HostShadow::new(&program.bound, program.shadow_plan(), &seeds);
        let instance_id = crate::pipeline::instance::next_instance_id();
        let bound_instance = crate::engine::BoundInstance::new(
            &::engine::BoundInstance {
                id: ::engine::InstanceId(instance_id),
                program: ::engine::ProgramId(program.hash),
                geometry: GeometryClass::DecodeEnvelope,
                standing_guest_bytes: 0,
            },
            0,
        );
        pass.attach_bound(BoundForwardPass {
            instance: Instance {
                program: program.clone(),
                instance_id,
                seeds,
            },
            bound_instance,
            scheduler: crate::scheduler::scheduler_handle(0)?,
            cells: Vec::new(),
            channel_reps: Vec::new(),
            fires: None,
            lanes: vec![working_set],
            kv_lanes: vec![kv],
            rs_ws: Vec::new(),
            failed: None,
            devgeo: None,
            decode_envelope: Some(PortMask::NONE.with(Port::EmbedTokens).with(Port::Fold)),
            host_geometry: None,
            host_shadow,
            facts: Vec::new(),
            float: None,
            closed: false,
        })
        .map_err(anyhow::Error::msg)?;
        let pass = ctx.resources.push(pass)?;
        let pipe = ctx.resources.push(Pipeline::new())?;
        let fires = ctx.resources.get(&pipe)?.fires.clone();
        submit::submit_pass_stamped(&mut ctx, pipe, pass, None, 0)
            .await?
            .map_err(anyhow::Error::msg)?;
        let (completion, tag) = {
            let queue = fires.lock().unwrap();
            let Some(PendingOp::Fire(fire)) = queue.front() else {
                panic!("the image fire must be pending");
            };
            (fire.completion.clone(), fire.kv[0].reports[0].0)
        };
        record_kv_writes(vec![::engine::KvWrites {
            tag,
            tokens: tokens.clone(),
            positions: (0..16).collect(),
            pages: vec![page; 16],
            offsets: (0..16).collect(),
            fold: Some(16),
            ..Default::default()
        }]);
        let (settled, retired) = tokio::sync::oneshot::channel();
        completion.on_settled(move || {
            let _ = settled.send(());
        });
        resolve_test_completion(&completion, false);
        retired.await?;
        finalize_all(&mut ctx, &fires, false).await?;

        let mut kv = stores.kv.lock();
        assert_eq!(kv.folded(ws)?, 16, "the report must still place the fold");
        kv.log_rows(ws, 16, &[42; 16])?;
        kv.fold(ws, 32, false)?;
        let (pin, saved) = kv.export(ws)?;
        kv.release_reader(pin);
        saved_images.push(saved);
    }
    assert_eq!(
        saved_images
            .iter()
            .map(|saved| saved.prompt_pages)
            .collect::<Vec<_>>(),
        [0, 0],
        "images with identical placeholders must not seal token keys"
    );
    for saved in saved_images {
        assert!(saved.logged.is_empty());
        assert!(saved.pages.iter().all(|page| page.key.is_none()));
    }
    Ok(())
}
