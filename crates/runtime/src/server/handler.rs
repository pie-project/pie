use bytes::Bytes;
use client::message::ServerMessage;

use crate::inferlet::ProcessId;
use crate::inferlet::process;
use crate::inferlet::program;
use crate::inferlet::program::{Namespace, ProgramRef};
use crate::model;

use super::data_transfer::{ChunkResult, InFlightUpload};
use super::inbox;
use super::{MAX_INFLIGHT_UPLOADS, Session, UploadKey};

impl Session {
    pub(super) async fn handle_check_program(&self, corr_id: u32, inferlet: &str) {
        match ProgramRef::parse(inferlet) {
            Ok(reference) => {
                let found = program::resolve(Some(&self.tenant), &reference)
                    .await
                    .is_ok();
                self.send_response(corr_id, true, found.to_string()).await;
            }
            Err(e) => self.send_response(corr_id, false, e.to_string()).await,
        }
    }

    pub(super) async fn handle_reload_weights(
        &mut self,
        corr_id: u32,
        path: String,
        version: Option<u64>,
    ) {
        if !self.state.allow_weight_reload {
            self.send_response(
                corr_id,
                false,
                "this server lets no client reload its weights, which every tenant is \
                 served: `[server] allow_weight_reload = true` turns it on"
                    .to_string(),
            )
            .await;
            return;
        }
        match model::reload::reload(std::path::Path::new(&path), version).await {
            Ok(reloaded) => {
                let answer = serde_json::to_string(&reloaded).unwrap_or_default();
                self.send_response(corr_id, true, answer).await;
            }
            Err(error) => {
                self.send_response(corr_id, false, format!("reload_weights: {error:#}"))
                    .await;
            }
        }
    }

    pub(super) async fn handle_query(&mut self, corr_id: u32, subject: String, _record: String) {
        match subject.as_str() {
            client::message::QUERY_MODEL_STATUS => {
                let mut stats = serde_json::Map::new();

                {
                    let model_name = model::model().name().to_string();
                    let (used, total) = {
                        let (mut u, mut t) = (0u64, 0u64);
                        for stores in crate::store::registry::all_for_model(0) {
                            crate::store::registry::with_kv_lock(&stores.kv, "other", |kv| {
                                u += u64::from(kv.pages_out());
                                t += u64::from(kv.capacity_pages());
                            });
                        }
                        (u, t)
                    };
                    stats.insert(
                        format!("{}.weights_version", model_name),
                        serde_json::Value::from(model::reload::version()),
                    );
                    stats.insert(
                        format!("{}.kv_pages_used", model_name),
                        serde_json::Value::from(used),
                    );
                    stats.insert(
                        format!("{}.kv_pages_total", model_name),
                        serde_json::Value::from(total),
                    );

                    // Every way a fire was served other than by a body
                    // the load captured, or refused, as the engines serving
                    // the model counted it: summed, and each engine's.
                    let lives = crate::engine::backend::lives();
                    for tally in ::engine::live::Tally::ALL {
                        let each: Vec<u64> = lives.iter().map(|live| live.tallied(tally)).collect();
                        stats.insert(
                            format!("{}.engine.{}", model_name, tally.name()),
                            serde_json::Value::from(each.iter().sum::<u64>()),
                        );
                        stats.insert(
                            format!("{}.engine.{}_by_engine", model_name, tally.name()),
                            serde_json::Value::from(each),
                        );
                    }
                    // Programs registered anew since boot (the standard
                    // samplers' at load among them), and registrations that
                    // found one held: a request of a kind already served
                    // registers none, whatever its prompt's length.
                    let (registered, found) = crate::pipeline::program::counts();
                    stats.insert(
                        format!("{}.programs.registered", model_name),
                        serde_json::Value::from(registered),
                    );
                    stats.insert(
                        format!("{}.programs.found", model_name),
                        serde_json::Value::from(found),
                    );
                    // The rungs each engine stated eager at load: where an
                    // `engine.eager` fire is as stated, and no bug.
                    stats.insert(
                        format!("{}.engine.eager_rungs_by_engine", model_name),
                        serde_json::Value::from(crate::engine::backend::eager_rungs()),
                    );

                    // Fires whose geometry the host evaluated though it is
                    // not host-derivable: the program's class, named at bind.
                    // Summed, and split by the engine the pass bound on and
                    // the program.
                    let host_fires = crate::pipeline::fire::host_geometry::by();
                    stats.insert(
                        format!("{}.host_geometry_fires", model_name),
                        serde_json::Value::from(crate::pipeline::fire::host_geometry::fires()),
                    );
                    stats.insert(
                        format!("{}.host_geometry_fires_by", model_name),
                        serde_json::Value::Array(
                            host_fires
                                .iter()
                                .map(|(key, fires)| {
                                    serde_json::json!({
                                        "engine": key.engine,
                                        "kind": key.kind,
                                        "program": format!("{:016x}", key.program),
                                        "fires": fires,
                                    })
                                })
                                .collect(),
                        ),
                    );

                    // Prefills a peer asked for streamed that went whole:
                    // this engine streams no layer out as it computes.
                    stats.insert(
                        format!("{}.offload.prefill_unstreamed", model_name),
                        serde_json::Value::from(crate::offload::stream::unstreamed()),
                    );

                    let inf = crate::scheduler::get_stats().await;
                    // How often the engine lanes slept between requests,
                    // and stayed awake for work owed them instead.
                    let (sleeps, awaits) = crate::scheduler::lane_waits();
                    stats.insert(
                        format!("{}.engine_lane_sleeps", model_name),
                        serde_json::Value::from(sleeps),
                    );
                    stats.insert(
                        format!("{}.engine_lane_awaits", model_name),
                        serde_json::Value::from(awaits),
                    );
                    stats.insert(
                        format!("{}.total_batches", model_name),
                        serde_json::Value::from(inf.total_batches),
                    );
                    stats.insert(
                        format!("{}.total_tokens_processed", model_name),
                        serde_json::Value::from(inf.total_tokens_processed),
                    );
                    stats.insert(
                        format!("{}.total_requests_processed", model_name),
                        serde_json::Value::from(inf.total_requests_processed),
                    );
                    stats.insert(
                        format!("{}.max_forward_requests_observed", model_name),
                        serde_json::Value::from(inf.max_forward_requests_observed),
                    );
                    stats.insert(
                        format!("{}.batch_size_hist", model_name),
                        serde_json::Value::from(inf.batch_size_hist.to_vec()),
                    );
                    stats.insert(
                        format!("{}.last_batch_latency_us", model_name),
                        serde_json::Value::from(inf.last_batch_latency_us),
                    );
                    stats.insert(
                        format!("{}.cumulative_batch_latency_us", model_name),
                        serde_json::Value::from(inf.cumulative_batch_latency_us),
                    );
                    stats.insert(
                        format!("{}.avg_batch_latency_us", model_name),
                        serde_json::Value::from(inf.avg_batch_latency_us),
                    );
                    stats.insert(
                        format!("{}.fire.execute.batch_build_us", model_name),
                        serde_json::Value::from(inf.fire.execute.avg_batch_build_us),
                    );
                    stats.insert(
                        format!("{}.fire.execute.engine_fire_us", model_name),
                        serde_json::Value::from(inf.fire.execute.avg_engine_fire_us),
                    );
                    stats.insert(
                        format!("{}.fire.execute.batch_build_us_sum", model_name),
                        serde_json::Value::from(inf.fire.execute.batch_build_us_sum),
                    );
                    stats.insert(
                        format!("{}.fire.execute.engine_fire_us_sum", model_name),
                        serde_json::Value::from(inf.fire.execute.engine_fire_us_sum),
                    );
                    stats.insert(
                        format!("{}.fire.post_dispatch.stats_update_us", model_name),
                        serde_json::Value::from(inf.fire.post_dispatch.avg_stats_update_us),
                    );
                    stats.insert(
                        format!("{}.fire.post_dispatch.stats_update_us_sum", model_name),
                        serde_json::Value::from(inf.fire.post_dispatch.stats_update_us_sum),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.inter_batch_bubble_us", model_name),
                        serde_json::Value::from(inf.fire.quorum.avg_inter_batch_bubble_us),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.quorum_latency_us", model_name),
                        serde_json::Value::from(inf.fire.quorum.avg_quorum_latency_us),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.inter_batch_bubble_us_sum", model_name),
                        serde_json::Value::from(inf.fire.quorum.inter_batch_bubble_us_sum),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.quorum_latency_us_sum", model_name),
                        serde_json::Value::from(inf.fire.quorum.quorum_latency_us_sum),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.escape_fires", model_name),
                        serde_json::Value::from(inf.fire.quorum.escape_fires),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.submit_ahead_fires", model_name),
                        serde_json::Value::from(inf.fire.quorum.submit_ahead_fires),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.straggler_fires", model_name),
                        serde_json::Value::from(inf.fire.quorum.straggler_fires),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.straggler_demotions", model_name),
                        serde_json::Value::from(inf.fire.quorum.straggler_demotions),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.readiness_miss", model_name),
                        serde_json::Value::from(inf.fire.quorum.readiness_miss),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.avg_active_pipelines_at_fire", model_name),
                        serde_json::Value::from(inf.fire.quorum.avg_active_pipelines_at_fire),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.avg_missing_at_fire", model_name),
                        serde_json::Value::from(inf.fire.quorum.avg_missing_at_fire),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.wave_active_sum", model_name),
                        serde_json::Value::from(inf.fire.quorum.wave_active_sum),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.wave_missing_sum", model_name),
                        serde_json::Value::from(inf.fire.quorum.wave_missing_sum),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.wave_fires", model_name),
                        serde_json::Value::from(inf.fire.quorum.wave_fires),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.seal_events", model_name),
                        serde_json::Value::from(inf.fire.quorum.seal_events),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.seal_while_executing", model_name),
                        serde_json::Value::from(inf.fire.quorum.seal_while_executing),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.dispatch_blocked_holds", model_name),
                        serde_json::Value::from(inf.fire.quorum.dispatch_blocked_holds),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.frames_parked_on_lane", model_name),
                        serde_json::Value::from(inf.fire.quorum.frames_parked_on_lane),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.frames_past_waiting_lane", model_name),
                        serde_json::Value::from(inf.fire.quorum.frames_past_waiting_lane),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.device_idle_us", model_name),
                        serde_json::Value::from(inf.fire.quorum.device_idle_us),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.device_idle_gaps", model_name),
                        serde_json::Value::from(inf.fire.quorum.device_idle_gaps),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.idle_break_control", model_name),
                        serde_json::Value::from(inf.fire.quorum.idle_break_control),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.idle_break_depth", model_name),
                        serde_json::Value::from(inf.fire.quorum.idle_break_depth),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.idle_park_control_us", model_name),
                        serde_json::Value::from(inf.fire.quorum.idle_park_control_us),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.idle_park_other_us", model_name),
                        serde_json::Value::from(inf.fire.quorum.idle_park_other_us),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.accept_us", model_name),
                        serde_json::Value::from(inf.fire.quorum.accept_us),
                    );
                    stats.insert(
                        format!("{}.fire.quorum.accept_calls", model_name),
                        serde_json::Value::from(inf.fire.quorum.accept_calls),
                    );
                    for (key, value) in [
                        (
                            "fire.quorum.turnaround_sum_us",
                            inf.fire.quorum.turnaround_sum_us,
                        ),
                        (
                            "fire.quorum.turnaround_max_us",
                            inf.fire.quorum.turnaround_max_us,
                        ),
                        ("fire.quorum.turnaround_n", inf.fire.quorum.turnaround_n),
                        ("fire.quorum.lane_launch_us", inf.fire.quorum.lane_launch_us),
                        ("fire.quorum.lane_launch_n", inf.fire.quorum.lane_launch_n),
                        (
                            "fire.quorum.lane_prefill_us",
                            inf.fire.quorum.lane_prefill_us,
                        ),
                        ("fire.quorum.lane_prefill_n", inf.fire.quorum.lane_prefill_n),
                        (
                            "fire.quorum.lane_control_us",
                            inf.fire.quorum.lane_control_us,
                        ),
                        ("fire.quorum.lane_control_n", inf.fire.quorum.lane_control_n),
                        (
                            "fire.quorum.lane_control_max_us",
                            inf.fire.quorum.lane_control_max_us,
                        ),
                    ] {
                        stats.insert(
                            format!("{model_name}.{key}"),
                            serde_json::Value::from(value),
                        );
                    }
                    let proc = process::get_runtime_stats();
                    for (key, value) in [
                        ("process.completed", proc.completed),
                        ("process.avg_admission_wait_us", proc.avg_admission_wait_us),
                        (
                            "process.last_admission_wait_us",
                            proc.last_admission_wait_us,
                        ),
                        ("process.avg_instantiate_us", proc.avg_instantiate_us),
                        ("process.last_instantiate_us", proc.last_instantiate_us),
                        ("process.avg_wasm_run_us", proc.avg_wasm_run_us),
                        (
                            "process.cumulative_instantiate_us",
                            proc.cumulative_instantiate_us,
                        ),
                        (
                            "process.cumulative_admission_wait_us",
                            proc.cumulative_admission_wait_us,
                        ),
                    ] {
                        stats.insert(
                            format!("{model_name}.{key}"),
                            serde_json::Value::from(value),
                        );
                    }
                }

                self.send_response(corr_id, true, serde_json::Value::Object(stats).to_string())
                    .await;
            }
            _ => {
                self.send_response(
                    corr_id,
                    false,
                    format!(
                        "unknown query subject {subject:?} (known: {})",
                        client::message::QUERY_MODEL_STATUS
                    ),
                )
                .await
            }
        }
    }

    pub(super) async fn handle_list_processes(&self, corr_id: u32) {
        let mut processes = Vec::new();
        for id in process::list() {
            if let Ok(stats) = process::get_stats(id).await
                && self.owns(&stats.owner)
            {
                processes.push(stats);
            }
        }
        let json = serde_json::to_string(&processes).unwrap();
        self.send_response(corr_id, true, json).await;
    }
}

impl Session {
    pub(super) async fn handle_add_program(
        &mut self,
        corr_id: u32,
        program_hash: String,
        file: String,
        chunk_index: usize,
        total_chunks: usize,
        chunk_data: Vec<u8>,
    ) {
        let key = UploadKey::Program(corr_id);
        if !self.inflight_uploads.contains_key(&key) {
            // Refused before a byte is kept: the whole upload is not waited for.
            if !self.state.allow_upload {
                self.send_response(
                    corr_id,
                    false,
                    "this server runs its own programs alone; it takes no uploads".to_string(),
                )
                .await;
                return;
            }
            if chunk_index != 0 {
                self.send_response(corr_id, false, "First chunk index must be 0".to_string())
                    .await;
                return;
            }
            if self.inflight_uploads.len() >= MAX_INFLIGHT_UPLOADS {
                self.send_response(
                    corr_id,
                    false,
                    format!("Too many uploads in flight (limit {MAX_INFLIGHT_UPLOADS})"),
                )
                .await;
                return;
            }
            self.inflight_uploads.insert(
                key.clone(),
                InFlightUpload::new(total_chunks, file, self.state.max_upload_bytes),
            );
        }

        let mut inflight = self.inflight_uploads.get_mut(&key).unwrap();

        match inflight.process_chunk(chunk_index, total_chunks, chunk_data) {
            ChunkResult::InProgress => {}
            ChunkResult::Error(msg) => {
                self.send_response(corr_id, false, msg).await;
                drop(inflight);
                self.inflight_uploads.remove(&key);
            }
            ChunkResult::Complete { buffer, file } => {
                drop(inflight);
                self.inflight_uploads.remove(&key);

                let uploaded_hash = blake3::hash(&buffer).to_hex().to_string();
                if uploaded_hash != program_hash {
                    self.send_response(
                        corr_id,
                        false,
                        format!(
                            "Program hash mismatch: declared {program_hash}, uploaded {uploaded_hash}"
                        ),
                    )
                    .await;
                    return;
                }

                let namespace = Namespace::Tenant(self.tenant.clone());
                match program::add(namespace, &file, buffer).await {
                    Ok(program) => self.send_response(corr_id, true, program.pinned()).await,
                    Err(e) => self.send_response(corr_id, false, format!("{e:#}")).await,
                }
            }
        }
    }
}

impl Session {
    #[allow(
        clippy::too_many_arguments,
        reason = "the launch message's fields, destructured where it is matched: a \
                  struct for them would be the message again"
    )]
    pub(super) async fn handle_launch_process(
        &mut self,
        corr_id: u32,
        inferlet: String,
        input: String,
        capture_outputs: bool,
        mut props: client::Props,
        session: Option<String>,
        files: client::Files,
        handles: client::Handles,
        returns: client::Handles,
        cluster_props: client::Props,
        executors: Vec<String>,
    ) {
        // A worker also takes clients that did not come through a gateway.
        if let Err(why) = client::props::from_client(&mut props)
            .and_then(|()| client::props::check_session(session.as_deref()))
        {
            self.send_response(corr_id, false, format!("launch refused: {why}"))
                .await;
            return;
        }
        // The gateway's cluster policy speaks for itself, under its prefix.
        props.extend(
            cluster_props
                .into_iter()
                .map(|(name, value)| (format!("{}{name}", client::props::CLUSTER_PREFIX), value)),
        );
        // A bare `name` runs its latest install, the tenant's own before the
        // system's: how the gateway's relay reaches the bound driver.
        let program = match self.launchable(&inferlet).await {
            Ok(program) => program,
            Err(e) => {
                self.send_response(corr_id, false, format!("{e:#}")).await;
                return;
            }
        };
        // A driver answers requests on a route; a launch runs a program.
        if let Err(why) = program::expect_world(&program, program::World::Inferlet).await {
            self.send_response(corr_id, false, format!("{why:#}")).await;
            return;
        }

        if crate::store::registry::all_for_model(0).is_empty() {
            self.send_response(
                corr_id,
                false,
                "no engine is serving this model, so nothing can run a forward pass; \
                 boot with an engine to launch programs"
                    .to_string(),
            )
            .await;
            return;
        }

        let lease = match self
            .handles
            .lend(self.id, handles, returns, session.as_deref())
        {
            Ok(lease) => lease,
            Err(why) => {
                self.send_response(corr_id, false, why.to_string()).await;
                return;
            }
        };
        let client_id = if capture_outputs { Some(self.id) } else { None };
        match process::spawn(
            self.username.clone(),
            program,
            input,
            std::sync::Arc::new(files),
            client_id,
            capture_outputs,
            None,
            lease,
            crate::policy::Arrival {
                tenant: self.tenant.clone(),
                session,
                props,
                keys_under: None,
            },
            executors,
        ) {
            Ok(process_id) => {
                // Uncaptured, the process is detached: nothing of it comes
                // here, and this session's close does not end it. Its id
                // is how a client attaches to it, or terminates it, later.
                if capture_outputs {
                    self.attached_processes.push(process_id);
                    self.launched_processes.insert(process_id);
                }
                self.send_response(corr_id, true, process_id.to_string())
                    .await;
            }
            Err(e) => {
                self.send_response(corr_id, false, e.to_string()).await;
            }
        }
    }
}

impl Session {
    /// The program `inferlet` names for this session's tenant, compiled.
    async fn launchable(&self, inferlet: &str) -> anyhow::Result<program::Program> {
        let reference = ProgramRef::parse(inferlet)?;
        let t0 = crate::rt::Instant::now();
        let program = program::resolve(Some(&self.tenant), &reference).await?;
        let resolved = t0.elapsed();
        program::load(&program).await?;
        tracing::debug!(
            target: "pie::launch",
            %program,
            resolve_us = resolved.as_micros() as u64,
            load_us = (t0.elapsed() - resolved).as_micros() as u64,
            "launchable"
        );
        Ok(program)
    }

    fn parse_process_id(uuid_str: &str) -> Option<ProcessId> {
        uuid_str.parse().ok()
    }

    pub(super) fn owns(&self, owner: &process::Owner) -> bool {
        owner.tenant == self.tenant && owner.username == self.username
    }

    pub(super) async fn handle_attach_process(&mut self, corr_id: u32, process_id_str: String) {
        let process_id = match Self::parse_process_id(&process_id_str) {
            Some(id) => id,
            None => {
                self.send_response(corr_id, false, "Invalid process_id".to_string())
                    .await;
                return;
            }
        };

        match process::get_owner(process_id).await {
            Ok(owner) if !self.owns(&owner) => {
                self.send_response(corr_id, false, "Permission denied".to_string())
                    .await;
                return;
            }
            Err(_) => {
                self.send_response(corr_id, false, "Process not found".to_string())
                    .await;
                return;
            }
            _ => {}
        }

        match process::attach(process_id, self.id).await {
            Ok(()) => {
                self.attached_processes.push(process_id);
                self.send_response(corr_id, true, "Process attached".to_string())
                    .await;
            }
            Err(why) => {
                self.send_response(corr_id, false, format!("Cannot attach: {why}"))
                    .await;
            }
        }
    }

    pub(super) async fn handle_signal_process(&mut self, process_id_str: String, message: String) {
        let Some(process_id) = Self::parse_process_id(&process_id_str) else {
            tracing::error!("SignalProcess: invalid process_id {}", process_id_str);
            return;
        };

        if !self.attached_processes.contains(&process_id) {
            tracing::warn!(
                "SignalProcess: process {} not owned by client",
                process_id_str
            );
            return;
        }

        let target = crate::inferlet::process::resolve(process_id);
        if let Err(err) = inbox::send(target.to_string(), message) {
            tracing::error!(
                process_id = %process_id,
                error = %err,
                "SignalProcess delivery failed"
            );
        }
    }

    pub(super) async fn handle_terminate_process(&mut self, corr_id: u32, process_id_str: String) {
        let process_id = match Self::parse_process_id(&process_id_str) {
            Some(id) => id,
            None => {
                self.send_response(corr_id, false, "Invalid process ID".to_string())
                    .await;
                return;
            }
        };

        match process::get_owner(process_id).await {
            Ok(owner) if !self.owns(&owner) => {
                self.send_response(corr_id, false, "Permission denied".to_string())
                    .await;
                return;
            }
            Err(_) => {
                self.send_response(corr_id, false, "Process not found".to_string())
                    .await;
                return;
            }
            _ => {}
        }

        process::terminate(process_id, Err("Signal".to_string()));
        self.send_response(corr_id, true, "Process terminated".to_string())
            .await;
    }
}

impl Session {
    pub(super) async fn handle_transfer_file(
        &mut self,
        process_id_str: String,
        file_hash: String,
        chunk_index: usize,
        total_chunks: usize,
        chunk_data: Vec<u8>,
    ) {
        let process_id = match Self::parse_process_id(&process_id_str) {
            Some(id) => id,
            None => {
                tracing::error!("TransferFile: invalid process_id {}", process_id_str);
                return;
            }
        };

        if !self.attached_processes.contains(&process_id) {
            tracing::error!(
                "TransferFile: process {} not owned by client",
                process_id_str
            );
            return;
        }

        let key = UploadKey::File(process_id, file_hash.clone());
        if !self.inflight_uploads.contains_key(&key) {
            if chunk_index != 0 {
                tracing::error!("TransferFile: first chunk index must be 0");
                return;
            }
            if self.inflight_uploads.len() >= MAX_INFLIGHT_UPLOADS {
                tracing::error!(
                    "TransferFile: too many uploads in flight (limit {})",
                    MAX_INFLIGHT_UPLOADS
                );
                return;
            }
            self.inflight_uploads.insert(
                key.clone(),
                InFlightUpload::new(total_chunks, String::new(), self.state.max_upload_bytes),
            );
        }

        let mut inflight = self.inflight_uploads.get_mut(&key).unwrap();

        match inflight.process_chunk(chunk_index, total_chunks, chunk_data) {
            ChunkResult::InProgress => {}
            ChunkResult::Error(msg) => {
                tracing::error!("TransferFile error: {}", msg);
                drop(inflight);
                self.inflight_uploads.remove(&key);
            }
            ChunkResult::Complete { buffer, .. } => {
                drop(inflight);
                self.inflight_uploads.remove(&key);

                let final_hash = blake3::hash(&buffer).to_hex().to_string();
                if final_hash != file_hash {
                    tracing::error!(
                        "TransferFile hash mismatch: expected {}, got {}",
                        file_hash,
                        final_hash
                    );
                    return;
                }

                let mut file = Bytes::from(buffer);
                if let Some(sender) = self.file_waiters.remove(&process_id) {
                    match sender.send(file) {
                        Ok(()) => return,
                        Err(back) => file = back,
                    }
                }
                self.pending_files
                    .entry(process_id)
                    .or_default()
                    .push_back(file);
            }
        }
    }

    /// Answers as a launch does, so the file comes under an id every layer
    /// between here and the client already routes.
    pub(super) async fn handle_read_handle(
        &mut self,
        corr_id: u32,
        name: client::HandleName,
        format: &str,
        reader: &str,
    ) {
        let read = uuid::Uuid::parse_str(reader)
            .map_err(|_| "invalid: a reader is a UUID".to_string())
            .and_then(|id| Ok((id, self.handles.read(name, format)?)));
        let (id, (encode, file)) = match read {
            Ok(read) => read,
            Err(why) => {
                self.send_response(corr_id, false, why).await;
                return;
            }
        };
        self.send_response(corr_id, true, id.to_string()).await;
        let client_id = self.id;
        crate::rt::spawn(async move {
            let ended = match crate::rt::spawn_blocking(encode).await {
                Ok(Ok(data)) => {
                    let _ = super::send_file(client_id, id, data.into(), Some(file));
                    process::ProcessEvent::Return(String::new())
                }
                Ok(Err(why)) => process::ProcessEvent::Error(why),
                Err(error) => process::ProcessEvent::Error(error.to_string()),
            };
            let _ = super::send_event(client_id, id, &ended);
        });
    }

    pub(super) async fn send_file_download(
        &mut self,
        process_id: ProcessId,
        data: Bytes,
        name: Option<String>,
    ) {
        let file_hash = blake3::hash(&data).to_hex().to_string();
        let total_chunks = data.len().div_ceil(client::message::CHUNK_SIZE_BYTES);

        let uuid_str = process_id.to_string();

        for (i, chunk) in data.chunks(client::message::CHUNK_SIZE_BYTES).enumerate() {
            self.send(ServerMessage::File {
                process_id: uuid_str.clone(),
                file_hash: file_hash.clone(),
                chunk_index: i,
                total_chunks,
                chunk_data: chunk.to_vec(),
                name: name.clone(),
            })
            .await;
        }
    }
}

impl Session {
    /// An HTTP request for the driver its path's route mounts, answered as
    /// [`ServerMessage::ServeHead`], chunks and an end. A request no route
    /// takes, for the gateway's `/_pie` tree, or of a method no driver
    /// serves is answered 404 or 405 here; one no launch can serve is
    /// refused with a failed response.
    #[allow(
        clippy::too_many_arguments,
        reason = "the serve message's fields, destructured where it is matched"
    )]
    pub(super) async fn handle_serve(
        &mut self,
        corr_id: u32,
        method: String,
        path: String,
        query: String,
        headers: Vec<(String, String)>,
        body: client::ServeBody,
        mut props: client::Props,
        session: Option<String>,
        cluster_props: client::Props,
        executors: Vec<String>,
    ) {
        if let Err(why) = client::props::from_client(&mut props)
            .and_then(|()| client::props::check_session(session.as_deref()))
        {
            self.send_response(corr_id, false, format!("serve refused: {why}"))
                .await;
            return;
        }
        // The gateway's cluster policy speaks for itself, under its prefix.
        props.extend(
            cluster_props
                .into_iter()
                .map(|(name, value)| (format!("{}{name}", client::props::CLUSTER_PREFIX), value)),
        );
        if client::route::is_reserved(&path) {
            self.answer_serve(
                corr_id,
                404,
                format!("no driver serves `{path}`: it is the gateway's"),
            )
            .await;
            return;
        }
        let Some(mount) = crate::inferlet::routes::route(&path) else {
            self.answer_serve(corr_id, 404, format!("no route serves `{path}`"))
                .await;
            return;
        };
        let Some(method) = served_method(&method) else {
            self.answer_serve(
                corr_id,
                405,
                format!("a driver serves no `{method}` request"),
            )
            .await;
            return;
        };
        use crate::inferlet::host::serve::Arriving;
        let websocket = matches!(
            body,
            client::ServeBody::Open {
                websocket: true,
                ..
            }
        );
        let body = match body {
            client::ServeBody::Inline(bytes) => Arriving::Whole(bytes.into_vec().into()),
            client::ServeBody::Open { id, .. } => match super::body::BodyOut::take(id) {
                Some(body) => Arriving::Open(body),
                None => {
                    self.send_response(corr_id, false, "the request's body is gone".to_string())
                        .await;
                    return;
                }
            },
            client::ServeBody::Blob { hash, .. } => {
                self.send_response(
                    corr_id,
                    false,
                    format!("the request body {hash} is held at its gateway, and this worker reads none there"),
                )
                .await;
                return;
            }
        };
        let program = match self.launchable(&mount.program).await {
            Ok(program) => program,
            Err(why) => {
                self.send_response(corr_id, false, format!("{why:#}")).await;
                return;
            }
        };
        if let Err(why) = program::expect_world(&program, program::World::Driver).await {
            self.send_response(corr_id, false, format!("{why:#}")).await;
            return;
        }
        let (sink, mut events) =
            tokio::sync::mpsc::channel(crate::inferlet::host::serve::SERVE_EVENTS_HELD);
        let served = process::Served {
            request: process::ServedRequest {
                method,
                path,
                query,
                headers,
                websocket,
                body,
            },
            args: mount.args.to_string(),
            sink,
            route: mount.prefix,
            request_id: uuid::Uuid::new_v4().simple().to_string(),
        };
        let arrival = crate::policy::Arrival {
            tenant: self.tenant.clone(),
            session,
            props,
            keys_under: None,
        };
        let (process_id, ending) =
            match process::spawn_served(self.username.clone(), program, served, arrival, executors)
            {
                Ok(spawned) => spawned,
                Err(why) => {
                    self.send_response(corr_id, false, why.to_string()).await;
                    return;
                }
            };
        self.serving.lock().unwrap().insert(corr_id, process_id);
        // The response goes out as the driver makes it, until its end; a
        // session that can take no more of it ends the driver.
        let out = self.out_tx.clone();
        let serving = self.serving.clone();
        let room = super::unsent::Room::open(self.id, corr_id);
        crate::rt::spawn(async move {
            let gone = || {
                let ours = {
                    let mut serving = serving.lock().unwrap();
                    let ours = serving.get(&corr_id) == Some(&process_id);
                    if ours {
                        serving.remove(&corr_id);
                    }
                    ours
                };
                if ours {
                    process::terminate(process_id, Err("client disconnected".to_string()));
                }
            };
            let done = || {
                let mut serving = serving.lock().unwrap();
                if serving.get(&corr_id) == Some(&process_id) {
                    serving.remove(&corr_id);
                }
            };
            use crate::inferlet::host::serve::ServeEvent;
            let mut headed = false;
            while let Some(event) = events.recv().await {
                let (message, last) = match event {
                    ServeEvent::Head { status, headers } => (
                        ServerMessage::ServeHead {
                            corr_id,
                            status,
                            headers,
                        },
                        false,
                    ),
                    ServeEvent::Chunk { data, text } => {
                        // Each chunk fits a link frame with room to spare.
                        let mut rest = data;
                        while !rest.is_empty() {
                            let part = rest.split_to(rest.len().min(SERVE_CHUNK_MAX));
                            let chunk = ServerMessage::ServeChunk {
                                corr_id,
                                data: part.to_vec(),
                                text,
                                more: !rest.is_empty(),
                            };
                            if !room.take(part.len()).await || out.send(chunk).await.is_err() {
                                gone();
                                return;
                            }
                        }
                        continue;
                    }
                    ServeEvent::End => (ServerMessage::ServeEnd { corr_id }, true),
                    ServeEvent::Abort => (
                        ServerMessage::ServeAbort {
                            corr_id,
                            reason: "the driver cut its response short".into(),
                        },
                        true,
                    ),
                };
                headed |= matches!(message, ServerMessage::ServeHead { .. });
                if out.send(message).await.is_err() {
                    gone();
                    return;
                }
                if last {
                    done();
                    return;
                }
            }
            done();
            // The launch went without ending its response: how the process
            // ended says what its client is told, unless the client left
            // while it waited.
            let ended = tokio::select! {
                ended = how_ended(ending, ENDED_WITHIN) => ended,
                () = out.closed() => return,
            };
            let messages = match unended(headed, ended) {
                Unended::Answer {
                    status,
                    content_type,
                    body,
                } => answered(corr_id, status, content_type, body),
                Unended::Abort(reason) => vec![ServerMessage::ServeAbort { corr_id, reason }],
            };
            for message in messages {
                if out.send(message).await.is_err() {
                    return;
                }
            }
        });
    }
}

/// How long a served request whose events ended waits for its process's
/// end before it is told the bare sentence.
const ENDED_WITHIN: std::time::Duration = std::time::Duration::from_secs(1);

/// The process's result, from `ending`, where it comes `within`: else
/// `None`. The events of a served request end without its end only where
/// its run was dropped (`call_serve` ends every response it returns from,
/// a failure's with a 500): the sink is the host's, held by that run and
/// its store, never the guest's to drop. Its process's end is sent as the
/// run is aborted (`terminate`), so it is there at once; the bound keeps a
/// run that went another way (a panic) from holding its client.
async fn how_ended(
    ending: tokio::sync::oneshot::Receiver<Result<String, String>>,
    within: std::time::Duration,
) -> Option<Result<String, String>> {
    crate::rt::time::timeout(within, ending).await.ok()?.ok()
}

/// What a served request is told when its driver ended without ending its
/// response.
#[derive(Debug, PartialEq)]
enum Unended {
    /// No head went out: the request is answered whole.
    Answer {
        status: u16,
        content_type: &'static str,
        body: String,
    },
    /// A head went out: the response is cut short, for this reason.
    Abort(String),
}

/// What [`Unended`] the process's end (`ended`: its result, `None` where
/// none came) makes of a response that a head went out of or not
/// (`headed`). A refusal led by its code (`[code] `) is told by what
/// follows the code, in one error shape whatever API the route speaks
/// (the handler knows none): the request's own (`never_fits`,
/// `context_length_exceeded`, `invalid_request`) a 400 naming its code, the
/// planner's shortage (`admission_refused`, `tiers_full`, `starved`) a 503,
/// what this load serves none of (`unserved`) a 501.
/// Its counterpart on a driver's side, for the same codes, is
/// `drivers/compat/src/error.rs`. What else the process ended by (a guest's
/// trap, which can name the paths of its build) goes to the log alone, and
/// the client is told the driver ended without a response.
fn unended(headed: bool, ended: Option<Result<String, String>>) -> Unended {
    use crate::planner::{ADMISSION_REFUSED, CONTEXT_EXCEEDED, NEVER_FITS, STARVED, TIERS_FULL};
    const BARE: &str = "the driver ended without a response";
    const OWN: [&str; 3] = [NEVER_FITS, CONTEXT_EXCEEDED, ::engine::REQUEST_REFUSED];
    const SHORT: [&str; 3] = [ADMISSION_REFUSED, TIERS_FULL, STARVED];
    let reason = match ended {
        Some(Err(reason)) => reason,
        _ => String::new(),
    };
    let mut codes = OWN.into_iter().chain(SHORT).chain([::engine::UNSERVED]);
    let coded = codes.find_map(|code| {
        let marker = format!("[{code}] ");
        (reason.find(&marker)).map(|at| (code, reason[at + marker.len()..].to_string()))
    });
    if coded.is_none() && !reason.is_empty() {
        tracing::warn!(%reason, "a served driver ended without a response");
    }
    let json = |status: u16, kind: &str, text: String, code: Option<&str>| Unended::Answer {
        status,
        content_type: "application/json",
        body: serde_json::json!({
            "error": {"message": text, "type": kind, "param": null, "code": code}
        })
        .to_string(),
    };
    match (headed, coded) {
        (true, Some((_, text))) => Unended::Abort(text),
        (true, None) => Unended::Abort(BARE.to_string()),
        (false, Some((code, text))) if OWN.contains(&code) => {
            json(400, "invalid_request_error", text, Some(code))
        }
        (false, Some((::engine::UNSERVED, text))) => json(501, "server_error", text, None),
        (false, Some((_, text))) => json(503, "overloaded_error", text, None),
        (false, None) => json(502, "server_error", BARE.to_string(), None),
    }
}

/// The messages that answer `corr_id` whole: `status`, `body` of
/// `content_type`.
fn answered(corr_id: u32, status: u16, content_type: &str, body: String) -> Vec<ServerMessage> {
    vec![
        ServerMessage::ServeHead {
            corr_id,
            status,
            headers: vec![("content-type".to_string(), content_type.to_string())],
        },
        ServerMessage::ServeChunk {
            corr_id,
            data: body.into_bytes(),
            text: false,
            more: false,
        },
        ServerMessage::ServeEnd { corr_id },
    ]
}

impl Session {
    /// Answers the served request `corr_id` itself: `status`, with `text`.
    async fn answer_serve(&self, corr_id: u32, status: u16, mut text: String) {
        text.push('\n');
        for message in [
            ServerMessage::ServeHead {
                corr_id,
                status,
                headers: vec![(
                    "content-type".to_string(),
                    "text/plain; charset=utf-8".to_string(),
                )],
            },
            ServerMessage::ServeChunk {
                corr_id,
                data: text.into_bytes(),
                text: false,
                more: false,
            },
            ServerMessage::ServeEnd { corr_id },
        ] {
            if self.out_tx.send(message).await.is_err() {
                return;
            }
        }
    }
}

/// The most bytes one served chunk carries: a larger write goes as several.
const SERVE_CHUNK_MAX: usize = 1 << 20;

/// The WIT method `method` names, where a driver serves it.
fn served_method(method: &str) -> Option<crate::inferlet::host::pie::inferlet::serve::Method> {
    use crate::inferlet::host::pie::inferlet::serve::Method;
    Some(match method.to_ascii_uppercase().as_str() {
        "GET" => Method::Get,
        "HEAD" => Method::Head,
        "POST" => Method::Post,
        "PUT" => Method::Put,
        "DELETE" => Method::Delete,
        "PATCH" => Method::Patch,
        "OPTIONS" => Method::Options,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A process whose end never comes holds its client for the bound
    /// alone, and is then told the bare sentence; one whose end came is
    /// read at once.
    #[tokio::test(flavor = "current_thread")]
    async fn a_served_request_waits_a_bounded_time_for_its_process_s_end() {
        let (held, ending) = tokio::sync::oneshot::channel();
        let within = std::time::Duration::from_millis(50);
        let start = std::time::Instant::now();
        assert_eq!(how_ended(ending, within).await, None);
        assert!(start.elapsed() < std::time::Duration::from_secs(1));
        drop(held);

        let (sent, ending) = tokio::sync::oneshot::channel();
        sent.send(Err("[never_fits] no".to_string())).unwrap();
        assert_eq!(
            how_ended(ending, within).await,
            Some(Err("[never_fits] no".to_string()))
        );
        let (dropped, ending) = tokio::sync::oneshot::channel::<Result<String, String>>();
        drop(dropped);
        assert_eq!(how_ended(ending, within).await, None);
        assert_eq!(
            unended(false, None),
            unended(false, Some(Ok(String::new())))
        );
    }

    /// A process the planner ended because a fire of it can never fit,
    /// before its head went out, answers 400 with the planner's words in
    /// the handler's error shape; after its head, the response is cut short with
    /// them. A shortage by code answers 503 with its words; what else it
    /// ended by, a 502 with the bare sentence.
    #[test]
    fn a_driver_ended_by_its_planner_answers_with_the_planner_s_reason() {
        let never = crate::planner::lead_code(
            crate::planner::NEVER_FITS,
            "a fire of this process can never fit beside what the process holds".to_string(),
        );
        let Unended::Answer {
            status,
            content_type,
            body,
        } = unended(false, Some(Err(never.clone())))
        else {
            panic!("no answer");
        };
        assert_eq!((status, content_type), (400, "application/json"));
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["code"], crate::planner::NEVER_FITS);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(
            body["error"]["message"],
            "a fire of this process can never fit beside what the process holds"
        );
        assert_eq!(
            unended(true, Some(Err(never))),
            Unended::Abort(
                "a fire of this process can never fit beside what the process holds".into()
            )
        );

        let context =
            crate::planner::lead_code(crate::planner::CONTEXT_EXCEEDED, "past 4288".to_string());
        let Unended::Answer { status, body, .. } = unended(false, Some(Err(context))) else {
            panic!("no answer");
        };
        let body: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (status, &body["error"]["code"]),
            (400, &"context_length_exceeded".into())
        );

        let full = crate::planner::lead_code(crate::planner::TIERS_FULL, "1 page".to_string());
        assert_eq!(
            unended(false, Some(Err(full))),
            Unended::Answer {
                status: 503,
                content_type: "application/json",
                body: r#"{"error":{"message":"1 page","type":"overloaded_error","param":null,"code":null}}"#
                    .into(),
            }
        );
        let unserved = Some(Err(format!("[{}] no kernel", ::engine::UNSERVED)));
        let Unended::Answer { status, body, .. } = unended(false, unserved) else {
            panic!("no answer");
        };
        assert_eq!(status, 501);
        assert!(body.contains(r#""message":"no kernel""#), "{body}");
        let bare = Unended::Answer {
            status: 502,
            content_type: "application/json",
            body: r#"{"error":{"message":"the driver ended without a response","type":"server_error","param":null,"code":null}}"#
                .into(),
        };
        for ended in [
            Some(Err(
                "wasm trap at /build/drivers/latent/src/lib.rs:1".to_string()
            )),
            Some(Ok(String::new())),
            None,
        ] {
            assert_eq!(unended(false, ended), bare);
        }
        assert_eq!(
            unended(true, None),
            Unended::Abort("the driver ended without a response".into())
        );
    }
}
