use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use fabric::control::{EpGroupId, Health, Role, RoutingTable};
use fabric::gateway::{Accepted, Request};
use ids::WorkerId;
use tokio::sync::watch;

use crate::admission::{AdmissionDecision, admit};

pub mod model;

pub trait WorkerDispatch {
    type Err: std::fmt::Display;

    fn dispatch(
        &self,
        id: WorkerId,
        req: Request,
    ) -> impl std::future::Future<Output = Result<Accepted, Self::Err>> + Send;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dispatched {
    pub worker_id: WorkerId,
    pub accepted: Accepted,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteError {
    NoCandidate,
    Exhausted { attempts: usize },
}

impl std::fmt::Display for RouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RouteError::NoCandidate => {
                f.write_str("no healthy, connected worker available to route")
            }
            RouteError::Exhausted { attempts } => {
                write!(
                    f,
                    "no worker accepted the turn after {attempts} dispatch attempt(s)"
                )
            }
        }
    }
}

impl std::error::Error for RouteError {}

/// The routing table as the controller last sent it, and the workers linked
/// to this gateway. It places nothing by load: a launch goes where its
/// placement row lists, else to the eligible workers in the table's order.
#[derive(Clone)]
pub struct RoutingHandle {
    routing: watch::Receiver<RoutingTable>,
    connected: watch::Receiver<Arc<HashSet<WorkerId>>>,
}

impl RoutingHandle {
    pub fn new(
        routing: watch::Receiver<RoutingTable>,
        connected: watch::Receiver<Arc<HashSet<WorkerId>>>,
    ) -> Self {
        Self { routing, connected }
    }

    pub fn table_watch(&self) -> watch::Receiver<RoutingTable> {
        self.routing.clone()
    }

    // Only a launch or a served request takes a seat on a worker: a ping,
    // an upload, a query or a terminate holds no KV and no lane, so it is
    // never refused here.
    pub fn admit(&self, req: &Request) -> AdmissionDecision {
        if !req.message.starts_work() {
            return AdmissionDecision::Admit;
        }
        admit(&self.routing.borrow())
    }

    /// The model `asked` is for, among the pools of the workers a request
    /// can be dispatched to ([`model::pick`]).
    ///
    /// # Errors
    ///
    /// No pool, or several equally, serve its path and it names none.
    pub fn pick_model(&self, asked: model::Asked<'_>) -> Result<Option<String>, model::Unrouted> {
        let table = self.routing.borrow();
        let eligible: HashSet<WorkerId> = select_candidates(&table, &self.connected.borrow(), None)
            .into_iter()
            .collect();
        model::pick(&table, &eligible, asked)
    }

    /// The eligible workers, in the table's order.
    pub fn select_worker(&self) -> Vec<WorkerId> {
        self.select_worker_for(None)
    }

    /// The eligible workers matching `want_model` (if specified), in the table's order.
    pub fn select_worker_for(&self, want_model: Option<&str>) -> Vec<WorkerId> {
        select_candidates(&self.routing.borrow(), &self.connected.borrow(), want_model)
    }

    /// The pools a request can reach now, each with the path prefixes its
    /// workers mount: the models of the workers [`Self::select_worker`]
    /// would dispatch to. Empty until one such worker is linked.
    pub fn routable_pools(&self) -> BTreeMap<String, BTreeSet<String>> {
        let table = self.routing.borrow();
        let eligible: HashSet<WorkerId> = select_candidates(&table, &self.connected.borrow(), None)
            .into_iter()
            .collect();
        let mut pools: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for worker in table.workers.iter().filter(|w| eligible.contains(&w.id)) {
            pools
                .entry(worker.model.clone())
                .or_default()
                .extend(worker.routes.iter().cloned());
        }
        pools
    }

    /// Healthy `Role::Prefill` executors matching `want_model` (stripping `-tpN`,
    /// `-ppN`, `-epN` mesh suffixes so asymmetric prefill/decode topologies pair
    /// cleanly, and excluding broken coupled `--ep` groups).
    pub fn select_prefill_executors(&self, want_model: Option<&str>) -> Vec<WorkerId> {
        let table = self.routing.borrow();
        let connected = self.connected.borrow();
        let want = want_model.map(strip_mesh_suffixes);
        let ep_ok = healthy_ep_groups(&table, None);
        table
            .workers
            .iter()
            .filter(|w| w.health == Health::Healthy && w.role == Role::Prefill)
            .filter(|w| connected.is_empty() || connected.contains(&w.id))
            .filter(|w| w.ep_group.is_none_or(|ep| ep_ok.contains(&ep.group)))
            .filter(|w| want.is_none_or(|m| strip_mesh_suffixes(&w.model) == m))
            .map(|w| w.id)
            .collect()
    }

    /// Tries the eligible workers in order, `preferred` first when it is
    /// one, and only `pinned` when set, until one accepts.
    pub async fn dispatch_with_retry<W: WorkerDispatch>(
        &self,
        workers: &W,
        req: &Request,
        preferred: Option<WorkerId>,
        pinned: Option<WorkerId>,
    ) -> Result<Dispatched, RouteError> {
        let candidates = {
            let mut candidates = self.select_worker_for(req.want_model.as_deref());
            if let Some(at) = preferred.and_then(|p| candidates.iter().position(|&w| w == p)) {
                let worker = candidates.remove(at);
                candidates.insert(0, worker);
            }
            if let Some(pinned) = pinned {
                candidates.retain(|&worker| worker == pinned);
            }
            candidates
        };
        if candidates.is_empty() {
            return Err(RouteError::NoCandidate);
        }

        let mut attempts = 0usize;
        for id in candidates {
            attempts += 1;
            match workers.dispatch(id, req.clone()).await {
                Ok(accepted @ Accepted::Ok { .. }) => {
                    return Ok(Dispatched {
                        worker_id: id,
                        accepted,
                    });
                }
                Ok(Accepted::Reject) | Ok(Accepted::Redirect { .. }) => {
                    tracing::debug!(%id, req_id = %req.req_id, "worker declined turn; trying next candidate");
                }
                Err(e) => {
                    tracing::debug!(%id, req_id = %req.req_id, error = %e, "dispatch failed; trying next candidate");
                }
            }
        }
        Err(RouteError::Exhausted { attempts })
    }
}

/// Strips trailing `-tp<N>`, `-pp<N>`, `-ep<N>` parallelism suffixes in any order
/// so asymmetric prefill/decode deployments match by base model identity.
fn strip_mesh_suffixes(mut name: &str) -> &str {
    loop {
        let mut stripped = false;
        for tag in ["-tp", "-pp", "-ep"] {
            if let Some((base, digits)) = name.rsplit_once(tag)
                && !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
            {
                name = base;
                stripped = true;
                break;
            }
        }
        if !stripped {
            return name;
        }
    }
}

/// Computes the set of coupled `--ep` groups whose every rank `0..ep_size` is
/// `Health::Healthy` (and present in `connected`, when `Some`).
fn healthy_ep_groups(
    table: &RoutingTable,
    connected: Option<&HashSet<WorkerId>>,
) -> HashSet<EpGroupId> {
    let mut ep_groups: HashMap<EpGroupId, (u32, HashSet<u32>, bool)> = HashMap::new();
    for w in &table.workers {
        let Some(ep) = w.ep_group else {
            continue;
        };
        let entry = ep_groups
            .entry(ep.group)
            .or_insert_with(|| (ep.ep_size, HashSet::new(), true));
        if ep.ep_size == 0 || ep.ep_rank >= ep.ep_size || ep.ep_size != entry.0 {
            entry.2 = false;
            continue;
        }
        let link_ok = connected.is_none_or(|c| c.contains(&w.id));
        if w.health == Health::Healthy && link_ok {
            entry.1.insert(ep.ep_rank);
        } else {
            entry.2 = false;
        }
    }
    ep_groups
        .into_iter()
        .filter_map(|(group, (ep_size, ranks, ok))| {
            (ok && ep_size > 0 && ranks.len() == ep_size as usize).then_some(group)
        })
        .collect()
}

/// The healthy, linked decode workers (of `want_model`, when named), in the
/// table's order. Coupled `--ep` groups are routed atomically: if any rank of
/// an `EpGroupId` is unhealthy or disconnected from this gateway, every rank
/// in that group is excluded immediately.
fn select_candidates(
    table: &RoutingTable,
    connected: &HashSet<WorkerId>,
    want_model: Option<&str>,
) -> Vec<WorkerId> {
    let healthy_ep = healthy_ep_groups(table, Some(connected));

    table
        .workers
        .iter()
        .filter(|w| w.health == Health::Healthy)
        .filter(|w| w.role == Role::Decode)
        .filter(|w| connected.contains(&w.id))
        .filter(|w| want_model.is_none_or(|m| w.model == m))
        .filter(|w| w.ep_group.is_none_or(|ep| healthy_ep.contains(&ep.group)))
        .map(|w| w.id)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use client::ClientMessage;
    use fabric::control::{RoutableWorker, WorkerStatus};
    use fabric::gateway::Priority;
    use ids::{ReqId, SessionId, TenantId};
    use std::sync::Mutex;

    fn worker(id: u64, model: &str, health: Health, kv: u8, inflight: u32) -> RoutableWorker {
        RoutableWorker {
            id: WorkerId(id),
            addr: format!("10.0.0.{id}:7000"),
            role: Role::Decode,
            model: model.to_string(),
            engine: String::new(),
            health,
            coarse_load: WorkerStatus {
                kv_pressure_bucket: kv,
                inflight,
                ..WorkerStatus::default()
            },
            ep_group: None,
            routes: Vec::new(),
        }
    }

    fn table(workers: Vec<RoutableWorker>) -> RoutingTable {
        RoutingTable {
            epoch: 1,
            workers,
            author: None,
        }
    }

    fn connset(ids: &[u64]) -> HashSet<WorkerId> {
        ids.iter().map(|&i| WorkerId(i)).collect()
    }

    #[test]
    fn a_pool_is_routable_once_a_healthy_linked_decode_worker_serves_it() {
        let mut down = worker(1, "down", Health::Unreachable, 0, 0);
        down.routes = vec!["/".into()];
        let mut unlinked = worker(2, "unlinked", Health::Healthy, 0, 0);
        unlinked.routes = vec!["/".into()];
        let mut prefill = worker(3, "prefill", Health::Healthy, 0, 0);
        prefill.role = Role::Prefill;
        let mut a = worker(4, "m", Health::Healthy, 0, 0);
        a.routes = vec!["/".into()];
        let mut b = worker(5, "m", Health::Healthy, 0, 0);
        b.routes = vec!["/v1/embeddings".into()];
        let bare = worker(6, "bare", Health::Healthy, 0, 0);

        assert!(handle_with(table(vec![]), &[]).routable_pools().is_empty());
        let pools = handle_with(
            table(vec![down, unlinked, prefill, a, b, bare]),
            &[1, 3, 4, 5, 6],
        )
        .routable_pools();
        let prefixes = |p: &[&str]| p.iter().map(|s| (*s).to_string()).collect::<BTreeSet<_>>();
        assert_eq!(
            pools,
            BTreeMap::from([
                ("bare".to_string(), prefixes(&[])),
                ("m".to_string(), prefixes(&["/", "/v1/embeddings"])),
            ])
        );
    }

    #[test]
    fn route_every_case() {
        filters_unhealthy_disconnected_and_model();
        filters_executor_roles();
        empty_when_nothing_eligible();
        the_table_order_holds_whatever_the_load();
    }

    fn filters_unhealthy_disconnected_and_model() {
        let t = table(vec![
            worker(1, "m", Health::Unreachable, 0, 0), // unhealthy
            worker(2, "m", Health::Healthy, 0, 0),     // not connected
            worker(3, "other", Health::Healthy, 0, 0), // wrong model
            worker(4, "m", Health::Healthy, 0, 0),     // ✓ only eligible
        ]);
        let conn = connset(&[1, 3, 4]);
        assert_eq!(select_candidates(&t, &conn, Some("m")), vec![WorkerId(4)]);
    }

    fn filters_executor_roles() {
        let mut prefill = worker(1, "m", Health::Healthy, 0, 0);
        prefill.role = Role::Prefill;
        let mut encode = worker(2, "m", Health::Healthy, 0, 0);
        encode.role = Role::Encode;
        let decode = worker(3, "m", Health::Healthy, 0, 0);
        let t = table(vec![prefill, encode, decode]);
        let conn = connset(&[1, 2, 3]);
        assert_eq!(select_candidates(&t, &conn, Some("m")), vec![WorkerId(3)]);
    }

    fn empty_when_nothing_eligible() {
        let t = table(vec![worker(1, "m", Health::Unreachable, 0, 0)]);
        let conn = connset(&[1]);
        assert!(select_candidates(&t, &conn, Some("m")).is_empty());
        assert!(select_candidates(&t, &conn, None).is_empty());
    }

    /// With no placement row, the eligible workers go in the table's order:
    /// load orders nothing here, the cluster policy's rows do.
    fn the_table_order_holds_whatever_the_load() {
        let t = table(vec![
            worker(3, "m", Health::Healthy, 255, 1000),
            worker(1, "m", Health::Healthy, 0, 0),
            worker(2, "m", Health::Healthy, 128, 10),
        ]);
        let conn = connset(&[1, 2, 3]);
        assert_eq!(
            select_candidates(&t, &conn, None),
            vec![WorkerId(3), WorkerId(1), WorkerId(2)]
        );
    }

    fn req() -> Request {
        Request {
            req_id: ReqId(7),
            session: SessionId(1),
            tenant: TenantId("t".to_string()),
            user: "u".to_string(),
            priority: Priority::Normal,
            blobs: Vec::new(),
            cluster_props: Default::default(),
            executors: Vec::new(),
            want_model: None,
            message: ClientMessage::Query {
                corr_id: 1,
                subject: "s".to_string(),
                record: "r".to_string(),
            },
        }
    }

    struct StubRegistry {
        answers: std::collections::HashMap<WorkerId, Result<Accepted, String>>,
        calls: Mutex<Vec<WorkerId>>,
    }

    impl WorkerDispatch for StubRegistry {
        type Err = String;
        async fn dispatch(&self, id: WorkerId, _req: Request) -> Result<Accepted, String> {
            self.calls.lock().unwrap().push(id);
            self.answers
                .get(&id)
                .cloned()
                .unwrap_or(Err("not-connected".to_string()))
        }
    }

    fn handle_with(table_v: RoutingTable, connected: &[u64]) -> RoutingHandle {
        let (_rt, rr) = watch::channel(table_v);
        let (_ct, cr) = watch::channel(Arc::new(connset(connected)));
        RoutingHandle::new(rr, cr)
    }

    fn launch() -> Request {
        let mut request = req();
        request.message = ClientMessage::LaunchProcess {
            corr_id: 1,
            inferlet: "chat".into(),
            input: String::new(),
            capture_outputs: false,
            props: Default::default(),
            session: None,
            files: Default::default(),
            handles: Default::default(),
            returns: Default::default(),
            cluster_props: Default::default(),
            executors: Vec::new(),
        };
        request
    }

    /// The gateway holds no launch for load (the cluster policy does): a
    /// launch is refused only when no worker is healthy, and nothing else
    /// that takes no seat ever is.
    #[test]
    fn a_launch_is_refused_only_with_no_healthy_worker() {
        let full = handle_with(
            table(vec![worker(1, "m", Health::Healthy, 255, 4096)]),
            &[1],
        );
        assert_eq!(full.admit(&launch()), AdmissionDecision::Admit);
        let gone = handle_with(table(vec![worker(1, "m", Health::Unreachable, 0, 0)]), &[1]);
        assert_eq!(
            gone.admit(&launch()),
            AdmissionDecision::Reject(crate::admission::RejectReason::NoHealthyWorker)
        );
        let mut ping = req();
        ping.message = ClientMessage::Ping { corr_id: 1 };
        assert_eq!(gone.admit(&ping), AdmissionDecision::Admit);
    }

    #[tokio::test]
    async fn process_control_still_requires_a_healthy_connected_worker() {
        for (health, connected) in [(Health::Unreachable, vec![1]), (Health::Healthy, vec![])] {
            let h = handle_with(table(vec![worker(1, "m", health, 255, 256)]), &connected);
            let reg = StubRegistry {
                answers: Default::default(),
                calls: Mutex::new(Vec::new()),
            };
            let mut request = req();
            request.message = ClientMessage::ListProcesses { corr_id: 1 };
            assert_eq!(h.admit(&request), AdmissionDecision::Admit);
            assert_eq!(
                h.dispatch_with_retry(&reg, &request, None, None)
                    .await
                    .unwrap_err(),
                RouteError::NoCandidate
            );
            assert!(reg.calls.lock().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn dispatch_returns_dispatched_on_first_accept() {
        let t = table(vec![worker(1, "m", Health::Healthy, 0, 0)]);
        let h = handle_with(t, &[1]);
        let reg = StubRegistry {
            answers: [(
                WorkerId(1),
                Ok(Accepted::Ok {
                    worker: WorkerId(1),
                }),
            )]
            .into(),
            calls: Mutex::new(Vec::new()),
        };
        let d = h
            .dispatch_with_retry(&reg, &req(), None, None)
            .await
            .unwrap();
        assert_eq!(d.worker_id, WorkerId(1));
        assert_eq!(
            d.accepted,
            Accepted::Ok {
                worker: WorkerId(1)
            }
        );
    }

    #[tokio::test]
    async fn dispatch_advances_past_reject_and_transport_error() {
        let t = table(
            (1..=3)
                .map(|i| worker(i, "m", Health::Healthy, 10, 0))
                .collect(),
        );
        let h = handle_with(t, &[1, 2, 3]);
        let order = h.select_worker();
        assert_eq!(order.len(), 3);
        let (first, second, accepting) = (order[0], order[1], order[2]);
        let reg = StubRegistry {
            answers: [
                (first, Err("not-connected".to_string())),
                (second, Ok(Accepted::Reject)),
                (accepting, Ok(Accepted::Ok { worker: accepting })),
            ]
            .into(),
            calls: Mutex::new(Vec::new()),
        };
        let d = h
            .dispatch_with_retry(&reg, &req(), None, None)
            .await
            .unwrap();
        assert_eq!(d.worker_id, accepting);
        assert_eq!(*reg.calls.lock().unwrap(), vec![first, second, accepting]);
    }

    #[tokio::test]
    async fn a_preferred_worker_goes_first_when_it_is_eligible() {
        let t = table(
            (1..=3)
                .map(|i| worker(i, "m", Health::Healthy, 10, 0))
                .collect(),
        );
        let h = handle_with(t, &[1, 2, 3]);
        let order = h.select_worker();
        let preferred = order[2];
        let accept_all = || StubRegistry {
            answers: (1..=3)
                .map(|i| {
                    (
                        WorkerId(i),
                        Ok(Accepted::Ok {
                            worker: WorkerId(i),
                        }),
                    )
                })
                .collect(),
            calls: Mutex::new(Vec::new()),
        };
        let d = h
            .dispatch_with_retry(&accept_all(), &req(), Some(preferred), None)
            .await
            .unwrap();
        assert_eq!(d.worker_id, preferred);

        // One that is not connected is no candidate: the default order holds.
        let d = h
            .dispatch_with_retry(&accept_all(), &req(), Some(WorkerId(9)), None)
            .await
            .unwrap();
        assert_eq!(d.worker_id, order[0]);
    }

    #[tokio::test]
    async fn dispatch_no_candidate_when_none_connected() {
        let t = table(vec![worker(1, "m", Health::Healthy, 0, 0)]);
        let h = handle_with(t, &[]);
        let reg = StubRegistry {
            answers: Default::default(),
            calls: Mutex::new(Vec::new()),
        };
        let err = h
            .dispatch_with_retry(&reg, &req(), None, None)
            .await
            .unwrap_err();
        assert_eq!(err, RouteError::NoCandidate);
    }

    #[tokio::test]
    async fn dispatch_exhausted_when_all_reject() {
        let t = table(
            (1..=2)
                .map(|i| worker(i, "m", Health::Healthy, 10, 0))
                .collect(),
        );
        let h = handle_with(t, &[1, 2]);
        let reg = StubRegistry {
            answers: [
                (WorkerId(1), Ok(Accepted::Reject)),
                (WorkerId(2), Ok(Accepted::Reject)),
            ]
            .into(),
            calls: Mutex::new(Vec::new()),
        };
        let err = h
            .dispatch_with_retry(&reg, &req(), None, None)
            .await
            .unwrap_err();
        assert_eq!(err, RouteError::Exhausted { attempts: 2 });
    }

    #[test]
    fn select_prefill_executors_excludes_broken_ep_group_and_strips_mesh_suffixes() {
        use fabric::control::EpGroupMember;

        let mut p_good = worker(1, "qwen3-8b-pp2-tp2-ep2", Health::Healthy, 0, 0);
        p_good.role = Role::Prefill;

        let mut p_broken0 = worker(2, "qwen3-8b-tp2", Health::Healthy, 0, 0);
        p_broken0.role = Role::Prefill;
        p_broken0.ep_group = Some(EpGroupMember {
            group: EpGroupId(5),
            ep_rank: 0,
            ep_size: 2,
        });
        let mut p_broken1 = worker(3, "qwen3-8b-tp2", Health::Unreachable, 0, 0);
        p_broken1.role = Role::Prefill;
        p_broken1.ep_group = Some(EpGroupMember {
            group: EpGroupId(5),
            ep_rank: 1,
            ep_size: 2,
        });

        let h = handle_with(table(vec![p_good, p_broken0, p_broken1]), &[1, 2, 3]);
        let selected = h.select_prefill_executors(Some("qwen3-8b-pp1-tp1"));
        assert_eq!(
            selected,
            vec![WorkerId(1)],
            "must match across -pp/-tp/-ep suffixes and exclude broken EP group"
        );
    }
}
