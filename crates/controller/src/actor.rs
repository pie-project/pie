use std::time::{Duration, Instant};

use tokio::sync::{mpsc, oneshot, watch};

use fabric::control::{Ack, PoolInfo, RoutingTable, WorkerInfo, WorkerStatus};
use ids::{GatewayId, MemberId, PoolId, WorkerId};

use crate::state::Cluster;
use crate::topology::{Topology, routing_table, worker_topology};

pub enum Command {
    RegisterWorker {
        info: WorkerInfo,
        reply: oneshot::Sender<WorkerId>,
    },
    RegisterGateway {
        addr: String,
        prior: Option<GatewayId>,
        reply: oneshot::Sender<GatewayId>,
    },
    RegisterPool {
        info: PoolInfo,
        reply: oneshot::Sender<PoolId>,
    },
    DeregisterWorker {
        id: WorkerId,
    },
    DeregisterPool {
        id: PoolId,
    },
    Heartbeat {
        node: MemberId,
        reply: oneshot::Sender<Ack>,
    },
    ReportWorker {
        id: WorkerId,
        status: WorkerStatus,
    },
    Tick,
}

#[derive(Debug, Clone, Copy)]
pub struct ActorConfig {
    pub heartbeat_timeout: Duration,
}

impl Default for ActorConfig {
    fn default() -> Self {
        Self {
            heartbeat_timeout: Duration::from_secs(8),
        }
    }
}

pub struct Actor {
    cluster: Cluster,
    worker_tx: watch::Sender<Topology>,
    gateway_tx: watch::Sender<RoutingTable>,
    cmd_rx: mpsc::Receiver<Command>,
    config: ActorConfig,
}

impl Actor {
    pub fn new(
        cmd_rx: mpsc::Receiver<Command>,
        worker_tx: watch::Sender<Topology>,
        gateway_tx: watch::Sender<RoutingTable>,
        config: ActorConfig,
    ) -> Self {
        let cluster = Cluster::new();
        Self {
            cluster,
            worker_tx,
            gateway_tx,
            cmd_rx,
            config,
        }
    }

    pub async fn run(mut self) {
        while let Some(cmd) = self.cmd_rx.recv().await {
            match cmd {
                Command::RegisterWorker { info, reply } => {
                    let _ = reply.send(self.register_worker(info));
                }
                Command::RegisterGateway { addr, prior, reply } => {
                    let _ = reply.send(self.register_gateway(addr, prior));
                }
                Command::RegisterPool { info, reply } => {
                    let _ = reply.send(self.register_pool(info));
                }
                Command::DeregisterWorker { id } => self.deregister_worker(id),
                Command::DeregisterPool { id } => self.deregister_pool(id),
                Command::Heartbeat { node, reply } => {
                    let ack = if self.cluster.touch(node, Instant::now()) {
                        Ack::Ok
                    } else {
                        Ack::ReRegister
                    };
                    self.publish_routing();
                    let _ = reply.send(ack);
                }
                Command::ReportWorker { id, status } => self.report_worker(id, status),
                Command::Tick => self.tick(),
            }
        }
    }

    fn register_worker(&mut self, info: WorkerInfo) -> WorkerId {
        let id = self.cluster.insert_worker_as(
            info.prior,
            info.role,
            info.model,
            info.addr,
            Instant::now(),
        );
        if let Some(worker) = self.cluster.workers.get_mut(&id) {
            worker.engine = info.engine;
            worker.ep_group = info.ep_group;
            worker.routes = info.routes;
        }
        self.cluster.worker_epoch += 1;
        self.replan_and_publish();
        id
    }

    fn deregister_worker(&mut self, id: WorkerId) {
        if self.cluster.remove_worker(id) {
            self.cluster.worker_epoch += 1;
            self.replan_and_publish();
        }
    }

    /// The gateways changed: workers hear the roster, and gateways the
    /// routing table, which names the author.
    fn register_gateway(&mut self, addr: String, prior: Option<GatewayId>) -> GatewayId {
        let id = self.cluster.insert_gateway_as(prior, addr, Instant::now());
        self.cluster.worker_epoch += 1;
        self.replan_and_publish();
        id
    }

    fn register_pool(&mut self, info: PoolInfo) -> PoolId {
        let id = self
            .cluster
            .insert_pool_as(info.prior, info.addr, Instant::now());
        self.cluster.worker_epoch += 1;
        self.replan_and_publish();
        id
    }

    fn deregister_pool(&mut self, id: PoolId) {
        if self.cluster.remove_pool(id) {
            self.cluster.worker_epoch += 1;
            self.replan_and_publish();
        }
    }

    fn report_worker(&mut self, id: WorkerId, status: WorkerStatus) {
        self.cluster.report(id, status, Instant::now());
        self.publish_routing();
    }

    fn tick(&mut self) {
        let (workers_removed, gateways_removed, pools_removed) = self
            .cluster
            .evict_expired(Instant::now(), self.config.heartbeat_timeout);
        self.cluster
            .grade(Instant::now(), self.config.heartbeat_timeout / 2);
        if workers_removed > 0 || gateways_removed > 0 || pools_removed > 0 {
            self.cluster.worker_epoch += 1;
            self.replan_and_publish();
        } else {
            self.publish_routing();
        }
    }

    fn replan_and_publish(&self) {
        let _ = self.worker_tx.send(worker_topology(&self.cluster));
        self.publish_routing();
    }

    fn publish_routing(&self) {
        let mut next = routing_table(&self.cluster);
        self.gateway_tx.send_if_modified(|last| {
            next.epoch = last.epoch;
            if next == *last {
                return false;
            }
            next.epoch += 1;
            *last = next;
            true
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fabric::control::{EpGroupId, EpGroupMember, Health, Role};

    fn actor(cmd_rx: mpsc::Receiver<Command>) -> (Actor, watch::Receiver<RoutingTable>) {
        let (worker_tx, _) = watch::channel(Topology::default());
        let (gateway_tx, gateway_rx) = watch::channel(crate::topology::empty_routing());
        let actor = Actor::new(cmd_rx, worker_tx, gateway_tx, ActorConfig::default());
        (actor, gateway_rx)
    }

    fn decode_worker() -> WorkerInfo {
        WorkerInfo {
            role: Role::Decode,
            model: "test".into(),
            engine: "cpu".into(),
            addr: "worker".into(),
            prior: None,
            ep_group: None,
            routes: Vec::new(),
        }
    }

    async fn heartbeat(actor: Actor, cmd: mpsc::Sender<Command>, worker: WorkerId) {
        let (reply, ack) = oneshot::channel();
        cmd.try_send(Command::Heartbeat {
            node: MemberId::Runtime(worker),
            reply,
        })
        .unwrap();
        drop(cmd);
        actor.run().await;
        assert_eq!(ack.await.unwrap(), Ack::Ok);
    }

    #[test]
    fn the_lowest_live_gateway_authors_and_the_next_takes_over_when_it_is_evicted() {
        let (_cmd, cmd_rx) = mpsc::channel(1);
        let (mut actor, routing) = actor(cmd_rx);
        assert_eq!(routing.borrow().author, None);
        let b = actor.register_gateway("b".into(), Some(GatewayId(4)));
        assert_eq!(routing.borrow().author, Some(b), "the only one");
        let a = actor.register_gateway("a".into(), Some(GatewayId(1)));
        assert_eq!(routing.borrow().author, Some(a), "a lower id takes it");
        let c = actor.register_gateway("c".into(), None);
        assert_eq!(routing.borrow().author, Some(a), "a higher one does not");

        // The author's heartbeats lapse: on the tick that evicts it, the next
        // lowest is named.
        let epoch = routing.borrow().epoch;
        actor.cluster.gateways.get_mut(&a).unwrap().last_hb =
            Instant::now() - 2 * actor.config.heartbeat_timeout;
        actor.tick();
        assert_eq!(routing.borrow().author, Some(b));
        assert!(routing.borrow().epoch > epoch, "gateways hear it");
        assert!(actor.cluster.gateways.contains_key(&c));
    }

    #[tokio::test]
    async fn a_heartbeat_publishes_the_health_of_a_completed_ep_group() {
        let (cmd, cmd_rx) = mpsc::channel(1);
        let (mut actor, routing) = actor(cmd_rx);
        let worker = |ep_rank| WorkerInfo {
            addr: format!("worker-{ep_rank}"),
            ep_group: Some(EpGroupMember {
                group: EpGroupId(0),
                ep_rank,
                ep_size: 2,
            }),
            ..decode_worker()
        };
        let leader = actor.register_worker(worker(0));
        actor.tick();
        assert_eq!(actor.cluster.workers[&leader].health, Health::Unreachable);
        actor.register_worker(worker(1));

        heartbeat(actor, cmd, leader).await;
        let health: Vec<_> = routing.borrow().workers.iter().map(|w| w.health).collect();
        assert_eq!(health, [Health::Healthy; 2]);
    }

    #[test]
    fn a_draining_workers_report_publishes_recovered_health() {
        let (_cmd, cmd_rx) = mpsc::channel(1);
        let (mut actor, routing) = actor(cmd_rx);
        let id = actor.register_worker(decode_worker());
        let status = WorkerStatus {
            draining: true,
            ..WorkerStatus::default()
        };
        actor.report_worker(id, status);
        actor.cluster.workers.get_mut(&id).unwrap().health = Health::Unreachable;
        actor.replan_and_publish();
        assert_eq!(routing.borrow().workers[0].health, Health::Unreachable);

        actor.report_worker(id, status);
        assert_eq!(routing.borrow().workers[0].health, Health::Degraded);
    }

    #[tokio::test]
    async fn an_ordinary_heartbeat_leaves_the_routing_epoch_unchanged() {
        let (cmd, cmd_rx) = mpsc::channel(1);
        let (mut actor, routing) = actor(cmd_rx);
        let id = actor.register_worker(decode_worker());
        let epoch = routing.borrow().epoch;
        heartbeat(actor, cmd, id).await;
        assert_eq!(routing.borrow().epoch, epoch);
    }
}
