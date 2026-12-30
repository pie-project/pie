use std::sync::atomic::Ordering;

use super::holdings::held_page_count;
use super::proc::Residency;
use super::wait::WaitKind;
use super::{ProcessId, ResidencyPlanner};

const RUNNER_DUMP_CAP: usize = 24;

impl ResidencyPlanner {
    pub fn debug_queue(&self) -> String {
        self.with_inner(|inner| {
            inner
                .queue
                .iter()
                .map(|(key, waiter)| {
                    let kind = match &waiter.kind {
                        WaitKind::Allocation {
                            demand,
                            outcome,
                            yielded,
                            ..
                        } => format!(
                            "alloc kv={:?} rs={} outcome={} yielded={yielded}",
                            demand.kv_pages,
                            demand.rs,
                            match outcome {
                                None => "none",
                                Some(Ok(_)) => "granted",
                                Some(Err(_)) => "err",
                            }
                        ),
                        WaitKind::Restore { demand } => {
                            format!("restore kv={} rs={}", demand.kv_pages, demand.rs)
                        }
                        WaitKind::BindRoom {
                            run,
                            pieces,
                            served,
                            ..
                        } => format!("bind room {pieces} runs of {run} served={served}"),
                    };
                    format!("{key:?} pid={} {kind}", waiter.pid)
                })
                .collect::<Vec<_>>()
                .join("; ")
        })
    }

    pub fn kv_pressure_bucket(&self) -> u8 {
        let ratio = |(free, total): (u32, u32)| {
            if total == 0 {
                0.0
            } else {
                f64::from(total.saturating_sub(free)) / f64::from(total)
            }
        };
        // Pages an idle process holds are headroom: the next demand evicts
        // them first. Counted as pressure, they would hold a launch at the
        // gateway that no fire is left to free them for. So are the pages
        // only an unused cache lease keeps (a finished process's indexed
        // prefix): the next reservation drops the lease, but a launch the
        // gateway holds back on their account never makes one.
        let idle: Vec<ProcessId> = self.with_inner(|inner| {
            inner
                .procs
                .iter()
                .filter(|(_, proc)| proc.idle && proc.state == Residency::Resident)
                .map(|(pid, _)| *pid)
                .collect()
        });
        let (model, engine) = self.port.locus();
        let reclaimable: u32 = idle
            .into_iter()
            .map(|pid| held_page_count(pid, model, engine))
            .sum::<u32>()
            .saturating_add(self.port.reclaimable_idle());
        let (_, total) = self.port.device_stats();
        // Over what is out, not what the target leaves: a low target holds
        // no one back, and a launch held here would never raise it.
        let device = ratio((
            total
                .saturating_sub(self.port.device_out())
                .saturating_add(reclaimable)
                .min(total),
            total,
        ));
        let swap = ratio(self.port.host_stats());
        let mut bucket = (device.max(swap) * 255.0).round() as u8;
        // A parked process or a waiter marks pressure but stays below the
        // gateway's saturation mark (`kv_saturate_bucket`, 240): a process
        // parked idle comes back only when it fires, so on its own it must
        // never hold a launch.
        if self.nonresident.load(Ordering::Acquire) != 0
            || self.returns.waiters.load(Ordering::Acquire) != 0
        {
            bucket = bucket.max(224);
        }
        bucket
    }
}
