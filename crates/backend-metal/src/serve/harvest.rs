//! The shell's harvest: what a settled fire's lanes read back, reaped and
//! forgotten.

use super::*;

impl Shell {
    /// Lets step `landed`'s rows go, landed or not: a frame no one will ask
    /// the rows of.
    pub fn forget(&mut self, landed: &Landed) {
        if self.landed.remove(&landed.seq).is_none()
            && self.inflight.iter().any(|flight| flight.seq == landed.seq)
        {
            self.forgotten.insert(landed.seq);
        }
    }

    pub fn reap(&mut self) -> Result<()> {
        while self
            .inflight
            .front()
            .is_some_and(|flight| flight.pending.landed())
        {
            self.harvest_one()?;
        }
        Ok(())
    }

    pub fn harvest_through(&mut self, seq: u64) -> Result<()> {
        while self
            .inflight
            .front()
            .is_some_and(|flight| flight.seq <= seq)
        {
            self.harvest_one()?;
        }
        Ok(())
    }

    pub(super) fn harvest_one(&mut self) -> Result<()> {
        let Some(flight) = self.inflight.pop_front() else {
            return Ok(());
        };
        // A host-bridged exchange the service failed never landed its result
        // (the GPU was let go on), so a fire harvested after it fails.
        let waited = flight
            .pending
            .wait()
            .and_then(|()| match self.device.host_service_fault() {
                Some(why) => Err(crate::error::Fault::Device {
                    call: "host collective",
                    why,
                }),
                None => Ok(()),
            });
        // Each attached instance's epilogue, settled once the buffer
        // completed: one that did not commit faults its own lanes alone,
        // and the rest of the step commits.
        let mut faulted = Vec::new();
        if waited.is_ok() {
            for (instance, lanes) in &flight.attached {
                let outcome =
                    self.programs
                        .settle_launched(*instance)
                        .and_then(|fired| match fired {
                            crate::Fired::Committed => Ok(()),
                            other => Err(refused(&other, *instance)),
                        });
                if let Err(fault) = outcome {
                    if flight.told.is_none() {
                        // The handler told this step from the epilogue's
                        // status words; the full report is here.
                        tracing::warn!(instance = %instance, %fault, "an attached epilogue did not commit");
                    }
                    faulted.push((lanes.clone(), *instance, fault.to_string()));
                }
            }
        }
        if waited.is_ok()
            && let Some(check) = flight.beam_check.as_ref()
        {
            faulted.extend(beam_faulted(check));
        }
        // The sink hears the fire here, the buffer complete and its
        // epilogues settled, before the harvest returns.
        if let Some(told) = flight.told.as_ref() {
            // A pipeline's last stage reports the next tokens its step left
            // with the step, so the group fills the next step's control
            // without waiting on this stage's next fire.
            let next_tokens =
                if waited.is_ok() && self.host_comm.is_some() && !flight.attached.is_empty() {
                    let attached: Vec<Attached> = flight
                        .attached
                        .iter()
                        .map(|(instance, lanes)| Attached {
                            lane: lanes.start,
                            lanes: lanes.end - lanes.start,
                            instance: *instance,
                            adapter_only: false,
                        })
                        .collect();
                    self.settled_tokens(&attached)
                } else {
                    Vec::new()
                };
            told(
                waited.as_ref().err().map(ToString::to_string),
                &faulted,
                next_tokens,
                Vec::new(),
            );
        }
        if let Some(keepalive) = &self.keepalive {
            keepalive.end();
        }
        fire_trace(|| {
            let (start, end) = flight.pending.gpu_span_us();
            let spans = flight.pending.buffer_spans_us();
            let busy: u64 = spans.iter().map(|(s, e, _)| e.saturating_sub(*s)).sum();
            format!(
                "device-done seq={} rows={} gpu_us={} busy_us={busy} buffers={}",
                flight.seq,
                flight.lanes,
                end.saturating_sub(start),
                spans.len()
            )
        });
        if let Err(fault) = waited {
            self.arms.give(flight.arm);
            // Nothing the buffer ran committed: each attached instance's
            // pass is let go, so the instance stands where it stood before
            // the fire and its next fire stages afresh (an airborne pass
            // left set refused every later staging and fire of it).
            for (instance, _) in &flight.attached {
                self.programs.abandon_launched(*instance);
            }
            self.forgotten.remove(&flight.seq);
            if flight.told.is_none() {
                // The completion handler told the sink the step was lost:
                // whoever harvests next (another submit's staging, a close's
                // fence) is not the frame that failed and is not refused
                // for it.
                tracing::warn!(seq = flight.seq, %fault, "a frame's command buffer failed; its step was told lost");
                return Ok(());
            }
            return Err(match fault {
                Fault::Device { call, why } => Fault::Device {
                    call,
                    why: format!("step {} of this load: {why}", flight.seq),
                },
                other => other,
            });
        }

        if let Some(plane) = self.nan_flags.as_ref() {
            let words = self.trace.values.len() + 1;
            let mut raw = vec![0u8; words * 4];
            if plane.read(0, &mut raw).is_ok() {
                let mut said = 0usize;
                for (value, word) in raw.as_chunks::<4>().0.iter().enumerate() {
                    let at = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                    if at == 0 {
                        continue;
                    }
                    said += 1;
                    if said <= 12 {
                        let node = self.trace.nodes.iter().position(|node| {
                            use poem_ir::Operands as _;
                            let mut outs = Vec::new();
                            node.op.outputs(&mut outs);
                            outs.iter().any(|out| out.0 as usize == value)
                        });
                        let named = node
                            .and_then(|at| {
                                use poem_ir::Operands as _;
                                self.trace.nodes.get(at).map(|n| (at, n.op.name()))
                            })
                            .map_or_else(
                                || "?".to_string(),
                                |(at, name)| format!("node {at} {name}"),
                            );
                        eprintln!(
                            "nan-check: seq {} value {value} ({named}) carries a non-finite \
                             element at or before {}",
                            flight.seq,
                            at - 1
                        );
                    }
                }
                if said > 0 {
                    eprintln!("nan-check: seq {} — {said} value(s)", flight.seq);
                }
            }
        }
        let mut rows = vec![(String::new(), 0u32, 0u32, Vec::new()); flight.lanes];
        for (lane, read) in flight.readbacks.iter().enumerate() {
            let Some((name, slot_start, count, width, element)) = read else {
                continue;
            };
            let row_bytes = *width as usize * *element as usize;
            let mut raw = vec![0u8; row_bytes];
            let mut values = Vec::with_capacity(*count as usize * *width as usize);
            for k in 0..*count {
                let off = u64::from(*slot_start + k) * self.readout_row_bytes;
                if let Some(overflow) = flight.readout_overflow.as_ref() {
                    overflow.read(off, &mut raw)?;
                } else {
                    self.readout[self.arena.current()][flight.arm].read(off, &mut raw)?;
                }
                values.extend_from_slice(&widen(&raw, *element as usize));
            }
            rows[lane] = (name.clone(), *count, *width, values);
        }
        fire_trace(|| format!("readout-done seq={} rows={}", flight.seq, flight.lanes));
        self.arms.give(flight.arm);
        if !self.forgotten.remove(&flight.seq) {
            self.landed.insert(flight.seq, rows);
        }
        Ok(())
    }
}
