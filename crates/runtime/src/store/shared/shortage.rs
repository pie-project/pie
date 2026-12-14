use super::{ShapeId, SharedPool, TokenShape};
use crate::planner::Demand;
use crate::store::rs::RsUnits;

#[derive(Clone, Copy, Debug, Default)]
pub struct StateShortage {
    /// Slots missing when each shape can use the free chunks on its own.
    pub units: RsUnits,
    /// Whole chunks missing when all shapes share the remaining room.
    pub chunks: u32,
}

pub enum ReserveShortage {
    Kv,
    State(StateShortage),
}

impl SharedPool {
    pub(crate) fn reserve(
        &mut self,
        demand: Demand,
        keep: RsUnits,
    ) -> Result<[Vec<u32>; 4], ReserveShortage> {
        let kv = self.list.map(|list| list.pool);
        if u64::from(demand.kv_pages) > kv.map_or(0, |shape| self.available_refs(shape)) {
            return Err(ReserveShortage::Kv);
        }
        if let Some(short) = self.state_shortage(demand.rs.add(keep), demand.kv_pages) {
            return Err(ReserveShortage::State(short));
        }
        let rs = demand.rs;
        let list = self.buffer_list().map(|list| list.pool);
        let windows = self.rs_list.and(self.window_buffer).map(|list| list.pool);
        let mut take = |shape: Option<ShapeId>, count| {
            shape.filter(|_| count > 0).map_or_else(Vec::new, |shape| {
                self.take_fitting_refs(shape, u64::from(count))
                    .expect("slots fit")
            })
        };
        let pages = take(list, rs.pages.saturating_sub(rs.wbuf));
        let windows = take(windows, rs.wbuf);
        let kv = take(kv, demand.kv_pages);
        let records = self.take_fitting_records(rs.slots as usize);
        Ok([kv, records, pages, windows])
    }

    pub(in crate::store) fn available_refs(&self, shape: ShapeId) -> u64 {
        let target = self.vm_target();
        if target > 0 {
            if self.list.is_some_and(|list| list.pool == shape) {
                return self
                    .pool
                    .available(shape)
                    .min(self.vm_kv_available_pages(shape, target) as u64);
            }
            if self.rs_list.is_some_and(|list| list.pool == shape)
                || self.window_buffer.is_some_and(|list| list.pool == shape)
            {
                return self.state_refs_available(shape, self.state_room());
            }
        }
        self.pool.available(shape)
    }

    fn vm_target(&self) -> u32 {
        self.vm_tracker().map_or(0, |vm| vm.target_capacity_pages())
    }

    /// State missing beside the KV pages that have yet to be gathered.
    pub(crate) fn state_shortage(&self, need: RsUnits, kv: u32) -> Option<StateShortage> {
        if need.is_zero() {
            return None;
        }
        let slots = self
            .records_capacity()
            .saturating_sub(self.live_records() as u32);
        if need.slots > slots
            || (need.pages > need.wbuf && self.buffer_list().is_none())
            || (need.wbuf > 0 && self.rs_list.and(self.window_buffer).is_none())
        {
            return Some(StateShortage {
                units: need,
                chunks: 0,
            });
        }
        let kv_chunks = self
            .kv_takes(kv)
            .and_then(|take| self.pool.chunks_for(&[take]))
            .unwrap_or(0);
        let state_room = self.state_room();
        let room = u64::from(state_room).saturating_sub(kv_chunks);
        let chunks = self.state_chunks_short(need, room);
        (chunks > 0).then(|| {
            let available = |shape: Option<TokenShape>| {
                shape.map_or(0, |list| {
                    self.state_refs_available(list.pool, state_room)
                        .try_into()
                        .unwrap_or(u32::MAX)
                })
            };
            let wbuf = need
                .wbuf
                .saturating_sub(available(self.rs_list.and(self.window_buffer)));
            let pages = need
                .pages
                .saturating_sub(need.wbuf)
                .saturating_sub(available(self.buffer_list()));
            StateShortage {
                units: RsUnits {
                    slots: need
                        .slots
                        .saturating_sub(self.records_available_in(state_room, need.slots)),
                    pages: pages.saturating_add(wbuf),
                    wbuf,
                },
                chunks,
            }
        })
    }

    fn state_refs_available(&self, shape: ShapeId, room: u32) -> u64 {
        self.pool.partial_free(shape) + u64::from(self.shape_slots_fitting(shape, room))
    }

    pub(super) fn state_room(&self) -> u32 {
        let target = self.vm_target();
        let free = self.pool.free_chunks();
        if target == 0 {
            free
        } else {
            free.min(self.vm_combined_free_chunks(target))
        }
    }

    pub(super) fn state_chunks_short(&self, need: RsUnits, room: u64) -> u32 {
        self.pool
            .chunks_for(&self.state_takes(need))
            .expect("state shapes")
            .saturating_sub(room)
            .min(u64::from(u32::MAX)) as u32
    }
}
