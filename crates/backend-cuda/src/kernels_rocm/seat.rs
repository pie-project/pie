#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rows(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Lanes(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Routes(pub u32);

impl Rows {
    #[must_use]
    pub const fn fan(self, fan: u32) -> Routes {
        Routes(self.0 * fan)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reads {
    Nothing,
    Rows,
    RowsAndLanes,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EntryInfo {
    pub name: &'static str,
    pub reads: Reads,
}

const fn entry(name: &'static str, reads: Reads) -> EntryInfo {
    EntryInfo { name, reads }
}

pub const ENTRIES: &[EntryInfo] = &[
    entry("attn.paged", Reads::RowsAndLanes),
    entry("attn.ragged", Reads::RowsAndLanes),
    entry("attn.plan", Reads::Nothing),
    entry("attn.index_block_mean", Reads::Rows),
    entry("attn.index_topk", Reads::Rows),
    entry("attn.kv_append", Reads::Rows),
    entry("attn.mla_paged", Reads::Rows),
    entry("gather.ngram_ids", Reads::RowsAndLanes),
    entry("attn.pool_lse", Reads::Rows),
    entry("attn.replay_floor", Reads::RowsAndLanes),
    entry("ssm.causal_conv1d", Reads::RowsAndLanes),
    entry("ssm.gated_delta", Reads::RowsAndLanes),
    entry("ssm.kda", Reads::RowsAndLanes),
    entry("ssm.mamba2", Reads::RowsAndLanes),
    entry("elemwise.unary", Reads::Rows),
    entry("elemwise.binary", Reads::Rows),
    entry("elemwise.cast", Reads::Rows),
    entry("elemwise.fill", Reads::Rows),
    entry("elemwise.iota", Reads::Rows),
    entry("elemwise.peer", Reads::Rows),
    entry("elemwise.reduce", Reads::Rows),
    entry("elemwise.select", Reads::Rows),
    entry("elemwise.relative_bucket_bias", Reads::Nothing),
    entry("elemwise.rope", Reads::Rows),
    entry("elemwise.rope_axes", Reads::Rows),
    entry("gather.embed", Reads::Rows),
    entry("gather.pack_rows", Reads::Rows),
    entry("gather.scatter_live_rows", Reads::Rows),
    entry("gather.slice", Reads::Rows),
    entry("gather.transpose", Reads::Rows),
    entry("gather.split_heads", Reads::Rows),
    entry("gather.split_cols", Reads::Rows),
    entry("gather.split_qkv_padded", Reads::Rows),
    entry("gather.unpack_rows", Reads::Rows),
    entry("sampling.argmax", Reads::Rows),
    entry("sampling.top_k", Reads::Rows),
    entry("linear.weighted_sum", Reads::Rows),
    entry("linear.moe_route", Reads::Rows),
    entry("linear.group_routes", Reads::Rows),
    entry("linear.indexed_matmul", Reads::Rows),
    entry("fused.lora_shrink_expand", Reads::Rows),
    entry("linear.rel_bias", Reads::Rows),
    entry("linear.batched_matmul", Reads::Rows),
    entry("linear.mix_heads", Reads::Rows),
];

#[must_use]
pub fn reads(op: &str) -> Reads {
    ENTRIES
        .iter()
        .find(|entry| entry.name == op)
        .map_or(Reads::Nothing, |entry| entry.reads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seat_every_case() {
        names_are_unique();
        lookup_reads_the_table();
    }

    fn names_are_unique() {
        for (i, a) in ENTRIES.iter().enumerate() {
            assert!(
                ENTRIES[i + 1..].iter().all(|b| b.name != a.name),
                "`{}` is declared twice",
                a.name
            );
        }
    }

    fn lookup_reads_the_table() {
        assert_eq!(reads("ssm.kda"), Reads::RowsAndLanes);
        assert_eq!(reads("elemwise.binary"), Reads::Rows);
        assert_eq!(reads("linear.matmul"), Reads::Nothing);
    }
}
