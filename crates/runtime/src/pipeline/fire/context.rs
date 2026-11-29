use wasmtime::component::ResourceTable;

pub trait FireContext {
    fn resources(&mut self) -> &mut ResourceTable;

    fn process_id(&self) -> uuid::Uuid;

    /// A fire of this process's found `rows` already cached and mapped them
    /// in rather than computed them.
    fn note_cached(&mut self, _rows: u64) {}

    /// The most tokens this process's request asks generated
    /// (`client_api::props::MAX_TOKENS`), where it states it.
    fn max_tokens(&self) -> Option<u64> {
        None
    }

    async fn settle_pipeline_tail(&mut self) -> anyhow::Result<()> {
        Ok(())
    }
}
