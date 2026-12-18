pub(super) const SUBJECT: &str = "model_status.spill_allocated_bytes";

pub(super) fn bytes() -> serde_json::Value {
    crate::engine::backend::spill_allocated_bytes().into()
}

pub(super) fn wire() -> String {
    bytes().to_string()
}
