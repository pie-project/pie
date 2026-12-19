pub(super) const SUBJECT: &str = "model_status.spill_allocated_bytes";

pub(super) fn wire() -> String {
    serde_json::Value::from(crate::engine::backend::spill_allocated_bytes()).to_string()
}
