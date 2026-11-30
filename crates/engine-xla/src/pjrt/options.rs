//! The slice of `xla.CompileOptionsProto` this engine sets, declared by hand
//! with the upstream field numbers (`xla/pjrt/proto/compile_options.proto`)
//! so no protoc runs at build time. Fields left out decode as their defaults
//! on the plugin side.

use prost::Message;

#[derive(Clone, PartialEq, Message)]
pub struct ExecutableBuildOptionsProto {
    #[prost(int64, tag = "1")]
    pub device_ordinal: i64,
    #[prost(int64, tag = "4")]
    pub num_replicas: i64,
    #[prost(int64, tag = "5")]
    pub num_partitions: i64,
    #[prost(bool, tag = "6")]
    pub use_spmd_partitioning: bool,
}

/// `xla.OptionOverrideProto`: one compiler flag's value.
#[derive(Clone, PartialEq, Message)]
pub struct OptionOverrideProto {
    #[prost(bool, tag = "2")]
    pub bool_field: bool,
}

#[derive(Clone, PartialEq, Message)]
pub struct CompileOptionsProto {
    #[prost(message, optional, tag = "3")]
    pub executable_build_options: Option<ExecutableBuildOptionsProto>,
    #[prost(map = "string, message", tag = "7")]
    pub env_option_overrides: std::collections::HashMap<String, OptionOverrideProto>,
}

/// The TPU compiler's flags every program builds under (part of a cached
/// program's key). A conditional's arms share their caller's instruction
/// overlay, so entering one does not wait for its code to load (v6e
/// qwen3-0.6b, 2048-token prefill: a ~5 us overlay wait at each layer's kv
/// append and attention case, 250 us a prompt).
pub const TPU_FLAGS: [(&str, bool); 1] = [("xla_tpu_prefer_conditional_same_overlay", true)];

/// Builds `CompileOptionsProto` bytes for `num_replicas` x `num_partitions`
/// (enabling SPMD partitioning when requested or when `num_partitions > 1`).
#[must_use]
pub fn multi_device(
    tpu: bool,
    num_replicas: i64,
    num_partitions: i64,
    use_spmd: bool,
) -> Vec<u8> {
    let env_option_overrides = if tpu {
        TPU_FLAGS
            .iter()
            .map(|&(k, v)| (k.to_string(), OptionOverrideProto { bool_field: v }))
            .collect()
    } else {
        std::collections::HashMap::new()
    };
    let replicas = num_replicas.max(1);
    let partitions = num_partitions.max(1);
    CompileOptionsProto {
        env_option_overrides,
        executable_build_options: Some(ExecutableBuildOptionsProto {
            device_ordinal: -1,
            num_replicas: replicas,
            num_partitions: partitions,
            use_spmd_partitioning: use_spmd || partitions > 1,
        }),
    }
    .encode_to_vec()
}

/// One replica, one partition, placed by the client: every executable this
/// engine builds runs on a single device; on a TPU, under [`TPU_FLAGS`].
#[must_use]
pub fn single_device(tpu: bool) -> Vec<u8> {
    multi_device(tpu, 1, 1, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_device_compile_options_roundtrip_proto() {
        let bytes = multi_device(true, 4, 2, true);
        let decoded = CompileOptionsProto::decode(bytes.as_slice()).expect("decode proto");
        let build = decoded.executable_build_options.expect("build options");
        assert_eq!(build.device_ordinal, -1);
        assert_eq!(build.num_replicas, 4);
        assert_eq!(build.num_partitions, 2);
        assert!(build.use_spmd_partitioning);
        assert_eq!(
            decoded
                .env_option_overrides
                .get("xla_tpu_prefer_conditional_same_overlay")
                .map(|v| v.bool_field),
            Some(true)
        );
    }
}
