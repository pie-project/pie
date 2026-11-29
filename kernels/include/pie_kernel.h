/*
 * Pie Drop-In Kernel C-ABI (`kernels/include/pie_kernel.h`, ABI version 1).
 *
 * Canonical public header for external Tier-2 `.so`/`.dylib` plugins and
 * `Operation::Extern` libraries. Must stay binary-identical to
 * `crates/pie-kernel-abi/src/lib.rs` (enforced by CI layout tests).
 *
 * Exported entry point:
 *     const PieKernelVtable* my_kernel_vtable(void);
 *
 * Loaded via `dlopen(path, RTLD_NOW | RTLD_LOCAL)`.
 */

#ifndef PIE_KERNEL_H
#define PIE_KERNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PIE_KERNEL_ABI_VERSION 1u

typedef enum PieStatus {
    PIE_STATUS_OK = 0,
    PIE_STATUS_DECLINED = 1,
    PIE_STATUS_INVALID_ARG = 2,
    PIE_STATUS_UNSUPPORTED = 3,
    PIE_STATUS_DEVICE_ERROR = 4,
    PIE_STATUS_PANIC = 5,
    PIE_STATUS_ABI_MISMATCH = 6,
} PieStatus;

typedef enum PieBackendKind {
    PIE_BACKEND_CUDA = 1,
    PIE_BACKEND_ROCM = 2,
    PIE_BACKEND_METAL = 3,
    PIE_BACKEND_VULKAN = 4,
    PIE_BACKEND_WGPU = 5,
    PIE_BACKEND_XLA = 6,
    PIE_BACKEND_CEREBRAS = 7,
} PieBackendKind;

typedef enum PieDtype {
    PIE_DTYPE_UNKNOWN = 0,
    PIE_DTYPE_F32 = 1,
    PIE_DTYPE_F16 = 2,
    PIE_DTYPE_BF16 = 3,
    PIE_DTYPE_FP8_E4M3 = 4,
    PIE_DTYPE_FP8_E5M2 = 5,
    PIE_DTYPE_I32 = 6,
    PIE_DTYPE_I64 = 7,
    PIE_DTYPE_U8 = 8,
    PIE_DTYPE_U32 = 9,
    PIE_DTYPE_U4G64 = 10,
    PIE_DTYPE_MXFP4 = 11,
    PIE_DTYPE_NVFP4 = 12,
    PIE_DTYPE_BOOL = 13,
} PieDtype;

#define PIE_TENSOR_FLAG_ABSENT     (1u << 0)
#define PIE_TENSOR_FLAG_CONTIGUOUS (1u << 1)
#define PIE_TENSOR_FLAG_WEIGHT     (1u << 2)
#define PIE_TENSOR_FLAG_MUTABLE    (1u << 3)
#define PIE_TENSOR_FLAG_BANK       (1u << 4)

typedef struct PieTensorView {
    uint64_t ptr;
    uint64_t aux_ptr;
    uint64_t aux2_ptr;
    uint32_t rows;
    uint32_t cols;
    uint64_t stride_rows;
    uint32_t dtype;
    uint32_t flags;
} PieTensorView;

typedef enum PieAttrTag {
    PIE_ATTR_NONE = 0,
    PIE_ATTR_BOOL = 1,
    PIE_ATTR_U32 = 2,
    PIE_ATTR_I32 = 3,
    PIE_ATTR_F32 = 4,
    PIE_ATTR_STR = 5,
} PieAttrTag;

typedef struct PieAttr {
    uint32_t tag;
    uint32_t str_len;
    uint64_t bits;
    const char* str_ptr;
} PieAttr;

typedef struct PieCommView {
    uint32_t rank;
    uint32_t world_size;
    void* nccl_comm;
    const uint64_t* peer_stage_ptrs;
    const uint64_t* peer_signal_ptrs;
    uint64_t nvls_mc_ptr;
} PieCommView;

typedef struct PieBackendHandles {
    uint32_t backend_kind;
    int32_t device_ordinal;
    uint32_t sm_arch;
    uint32_t num_sms;
    void* stream;
    void* cublaslt_handle;
    const void* device_props;
    const PieCommView* comm_view;
} PieBackendHandles;

typedef struct PiePlanRequest {
    const char* symbol;
    uint8_t alt;
    uint8_t _pad[3];
    uint32_t n_ins;
    const PieTensorView* ins;
    uint32_t n_outs;
    const PieTensorView* outs;
    uint32_t n_attrs;
    const PieAttr* attrs;
    uint32_t max_bucket_rows;
    const PieBackendHandles* handles;
} PiePlanRequest;

typedef struct PiePlanResult {
    uint64_t ephemeral_scratch_bytes;
    uint64_t zeroed_scratch_bytes;
    uint64_t step_plan_host_bytes;
    uint64_t step_plan_device_bytes;
    uint64_t shared_plan_key;
    uint8_t capture_safe;
    uint8_t may_decline;
    uint8_t _pad[6];
    void* user_handle;
} PiePlanResult;

typedef struct PiePrepareCtx {
    void* user_handle;
    uint32_t live_rows;
    uint32_t row_offset;
    uint32_t lanes;
    uint32_t lane_offset;
    void* pinned_staging;
    uint64_t pinned_bytes;
    const PieBackendHandles* handles;
} PiePrepareCtx;

typedef struct PieEnqueueCtx {
    void* user_handle;
    const PieTensorView* ins;
    uint32_t n_ins;
    uint32_t n_outs;
    const PieTensorView* outs;
    const PieAttr* attrs;
    uint32_t n_attrs;
    uint32_t bucket_rows;
    uint32_t live_rows;
    uint32_t row_offset;
    uint64_t device_window_ptr;
    uint64_t ephemeral_scratch_ptr;
    uint64_t ephemeral_scratch_bytes;
    uint64_t zeroed_scratch_ptr;
    uint64_t zeroed_scratch_bytes;
    uint64_t device_plan_ptr;
    uint64_t device_plan_bytes;
    const PieBackendHandles* handles;
} PieEnqueueCtx;

typedef int32_t (*PiePlanFn)(const PiePlanRequest* req, PiePlanResult* out);
typedef int32_t (*PiePrepareFn)(const PiePrepareCtx* ctx);
typedef int32_t (*PieEnqueueFn)(const PieEnqueueCtx* ctx);
typedef void (*PieDestroyFn)(void* user_handle);

typedef struct PieKernelVtable {
    uint32_t abi_version;
    uint32_t struct_size;
    const char* name;
    PiePlanFn plan;
    PiePrepareFn prepare;
    PieEnqueueFn enqueue;
    PieDestroyFn destroy;
} PieKernelVtable;

typedef const PieKernelVtable* (*PieVtableEntryFn)(void);

#ifdef __cplusplus
}
#endif

#endif /* PIE_KERNEL_H */
