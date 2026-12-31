#pragma once

// A plane is bound where its element is the one the kernel reads: the host
// holds each to its binding's type (`kernels_slang::reads`). A binding of
// words says more where it is no bf16 pair or code: `[Words]`, that they are
// moved, or read as a scalar beside them states, whatever their element;
// `[Floats]`, that each is an f32's bits.
[__AttributeUsage(_AttributeTargets.Var)]
struct WordsAttribute {};
[__AttributeUsage(_AttributeTargets.Var)]
struct FloatsAttribute {};

// The fewest lanes a subgroup may hold for an entry whose folds count on
// them: no device of narrower ones builds it (`kernels_slang::holds_lanes`).
[__AttributeUsage(_AttributeTargets.Function)]
struct LanesAttribute { int least; };

// A kernel's scalars: a push constant on SPIR-V (backend-vulkan pushes them,
// and a recording keeps them), a uniform block at `binding_`, the slot after
// the buffers, on WGSL (backend-wgpu binds them there). Either way the fields
// are the scalars in the order the host passes them.
//
// `PIE_PARAMS_FIRED` declares the same block, and on SPIR-V the same fields
// again as a uniform at `binding_` of descriptor set 1 (a set of its own,
// bound at the dispatch's place by a dynamic offset, so every dispatch of an
// arm binds one), which backend-vulkan backs with the fire
// block: the per-fire memory a recording reads what a fire changes from. A
// field read as `PIE_FIRE(field)` (a row count, an element count, a GEMM's
// M, a split's rows) comes from there, so a recording's commands do not
// carry it; on WGSL it is the field itself.
//
// `PIE_PARAMS_FIRE_ONLY` declares the block in the fire block alone, no push
// block (a block past a push range's bytes: a table of runs); every field is
// read as `PIE_FIRE(field)`.
#ifdef PIE_WGSL
#define PIE_PARAMS(binding_, type_, name_) [[vk::binding(binding_)]] ConstantBuffer<type_> name_
#define PIE_PARAMS_FIRED(binding_, type_, name_) PIE_PARAMS(binding_, type_, name_)
#define PIE_PARAMS_FIRE_ONLY(binding_, type_, name_) PIE_PARAMS(binding_, type_, name_)
#define PIE_FIRE(field_) params.field_
#else
#define PIE_PARAMS_FIRE_ONLY(binding_, type_, name_) \
    [[vk::binding(binding_, 1)]] ConstantBuffer<type_> pie_fire
#define PIE_PARAMS(binding_, type_, name_) [[vk::push_constant]] ConstantBuffer<type_> name_
#define PIE_PARAMS_FIRED(binding_, type_, name_) \
    [[vk::push_constant]] ConstantBuffer<type_> name_; \
    [[vk::binding(binding_, 1)]] ConstantBuffer<type_> pie_fire
#define PIE_FIRE(field_) pie_fire.field_
#endif
