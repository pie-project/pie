// Does a RUNNING Metal kernel see CPU stores to shared memory, and does the CPU
// see a running kernel's stores? Measured on M5 Max, macOS 27.2: NO, either way,
// for relaxed / RMW atomics, coherent(device) volatile loads, seq_cst fences,
// write-combined buffers, and mmap'd bytesNoCopy buffers (hazard-tracked or not):
// stores cross only when the command buffer completes. So a GPU-side spin on a
// host-written flag cannot replace MTLSharedEvent for host-bridged collectives.
//   clang -O2 -fobjc-arc spin_visibility.m -framework Metal -framework Foundation -o spin_visibility
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <time.h>
// Variants of a running kernel's read of a CPU-written flag.
static const char *kSrc =
"#include <metal_stdlib>\nusing namespace metal;\n"
"kernel void rmw(device atomic_uint *f [[buffer(0)]], device uint *out [[buffer(1)]], constant uint2 &a [[buffer(2)]]) {\n"
"  atomic_store_explicit((device atomic_uint*)&out[2], 1u, memory_order_relaxed);\n"
"  uint s=0,v=0; while ((v = atomic_fetch_add_explicit(&f[0], 0u, memory_order_relaxed)) < a.x) { if (++s >= a.y) break; }\n"
"  out[0]=v; out[1]=s; }\n"
"kernel void coh(coherent(device) device uint *f [[buffer(0)]], device uint *out [[buffer(1)]], constant uint2 &a [[buffer(2)]]) {\n"
"  atomic_store_explicit((device atomic_uint*)&out[2], 1u, memory_order_relaxed);\n"
"  uint s=0,v=0; while ((v = ((volatile coherent(device) device uint*)f)[0]) < a.x) { if (++s >= a.y) break; }\n"
"  out[0]=v; out[1]=s; }\n"
"kernel void fenced(device atomic_uint *f [[buffer(0)]], device uint *out [[buffer(1)]], constant uint2 &a [[buffer(2)]]) {\n"
"  atomic_store_explicit((device atomic_uint*)&out[2], 1u, memory_order_relaxed);\n"
"  uint s=0,v=0; while (true) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n"
"    v = atomic_load_explicit(&f[0], memory_order_relaxed); if (v >= a.x) break; if (++s >= a.y) break; }\n"
"  out[0]=v; out[1]=s; }\n";
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC_RAW,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(void){@autoreleasepool{
  id<MTLDevice> d=MTLCreateSystemDefaultDevice(); NSError*e=nil;
  MTLCompileOptions*o=[MTLCompileOptions new]; o.languageVersion=MTLLanguageVersion3_2;
  id<MTLLibrary> l=[d newLibraryWithSource:@(kSrc) options:o error:&e]; if(!l){printf("%s\n",e.description.UTF8String);return 1;}
  id<MTLCommandQueue> q=[d newCommandQueue];
  const char *kn[3]={"rmw","coh","fenced"};
  MTLResourceOptions modes[2]={MTLResourceStorageModeShared, MTLResourceStorageModeShared|MTLResourceCPUCacheModeWriteCombined};
  const char *mn[2]={"shared","shared+writecombined"};
  for (int ki=0;ki<3;ki++) for (int mi=0;mi<2;mi++) {
    id<MTLComputePipelineState> p=[d newComputePipelineStateWithFunction:[l newFunctionWithName:@(kn[ki])] error:&e];
    if(!p){printf("%s pso %s\n",kn[ki],e.description.UTF8String);continue;}
    id<MTLBuffer> fb=[d newBufferWithLength:16384 options:modes[mi]], ob=[d newBufferWithLength:64 options:MTLResourceStorageModeShared];
    _Atomic uint32_t *f=(_Atomic uint32_t*)fb.contents; uint32_t*out=(uint32_t*)ob.contents;
    atomic_store(&f[0],0); out[0]=out[1]=0;
    uint32_t a[2]={5, 1u<<24};
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
    [en setComputePipelineState:p]; [en setBuffer:fb offset:0 atIndex:0]; [en setBuffer:ob offset:0 atIndex:1]; [en setBytes:a length:8 atIndex:2];
    [en dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)]; [en endEncoding];
    out[2]=0; double t0=now(); [cb commit];
    double started=-1; while (now()-t0 < 0.2) { if (atomic_load_explicit((_Atomic uint32_t*)&out[2], memory_order_acquire)) { started=now()-t0; break; } }
    if (started < 0) usleep(1000);
    atomic_store_explicit(&f[0],5,memory_order_seq_cst);
    [cb waitUntilCompleted];
    printf("[GPU 'started' store seen by CPU mid-kernel: %s] ", started>=0?"yes":"NO (waited 200 ms)");
    printf("%-7s %-21s: kernel read v=%u after %u spins (%s), %.1f ms, cb %s\n", kn[ki], mn[mi], out[0], out[1],
           out[0]>=5?"SAW CPU STORE":"never saw it", (now()-t0)*1e3, cb.error?"ERROR":"ok");
  }
}}
