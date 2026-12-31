#include "ssm/state.cuh"
#include "window.cuh"

namespace pie::ssm {

template <class T>
__global__ void widen(
    const T* __restrict__ x, float* __restrict__ y, usize n)
{
    const usize i = blockIdx.x * (usize)blockDim.x + threadIdx.x;
    if (i < n) y[i] = Elem<T>::to_f32(x[i]);
}

template <class T>
__global__ void narrow(
    const float* __restrict__ x, T* __restrict__ y, usize n)
{
    const usize i = blockIdx.x * (usize)blockDim.x + threadIdx.x;
    if (i < n) y[i] = Elem<T>::from_f32(x[i]);
}

template <class T>
__device__ __forceinline__ void repeat_heads_f32_rows(
    Live live, const T* __restrict__ in, T* __restrict__ out, int K_h, int V_h, int D, int repeat) {
    const int n   = blockIdx.x;

    if (live.past(n)) return;
    const int h_v = blockIdx.y;
    const int d   = threadIdx.x;
    if (h_v >= V_h || d >= D) return;
    const int h_k = h_v / repeat;
    const long long src = ((long long)n * K_h + h_k) * D + d;
    const long long dst = ((long long)n * V_h + h_v) * D + d;
    if (d < D) out[dst] = in[src];

    for (int dd = d + blockDim.x; dd < D; dd += blockDim.x) {
        out[((long long)n * V_h + h_v) * D + dd] =
            in[((long long)n * K_h + h_k) * D + dd];
    }
}

template <class T>
__global__ void repeat_heads_f32(
    const T* __restrict__ in, T* __restrict__ out,
    int K_h, int V_h, int D, int repeat,
    FireWindow win) {
    windowed<&repeat_heads_f32_rows<T>>(win, in, out, K_h, V_h, D, repeat);
}

template <class T, int BLOCK>
__device__ __forceinline__ void gdn_prep_qk_norm_impl(
    Live live,
    const T* __restrict__ qkv_post,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    int K_h, int K_d, int conv_dim,
    float q_scale)
{
    const int n = blockIdx.x;

    if (live.past(n)) return;

    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int K_dim = K_h * K_d;
    const T* q_base =
        qkv_post + (long long)n * conv_dim + (long long)h * K_d;
    const T* k_base =
        qkv_post + (long long)n * conv_dim + K_dim + (long long)h * K_d;

    __shared__ float q_buf[BLOCK];
    __shared__ float k_buf[BLOCK];
    if (K_d <= 128 && BLOCK >= 16) {
        // Match `gdn_keys` (`gdn_recurrent.cu:441`) 16-lane strided sum
        // (`i0 = 0..15`, `m = 0..7`) + down-tree (`off = 8, 4, 2, 1`) so
        // q/k normalization is bit-identical to `gdn_step_carried`.
        if (tid < 16) {
            float q_sum = 0.f;
            float k_sum = 0.f;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int i = tid + 16 * m;
                if (i < K_d) {
                    const float qv = Elem<T>::to_f32(q_base[i]);
                    const float kv = Elem<T>::to_f32(k_base[i]);
                    q_sum += qv * qv;
                    k_sum += kv * kv;
                }
            }
            q_buf[tid] = q_sum;
            k_buf[tid] = k_sum;
        }
        __syncthreads();
        for (int off = 8; off > 0; off >>= 1) {
            if (tid < off) {
                q_buf[tid] += q_buf[tid + off];
                k_buf[tid] += k_buf[tid + off];
            }
            __syncthreads();
        }
    } else {
        float q_sum = 0.f;
        float k_sum = 0.f;
        for (int i = tid; i < K_d; i += BLOCK) {
            const float qv = Elem<T>::to_f32(q_base[i]);
            const float kv = Elem<T>::to_f32(k_base[i]);
            q_sum += qv * qv;
            k_sum += kv * kv;
        }
        q_buf[tid] = q_sum;
        k_buf[tid] = k_sum;
        __syncthreads();
        for (int off = BLOCK / 2; off > 0; off >>= 1) {
            if (tid < off) {
                q_buf[tid] += q_buf[tid + off];
                k_buf[tid] += k_buf[tid + off];
            }
            __syncthreads();
        }
    }

    const float q_inv = rsqrtf(q_buf[0] + 1e-6f) * q_scale;
    const float k_inv = rsqrtf(k_buf[0] + 1e-6f);
    float* q_dst = q_out + ((long long)n * K_h + h) * K_d;
    float* k_dst = k_out + ((long long)n * K_h + h) * K_d;
    for (int i = tid; i < K_d; i += BLOCK) {
        q_dst[i] = Elem<T>::to_f32(q_base[i]) * q_inv;
        k_dst[i] = Elem<T>::to_f32(k_base[i]) * k_inv;
    }
}

template <class T, int BLOCK>
__global__ void gdn_prep_qk_norm(
    const T* __restrict__ qkv_post,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    int K_h, int K_d, int conv_dim,
    float q_scale,
    FireWindow win)
{
    windowed<&gdn_prep_qk_norm_impl<T, BLOCK>>(
        win, by_rows(qkv_post, conv_dim), q_out, k_out, K_h, K_d, conv_dim, q_scale);
}

template <class T>
__device__ __forceinline__ void gdn_prep_ba_gates_rows(
    Live live, const T* __restrict__ ba, const float* __restrict__ A_log,
    const T* __restrict__ dt_bias, float* __restrict__ gates, int N, int V_h) {
    const int t = blockIdx.x;

    if (live.past(t)) return;

    const int h = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= N || h >= V_h) return;

    const T* row = ba + (long long)t * 2 * V_h;
    const float bv = Elem<T>::to_f32(row[h]);
    const float av = Elem<T>::to_f32(row[V_h + h]);

    const float z = av + Elem<T>::to_f32(dt_bias[h]);
    const float sp = (z > 20.f) ? z : log1pf(__expf(z));

    float* out = gates + (long long)t * 2 * V_h;
    out[h] = -__expf(A_log[h]) * sp;
    out[V_h + h] = 1.f / (1.f + __expf(-bv));
}

template <class T>
__global__ void gdn_prep_ba_gates(
    const T* __restrict__ ba,
    const float* __restrict__ A_log,
    const T* __restrict__ dt_bias,
    float* __restrict__ gates,
    int N, int V_h,
    FireWindow win) {
    windowed<&gdn_prep_ba_gates_rows<T>>(
        win, by_rows(ba, 2 * V_h), A_log, dt_bias, by_rows(gates, 2 * V_h), N, V_h);
}

template <class T, int BLOCK>
__device__ __forceinline__ void gdn_prep_v_gates_impl(
    Live live,
    const T* __restrict__ qkv_post,
    const float* __restrict__ gates,
    float* __restrict__ v_out,
    float* __restrict__ g_log_out,
    float* __restrict__ beta_out,
    int K_h, int V_h, int K_d, int V_d, int conv_dim)
{
    const int n = blockIdx.x;

    if (live.past(n)) return;

    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int K_dim = K_h * K_d;
    const T* v_base =
        qkv_post + (long long)n * conv_dim + 2 * K_dim + (long long)h * V_d;
    float* v_dst = v_out + ((long long)n * V_h + h) * V_d;
    for (int i = tid; i < V_d; i += BLOCK) {
        v_dst[i] = Elem<T>::to_f32(v_base[i]);
    }

    if (tid == 0) {
        const long long gh = (long long)n * V_h + h;
        const float* row = gates + (long long)n * 2 * V_h;
        g_log_out[gh] = row[h];
        beta_out[gh] = row[V_h + h];
    }
}

template <class T, int BLOCK>
__global__ void gdn_prep_v_gates(
    const T* __restrict__ qkv_post,
    const float* __restrict__ gates,
    float* __restrict__ v_out,
    float* __restrict__ g_log_out,
    float* __restrict__ beta_out,
    int K_h, int V_h, int K_d, int V_d, int conv_dim,
    FireWindow win)
{
    windowed<&gdn_prep_v_gates_impl<T, BLOCK>>(
        win, by_rows(qkv_post, conv_dim), by_rows(gates, 2 * V_h), v_out, g_log_out, beta_out, K_h,
        V_h, K_d, V_d, conv_dim);
}

}

extern "C" __global__ void pie_gdn_prep_qk_norm(
    const ::pie::bf16* __restrict__ qkv_post,
    unsigned char* __restrict__ scratch,
    int off_q,
    int off_k,
    int K_h,
    int K_d,
    int conv_dim,
    float q_scale,
    ::pie::FireWindow win)
{
    float* q_out = reinterpret_cast<float*>(scratch + static_cast<long long>(off_q));
    float* k_out = reinterpret_cast<float*>(scratch + static_cast<long long>(off_k));
    ::pie::windowed<&::pie::ssm::gdn_prep_qk_norm_impl<::pie::bf16, 128>>(
        win, ::pie::by_rows(qkv_post, conv_dim), q_out, k_out, K_h, K_d, conv_dim, q_scale);
}

extern "C" __global__ void pie_gdn_prep_v_gates(
    const ::pie::bf16* __restrict__ qkv_post,
    const float* __restrict__ gates,
    unsigned char* __restrict__ scratch,
    int off_v,
    int off_g,
    int off_b,
    int K_h,
    int V_h,
    int K_d,
    int V_d,
    int conv_dim,
    ::pie::FireWindow win)
{
    float* v_out = reinterpret_cast<float*>(scratch + static_cast<long long>(off_v));
    float* g_out = reinterpret_cast<float*>(scratch + static_cast<long long>(off_g));
    float* b_out = reinterpret_cast<float*>(scratch + static_cast<long long>(off_b));
    ::pie::windowed<&::pie::ssm::gdn_prep_v_gates_impl<::pie::bf16, 128>>(
        win, ::pie::by_rows(qkv_post, conv_dim), ::pie::by_rows(gates, 2 * V_h), v_out, g_out,
        b_out, K_h, V_h, K_d, V_d, conv_dim);
}
