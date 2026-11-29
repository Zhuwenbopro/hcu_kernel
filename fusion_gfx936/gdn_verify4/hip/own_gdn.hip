// GDN VERIFY4, gfx936, BF16 Q/K/V with FP32 recurrent state.
// Each lane group owns one value row. It holds its 128 state elements
// across four tokens, and stores the state separately after each token.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>

using bf16 = hip_bfloat16;
using i32 = int32_t;

struct Arguments {
    const bf16 *q, *k, *v, *a, *b;
    const float *a_log;
    const void *dt_bias;
    const float *live;
    float *windows;
    const i32 *slots, *scratch_slots, *cu;
    const float *inv_q, *inv_k, *beta;
    bf16 *out;
    int q_stride, k_stride, v_stride, a_stride, b_stride, bias_is_fp32;
    int total_tokens, live_capacity, scratch_capacity;
    float scale;
};

__device__ __forceinline__ float fast_exp(float x) {
    return __builtin_elementwise_exp2(x * 1.4426950408889634f);
}
__device__ __forceinline__ float fast_log(float x) {
    // Match the compensated log2-to-ln conversion emitted by Triton on gfx936.
    // Its caller passes 1 + exp(x), always at least 1 for a finite input.
    const float lg=__builtin_amdgcn_logf(x);
    const float hi=__int_as_float(0x3f317217), lo=__int_as_float(0x3377d1cf);
    const float prod=lg*hi;
    const float err=fmaf(lg,hi,-prod);
    const float correction=fmaf(lg,lo,err);
    return fmaf(lg,hi,correction);
}
template<int Lanes>
__device__ __forceinline__ float sum_group(float x) {
    #pragma unroll
    for (int d = Lanes / 2; d > 0; d /= 2) x += __shfl_xor(x, d, Lanes);
    return x;
}
// The reference first reduces adjacent channels, then channel XOR distances
// 16, 8, 4, 2, 32 and 64. Each group lane owns four adjacent channels.
__device__ __forceinline__ float reference_norm2(const float (&x)[4]) {
    float lo=x[0]*x[0]+x[1]*x[1];
    float hi=x[2]*x[2]+x[3]*x[3];
    #pragma unroll
    for (int d=4;d>=1;d/=2) {
        lo+=__shfl_xor(lo,d,32);
        hi+=__shfl_xor(hi,d,32);
    }
    float sum=lo+hi;
    sum+=__shfl_xor(sum,8,32);
    sum+=__shfl_xor(sum,16,32);
    return sum;
}
using vec4= float __attribute__((ext_vector_type(4)));
template<int Rows>
__global__ __launch_bounds__(256) void own_gdn_verify4(Arguments p) {
    constexpr int dim=128, heads=8, vh_count=24, steps=4, lane_count=32, threads=256;
    const int lane=threadIdx.x%lane_count, group=threadIdx.x/lane_count;
    const int row0=(blockIdx.x*(threads/lane_count)+group)*Rows;
    const int vh=blockIdx.y, req=blockIdx.z, h=vh/(vh_count/heads);
    const int first=p.cu[req], count=p.cu[req+1]-first;
    if (first<0 || count<=0 || count>steps || first>p.total_tokens-count) return;
    const int slot=p.slots[req], scratch=p.scratch_slots[req];
    if (slot>=p.live_capacity || scratch>=p.scratch_capacity) return;
    const int entry=vh*dim*dim + row0*dim + 4*lane;
    vec4 state[Rows];
    #pragma unroll
    for (int r=0;r<Rows;++r) {
        state[r]=slot<0 ? vec4(0.0f) : *reinterpret_cast<const vec4*>(
            p.live+static_cast<int64_t>(slot)*vh_count*dim*dim+entry+r*dim);
    }
    const float amplitude=fast_exp(p.a_log[vh]);
    const float bias=p.bias_is_fp32 ? static_cast<const float*>(p.dt_bias)[vh]
                                    : static_cast<float>(static_cast<const bf16*>(p.dt_bias)[vh]);
    #pragma unroll 1
    for (int step=0;step<count;++step) {
        const int token=first+step;
        const float x=static_cast<float>(p.a[token*p.a_stride+vh])+bias;
        const float decay=fast_exp(-amplitude*(x<=20.0f ? fast_log(1.0f+fast_exp(x)) : x));
        const float beta=p.beta ? p.beta[token*vh_count+vh]
                                : 1.0f/(1.0f+fast_exp(-static_cast<float>(p.b[token*p.b_stride+vh])));
        float raw_q[4], raw_k[4];
        #pragma unroll
        for (int i=0;i<4;++i) {
            raw_q[i]=static_cast<float>(p.q[token*p.q_stride+h*dim+4*lane+i]);
            raw_k[i]=static_cast<float>(p.k[token*p.k_stride+h*dim+4*lane+i]);
        }
        const float iq=p.inv_q ? p.inv_q[token*heads+h] : __builtin_amdgcn_rsqf(reference_norm2(raw_q)+1e-6f);
        const float ik=p.inv_k ? p.inv_k[token*heads+h] : __builtin_amdgcn_rsqf(reference_norm2(raw_k)+1e-6f);
        vec4 key,query;
        #pragma unroll
        for (int i=0;i<4;++i) {
            key[i]=raw_k[i]*ik;
            query[i]=(raw_q[i]*iq)*p.scale;
        }
        #pragma unroll
        for (int r=0;r<Rows;++r) {
            const int vi=(token*vh_count+vh)*dim+row0+r;
            state[r]*=decay;
            const vec4 hk=state[r]*key;
            const float pred=sum_group<32>(((hk[0]+hk[1])+hk[2])+hk[3]);
            const float delta=(static_cast<float>(p.v[token*p.v_stride+vh*dim+row0+r])-pred)*beta;
            #pragma unroll
            for (int i=0;i<4;++i) state[r][i]=fmaf(key[i],delta,state[r][i]);
            if (scratch>=0) {
                const int64_t base=(static_cast<int64_t>(scratch)*steps+step)*vh_count*dim*dim;
                *reinterpret_cast<vec4*>(p.windows+base+entry+r*dim)=state[r];
            }
            const vec4 hq=state[r]*query;
            const float out=sum_group<32>(((hq[0]+hq[1])+hq[2])+hq[3]);
            if (lane==0) p.out[vi]=bf16(out);
        }
    }
    return;
}
template<int Rows>
static void dispatch(const Arguments& p,int n,hipStream_t stream) {
    const dim3 grid(128/(8*Rows),24,n);
    hipLaunchKernelGGL(own_gdn_verify4<Rows>,grid,dim3(256),0,stream,p);
}
extern "C" int launch_verify4(const Arguments *p,int n,void *s,int rows) {
    hipStream_t stream=reinterpret_cast<hipStream_t>(s);
    switch (rows) {
        case 1: dispatch<1>(*p,n,stream); break;
        case 2: dispatch<2>(*p,n,stream); break;
        case 4: dispatch<4>(*p,n,stream); break;
        case 8: dispatch<8>(*p,n,stream); break;
        case 16: dispatch<16>(*p,n,stream); break;
        default: return static_cast<int>(hipErrorInvalidValue);
    }
    return static_cast<int>(hipGetLastError());
}
