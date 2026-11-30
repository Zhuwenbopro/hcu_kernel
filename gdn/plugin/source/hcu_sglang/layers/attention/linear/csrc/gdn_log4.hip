// GDN VERIFY4, gfx936, BF16 Q/K/V with FP32 recurrent state.
// Each lane group owns one value row. It holds its 128 state elements
// across four tokens, emitting exact FP32 rank-one update operands.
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
    float *keys, *deltas, *decays;
    const void *slots;
    const float *inv_q, *inv_k, *beta;
    bf16 *out;
    int q_stride, k_stride, v_stride, a_stride, b_stride, bias_is_fp32;
    int live_capacity, slots_i64;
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
__device__ __forceinline__ int read_index(const void *p, int row, int is_i64) {
    return is_i64 ? static_cast<int>(static_cast<const int64_t*>(p)[row]) : static_cast<const int32_t*>(p)[row];
}
using vec4= float __attribute__((ext_vector_type(4)));
template<int Rows = 2>
__global__ __launch_bounds__(256) void logged_gdn_verify4(Arguments p) {
    constexpr int dim=128, heads=8, vh_count=24, steps=4, lane_count=32, threads=256;
    const int lane=threadIdx.x%lane_count, group=threadIdx.x/lane_count;
    const int row0=(blockIdx.x*(threads/lane_count)+group)*Rows;
    const int vh=blockIdx.y, req=blockIdx.z, h=vh/(vh_count/heads);
    const int first=req*steps, count=steps, scratch=req;
    const int slot=read_index(p.slots,req,p.slots_i64);
    if (slot<0 || slot>=p.live_capacity) return;
    const int entry=vh*dim*dim + row0*dim + 4*lane;
    vec4 state[Rows];
    #pragma unroll
    for (int r=0;r<Rows;++r) {
        state[r]=*reinterpret_cast<const vec4*>(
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

        const int64_t log_token=static_cast<int64_t>(scratch)*steps+step;
        if (row0==0) {
            if (vh%3==0) {
                const int64_t address=(log_token*heads+h)*dim+4*lane;
                *reinterpret_cast<vec4*>(p.keys+address)=key;
            }
            if (lane==0) p.decays[log_token*vh_count+vh]=decay;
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
            if (lane==0)
                p.deltas[(log_token*vh_count+vh)*dim+row0+r]=delta;
            const vec4 hq=state[r]*query;
            const float out=sum_group<32>(((hq[0]+hq[1])+hq[2])+hq[3]);
            if (lane==0) p.out[vi]=bf16(out);
        }
    }
    return;
}

extern "C" int launch_log4(const Arguments *p,int n,void *s) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(s);
    hipLaunchKernelGGL(logged_gdn_verify4<2>,dim3(8,24,n),dim3(256),0,stream,*p);
    return static_cast<int>(hipGetLastError());
}

struct Commit {
    float *states;
    const float *keys, *deltas, *decays;
    const void *slots, *last, *track_ids, *track_steps;
    int batch, capacity, scratch_capacity;
    int slots_i64, last_i64, track_ids_i64, track_steps_i64;
};

__global__ void commit_log4_rows(Commit p) {
    constexpr int D=128, VHEADS=24, KHEADS=8;
    constexpr int64_t ssize=VHEADS*D*D;
    const int layer=blockIdx.z/p.batch, req=blockIdx.z%p.batch;
    const int vh=blockIdx.y, elem=blockIdx.x*256+threadIdx.x;
    const int row=elem/32, k0=(elem%32)*4;
    const int live=read_index(p.slots,req,p.slots_i64), last=read_index(p.last,req,p.last_i64);
    if (live<0 || live>=p.capacity || last<0 || last>=4) return;
    const int id=p.track_ids ? read_index(p.track_ids,req,p.track_ids_i64) : -1;
    const int tracked=(id>=0 && id<p.capacity) ? read_index(p.track_steps,req,p.track_steps_i64) : -1;
    const int offset=(vh*D+row)*D+k0;
    const int64_t layerbase=static_cast<int64_t>(layer)*p.capacity;
    auto dst=reinterpret_cast<vec4*>(p.states+(layerbase+live)*ssize+offset);
    vec4 state=*dst;
    for(int t=0;t<=last;++t) {
        const int64_t token=(static_cast<int64_t>(layer)*p.scratch_capacity+req)*4+t;
        const vec4 key=*reinterpret_cast<const vec4*>(p.keys+(token*KHEADS+vh/3)*D+k0);
        const float delta=p.deltas[(token*VHEADS+vh)*D+row];
        state*=p.decays[token*VHEADS+vh];
        #pragma unroll
        for(int i=0;i<4;++i) state[i]=fmaf(key[i],delta,state[i]);
        if(t==tracked)
            *reinterpret_cast<vec4*>(p.states+(layerbase+id)*ssize+offset)=state;
    }
    *dst=state;
}

extern "C" int commit_log4_layers(const Commit *p,int layers,void *s) {
    hipStream_t stream=reinterpret_cast<hipStream_t>(s);
    hipLaunchKernelGGL(commit_log4_rows,dim3(16,24,layers*p->batch),dim3(256),0,stream,*p);
    return static_cast<int>(hipGetLastError());
}
