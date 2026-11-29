#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace {

constexpr int kInner = 5120;
constexpr int kColumns = 124160;
constexpr int kWave = 64;

using WordPair = uint32_t __attribute__((ext_vector_type(2)));
using WordQuad = uint32_t __attribute__((ext_vector_type(4)));

enum class Cache { Default, Glc, GlcSlc };

__device__ __forceinline__ float expand_bf16(uint32_t packed, int half) {
  return __uint_as_float(half ? packed & 0xffff0000u : packed << 16);
}

__device__ __forceinline__ uint16_t narrow_bf16(float x) {
  const uint32_t bits = __float_as_uint(x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    return (bits >> 16) | 0x40;
  }
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

template <Cache policy, typename Word>
__device__ __forceinline__ Word load_words(const uint16_t* address) {
  Word packed;
  if constexpr (std::is_same_v<Word, WordPair>) {
    if constexpr (policy == Cache::Default) {
      asm volatile("global_load_dwordx2 %0, %1, off"
                   : "=v"(packed) : "v"(address) : "memory");
    } else if constexpr (policy == Cache::Glc) {
      asm volatile("global_load_dwordx2 %0, %1, off glc"
                   : "=v"(packed) : "v"(address) : "memory");
    } else {
      asm volatile("global_load_dwordx2 %0, %1, off glc slc"
                   : "=v"(packed) : "v"(address) : "memory");
    }
  } else {
    if constexpr (policy == Cache::Default) {
      asm volatile("global_load_dwordx4 %0, %1, off"
                   : "=v"(packed) : "v"(address) : "memory");
    } else if constexpr (policy == Cache::Glc) {
      asm volatile("global_load_dwordx4 %0, %1, off glc"
                   : "=v"(packed) : "v"(address) : "memory");
    } else {
      asm volatile("global_load_dwordx4 %0, %1, off glc slc"
                   : "=v"(packed) : "v"(address) : "memory");
    }
  }
  return packed;
}

template <int V, int Fetch, bool ScalarX>
struct Stage {
  using Pack = std::conditional_t<V == 4, WordPair, WordQuad>;
  static constexpr int kPackColumns = V == 4 ? 4 : 8;
  static constexpr int kPacks = V / kPackColumns;

  Pack weights[Fetch][kPacks];
  uint32_t x_words[ScalarX ? Fetch : 1];
};

template <int V, int Splits, int Fetch, Cache Policy, bool ScalarX>
__device__ __forceinline__ Stage<V, Fetch, ScalarX> fetch_group(
    const uint16_t* x, const uint16_t* w, int first_k, int wave,
    int col, bool valid) {
  Stage<V, Fetch, ScalarX> data;
  using Pack = typename decltype(data)::Pack;
  if constexpr (ScalarX) {
    const int first_lane_wave = __builtin_amdgcn_readfirstlane(wave);
    const auto* input = reinterpret_cast<const uint32_t*>(x)
                        + (first_k + first_lane_wave) / 2;
    #pragma unroll
    for (int item = 0; item < Fetch; ++item) {
      const uint32_t* ptr = input + item * Splits / 2;
      asm volatile("s_load_dword %0, %1, 0x0"
                   : "=s"(data.x_words[item]) : "s"(ptr) : "memory");
    }
  }
  #pragma unroll
  for (int item = 0; item < Fetch; ++item) {
    const uint16_t* row = w + (first_k + item * Splits + wave) * kColumns + col;
    #pragma unroll
    for (int pack = 0; pack < decltype(data)::kPacks; ++pack) {
      data.weights[item][pack] = valid ? load_words<Policy, Pack>(row + pack * decltype(data)::kPackColumns)
                                       : Pack{};
    }
  }
  return data;
}

template <int V, int Splits, int Fetch, bool ScalarX, bool MemoryOnly>
__device__ __forceinline__ void use_group(
    const Stage<V, Fetch, ScalarX>& data, const uint16_t* x, int first_k, int wave,
    float (&accum)[V], uint32_t (&observed)[V / 2]) {
  constexpr int cols = Stage<V, Fetch, ScalarX>::kPackColumns;
  #pragma unroll
  for (int item = 0; item < Fetch; ++item) {
    float activation = 0;
    if constexpr (!MemoryOnly) {
      if constexpr (ScalarX) {
        activation = expand_bf16(data.x_words[item], wave & 1);
      } else {
        activation = expand_bf16(x[first_k + item * Splits + wave], 0);
      }
    }
    #pragma unroll
    for (int column = 0; column < V; ++column) {
      const auto weight = data.weights[item][column / cols][(column % cols) / 2];
      if constexpr (MemoryOnly) {
        if (column % 2 == 0) {
          observed[column / 2] ^= weight;
        }
      } else {
        accum[column] = fmaf(activation, expand_bf16(weight, column % 2), accum[column]);
      }
    }
  }
}

__device__ __forceinline__ void wait_for_loads() {
  asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
}

template <int V, int Splits, int Fetch, Cache Policy, bool ScalarX,
          bool Pipelined, bool MemoryOnly>
__global__ __launch_bounds__(Splits * kWave) void vector_kn_mone(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ y) {
  static_assert(kInner % (Splits * Fetch) == 0);
  static_assert(kColumns % V == 0);
  static_assert(!ScalarX || Splits % 2 == 0);
  constexpr int group_k = Splits * Fetch;
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int col = (blockIdx.x * kWave + lane) * V;
  const bool valid = col < kColumns;

  float accum[V] = {};
  uint32_t observed[V / 2] = {};
  if constexpr (Pipelined) {
    auto current = fetch_group<V, Splits, Fetch, Policy, ScalarX && !MemoryOnly>(
        x, w, 0, wave, col, valid);
    wait_for_loads();
    for (int first = 0; first + group_k < kInner; first += group_k) {
      auto next = fetch_group<V, Splits, Fetch, Policy, ScalarX && !MemoryOnly>(
          x, w, first + group_k, wave, col, valid);
      use_group<V, Splits, Fetch, ScalarX && !MemoryOnly, MemoryOnly>(
          current, x, first, wave, accum, observed);
      wait_for_loads();
      current = next;
    }
    use_group<V, Splits, Fetch, ScalarX && !MemoryOnly, MemoryOnly>(
        current, x, kInner - group_k, wave, accum, observed);
  } else {
    for (int first = 0; first < kInner; first += group_k) {
      const auto current = fetch_group<V, Splits, Fetch, Policy, ScalarX && !MemoryOnly>(
          x, w, first, wave, col, valid);
      wait_for_loads();
      use_group<V, Splits, Fetch, ScalarX && !MemoryOnly, MemoryOnly>(
          current, x, first, wave, accum, observed);
    }
  }

  if constexpr (MemoryOnly) {
    // Make each load observable without adding HBM traffic.
    __shared__ uint32_t partial[Splits][kWave * V / 2];
    #pragma unroll
    for (int item = 0; item < V / 2; ++item) {
      partial[wave][lane * V / 2 + item] = observed[item];
    }
    __syncthreads();
    if (wave == 0 && valid) {
      #pragma unroll
      for (int item = 0; item < V / 2; ++item) {
        uint32_t combined = partial[0][lane * V / 2 + item];
        #pragma unroll
        for (int part = 1; part < Splits; ++part) {
          combined ^= partial[part][lane * V / 2 + item];
        }
        reinterpret_cast<uint32_t*>(y + col)[item] = combined;
      }
    }
  } else if constexpr (Splits == 1) {
    if (valid) {
      #pragma unroll
      for (int column = 0; column < V; ++column) {
        y[col + column] = narrow_bf16(accum[column]);
      }
    }
  } else {
    __shared__ float partial[Splits][kWave * V];
    #pragma unroll
    for (int column = 0; column < V; ++column) {
      partial[wave][lane * V + column] = accum[column];
    }
    __syncthreads();
    if (wave == 0 && valid) {
      #pragma unroll
      for (int column = 0; column < V; ++column) {
        float total = partial[0][lane * V + column];
        #pragma unroll
        for (int part = 1; part < Splits; ++part) {
          total += partial[part][lane * V + column];
        }
        y[col + column] = narrow_bf16(total);
      }
    }
  }
}

template <int V, int Splits, int Fetch, Cache Policy, bool ScalarX, bool Pipelined>
int launch(const uint16_t* x, const uint16_t* w, uint16_t* y, hipStream_t stream,
           bool memory_only) {
  constexpr int blocks = (kColumns + V * kWave - 1) / (V * kWave);
  if (memory_only) {
    hipLaunchKernelGGL((vector_kn_mone<V, Splits, Fetch, Policy, ScalarX, Pipelined, true>),
                       dim3(blocks), dim3(kWave * Splits), 0, stream, x, w, y);
  } else {
    hipLaunchKernelGGL((vector_kn_mone<V, Splits, Fetch, Policy, ScalarX, Pipelined, false>),
                       dim3(blocks), dim3(kWave * Splits), 0, stream, x, w, y);
  }
  return hipGetLastError();
}

}  // namespace

extern "C" int run(const uint16_t* x, const uint16_t* w, uint16_t* y, float*,
                   int m, int config, hipStream_t stream) {
  if (m != 1) {
    return hipErrorInvalidValue;
  }
  const bool memory_only = config >= 128;
  if (memory_only) {
    config -= 128;
  }
  #define CONFIG(id, v, splits, fetch, policy, scalar, pipeline) \
    case id: return launch<v, splits, fetch, Cache::policy, scalar, pipeline>( \
        x, w, y, stream, memory_only)
  switch (config) {
    CONFIG(0, 8, 2, 4, GlcSlc, false, false);
    CONFIG(1, 8, 2, 4, Default, false, false);
    CONFIG(2, 8, 2, 4, Glc, false, false);
    CONFIG(3, 8, 2, 8, GlcSlc, false, false);
    CONFIG(4, 8, 2, 8, Default, false, false);
    CONFIG(5, 8, 2, 16, GlcSlc, false, false);
    CONFIG(6, 8, 4, 4, Default, false, false);
    CONFIG(7, 8, 4, 4, GlcSlc, false, false);
    CONFIG(8, 16, 4, 4, Default, false, false);
    CONFIG(9, 16, 4, 4, GlcSlc, false, false);
    CONFIG(10, 8, 2, 4, Default, true, false);
    CONFIG(11, 8, 2, 8, GlcSlc, true, false);
    CONFIG(12, 8, 2, 4, Default, false, true);
    CONFIG(13, 8, 2, 4, GlcSlc, false, true);
    CONFIG(14, 8, 2, 4, Default, true, true);
    CONFIG(15, 8, 4, 4, Default, false, true);
    CONFIG(16, 16, 4, 4, Default, false, true);
    CONFIG(17, 4, 1, 8, Default, false, false);
    CONFIG(18, 4, 2, 8, Default, false, false);
    CONFIG(19, 4, 4, 8, Default, false, false);
    CONFIG(20, 8, 1, 8, Default, false, false);
    default: return hipErrorInvalidValue;
  }
  #undef CONFIG
}
