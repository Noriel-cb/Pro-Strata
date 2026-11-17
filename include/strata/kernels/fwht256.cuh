// include/strata/kernels/fwht256.cuh - the orthonormal 256-point Walsh-Hadamard transform of one row of floats, one
// warp, 8 values a lane in registers (scale 1/16, so it is its own inverse). Moved here from src/kernels/cuda/kv_q4.cu
// (PR #21's fwht256_kernel, its body unchanged) so that strata's q4_0 cache (fwht256_cuda) and strata-poly's
// (hadamard256(), src/poly/kernels.cu) rotate by the same code. Device code only: each launches it from its own kernel.
#pragma once

#include <cstdint>

namespace strata::kernels {

// One row from row_src to row_dst (the same row is fine: a lane reads its eight values before it writes them).
// `lane` is the thread's place in its warp of 32.
__device__ __forceinline__ void fwht256_warp_row(const float* row_src, float* row_dst, int lane, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    float reg[el_w];

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * warp_size + lane] * scale;

    // the low 5 index bits live across lanes
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
    // the high 3 bits across each lane's registers
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

}  // namespace strata::kernels
