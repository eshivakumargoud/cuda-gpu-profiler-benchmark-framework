#include <cuda_runtime.h>

__global__ void vector_saxpy_scalar(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = 2.5f * a[idx] + b[idx];
    }
}

__global__ void vector_saxpy_float4(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < n) {
        float4 va = *reinterpret_cast<const float4*>(a + idx);
        float4 vb = *reinterpret_cast<const float4*>(b + idx);
        float4 vc;
        vc.x = 2.5f * va.x + vb.x;
        vc.y = 2.5f * va.y + vb.y;
        vc.z = 2.5f * va.z + vb.z;
        vc.w = 2.5f * va.w + vb.w;
        *reinterpret_cast<float4*>(c + idx) = vc;
    }
}
