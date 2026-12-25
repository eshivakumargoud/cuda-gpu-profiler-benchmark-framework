#include "benchmark_engine.cuh"
#include <iostream>
#include <cstring>

__global__ void vector_saxpy_scalar(const float*, const float*, float*, int);
__global__ void vector_saxpy_float4(const float*, const float*, float*, int);

int main(int argc, char** argv) {
    std::string out_path = "benchmark_results.json";
    for (int i = 1; i < argc - 1; ++i) {
        if (std::strcmp(argv[i], "--output") == 0) out_path = argv[i + 1];
    }

    BenchmarkEngine engine(true, 64);
    auto specs = engine.get_device_specs();
    std::cout << "GPU: " << specs.name << " | SMs: " << specs.sm_count
              << " | Peak DRAM BW: " << specs.peak_memory_bw_gbps << " GB/s\n";

    const int N = 1 << 25; // 33.5M floats (~134 MB per array)
    size_t bytes = N * sizeof(float);
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);
    cudaMemset(d_a, 1, bytes);
    cudaMemset(d_b, 2, bytes);

    std::vector<KernelMetrics> results;

    dim3 block1(256);
    dim3 grid1((N + 255) / 256);
    results.push_back(engine.profile_kernel(
        "saxpy_scalar_fp32",
        vector_saxpy_scalar,
        grid1, block1, 0,
        3 * bytes, 2.0 * N,
        [&](cudaStream_t s) { vector_saxpy_scalar<<<grid1, block1, 0, s>>>(d_a, d_b, d_c, N); }
    ));

    dim3 block4(256);
    dim3 grid4(((N / 4) + 255) / 256);
    results.push_back(engine.profile_kernel(
        "saxpy_float4_vectorized",
        vector_saxpy_float4,
        grid4, block4, 0,
        3 * bytes, 2.0 * N,
        [&](cudaStream_t s) { vector_saxpy_float4<<<grid4, block4, 0, s>>>(d_a, d_b, d_c, N); }
    ));

    for (const auto& r : results) {
        std::cout << r.name << " -> " << r.mean_latency_ms << " ms | "
                  << r.achieved_bandwidth_gbps << " GB/s | Occ: "
                  << r.theoretical_occupancy_pct << "% | " << r.bottleneck_classification << "\n";
    }

    engine.export_json(out_path, results);
    std::cout << "Exported JSON report to: " << out_path << "\n";

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    return 0;
}
