#pragma once
#include <cuda_runtime.h>
#include <string>
#include <vector>
#include <functional>

struct DeviceSpecs {
    std::string name;
    int compute_major;
    int compute_minor;
    int sm_count;
    int max_threads_per_sm;
    int max_threads_per_block;
    int regs_per_sm;
    size_t shared_mem_per_sm;
    double peak_memory_bw_gbps;
};

struct KernelMetrics {
    std::string name;
    int grid_dim;
    int block_dim;
    size_t dynamic_smem_bytes;
    int num_regs_per_thread;
    double theoretical_occupancy_pct;
    double mean_latency_ms;
    double std_latency_ms;
    double min_latency_ms;
    double p95_latency_ms;
    double achieved_bandwidth_gbps;
    double achieved_gflops;
    double arithmetic_intensity;
    std::string bottleneck_classification;
};

class BenchmarkEngine {
public:
    explicit BenchmarkEngine(bool flush_l2 = true, size_t l2_flush_mb = 64);
    ~BenchmarkEngine();

    DeviceSpecs get_device_specs() const { return specs_; }

    template <typename KernelFunc>
    KernelMetrics profile_kernel(
        const std::string& name,
        KernelFunc kernel_ptr,
        dim3 grid,
        dim3 block,
        size_t dynamic_smem,
        size_t bytes_transferred,
        double total_flops,
        std::function<void(cudaStream_t)> launch_fn,
        int warmup_iters = 15,
        int measure_iters = 60);

    void export_json(const std::string& filepath, const std::vector<KernelMetrics>& results) const;

private:
    DeviceSpecs specs_;
    bool flush_l2_;
    void* l2_flush_buffer_ = nullptr;
    size_t l2_flush_bytes_ = 0;
    cudaStream_t stream_;

    void query_device();
    void scrub_l2_cache();
};
