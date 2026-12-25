#include "benchmark_engine.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>

BenchmarkEngine::BenchmarkEngine(bool flush_l2, size_t l2_flush_mb)
    : flush_l2_(flush_l2), l2_flush_bytes_(l2_flush_mb * 1024ULL * 1024ULL) {
    query_device();
    cudaStreamCreate(&stream_);
    if (flush_l2_ && l2_flush_bytes_ > 0) {
        cudaMalloc(&l2_flush_buffer_, l2_flush_bytes_);
    }
}

BenchmarkEngine::~BenchmarkEngine() {
    if (l2_flush_buffer_) cudaFree(l2_flush_buffer_);
    cudaStreamDestroy(stream_);
}

void BenchmarkEngine::query_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);

    specs_.name = prop.name;
    specs_.compute_major = prop.major;
    specs_.compute_minor = prop.minor;
    specs_.sm_count = prop.multiProcessorCount;
    specs_.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    specs_.max_threads_per_block = prop.maxThreadsPerBlock;
    specs_.regs_per_sm = prop.regsPerMultiprocessor;
    specs_.shared_mem_per_sm = prop.sharedMemPerMultiprocessor;

    // Peak theoretical DRAM bandwidth: 2 (DDR) * memoryClockRate (kHz) * busWidth (bits) / 8
    double mem_clock_hz = static_cast<double>(prop.memoryClockRate) * 1e3;
    double bus_bytes = static_cast<double>(prop.memoryBusWidth) / 8.0;
    specs_.peak_memory_bw_gbps = (2.0 * mem_clock_hz * bus_bytes) / 1e9;
}

void BenchmarkEngine::scrub_l2_cache() {
    if (flush_l2_ && l2_flush_buffer_) {
        cudaMemsetAsync(l2_flush_buffer_, 0, l2_flush_bytes_, stream_);
    }
}

template <typename KernelFunc>
KernelMetrics BenchmarkEngine::profile_kernel(
    const std::string& name,
    KernelFunc kernel_ptr,
    dim3 grid,
    dim3 block,
    size_t dynamic_smem,
    size_t bytes_transferred,
    double total_flops,
    std::function<void(cudaStream_t)> launch_fn,
    int warmup_iters,
    int measure_iters) {

    cudaFuncAttributes attr;
    cudaFuncGetAttributes(&attr, kernel_ptr);

    int block_threads = block.x * block.y * block.z;
    int max_active_blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_blocks, kernel_ptr, block_threads, dynamic_smem);

    double occupancy_pct = 100.0 * static_cast<double>(max_active_blocks * block_threads) /
                           static_cast<double>(specs_.max_threads_per_sm);

    for (int i = 0; i < warmup_iters; ++i) {
        launch_fn(stream_);
    }
    cudaStreamSynchronize(stream_);

    std::vector<float> latencies_ms(measure_iters);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < measure_iters; ++i) {
        scrub_l2_cache();
        cudaEventRecord(start, stream_);
        launch_fn(stream_);
        cudaEventRecord(stop, stream_);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&latencies_ms[i], start, stop);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::sort(latencies_ms.begin(), latencies_ms.end());
    double sum = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
    double mean = sum / measure_iters;
    double sq_sum = 0.0;
    for (float v : latencies_ms) sq_sum += (v - mean) * (v - mean);
    double std_dev = std::sqrt(sq_sum / measure_iters);

    double min_lat = latencies_ms.front();
    double p95_lat = latencies_ms[static_cast<size_t>(0.95 * (measure_iters - 1))];

    double seconds = mean / 1e3;
    double bw_gbps = (static_cast<double>(bytes_transferred) / 1e9) / seconds;
    double gflops = (total_flops / 1e9) / seconds;
    double ai = (bytes_transferred > 0) ? (total_flops / static_cast<double>(bytes_transferred)) : 0.0;

    std::string bottleneck = "Balanced";
    if (ai < 4.0 && bw_gbps > 0.65 * specs_.peak_memory_bw_gbps) {
        bottleneck = "Memory-Bandwidth Bound";
    } else if (ai >= 10.0) {
        bottleneck = "Compute Bound";
    } else if (occupancy_pct < 35.0) {
        bottleneck = "Latency / Occupancy Bound";
    }

    KernelMetrics m;
    m.name = name;
    m.grid_dim = grid.x * grid.y * grid.z;
    m.block_dim = block_threads;
    m.dynamic_smem_bytes = dynamic_smem;
    m.num_regs_per_thread = attr.numRegs;
    m.theoretical_occupancy_pct = occupancy_pct;
    m.mean_latency_ms = mean;
    m.std_latency_ms = std_dev;
    m.min_latency_ms = min_lat;
    m.p95_latency_ms = p95_lat;
    m.achieved_bandwidth_gbps = bw_gbps;
    m.achieved_gflops = gflops;
    m.arithmetic_intensity = ai;
    m.bottleneck_classification = bottleneck;
    return m;
}

void BenchmarkEngine::export_json(const std::string& filepath, const std::vector<KernelMetrics>& results) const {
    std::ofstream out(filepath);
    out << "{\n";
    out << "  \"device\": {\n";
    out << "    \"name\": \"" << specs_.name << "\",\n";
    out << "    \"sm_count\": " << specs_.sm_count << ",\n";
    out << "    \"peak_memory_bw_gbps\": " << std::fixed << std::setprecision(2) << specs_.peak_memory_bw_gbps << "\n";
    out << "  },\n";
    out << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << "    {\n";
        out << "      \"name\": \"" << r.name << "\",\n";
        out << "      \"grid_dim\": " << r.grid_dim << ",\n";
        out << "      \"block_dim\": " << r.block_dim << ",\n";
        out << "      \"registers_per_thread\": " << r.num_regs_per_thread << ",\n";
        out << "      \"theoretical_occupancy_pct\": " << std::setprecision(2) << r.theoretical_occupancy_pct << ",\n";
        out << "      \"mean_latency_ms\": " << std::setprecision(5) << r.mean_latency_ms << ",\n";
        out << "      \"std_latency_ms\": " << std::setprecision(5) << r.std_latency_ms << ",\n";
        out << "      \"p95_latency_ms\": " << std::setprecision(5) << r.p95_latency_ms << ",\n";
        out << "      \"achieved_bandwidth_gbps\": " << std::setprecision(2) << r.achieved_bandwidth_gbps << ",\n";
        out << "      \"achieved_gflops\": " << std::setprecision(2) << r.achieved_gflops << ",\n";
        out << "      \"arithmetic_intensity\": " << std::setprecision(3) << r.arithmetic_intensity << ",\n";
        out << "      \"bottleneck\": \"" << r.bottleneck_classification << "\"\n";
        out << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

// Explicit template instantiations for sample kernels
using VoidKernelPtr = void(*)(const float*, const float*, float*, int);
template KernelMetrics BenchmarkEngine::profile_kernel<VoidKernelPtr>(
    const std::string&, VoidKernelPtr, dim3, dim3, size_t, size_t, double,
    std::function<void(cudaStream_t)>, int, int);
