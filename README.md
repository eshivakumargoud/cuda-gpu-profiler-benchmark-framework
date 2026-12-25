# CUDA GPU Performance Profiler & Benchmarking Framework

End-to-end C++17 / CUDA microbenchmarking harness, hardware occupancy calculator, NVIDIA Nsight Compute (`ncu`) & Nsight Systems (`nsys`) orchestrator, and automated performance regression analyzer.

## Components
1. **C++17 Core Benchmarking Engine (`cpp/`)**
   - High-precision `cudaEvent_t` timing harness with L2 cache flushing (`cudaMemsetAsync` on a dedicated 64 MB L2 scrub buffer) between iterations to prevent artificial cache hits.
   - Hardware device introspection via `cudaGetDeviceProperties` and theoretical occupancy calculation via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
   - Automatic computation of Achieved DRAM Bandwidth (`GB/s`), Arithmetic Throughput (`GFLOP/s`), and Arithmetic Intensity (`FLOP/Byte`) for Roofline analysis.
   - Structured JSON & CSV export for downstream CI/CD regression pipelines.
2. **Nsight Compute & Nsight Systems Orchestrator (`python/profiler/nsight_runner.py`)**
   - Automated subprocess runner invoking `ncu` (collecting `sm__warps_active.avg.pct_of_peak_sustained_active`, `dram__bytes.sum`, `smsp__sass_thread_inst_executed_op_ffma_pred_on.sum`, register pressure, and shared memory bank conflicts) and `nsys` timeline traces.
3. **Regression Detection & Automated Report Generator (`python/profiler/regression.py`, `python/profiler/report_gen.py`)**
   - Compares current benchmark runs against a saved baseline JSON using Welch's t-test and configurable latency/bandwidth threshold gates.
   - Generates self-contained Markdown and HTML benchmark comparison reports with bottleneck classifications (Memory-Bound vs. Compute-Bound vs. Latency-Bound).

## Quickstart
```bash
mkdir -p build && cd build
cmake .. && make -j
./cuda_bench_cli --output ../baseline.json

cd ..
python python/cli.py compare --baseline baseline.json --candidate baseline.json --report report.html
```
