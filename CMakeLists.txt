cmake_minimum_required(VERSION 3.18)
project(cuda_gpu_profiler LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")

find_package(CUDAToolkit REQUIRED)

add_executable(cuda_bench_cli
    cpp/src/main.cu
    cpp/src/benchmark_engine.cu
    cpp/src/sample_kernels.cu
)

target_include_directories(cuda_bench_cli PRIVATE cpp/include)
target_compile_options(cuda_bench_cli PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
)
