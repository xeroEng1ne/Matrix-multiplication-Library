cmake_minimum_required(VERSION 3.16)
project(parallel_matrix_lib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ENABLE_SIMD "Enable AVX2/FMA SIMD optimizations" ON)
option(ENABLE_PARALLEL "Enable multithreading (pthread)" ON)

add_library(pml INTERFACE)
target_include_directories(pml INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if (ENABLE_SIMD)
    target_compile_options(pml INTERFACE -mavx2 -mfma)
endif()

if (ENABLE_PARALLEL)
    find_package(Threads REQUIRED)
    target_link_libraries(pml INTERFACE Threads::Threads)
endif()

# Benchmarks
add_executable(bench_matmul bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE pml)

add_executable(bench_lu bench_lu.cpp)
target_link_libraries(bench_lu PRIVATE pml)
