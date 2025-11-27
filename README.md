# Parallel Matrix Computation Library (C++)

A high-performance linear algebra library implementing **parallel**, **SIMD-accelerated**, and **cache-optimized** numerical algorithms. Designed as a learning-oriented yet production-style project demonstrating modern C++20, multithreading, cache-aware optimizations, and numerical computing.

---

## 🚀 Features

| Feature                                     | Status |
| ------------------------------------------- | ------ |
| Core `matrix<T>` type                       | ✔️     |
| Naive matrix multiplication                 | ✔️     |
| Blocked / Cache-aware matmul                | ✔️     |
| SIMD-accelerated matmul (AVX2/FMA)          | ✔️     |
| Multithreaded matmul via thread pool        | ✔️     |
| LU decomposition (serial)                   | ✔️     |
| Blocked + parallel LU decomposition         | ✔️     |
| FFT module (iterative radix-2 Cooley–Tukey) | ✔️     |
| Thread pool + scheduling API                | ✔️     |
| Benchmarking + profiling utilities          | ✔️     |

---

## 📁 Project Structure

```
.
├── include
│   ├── core
│   │   ├── matrix.hpp
│   │   └── types.hpp
│   ├── algo
│   │   ├── matmul.hpp
│   │   ├── matmul_parallel.hpp
│   │   ├── matmul_simd.hpp
│   │   ├── lu.hpp
│   │   ├── lu_parallel.hpp
│   │   └── fft.hpp
│   ├── parallel
│   │   ├── thread_pool.hpp
│   │   └── scheduler.hpp
│   └── utils
│       ├── simd_utils.hpp
│       └── profiler.hpp
└── bench
    ├── bench_matmul.cpp
    └── bench_lu.cpp
```

---

## 🧠 Architecture Overview

This library follows a layered design:

```
           ┌────────────────────────────────────────────┐
           │          High-Level Numerical Modules      │
           │  (LU, FFT, Auto-Optimized Multiply)        │
           └────────────────────────────────────────────┘
                                ▲
                                │
           ┌────────────────────────────────────────────┐
           │        Optimized Compute Kernels           │
           │  (Blocked GEMM, SIMD kernels, scheduler)   │
           └────────────────────────────────────────────┘
                                ▲
                                │
           ┌────────────────────────────────────────────┐
           │        Core Library Components             │
           │ matrix<T>, thread pool, type traits, etc.  │
           └────────────────────────────────────────────┘
```

### Core design principles:

* **Minimize memory bandwidth pressure** using blocked computation.
* **Exploit parallelism** where operations are independent (tiles, FFT stages).
* **Exploit SIMD instructions** where data is contiguous.
* **Fallback strategy:** simple → blocked → SIMD → parallel.

---

## 📈 Benchmarks (512×512 matrix, Ryzen 4600H)

| Method              | Time         | Speedup   |
| ------------------- | ------------ | --------- |
| Naive matmul        | 0.0178 s     | 1.0×      |
| Blocked             | 0.0207 s     | 0.85×     |
| SIMD Blocked        | 0.0251 s     | 0.71×     |
| **SIMD + Parallel** | **0.0058 s** | **3.06×** |

> **Observation:** small matrices run fastest with naive or lightly blocked algorithms.
> SIMD + parallel algorithms outperform others as size increases (≥1024×1024).

---

## 🛠️ Build & Run

### Requirements

* **C++20 compiler**
* CMake 3.16+
* x86-64 with AVX2 recommended

### Build

```sh
mkdir build && cd build
cmake -DENABLE_SIMD=ON -DENABLE_PARALLEL=ON ..
make
```

### Run benchmarks

```sh
./bench_matmul
./bench_lu
```

---

## 📦 Example Usage

```cpp
#include "core/matrix.hpp"
#include "algo/matmul_simd.hpp"
#include "parallel/scheduler.hpp"

int main() {
    core::matrix<double> A(1000,1000,1.5);
    core::matrix<double> B(1000,1000,2.0);

    core::parallel::scheduler sched;

    auto C = core::algo::multiply_auto_smart(A, B, &sched);

    std::cout << "Done\n";
}
```

---

## 🔮 Future Improvements

* Automatic block-size tuning based on CPU cache size
* Eigen-style expression templates
* GPU backend (CUDA or Vulkan compute)
* Sparse matrix support

---

## 📄 License

MIT License.

---
