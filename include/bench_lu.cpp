#include "core/matrix.hpp"
#include "algo/lu.hpp"
#include "algo/lu_parallel.hpp"
#include "parallel/scheduler.hpp"
#include "utils/profiler.hpp"

#include <iostream>
#include <random>

int main() {
    using core::matrix;
    using core::sizeType;
    using namespace core::algo;
    using core::parallel::scheduler;
    using core::utils::time_it;

    const sizeType N = 512; // LU is O(N^3) too

    std::cout << "Benchmarking LU on " << N << "x" << N << " matrix\n";

    matrix<double> A(N, N);

    // Random-ish matrix
    std::mt19937_64 rng(123);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (sizeType i = 0; i < N; ++i) {
        for (sizeType j = 0; j < N; ++j) {
            A(i, j) = dist(rng);
        }
    }

    scheduler sched;

    double t_serial = time_it([&]{
        auto lu = lu_decompose(A);
        (void)lu;
    });

    double t_parallel = time_it([&]{
        auto lu = lu_decompose_parallel(A, sched, 64);
        (void)lu;
    });

    std::cout << "serial LU:\t"   << t_serial   << " s\n";
    std::cout << "parallel LU:\t" << t_parallel << " s\n";
    std::cout << "speedup:\t x"   << (t_serial / t_parallel) << "\n";

    return 0;
}
