#include "core/matrix.hpp"
#include "algo/matmul.hpp"
#include "algo/matmul_parallel.hpp"
#include "algo/matmul_simd.hpp"
#include "parallel/scheduler.hpp"
#include "utils/profiler.hpp"

#include <iostream>
#include <random>

int main() {
    using core::matrix;
    using core::sizeType;
    using core::parallel::scheduler;
    using namespace core::algo;
    using core::utils::time_it;

    const sizeType N = 512;  // adjust up to 1024+ when you’re confident

    std::cout << "Benchmarking matmul on " << N << "x" << N << " matrices\n";

    matrix<double> A(N, N);
    matrix<double> B(N, N);

    // Fill with random values
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (sizeType i = 0; i < N; ++i) {
        for (sizeType j = 0; j < N; ++j) {
            A(i, j) = dist(rng);
            B(i, j) = dist(rng);
        }
    }

    // warmup scheduler
    scheduler sched;

    // Naive (careful: O(N^3) unoptimized, can be slow for big N)
    double t_naive = time_it([&]{
        auto C = multiply_naive(A, B);
        (void)C;
    });
    std::cout << "naive:\t\t" << t_naive << " s\n";

    // Blocked
    double t_blocked = time_it([&]{
        auto C = multiply_blocked(A, B, 64);
        (void)C;
    });
    std::cout << "blocked:\t" << t_blocked << " s\n";

    // Blocked + SIMD
    double t_simd = time_it([&]{
        auto C = multiply_blocked_simd(A, B, 64);
        (void)C;
    });
    std::cout << "blocked+SIMD:\t" << t_simd << " s\n";

    // Blocked + SIMD + parallel
    double t_par_simd = time_it([&]{
        auto C = multiply_blocked_simd_parallel(A, B, sched, 64);
        (void)C;
    });
    std::cout << "SIMD+parallel:\t" << t_par_simd << " s\n";

    std::cout << "\nSpeedups vs naive:\n";
    std::cout << "blocked:        x" << (t_naive / t_blocked) << "\n";
    std::cout << "blocked+SIMD:   x" << (t_naive / t_simd) << "\n";
    std::cout << "SIMD+parallel:  x" << (t_naive / t_par_simd) << "\n";

    return 0;
}
