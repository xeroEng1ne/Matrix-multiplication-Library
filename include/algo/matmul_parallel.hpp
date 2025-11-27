#ifndef ALGO_MATMUL_PARALLEL_HPP
#define ALGO_MATMUL_PARALLEL_HPP

#include "../core/matrix.hpp"
#include "../parallel/scheduler.hpp"
#include "matmul.hpp"

#include <algorithm>

namespace core::algo {

// ----------------------------------------------------------
// Parallel blocked matrix multiplication
// ----------------------------------------------------------
template<NumericType T>
matrix<T> multiply_blocked_parallel(
    const matrix<T>& A,
    const matrix<T>& B,
    core::parallel::scheduler& sched,
    core::sizeType blockSize = 64
) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Inner dimensions must match for multiply_blocked_parallel.");
    }

    core::sizeType m = A.rows();
    core::sizeType n = A.cols();
    core::sizeType p = B.cols();

    matrix<T> C(m, p, T{});

    // Total row-blocks to parallelize
    core::sizeType numRowBlocks = (m + blockSize - 1) / blockSize;

    // Parallel loop over block rows
    sched.parallel_for(0, numRowBlocks, [&](core::sizeType blockIdx) {
        
        core::sizeType ii = blockIdx * blockSize;
        core::sizeType iMax = std::min(ii + blockSize, m);

        for (core::sizeType kk = 0; kk < n; kk += blockSize) {
            core::sizeType kMax = std::min(kk + blockSize, n);

            for (core::sizeType jj = 0; jj < p; jj += blockSize) {
                core::sizeType jMax = std::min(jj + blockSize, p);

                // Multiply block: identical to serial blocked logic
                for (core::sizeType i = ii; i < iMax; ++i) {
                    for (core::sizeType k = kk; k < kMax; ++k) {
                        T aik = A(i, k);
                        for (core::sizeType j = jj; j < jMax; ++j) {
                            C(i, j) += aik * B(k, j);
                        }
                    }
                }
            }
        }
    }, /*min_chunk_size=*/1);

    return C;
}


// Auto strategy: choose naive / blocked / parallel depending on size
template<NumericType T>
matrix<T> multiply_auto_parallel(
    const matrix<T>& A,
    const matrix<T>& B,
    core::parallel::scheduler* sched,
    core::sizeType blockSize = 64
) {
    core::sizeType maxDim = std::max({A.rows(), A.cols(), B.cols()});

    // small -> naive
    if (maxDim <= 64)
        return multiply_naive(A, B);

    // medium -> serial blocked
    if (!sched || maxDim <= 256)
        return multiply_blocked(A, B, blockSize);

    // large -> parallel blocked
    return multiply_blocked_parallel(A, B, *sched, blockSize);
}

} // namespace core::algo

#endif // ALGO_MATMUL_PARALLEL_HPP
