#ifndef ALGO_MATMUL_SIMD_HPP
#define ALGO_MATMUL_SIMD_HPP

#include "../core/matrix.hpp"
#include "../core/types.hpp"
#include "../utils/simd_utils.hpp"
#include "../parallel/scheduler.hpp"
#include "matmul.hpp"

#include <algorithm>

namespace core::algo {

// ----------------------------------------------------------
// SIMD-optimized blocked matrix multiply (serial)
// ----------------------------------------------------------
template<NumericType T>
matrix<T> multiply_blocked_simd(
    const matrix<T>& A,
    const matrix<T>& B,
    core::sizeType blockSize = 64
) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Inner dimensions must match for multiply_blocked_simd.");
    }

    core::sizeType m = A.rows();
    core::sizeType n = A.cols();
    core::sizeType p = B.cols();

    matrix<T> C(m, p, T{});

    for (core::sizeType ii = 0; ii < m; ii += blockSize) {
        core::sizeType iMax = std::min(ii + blockSize, m);

        for (core::sizeType kk = 0; kk < n; kk += blockSize) {
            core::sizeType kMax = std::min(kk + blockSize, n);
            core::sizeType blockHeight = kMax - kk;

            for (core::sizeType jj = 0; jj < p; jj += blockSize) {
                core::sizeType jMax = std::min(jj + blockSize, p);
                core::sizeType blockCols = jMax - jj;

                // Build transposed tile of B: size [blockCols x blockHeight]
                matrix<T> BblockT(blockCols, blockHeight, T{});
                for (core::sizeType k = kk; k < kMax; ++k) {
                    core::sizeType kLocal = k - kk;
                    for (core::sizeType j = jj; j < jMax; ++j) {
                        core::sizeType jLocal = j - jj;
                        BblockT(jLocal, kLocal) = B(k, j);
                    }
                }

                // Now compute C block using SIMD dot over the k-dimension
                for (core::sizeType i = ii; i < iMax; ++i) {
                    const T* aRowBlock = &A(i, kk); // A(i, kk..kMax)

                    for (core::sizeType j = jj; j < jMax; ++j) {
                        core::sizeType jLocal = j - jj;
                        const T* bRowBlock = &BblockT(jLocal, 0); // B column j over kk..kMax

                        T partial = core::simd::dot(aRowBlock, bRowBlock, blockHeight);
                        C(i, j) += partial;
                    }
                }
            }
        }
    }

    return C;
}

// ----------------------------------------------------------
// Parallel SIMD blocked matrix multiply
//   - parallel over row-blocks (ii)
//   - SIMD over k-dimension inside each tile
// ----------------------------------------------------------
template<NumericType T>
matrix<T> multiply_blocked_simd_parallel(
    const matrix<T>& A,
    const matrix<T>& B,
    core::parallel::scheduler& sched,
    core::sizeType blockSize = 64
) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Inner dimensions must match for multiply_blocked_simd_parallel.");
    }

    core::sizeType m = A.rows();
    core::sizeType n = A.cols();
    core::sizeType p = B.cols();

    matrix<T> C(m, p, T{});

    core::sizeType numRowBlocks = (m + blockSize - 1) / blockSize;

    sched.parallel_for(0, numRowBlocks, [&](core::sizeType blockIdx) {
        core::sizeType ii = blockIdx * blockSize;
        core::sizeType iMax = std::min(ii + blockSize, m);

        for (core::sizeType kk = 0; kk < n; kk += blockSize) {
            core::sizeType kMax = std::min(kk + blockSize, n);
            core::sizeType blockHeight = kMax - kk;

            for (core::sizeType jj = 0; jj < p; jj += blockSize) {
                core::sizeType jMax = std::min(jj + blockSize, p);
                core::sizeType blockCols = jMax - jj;

                // Local B tile transpose
                matrix<T> BblockT(blockCols, blockHeight, T{});
                for (core::sizeType k = kk; k < kMax; ++k) {
                    core::sizeType kLocal = k - kk;
                    for (core::sizeType j = jj; j < jMax; ++j) {
                        core::sizeType jLocal = j - jj;
                        BblockT(jLocal, kLocal) = B(k, j);
                    }
                }

                for (core::sizeType i = ii; i < iMax; ++i) {
                    const T* aRowBlock = &A(i, kk);

                    for (core::sizeType j = jj; j < jMax; ++j) {
                        core::sizeType jLocal = j - jj;
                        const T* bRowBlock = &BblockT(jLocal, 0);

                        T partial = core::simd::dot(aRowBlock, bRowBlock, blockHeight);
                        C(i, j) += partial;
                    }
                }
            }
        }
    });

    return C;
}

// ----------------------------------------------------------
// High-level auto selector with SIMD + parallel
// ----------------------------------------------------------
template<NumericType T>
matrix<T> multiply_auto_smart(
    const matrix<T>& A,
    const matrix<T>& B,
    core::parallel::scheduler* sched = nullptr,
    core::sizeType blockSize = 64
) {
    core::sizeType maxDim = std::max({A.rows(), A.cols(), B.cols()});

    if (maxDim <= 64) {
        return multiply_naive(A, B);
    }

    if (!sched && maxDim <= 256) {
        return multiply_blocked_simd(A, B, blockSize);
    }

    if (sched) {
        return multiply_blocked_simd_parallel(A, B, *sched, blockSize);
    }

    // fallback
    return multiply_blocked(A, B, blockSize);
}

} // namespace core::algo

#endif // ALGO_MATMUL_SIMD_HPP
