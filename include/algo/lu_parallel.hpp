#ifndef ALGO_LU_PARALLEL_HPP
#define ALGO_LU_PARALLEL_HPP

#include "../core/matrix.hpp"
#include "../core/types.hpp"
#include "../parallel/scheduler.hpp"
#include "../utils/simd_utils.hpp"
#include "lu.hpp"
#include "matmul_simd.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace core::algo {

template<NumericType T>
lu_result<T> lu_decompose_parallel(
    const matrix<T>& A,
    parallel::scheduler& sched,
    core::sizeType blockSize = 64
) {
    core::sizeType n = A.rows();
    if (A.cols() != n) {
        throw std::invalid_argument("LU decomposition requires a square matrix.");
    }

    lu_result<T> res{A, std::vector<core::sizeType>(n), +1};
    for (core::sizeType i = 0; i < n; ++i) {
        res.piv[i] = i;
    }

    matrix<T>& LU = res.LU;

    for (core::sizeType k = 0; k < n; k += blockSize) {
        core::sizeType bs = std::min(blockSize, n - k);

        // ------------------------------
        // 1. Panel Factorization (serial)
        // ------------------------------
        // Extract A(k:k+bs , k:k+bs)
        matrix<T> panel(bs, bs);
        for (core::sizeType i = 0; i < bs; ++i)
            for (core::sizeType j = 0; j < bs; ++j)
                panel(i,j) = LU(k+i, k+j);

        auto localLU = lu_decompose(panel);

        // Apply pivot rows to global matrix
        for (core::sizeType i = 0; i < bs; ++i) {
            core::sizeType pivRow = localLU.piv[i];
            if (pivRow != i) {
                std::swap(res.piv[k+i], res.piv[k+pivRow]);
                res.sign = -res.sign;

                for (core::sizeType col = 0; col < n; ++col)
                    std::swap(LU(k+i, col), LU(k+pivRow, col));
            }
        }

        // Write factored block back into LU
        for (core::sizeType i = 0; i < bs; ++i)
            for (core::sizeType j = 0; j < bs; ++j)
                LU(k+i, k+j) = localLU.LU(i,j);

        // ---------------------------------------------
        // 2. Solve block row & block column (serial)
        // ---------------------------------------------
        for (core::sizeType i = k+bs; i < n; ++i) {
            for (core::sizeType j = 0; j < bs; ++j) {
                T sum = LU(i, k+j);
                for (core::sizeType p = 0; p < j; ++p)
                    sum -= LU(i, k+p) * LU(k+p, k+j);
                LU(i, k+j) = sum / LU(k+j, k+j);
            }
        }

        for (core::sizeType j = k+bs; j < n; ++j) {
            for (core::sizeType i = 0; i < bs; ++i) {
                T sum = LU(k+i, j);
                for (core::sizeType p = 0; p < i; ++p)
                    sum -= LU(k+p, j) * LU(k+i, k+p);
                LU(k+i, j) = sum;
            }
        }

        // ---------------------------------------------
        // 3. Update trailing matrix using GEMM (parallel)
        // LU(k+bs:n, k+bs:n) -= LU(k+bs:n, k:k+bs) * LU(k:k+bs, k+bs:n)
        // ---------------------------------------------
        if (k + bs < n) {
            matrix<T> A21(n - k - bs, bs);
            matrix<T> A12(bs, n - k - bs);

            // Copy sub-blocks
            for (core::sizeType i = k + bs; i < n; ++i)
                for (core::sizeType p = k; p < k+bs; ++p)
                    A21(i - (k + bs), p - k) = LU(i, p);

            for (core::sizeType p = k; p < k+bs; ++p)
                for (core::sizeType j = k + bs; j < n; ++j)
                    A12(p - k, j - (k + bs)) = LU(p, j);

            auto updateBlock = multiply_blocked_simd_parallel(A21, A12, sched, blockSize);

            // Apply update: LU22 -= updateBlock
            for (core::sizeType i = k + bs; i < n; ++i)
                for (core::sizeType j = k + bs; j < n; ++j)
                    LU(i, j) -= updateBlock(i - (k+bs), j - (k+bs));
        }
    }

    return res;
}

} // namespace core::algo

#endif // ALGO_LU_PARALLEL_HPP
