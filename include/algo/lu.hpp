#ifndef ALGO_LU_HPP
#define ALGO_LU_HPP

#include "../core/matrix.hpp"
#include "../core/types.hpp"

#include <vector>
#include <stdexcept>
#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>

namespace core::algo {

template<NumericType T>
struct lu_result {
    core::matrix<T> LU;           // combined L + U
    std::vector<core::sizeType> piv; // permutation indices
    int sign;                     // +1 or -1 (parity of permutations)
};

// LU decomposition with partial pivoting:
//  PA = LU
// Returns lu_result with:
//   - LU: combined L and U
//   - piv: permutation vector
//   - sign: determinant sign
template<NumericType T>
lu_result<T> lu_decompose(const core::matrix<T>& A, T tol = T(1e-12)) {
    static_assert(std::is_floating_point_v<T> || core::is_std_complex<T>::value,
                  "lu_decompose requires floating point or std::complex types.");

    core::sizeType n = A.rows();
    if (A.cols() != n) {
        throw std::invalid_argument("LU decomposition requires a square matrix.");
    }

    lu_result<T> res{A, std::vector<core::sizeType>(n), +1};
    for (core::sizeType i = 0; i < n; ++i) {
        res.piv[i] = i;
    }

    for (core::sizeType k = 0; k < n; ++k) {
        // ---- 1. Find pivot row (largest |LU(i,k)| for i >= k) ----
        core::sizeType pivot_row = k;
        auto max_val = std::abs(res.LU(k, k));
        for (core::sizeType i = k + 1; i < n; ++i) {
            auto val = std::abs(res.LU(i, k));
            if (val > max_val) {
                max_val = val;
                pivot_row = i;
            }
        }

        if (max_val <= std::abs(tol)) {
            throw std::runtime_error("Matrix is (numerically) singular in LU decomposition.");
        }

        // ---- 2. Swap rows if needed ----
        if (pivot_row != k) {
            for (core::sizeType j = 0; j < n; ++j) {
                std::swap(res.LU(k, j), res.LU(pivot_row, j));
            }
            std::swap(res.piv[k], res.piv[pivot_row]);
            res.sign = -res.sign;
        }

        // ---- 3. Elimination: compute multipliers and update trailing submatrix ----
        T diag = res.LU(k, k);
        for (core::sizeType i = k + 1; i < n; ++i) {
            res.LU(i, k) /= diag;         // L(i,k)
            T lik = res.LU(i, k);
            for (core::sizeType j = k + 1; j < n; ++j) {
                res.LU(i, j) -= lik * res.LU(k, j);
            }
        }
    }

    return res;
}

// Solve Ax = b using LU (from lu_decompose)
template<NumericType T>
std::vector<T> lu_solve(const lu_result<T>& lu, const std::vector<T>& b) {
    static_assert(std::is_floating_point_v<T> || core::is_std_complex<T>::value,
                  "lu_solve requires floating point or std::complex types.");

    core::sizeType n = lu.LU.rows();
    if (lu.LU.cols() != n) {
        throw std::invalid_argument("LU matrix must be square.");
    }
    if (b.size() != n) {
        throw std::invalid_argument("RHS vector size must match matrix dimension.");
    }

    std::vector<T> y(n);
    std::vector<T> x(n);

    // 1. Apply permutation: y = P b
    for (core::sizeType i = 0; i < n; ++i) {
        y[i] = b[lu.piv[i]];
    }

    // 2. Forward substitution: L * y = P b
    for (core::sizeType i = 0; i < n; ++i) {
        T sum = y[i];
        for (core::sizeType j = 0; j < i; ++j) {
            sum -= lu.LU(i, j) * y[j]; // L(i,j)
        }
        y[i] = sum; // L has 1s on diagonal
    }

    // 3. Back substitution: U * x = y
    for (int ii = static_cast<int>(n) - 1; ii >= 0; --ii) {
        core::sizeType i = static_cast<core::sizeType>(ii);
        T sum = y[i];
        for (core::sizeType j = i + 1; j < n; ++j) {
            sum -= lu.LU(i, j) * x[j]; // U(i,j)
        }
        T diag = lu.LU(i, i);

        auto mag = std::abs(diag);
        using Real = decltype(mag);

        if (mag <= std::numeric_limits<Real>::epsilon()) {
            throw std::runtime_error("Singular matrix detected in lu_solve.");
        }

        x[i] = sum / diag;
    }

    return x;
}

// Determinant from LU: det(A) = sign * Π diag(U)
template<NumericType T>
T lu_determinant(const lu_result<T>& lu) {
    static_assert(std::is_floating_point_v<T> || core::is_std_complex<T>::value,
                  "lu_determinant requires floating point or std::complex types.");

    core::sizeType n = lu.LU.rows();
    if (lu.LU.cols() != n) {
        throw std::invalid_argument("LU matrix must be square.");
    }

    T det = static_cast<T>(lu.sign);
    for (core::sizeType i = 0; i < n; ++i) {
        det *= lu.LU(i, i);
    }
    return det;
}

} // namespace core::algo

#endif // ALGO_LU_HPP
