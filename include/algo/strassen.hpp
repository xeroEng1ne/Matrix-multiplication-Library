#ifndef ALGO_STRASSEN_HPP
#define ALGO_STRASSEN_HPP

#include "../core/matrix.hpp"
#include "matmul.hpp"

namespace core::algo {

namespace detail {

// Compute smallest power of two >= n
inline sizeType next_power_of_two(sizeType n){
    if (n==0) return 1;
    --n;
    for (sizeType i=1;i<sizeof(sizeType)*8;i<<=1){
        n|=n>>i;
    }
    return n+1;
}

// Extract a submatrix (copy) from A: rows [row0, row0+rows), cols [col0, col0+cols)
template<NumericType T>
matrix<T> submatrix(const matrix<T>& A, sizeType row0, sizeType col0, sizeType rows, sizeType cols) {
    matrix<T> R(rows, cols, T{});
    for(sizeType i = 0; i < rows; ++i){
        for(sizeType j = 0; j < cols; ++j){
            R(i, j) = A(row0 + i, col0 + j);
        }
    }
    return R;
}

// Write submatrix src into dst at offset (row0, col0)
template<NumericType T>
void set_submatrix(matrix<T>& dst, const matrix<T>& src, sizeType row0, sizeType col0) {
    for(sizeType i = 0; i < src.rows(); ++i){
        for(sizeType j = 0; j < src.cols(); ++j){
            dst(row0 + i, col0 + j) = src(i, j);
        }
    }
}

// Internal recursive Strassen on square matrices of size n x n
template<NumericType T>
matrix<T> strassen_recursive(const matrix<T>& A, const matrix<T>& B, sizeType cutoff) {
    sizeType n = A.rows();
    if (n <= cutoff) {
        // Use a good base case: blocked or naive
        return multiply_blocked<T>(A, B, cutoff);
    }

    sizeType k=n/2;

    // Split into quadrants
    auto A11 = submatrix<T>(A, 0,   0,   k, k);
    auto A12 = submatrix<T>(A, 0,   k,   k, k);
    auto A21 = submatrix<T>(A, k,   0,   k, k);
    auto A22 = submatrix<T>(A, k,   k,   k, k);

    auto B11 = submatrix<T>(B, 0,   0,   k, k);
    auto B12 = submatrix<T>(B, 0,   k,   k, k);
    auto B21 = submatrix<T>(B, k,   0,   k, k);
    auto B22 = submatrix<T>(B, k,   k,   k, k);

    // M1..M7 computations
    auto M1 = strassen_recursive<T>(A11 + A22, B11 + B22, cutoff);
    auto M2 = strassen_recursive<T>(A21 + A22, B11,       cutoff);
    auto M3 = strassen_recursive<T>(A11,       B12 - B22, cutoff);
    auto M4 = strassen_recursive<T>(A22,       B21 - B11, cutoff);
    auto M5 = strassen_recursive<T>(A11 + A12, B22,       cutoff);
    auto M6 = strassen_recursive<T>(A21 - A11, B11 + B12, cutoff);
    auto M7 = strassen_recursive<T>(A12 - A22, B21 + B22, cutoff);

    // C11..C22
    auto C11 = M1 + M4 - M5 + M7;
    auto C12 = M3 + M5;
    auto C21 = M2 + M4;
    auto C22 = M1 - M2 + M3 + M6;

    matrix<T> C(n, n, T{});
    set_submatrix<T>(C, C11, 0,   0);
    set_submatrix<T>(C, C12, 0,   k);
    set_submatrix<T>(C, C21, k,   0);
    set_submatrix<T>(C, C22, k,   k);

    return C;
}

} // namespace detail

// Public Strassen multiply: handles non-square and non-power-of-two by padding.
template<NumericType T>
matrix<T> multiply_strassen(
    const matrix<T>& A,
    const matrix<T>& B,
    sizeType cutoff = 64
) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Inner dimensions must match for multiply_strassen.");
    }

    sizeType m = A.rows();
    sizeType n = A.cols();
    sizeType p = B.cols();

    // For simplicity, we handle only square-ish case for Strassen.
    // For general m x n * n x p, we'll pad to square n' = max(m, n, p).
    sizeType maxDim = std::max({m, n, p});
    sizeType s = detail::next_power_of_two(maxDim);

    // Pad A, B to size s x s
    matrix<T> Apad(s, s, T{});
    matrix<T> Bpad(s, s, T{});

    for (sizeType i = 0; i < m; ++i)
        for (sizeType j = 0; j < n; ++j)
            Apad(i, j) = A(i, j);

    for (sizeType i = 0; i < n; ++i)
        for (sizeType j = 0; j < p; ++j)
            Bpad(i, j) = B(i, j);

    // Run Strassen on padded matrices
    auto Cpad = detail::strassen_recursive<T>(Apad, Bpad, cutoff);

    // Extract the top-left m x p part as the actual result
    matrix<T> C(m, p, T{});
    for (sizeType i = 0; i < m; ++i)
        for (sizeType j = 0; j < p; ++j)
            C(i, j) = Cpad(i, j);

    return C;
}

} // namespace core::algo

#endif // ALGO_STRASSEN_HPP
