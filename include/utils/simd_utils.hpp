#ifndef UTILS_SIMD_UTILS_HPP
#define UTILS_SIMD_UTILS_HPP

#include "../core/types.hpp"

#include <type_traits>
#include <cstddef>

// AVX / FMA intrinsics are x86-specific
#if defined(__x86_64__) || defined(_M_X64)
    #include <immintrin.h>
#endif

namespace core::simd {

// -------------------------------------------
// Scalar fallback dot product
// -------------------------------------------
template<typename T>
inline T dot_scalar(const T* a, const T* b, core::sizeType n) {
    T sum = T{};
    for (core::sizeType i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// -------------------------------------------
// AVX2-accelerated dot for float / double
// -------------------------------------------

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))

inline float dot_float_avx2(const float* a, const float* b, core::sizeType n) {
    core::sizeType i = 0;
    __m256 acc = _mm256_setzero_ps(); // 8 floats

    // Process 8 at a time
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i); // unaligned load is fine
        __m256 vb = _mm256_loadu_ps(b + i);
    #if defined(__FMA__)
        acc = _mm256_fmadd_ps(va, vb, acc); // acc += va * vb
    #else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
    #endif
    }

    // Horizontal sum of acc
    alignas(32) float tmp[8];
    _mm256_storeu_ps(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3]
              + tmp[4] + tmp[5] + tmp[6] + tmp[7];

    // Tail
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }

    return sum;
}

inline double dot_double_avx2(const double* a, const double* b, core::sizeType n) {
    core::sizeType i = 0;
    __m256d acc = _mm256_setzero_pd(); // 4 doubles

    // Process 4 at a time
    for (; i + 4 <= n; i += 4) {
        __m256d va = _mm256_loadu_pd(a + i);
        __m256d vb = _mm256_loadu_pd(b + i);
    #if defined(__FMA__)
        acc = _mm256_fmadd_pd(va, vb, acc); // acc += va * vb
    #else
        acc = _mm256_add_pd(acc, _mm256_mul_pd(va, vb));
    #endif
    }

    // Horizontal sum
    alignas(32) double tmp[4];
    _mm256_storeu_pd(tmp, acc);
    double sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];

    // Tail
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }

    return sum;
}

#endif // __AVX2__ && x86_64

// -------------------------------------------
// Public dot<T> wrapper
// -------------------------------------------
template<typename T>
inline T dot(const T* a, const T* b, core::sizeType n) {
    // Only enable SIMD for float / double
    if constexpr (std::is_same_v<T, float>) {
    #if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
        return dot_float_avx2(a, b, n);
    #else
        return dot_scalar(a, b, n);
    #endif
    } else if constexpr (std::is_same_v<T, double>) {
    #if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64))
        return dot_double_avx2(a, b, n);
    #else
        return dot_scalar(a, b, n);
    #endif
    } else {
        // For other numeric types (int, complex, etc.) use scalar fallback
        return dot_scalar(a, b, n);
    }
}

} // namespace core::simd

#endif // UTILS_SIMD_UTILS_HPP
