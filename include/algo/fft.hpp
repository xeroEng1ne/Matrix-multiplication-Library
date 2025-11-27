#ifndef ALGO_FFT_HPP
#define ALGO_FFT_HPP

#include <vector>
#include <complex>
#include <cmath>
#include "../core/types.hpp"

namespace core::algo {

// -------------------------------------------------------------
// Utility: Check if N is power of two
// -------------------------------------------------------------
inline bool is_power_of_two(core::sizeType n) {
    return (n > 1) && !(n & (n - 1));
}

// -------------------------------------------------------------
// Bit-reversal permutation (in-place)
// -------------------------------------------------------------
template<typename Complex>
void bit_reverse(std::vector<Complex>& a) {
    core::sizeType n = a.size();
    core::sizeType j = 0;

    for (core::sizeType i = 1; i < n; ++i) {
        core::sizeType bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;

        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }
}

// -------------------------------------------------------------
// Forward FFT (in-place, iterative Cooley–Tukey radix-2)
// -------------------------------------------------------------
template<typename T = double>
void fft_inplace(std::vector<std::complex<T>>& a) {
    core::sizeType n = a.size();
    if (!is_power_of_two(n)) {
        throw std::invalid_argument("FFT size must be a power of 2.");
    }

    bit_reverse(a);

    for (core::sizeType len = 2; len <= n; len <<= 1) {
        T ang = -2.0 * M_PI / len;
        std::complex<T> wlen(std::cos(ang), std::sin(ang));

        for (core::sizeType i = 0; i < n; i += len) {
            std::complex<T> w(1.0, 0.0);
            for (core::sizeType j = 0; j < len/2; ++j) {
                auto u = a[i + j];
                auto v = a[i + j + len/2] * w;

                a[i + j] = u + v;
                a[i + j + len/2] = u - v;

                w *= wlen;
            }
        }
    }
}

// -------------------------------------------------------------
// Inverse FFT (just conjugate → fft → scale → conjugate)
// -------------------------------------------------------------
template<typename T = double>
void ifft_inplace(std::vector<std::complex<T>>& a) {
    for (auto& v : a) v = std::conj(v);

    fft_inplace(a);

    T inv = 1.0 / a.size();
    for (auto& v : a) {
        v = std::conj(v) * inv;
    }
}

// -------------------------------------------------------------
// Non-inplace wrappers
// -------------------------------------------------------------
template<typename T = double>
std::vector<std::complex<T>> fft(const std::vector<std::complex<T>>& input) {
    auto vec = input;
    fft_inplace(vec);
    return vec;
}

template<typename T = double>
std::vector<std::complex<T>> ifft(const std::vector<std::complex<T>>& input) {
    auto vec = input;
    ifft_inplace(vec);
    return vec;
}

} // namespace core::algo

#endif // ALGO_FFT_HPP
