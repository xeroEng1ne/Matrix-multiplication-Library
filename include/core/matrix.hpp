#ifndef CORE_MATRIX_HPP
#define CORE_MATRIX_HPP

#include "types.hpp"

#include <vector>
#include <stdexcept>
#include <iostream>
#include <initializer_list>
#include <algorithm>
#include <numeric>
#include <cassert>

namespace core {

template<NumericType T>
class matrix {
private:
    std::vector<T> m_data;
    sizeType m_rows = 0;
    sizeType m_cols = 0;

public:
    using value_type = T;
    using iterator = typename std::vector<T>::iterator;
    using const_iterator = typename std::vector<T>::const_iterator;

    // default
    matrix() = default;

    // dimension constructor
    explicit matrix(sizeType rows, sizeType cols, T initialValue = T{})
        : m_data(rows * cols, initialValue), m_rows(rows), m_cols(cols) {}

    // initializer list, e.g. matrix<double> m = {{1,2},{3,4}};
    matrix(std::initializer_list<std::initializer_list<T>> init) {
        m_rows = init.size();
        m_cols = (m_rows > 0) ? init.begin()->size() : 0;
        if (m_rows == 0 || m_cols == 0) return;

        m_data.reserve(m_rows * m_cols);
        for (const auto& row : init) {
            if (row.size() != m_cols) {
                throw std::invalid_argument("All rows must have the same width.");
            }
            m_data.insert(m_data.end(), row.begin(), row.end());
        }
    }

    // defaults for copy/move
    matrix(const matrix&) = default;
    matrix(matrix&&) noexcept = default;
    matrix& operator=(const matrix&) = default;
    matrix& operator=(matrix&&) noexcept = default;
    ~matrix() = default;

    // element access (no bounds check unless CORE_DEBUG)
    [[nodiscard]] inline T& operator()(sizeType row, sizeType col) {
#ifdef CORE_DEBUG
        if (row >= m_rows || col >= m_cols) throw std::out_of_range("matrix index out of bounds");
#endif
        return m_data[row * m_cols + col];
    }

    [[nodiscard]] inline const T& operator()(sizeType row, sizeType col) const {
#ifdef CORE_DEBUG
        if (row >= m_rows || col >= m_cols) throw std::out_of_range("matrix index out of bounds");
#endif
        return m_data[row * m_cols + col];
    }

    // safer access with bounds checking always
    [[nodiscard]] inline const T& at(sizeType row, sizeType col) const {
        if (row >= m_rows || col >= m_cols) throw std::out_of_range("matrix index out of bounds");
        return m_data[row * m_cols + col];
    }

    // raw data pointer (useful for SIMD & low-level APIs)
    T* data() noexcept { return m_data.empty() ? nullptr : m_data.data(); }
    const T* data() const noexcept { return m_data.empty() ? nullptr : m_data.data(); }

    // iterators
    iterator begin() noexcept { return m_data.begin(); }
    iterator end() noexcept { return m_data.end(); }
    const_iterator begin() const noexcept { return m_data.begin(); }
    const_iterator end() const noexcept { return m_data.end(); }

    // properties
    [[nodiscard]] sizeType rows() const noexcept { return m_rows; }
    [[nodiscard]] sizeType cols() const noexcept { return m_cols; }
    [[nodiscard]] sizeType size() const noexcept { return m_data.size(); }
    [[nodiscard]] bool empty() const noexcept { return m_data.empty(); }

    // utilities
    void fill(const T& value) {
        std::fill(m_data.begin(), m_data.end(), value);
    }

    void swap(matrix& other) noexcept {
        m_data.swap(other.m_data);
        std::swap(m_rows, other.m_rows);
        std::swap(m_cols, other.m_cols);
    }

    // create identity
    static matrix<T> identity(sizeType n) {
        matrix<T> I(n, n, T{});
        for (sizeType i = 0; i < n; ++i) I(i, i) = static_cast<T>(1);
        return I;
    }

    // transpose (returns a new matrix)
    matrix<T> transpose() const {
        matrix<T> out(m_cols, m_rows, T{});
        for (sizeType r = 0; r < m_rows; ++r)
            for (sizeType c = 0; c < m_cols; ++c)
                out(c, r) = (*this)(r, c);
        return out;
    }

    // elementwise add/subtract
    matrix<T> operator+(const matrix<T>& rhs) const {
        if (m_rows != rhs.m_rows || m_cols != rhs.m_cols)
            throw std::invalid_argument("matrix dimensions must match for addition.");
        matrix<T> out = *this;
        for (sizeType i = 0; i < out.m_data.size(); ++i) out.m_data[i] += rhs.m_data[i];
        return out;
    }

    matrix<T> operator-(const matrix<T>& rhs) const {
        if (m_rows != rhs.m_rows || m_cols != rhs.m_cols)
            throw std::invalid_argument("matrix dimensions must match for subtraction.");
        matrix<T> out = *this;
        for (sizeType i = 0; i < out.m_data.size(); ++i) out.m_data[i] -= rhs.m_data[i];
        return out;
    }

    // scalar multiply
    matrix<T> operator*(const T& scalar) const {
        matrix<T> out = *this;
        for (auto &v : out.m_data) v *= scalar;
        return out;
    }

    // naive matrix multiply (row-major, cache-aware: loop order i,k,j)
    matrix<T> operator*(const matrix<T>& rhs) const {
        if (m_cols != rhs.m_rows) throw std::invalid_argument("Inner dimensions must match for multiply.");
        matrix<T> out(m_rows, rhs.m_cols, T{});
        // block sizes and parallelization will be added later in optimized/parallel versions
        for (sizeType i = 0; i < m_rows; ++i) {
            for (sizeType k = 0; k < m_cols; ++k) {
                T temp = (*this)(i, k);
                for (sizeType j = 0; j < rhs.m_cols; ++j) {
                    out(i, j) += temp * rhs(k, j);
                }
            }
        }
        return out;
    }

    // pretty print
    friend std::ostream& operator<<(std::ostream& os, const matrix<T>& mat) {
        os << "[" << mat.rows() << "x" << mat.cols() << "]\n";
        for (sizeType r = 0; r < mat.rows(); ++r) {
            for (sizeType c = 0; c < mat.cols(); ++c) {
                os << mat(r, c) << (c + 1 == mat.cols() ? "" : "\t");
            }
            os << "\n";
        }
        return os;
    }
};

} // namespace core

#endif // CORE_MATRIX_HPP
