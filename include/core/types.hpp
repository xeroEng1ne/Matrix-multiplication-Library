#ifndef CORE_TYPES_HPP
#define CORE_TYPES_HPP

#include <cstddef>
#include <concepts>
#include <complex>
#include <type_traits>

namespace core{

using sizeType=std::size_t;

template<typename T>
struct is_std_complex : std::false_type {};

template<typename T>
struct is_std_complex<std::complex<T>> : std::true_type {};

template<typename T>
concept NumericType = std::is_arithmetic_v<T> || is_std_complex<T>::value;

} // namespace core

#endif // CORE_TYPES_HPP
