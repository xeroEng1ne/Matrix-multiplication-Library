#ifndef UTILS_PROFILER_HPP
#define UTILS_PROFILER_HPP

#include <chrono>
#include <string>
#include <iostream>
#include <utility>

namespace core::utils {

class scope_timer {
public:
    using clock = std::chrono::high_resolution_clock;
    using time_point = clock::time_point;

    explicit scope_timer(std::string name)
        : m_name(std::move(name)), m_start(clock::now())
    {}

    // non-copyable
    scope_timer(const scope_timer&) = delete;
    scope_timer& operator=(const scope_timer&) = delete;

    ~scope_timer() {
        auto end = clock::now();
        std::chrono::duration<double> diff = end - m_start;
        std::cout << "[TIMER] " << m_name << ": " << diff.count() << " s\n";
    }

    double elapsed_seconds() const {
        auto now = clock::now();
        std::chrono::duration<double> diff = now - m_start;
        return diff.count();
    }

    void reset() {
        m_start = clock::now();
    }

private:
    std::string m_name;
    time_point m_start;
};

// Simple timing helper that returns elapsed seconds and doesn’t print.
template<typename F>
double time_it(F&& f) {
    auto t0 = scope_timer::clock::now();
    std::forward<F>(f)();
    auto t1 = scope_timer::clock::now();
    std::chrono::duration<double> diff = t1 - t0;
    return diff.count();
}

} // namespace core::utils

#endif // UTILS_PROFILER_HPP
