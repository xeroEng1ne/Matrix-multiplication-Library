#ifndef PARALLEL_SCHEDULER_HPP
#define PARALLEL_SCHEDULER_HPP

#include "thread_pool.hpp"
#include "../core/types.hpp"

#include <vector>
#include <functional>
#include <algorithm>
#include <future>

namespace core::parallel{

class scheduler{
public:
    explicit scheduler(sizeType thread_count=std::thread::hardware_concurrency())
        : m_pool(thread_count)
    {}

    scheduler(const scheduler&)=delete;
    scheduler& operator=(const scheduler&)=delete;

    thread_pool& pool() noexcept { return m_pool; }
    const thread_pool& pool() const noexcept { return m_pool; } 

    sizeType thread_count() const noexcept {
        return m_pool.size();
    }

    template<typename F>
    void parallel_for(core::sizeType begin, core::sizeType end, F f, core::sizeType min_chunk_size=1){
        if(end<=begin) return;

        const core::sizeType total = end-begin;
        const std::size_t threads = std::max<std::size_t>(1,m_pool.size());

        core::sizeType chunks = std::min<core::sizeType>(
            total/std::max<core::sizeType>(min_chunk_size,1),
            static_cast<core::sizeType>(threads)
        );
        if(chunks==0) chunks=1;
        
        core::sizeType base_chunk=total/chunks;
        core::sizeType remainder=total%chunks;

        std::vector<std::future<void>> futures;
        futures.reserve(chunks);

        core::sizeType current=begin;

        for(core::sizeType c=0;c<chunks;c++){
            core::sizeType chunk_size=base_chunk+(c<remainder?1:0);
            core::sizeType chunk_begin=current;
            core::sizeType chunk_end=chunk_begin+chunk_size;
            current=chunk_end;

            futures.push_back(
                m_pool.submit([chunk_begin,chunk_end,f]() mutable {
                    for(core::sizeType i=chunk_begin;i<chunk_end;i++){
                        f(i);
                    }
                })
            );
        }

        for(auto &fut: futures){
            fut.get();
        }
    }

private:
    thread_pool m_pool;
};

} // namespace core::parallel

#endif // PARALLEL_SCHEDULER_HPP
