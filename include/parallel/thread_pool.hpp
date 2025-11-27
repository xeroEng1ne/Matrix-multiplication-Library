#ifndef PARALLEL_THREAD_POOL_HPP
#define PARALLEL_THREAD_POOL_HPP

#include "../core/types.hpp"

#include <vector>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <future>
#include <functional>
#include <stdexcept>

namespace core::parallel {

class thread_pool{
public:
    explicit thread_pool(sizeType thread_count=std::thread::hardware_concurrency())
    : m_stop(false){
        if(thread_count==0){
            thread_count=1;
        }

        m_workers.reserve(thread_count);
        for(sizeType i=0;i<thread_count;i++){
            m_workers.emplace_back([this]{
                worker_loop();
            });
        }
    }

    // deleted copy operations
    thread_pool(const thread_pool&)=delete;
    thread_pool& operator=(const thread_pool&)=delete;

    ~thread_pool(){
        {
            std::unique_lock<std::mutex> lock(m_queue_mutex);
            m_stop=true;
        }
        m_cv.notify_all();

        for(auto &t : m_workers){
            if(t.joinable()){
                t.join();
            }
        }
    }

    sizeType size() const noexcept{
        return m_workers.size();
    }

    template<typename F, typename ... Args>
    auto submit(F&& f, Args&&... args) 
        -> std::future<std::invoke_result_t<F, Args...>>{
        
        using return_type = std::invoke_result_t<F,Args...>;
        
        auto task_ptr=std::make_shared<std::packaged_task<return_type()>>(
            std::bind(std::forward<F>(f), std::forward<Args>(args)...)
        );

        std::future<return_type> fut=task_ptr->get_future();
        {
            std::unique_lock<std::mutex> lock(m_queue_mutex);
            if(m_stop){
                throw std::runtime_error("thread_pool is stopped; cannot submit new tasks");
            }
            m_tasks.emplace([task_ptr](){ (*task_ptr)();});
        }
        m_cv.notify_one();
        return fut;
    }

private:
    std::vector<std::thread> m_workers;
    std::queue<std::function<void()>> m_tasks;

    mutable std::mutex m_queue_mutex;
    std::condition_variable m_cv;
    bool m_stop;

    void worker_loop(){
        for(;;){
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(m_queue_mutex);
                m_cv.wait(lock,[this]{
                    return m_stop || !m_tasks.empty();
                });

                if(m_stop && m_tasks.empty()) return;
                task=std::move(m_tasks.front());
                m_tasks.pop();
            }

            task();
        }
    }
};

} // namespace core::parallel

#endif // PARALLEL_THREAD_POOL_HPP

