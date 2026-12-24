#include "thread_pool.hpp"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    struct work_state
    {
        std::mutex mtx;
        std::condition_variable taskCV;
        std::condition_variable doneCV;
        std::queue<std::function<void()>> tasks;

        unsigned int activeTasks = 0;
        unsigned int threadCount = 0;
        bool shouldStop = true;
        std::exception_ptr firstError;
    };

    thread_local const work_state* currentPool = nullptr;

    void thread_func(std::shared_ptr<work_state> work)
    {
        currentPool = work.get();

        while (true)
        {
            std::function<void()> task;

            {
                std::unique_lock lck{ work->mtx };

                work->taskCV.wait(lck, [&]() {
                    return work->shouldStop || !work->tasks.empty();
                });

                if (work->shouldStop && work->tasks.empty())
                    break;

                task = std::move(work->tasks.front());
                work->tasks.pop();
                ++work->activeTasks;
            }

            std::exception_ptr error;

            try
            {
                task();
            }
            catch (...)
            {
                error = std::current_exception();
            }

            task = nullptr;

            {
                std::lock_guard lck{ work->mtx };

                if (error && !work->firstError)
                    work->firstError = error;

                --work->activeTasks;

                if (work->tasks.empty() && work->activeTasks == 0)
                    work->doneCV.notify_all();
            }
        }

        currentPool = nullptr;
    }
}

struct thread_pool::state
{
    std::shared_ptr<work_state> work = std::make_shared<work_state>();
    std::mutex lifecycleMtx;
    std::vector<std::thread> threads;

    ~state()
    {
        stop();
    }

    void stop()
    {
        {
            std::lock_guard lck{ work->mtx };
            work->shouldStop = true;
        }

        work->taskCV.notify_all();

        const bool fromWorker = currentPool == work.get();

        for (std::thread& thr : threads)
        {
            if (fromWorker)
                thr.detach();
            else
                thr.join();
        }

        threads.clear();

        {
            std::lock_guard lck{ work->mtx };
            work->threadCount = 0;
        }
    }
};

thread_pool::thread_pool(unsigned int threadCount)
    : m_state{ std::make_shared<state>() }
{
    resize(threadCount);
}

thread_pool::~thread_pool() = default;

unsigned int thread_pool::size() const noexcept
{
    if (!m_state)
        return 0;

    std::lock_guard lck{ m_state->work->mtx };
    return m_state->work->threadCount;
}

void thread_pool::deploy(std::function<void()> task)
{
    if (!m_state)
        throw std::logic_error{ "Cannot deploy to a moved-from thread_pool" };

    if (!task)
        throw std::invalid_argument{ "Cannot deploy an empty task" };

    auto& work = *m_state->work;

    {
        std::lock_guard lck{ work.mtx };

        if (work.shouldStop || work.threadCount == 0)
            throw std::logic_error{ "Cannot deploy to a stopped thread_pool" };

        work.tasks.push(std::move(task));
    }

    work.taskCV.notify_one();
}

void thread_pool::wait() const
{
    if (!m_state)
        return;

    auto& work = *m_state->work;

    if (currentPool == &work)
        throw std::logic_error{ "A worker cannot wait on its own thread_pool" };

    std::exception_ptr error;

    {
        std::unique_lock lck{ work.mtx };

        work.doneCV.wait(lck, [&]() {
            return work.tasks.empty() && work.activeTasks == 0;
        });

        error = std::exchange(work.firstError, nullptr);
    }

    if (error)
        std::rethrow_exception(error);
}

void thread_pool::join_all()
{
    if (!m_state)
        return;

    if (currentPool == m_state->work.get())
        throw std::logic_error{ "A worker cannot join its own thread_pool" };

    std::lock_guard lck{ m_state->lifecycleMtx };
    m_state->stop();
}

void thread_pool::resize(unsigned int threadCount)
{
    if (!m_state)
        m_state = std::make_shared<state>();

    if (currentPool == m_state->work.get())
        throw std::logic_error{ "A worker cannot resize its own thread_pool" };

    std::lock_guard lifecycleLck{ m_state->lifecycleMtx };

    if (size() == threadCount)
        return;

    m_state->stop();

    if (threadCount == 0)
        return;

    auto& work = *m_state->work;

    {
        std::lock_guard lck{ work.mtx };
        work.shouldStop = false;
    }

    try
    {
        m_state->threads.reserve(threadCount);

        for (unsigned int i = 0; i < threadCount; ++i)
            m_state->threads.emplace_back(thread_func, m_state->work);
    }
    catch (...)
    {
        m_state->stop();
        throw;
    }

    {
        std::lock_guard lck{ work.mtx };
        work.threadCount = threadCount;
    }
}