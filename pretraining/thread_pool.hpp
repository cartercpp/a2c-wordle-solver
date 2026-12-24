// Created by cartercpp on 12/22/26.

#pragma once

#include <functional>
#include <memory>

class thread_pool
{
public:

    explicit thread_pool(unsigned int threadCount);
    ~thread_pool();

    // Copies share workers and tasks. Moving transfers the handle.
    thread_pool(const thread_pool&) noexcept = default;
    thread_pool(thread_pool&&) noexcept = default;
    thread_pool& operator=(const thread_pool&) noexcept = default;
    thread_pool& operator=(thread_pool&&) noexcept = default;

    unsigned int size() const noexcept;

    void deploy(std::function<void()> task);

    // Wait for queued and running tasks, without stopping the workers.
    // Rethrows the first unreported task exception, if any.
    void wait() const;

    // Drain and stop workers (also affects all copies).
    void join_all();

    // Drain existing work and change worker count (also affects all copies).
    // A count of zero stops the pool.
    void resize(unsigned int threadCount);

private:

    struct state;
    std::shared_ptr<state> m_state;
};