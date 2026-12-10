// SPDX-License-Identifier: Apache-2.0
// Tests for client-cancel abort tracking in server_queue and split-level abort in ggml_backend_sched.
#include "ggml-backend.h"
#include "ggml.h"
#include "server-queue.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static server_task make_cancel_task(int id, int id_target) {
    server_task t(SERVER_TASK_TYPE_CANCEL);
    t.id        = id;
    t.id_target = id_target;
    return t;
}

static server_task make_completion_task(int id) {
    server_task t(SERVER_TASK_TYPE_COMPLETION);
    t.id = id;
    return t;
}

static void test_queue_cancel_tracking() {
    server_queue q;
    require(!q.has_cancel_or_terminate(), "fresh queue has no cancel or terminate");
    require(!q.should_abort_tasks({ 1 }), "fresh queue does not abort target id 1");
    require(!q.should_abort_tasks({}), "fresh queue does not abort empty batch");
    const uint64_t seq0 = q.cancel_sequence();

    // Unrelated cancel increments sequence & marks pending, but does not abort target id 1.
    q.post(make_cancel_task(q.get_new_id(), 99), true);
    require(q.has_cancel_or_terminate(), "pending cancel flagged");
    const uint64_t seq1 = q.cancel_sequence();
    require(seq1 > seq0, "cancel sequence incremented");
    require(!q.should_abort_tasks({ 1 }), "unrelated cancel does not abort target id 1");

    // Partial cancel of a multi-slot batch must NOT abort the healthy peer task.
    q.post(make_cancel_task(q.get_new_id(), 1), true);
    require(q.should_abort_tasks({ 1 }), "single-slot cancelled task aborts");
    require(!q.should_abort_tasks({ 1, 2 }), "multi-slot batch with uncancelled peer does not abort");

    // Once every task in the batch is cancelled, batch aborts.
    std::vector<server_task> batch_cancels;
    server_task c2(SERVER_TASK_TYPE_CANCEL);
    c2.id_target = 2;
    batch_cancels.push_back(std::move(c2));
    q.post(std::move(batch_cancels), true);
    require(q.should_abort_tasks({ 1, 2 }), "multi-slot batch aborts when all tasks cancelled");

    // Cancelling a pending task removes it without corrupting pending cancel count.
    const int pending_id = q.get_new_id();
    q.post(make_completion_task(pending_id), false);
    q.post(make_cancel_task(q.get_new_id(), pending_id), true);

    // Run start_loop briefly to drain all queued cancel tasks and verify counter drops back to 0.
    std::mutex              mtx;
    std::condition_variable cv;
    bool                    entered_idle = false;
    int                     seen_cancels = 0;
    int                     seen_cmpl    = 0;

    q.on_new_task([&](server_task && task) {
        if (task.type == SERVER_TASK_TYPE_CANCEL) {
            ++seen_cancels;
        } else if (task.type == SERVER_TASK_TYPE_COMPLETION) {
            ++seen_cmpl;
        }
    });
    q.on_update_slots([]() {});
    q.on_idle([&]() {
        std::lock_guard<std::mutex> lock(mtx);
        entered_idle = true;
        cv.notify_one();
    });

    std::thread loop([&]() { q.start_loop(); });
    {
        std::unique_lock<std::mutex> lock(mtx);
        require(cv.wait_for(lock, std::chrono::seconds(5), [&]() { return entered_idle; }),
                "start_loop drained cancels and entered idle");
    }
    require(seen_cancels == 4, "drained all 4 cancel tasks, got " + std::to_string(seen_cancels));
    require(seen_cmpl == 0, "pending completion task was removed on cancel");
    require(!q.has_cancel_or_terminate(), "pending cancel counter returned to 0 after drain");
    require(!q.should_abort_tasks({ 1 }), "no abort after cancel drained");

    // terminate() immediately flags abort for any task set (including empty).
    const uint64_t seq_before_term = q.cancel_sequence();
    q.terminate();
    loop.join();
    require(q.has_cancel_or_terminate(), "terminate sets abort flag");
    require(q.cancel_sequence() > seq_before_term, "terminate increments cancel sequence");
    require(q.should_abort_tasks({ 42 }), "terminate aborts active task");
    require(q.should_abort_tasks({}), "terminate aborts even empty batch");
}

static void test_queue_mid_decode_cancel_wakeup() {
    server_queue q;
    const int    running_id = q.get_new_id();

    std::mutex              mtx;
    std::condition_variable cv;
    bool                    in_decode = false;
    std::atomic<bool>       aborted   { false };

    q.on_new_task([](server_task &&) {});
    q.on_update_slots([&]() {
        if (aborted.load()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            in_decode = true;
            cv.notify_one();
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            if (q.has_cancel_or_terminate() && q.should_abort_tasks({ running_id })) {
                aborted.store(true);
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    q.post(make_completion_task(running_id), false);
    std::thread loop([&]() { q.start_loop(); });

    {
        std::unique_lock<std::mutex> lock(mtx);
        require(cv.wait_for(lock, std::chrono::seconds(5), [&]() { return in_decode; }),
                "loop entered simulated decode");
    }

    q.post(make_cancel_task(q.get_new_id(), running_id), true);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!aborted.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    q.terminate();
    loop.join();

    require(aborted.load(), "mid-decode poll observed concurrent cancel immediately");
}

static void test_sched_abort_callback() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    require(cpu != nullptr, "initialized CPU backend");
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(cpu);

    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, &buft, 1, 256, false, true);
    require(sched != nullptr, "created backend scheduler");

    // Allocate persistent input/output tensors on CPU buffer.
    ggml_init_params p_data = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context *   ctx_d  = ggml_init(p_data);
    ggml_tensor *    a      = ggml_new_tensor_1d(ctx_d, GGML_TYPE_F32, 4);
    ggml_tensor *    b      = ggml_new_tensor_1d(ctx_d, GGML_TYPE_F32, 4);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_d, cpu);
    const float va[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    const float vb[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
    ggml_backend_tensor_set(a, va, 0, sizeof(va));
    ggml_backend_tensor_set(b, vb, 0, sizeof(vb));

    auto build_graph = [&](std::vector<uint8_t> & mem, ggml_context *& ctx_g, ggml_tensor *& out) -> ggml_cgraph * {
        mem.assign(ggml_tensor_overhead() * 16 + ggml_graph_overhead(), 0);
        ggml_init_params pg = { mem.size(), mem.data(), true };
        ctx_g = ggml_init(pg);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        out = ggml_add(ctx_g, a, b);
        ggml_build_forward_expand(gf, out);
        return gf;
    };

    struct abort_state {
        bool should_abort = false;
        int  calls        = 0;
    } st;
    auto cb = [](void * data) -> bool {
        auto * s = static_cast<abort_state *>(data);
        ++s->calls;
        return s->should_abort;
    };
    ggml_backend_sched_set_abort_callback(sched, cb, &st);

    // 1. Aborted run returns GGML_STATUS_ABORTED.
    {
        st.should_abort = true;
        st.calls        = 0;
        std::vector<uint8_t> mem;
        ggml_context *       ctx_g = nullptr;
        ggml_tensor *        out   = nullptr;
        ggml_cgraph *        gf    = build_graph(mem, ctx_g, out);
        require(ggml_backend_sched_alloc_graph(sched, gf), "alloc graph for abort test");
        const ggml_status ec = ggml_backend_sched_graph_compute_async(sched, gf);
        require(ec == GGML_STATUS_ABORTED, "expected GGML_STATUS_ABORTED, got " + std::to_string((int) ec));
        require(st.calls >= 1, "abort callback invoked during split compute");
        ggml_backend_sched_synchronize(sched);
        ggml_backend_sched_reset(sched);
        ggml_free(ctx_g);
    }

    // 2. Subsequent run after clearing abort succeeds with exact output.
    {
        st.should_abort = false;
        st.calls        = 0;
        std::vector<uint8_t> mem;
        ggml_context *       ctx_g = nullptr;
        ggml_tensor *        out   = nullptr;
        ggml_cgraph *        gf    = build_graph(mem, ctx_g, out);
        require(ggml_backend_sched_alloc_graph(sched, gf), "alloc graph for recovery test");
        const ggml_status ec = ggml_backend_sched_graph_compute_async(sched, gf);
        require(ec == GGML_STATUS_SUCCESS, "expected GGML_STATUS_SUCCESS after abort, got " + std::to_string((int) ec));
        ggml_backend_sched_synchronize(sched);
        float got[4] = {};
        ggml_backend_tensor_get(out, got, 0, sizeof(got));
        for (int i = 0; i < 4; ++i) {
            require(std::fabs(got[i] - (va[i] + vb[i])) < 1e-5f, "exact recovery output at " + std::to_string(i));
        }
        ggml_backend_sched_reset(sched);
        ggml_free(ctx_g);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx_d);
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
}

int main() {
    try {
        test_queue_cancel_tracking();
        test_queue_mid_decode_cancel_wakeup();
        test_sched_abort_callback();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
