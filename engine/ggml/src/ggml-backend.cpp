// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <condition_variable>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <dlfcn.h>
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));
        return size;
    }
    return ggml_nbytes(tensor);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

bool ggml_backend_buft_is_host_accessible(ggml_backend_buffer_type_t buft) {
    if (buft == NULL) {
        return false;
    }
    if (ggml_backend_buft_is_host(buft)) {
        return true;
    }
    if (buft->device == NULL || buft->device->reg == NULL) {
        return false;
    }
    typedef bool (*ggml_backend_buft_is_host_accessible_fn)(ggml_backend_buffer_type_t);
    auto fn = (ggml_backend_buft_is_host_accessible_fn)
        ggml_backend_reg_get_proc_address(buft->device->reg, "ggml_backend_buft_is_host_accessible");
    return fn != NULL && fn(buft);
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

bool ggml_backend_buffer_is_host_accessible(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return false;
    }
    return ggml_backend_buft_is_host_accessible(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    if (buffer->iface.set_usage != NULL) {
        buffer->iface.set_usage(buffer, usage);
    }

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

bool ggml_backend_tensor_is_ssd_kv(const struct ggml_tensor * tensor) {
    if (!tensor) {
        return false;
    }
    const ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    return buffer && buffer->usage == GGML_BACKEND_BUFFER_USAGE_SSD_KV;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    GGML_ASSERT(buf->iface.memset_tensor != NULL && "memset not implemented by backend buffer");

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    if (device->iface.buffer_from_host_ptr == NULL) {
        return NULL;
    }
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

size_t ggml_backend_dev_shader_tensor_limit(ggml_backend_dev_t device) {
    if (device == NULL || ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return SIZE_MAX;
    }
    size_t meta_limit = SIZE_MAX;
    if (ggml_backend_meta_dev_shader_tensor_limit(device, &meta_limit)) {
        return meta_limit;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(device);
    if (reg == NULL) {
        return SIZE_MAX;
    }
    auto * limit_fn = (ggml_backend_dev_shader_tensor_limit_t)
        ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_DEV_SHADER_TENSOR_LIMIT_PROC_NAME);
    return limit_fn != NULL ? limit_fn(device) : SIZE_MAX;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_usage       = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor * inputs[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_inputs;
    int n_zero_copy;
    bool has_compute;
    bool has_foreign_src;
    bool overlap_next; // CPU split whose immediately following GPU split is independent and can run concurrently
    uint32_t wait_backend_mask; // bitmask of backends that must be synchronized before this split executes
    // graph view of this split
    struct ggml_cgraph graph;
};

static_assert(GGML_SCHED_MAX_BACKENDS <= 32, "wait_backend_mask requires GGML_SCHED_MAX_BACKENDS <= 32");

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;
    bool is_split; // source pointers already borrow this scheduler's copy metadata
    bool auto_reserve; // explicit per-context fallback policy; default true
    struct ggml_cgraph * prepared_graph;
    uint64_t prepared_uid;
    bool prepared_reserved;
    bool prepared_needs_realloc[GGML_SCHED_MAX_BACKENDS];
    // the first pre-allocated tensor the last split could not place: no backend of its buffer runs its op
    const struct ggml_tensor * unplaceable;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_stage_h2d_fn stage_h2d[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids;       // [hash_set.size]
    int                 * hv_tensor_alloc_backend_ids; // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;            // [hash_set.size][n_backends][n_copies]

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]
    size_t backend_ids_size;     // the four arrays' length, grown with the graph copy (split_graph)

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_tensor * graph_inputs[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_graph_inputs;

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_abort_callback abort_callback;
    void * abort_callback_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;
    bool cpu_gpu_overlap;
    bool uma_input_zero_copy;
    const struct ggml_backend_sched_ssd_hooks * ssd_hooks;
    void * ssd_userdata;

    // the streamed weights of the split graph (ggml_backend_sched_ssd_hooks) in the order the splits copy them: the
    // weights, their copies, the last split that reads each copy, and whether the runtime placed the copies
    const struct ggml_tensor ** stream_weights;
    struct ggml_tensor ** stream_copies;
    int * stream_last_split;
    int n_stream;
    int stream_capacity;
    bool stream_placed;
    int stream_cursor; // the item the next copy is expected to be

    struct ggml_backend_sched_kv_state * kv_stream;

    int debug;
    char (* debug_causes)[64];

    // used for debugging graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int debug_realloc;
    int debug_graph_size;
    int debug_prev_graph_size;
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_alloc_backend_id(tensor) sched->hv_tensor_alloc_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static bool ggml_backend_sched_buffer_eligible(ggml_backend_t backend, ggml_backend_buffer_t buffer) {
    // Even a shared-memory GPU stages these views in its normal device buffers.
    return buffer->usage != GGML_BACKEND_BUFFER_USAGE_SSD_KV ||
        ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_sched_buffer_eligible(sched->backends[i], buffer) &&
            ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#define SET_CAUSE(node, ...) do { \
    if (sched->debug_causes != nullptr) { \
        snprintf(sched->debug_causes[hash_id(node)], sizeof(sched->debug_causes[0]), __VA_ARGS__); \
    } \
} while (0)
#define GET_CAUSE(node) (sched->debug_causes != nullptr ? sched->debug_causes[hash_id(node)] : "")

static int ggml_backend_sched_backend_from_non_weight_src(
        ggml_backend_sched_t sched,
        ggml_tensor * tensor,
        int max_backend_id);

// A streamed weight (ggml_backend_sched_ssd_hooks): a matrix in host memory (a mapped, plain or pinned host buffer)
// that the runtime streams to the GPU, whose matrix products run there at any batch size, its bytes copied in for each
// graph. t is the weight or a view of all of it (a reshape); the weight when it is streamed, else nullptr.
static const struct ggml_tensor * ggml_backend_sched_stream_home(ggml_backend_sched_t sched, const struct ggml_tensor * t) {
    if (sched->ssd_hooks == NULL) {
        return nullptr;
    }
    const struct ggml_tensor * w = t->view_src ? t->view_src : t;
    if (w->buffer == NULL || ggml_n_dims(w) > 2 ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_backend_buffer_is_host(w->buffer) ||
            (t != w && (t->view_offs != 0 || ggml_nbytes(t) != ggml_nbytes(w) || !ggml_is_contiguous(t)))) {
        return nullptr;
    }
    return sched->ssd_hooks->stream_home(sched->ssd_userdata, w) ? w : nullptr;
}

// the item of a placed copy of a streamed weight, -1 for any other tensor; the splits copy the items in order
static int ggml_backend_sched_stream_item(ggml_backend_sched_t sched, const struct ggml_tensor * copy) {
    if (!sched->stream_placed) {
        return -1;
    }
    for (int k = 0; k < sched->n_stream; k++) {
        const int item = (sched->stream_cursor + k) % sched->n_stream;
        if (sched->stream_copies[item] == copy) {
            sched->stream_cursor = (item + 1) % sched->n_stream;
            return item;
        }
    }
    return -1;
}

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend: the graph cannot be placed as it
        // is. The split stops there and its caller refuses the graph, as one that gets no memory (a backend refuses an
        // op whose tensors outgrow what its kernels address, and the same graph over fewer tokens may run)
        if (sched->unplaceable == NULL) {
            sched->unplaceable = tensor;
        }
        return -1;
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const struct ggml_tensor * src = tensor->src[i];
        if (src == NULL) {
            continue;
        }
        // a streamed weight (or a reshape of one): its matrix product runs on a GPU at any batch size, the one its
        // activations are on (the layer's) when that one supports it, else the first that does
        if (tensor->op == GGML_OP_MUL_MAT && i == 0 && ggml_backend_sched_stream_home(sched, src) != nullptr) {
            ggml_tensor * x = tensor->src[1];
            int b = x ? tensor_backend_id(x) : -1;
            if (b == -1 && x && x->view_src) {
                b = tensor_backend_id(x->view_src);
            }
            if (b < 0 || b >= sched->n_backends - 1 || !ggml_backend_supports_op(sched->backends[b], tensor)) {
                for (b = 0; b < sched->n_backends - 1; b++) {
                    if (ggml_backend_supports_op(sched->backends[b], tensor)) {
                        break;
                    }
                }
            }
            if (b < sched->n_backends - 1) {
                SET_CAUSE(tensor, "1.drv");
                return b;
            }
        }
        // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
        // not an ideal solution
        if (tensor->op != GGML_OP_ROPE && src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
            // check if a backend with higher prio wants to offload the op
            if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                const int non_weight_src_backend_id = ggml_backend_sched_backend_from_non_weight_src(sched, tensor, src_backend_id);
                if (non_weight_src_backend_id != -1) {
                    SET_CAUSE(tensor, "1.off-src%d", non_weight_src_backend_id);
                    return non_weight_src_backend_id;
                }
                for (int b = 0; b < src_backend_id; b++) {
                    if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                        SET_CAUSE(tensor, "1.off");
                        return b;
                    }
                }
            }
            SET_CAUSE(tensor, "1.wgt%d", i);
            return src_backend_id;
        }
    }

    // An op that reads what a GPU holds besides weights (the context's KV, recurrent or indexer cache, kept in that
    // GPU's buffer) runs on that GPU, as an op on its weights does. Left to the expansion below, it takes its
    // neighbours' backend: between two CPU nodes (the CPU-run experts of a MoE layer, a row lookup in a host table) it
    // would read the GPU's cache from the CPU, where no other graph of the model runs it. An op the GPU does not support,
    // or on a cache in host memory (whose backend is the CPU's or an accelerator's), is still left to the expansion.
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const struct ggml_tensor * src = tensor->src[i];
        const ggml_backend_buffer_t buffer = src == NULL ? NULL : src->view_src ? src->view_src->buffer : src->buffer;
        if (buffer == NULL || buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }
        const int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
        if (src_backend_id == -1) {
            continue;
        }
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(ggml_backend_get_device(sched->backends[src_backend_id]));
        // Read a mapped KV table on its supported host backend when transferring
        // the gathered rows is cheaper than staging the source view (including its strides).
        if (i == 0 && tensor->op == GGML_OP_GET_ROWS && buffer->usage == GGML_BACKEND_BUFFER_USAGE_SSD_KV &&
                ggml_nbytes(tensor) < ggml_nbytes(src)) {
            SET_CAUSE(tensor, "1.spill_rows");
            return src_backend_id;
        }
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            SET_CAUSE(tensor, "1.cache%d", i);
            return src_backend_id;
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    int active_split = -1;
    int gpu_backend_id = -1;
    if (sched->debug > 2) {
        for (int backend_id = 0; backend_id < sched->n_backends; ++backend_id) {
            if (ggml_backend_dev_type(ggml_backend_get_device(sched->backends[backend_id])) ==
                    GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu_backend_id = backend_id;
                break;
            }
        }
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            active_split = cur_split;
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            if (sched->splits[cur_split].n_zero_copy > 0) {
                GGML_LOG_DEBUG(" (%d zero-copy)", sched->splits[cur_split].n_zero_copy);
            }
            if (sched->splits[cur_split].overlap_next) {
                GGML_LOG_DEBUG(" (overlap_next)");
            }
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (sched->debug > 2) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            ggml_backend_buffer_t node_buffer = node->view_src != nullptr ? node->view_src->buffer : node->buffer;
            const bool gpu_supported = gpu_backend_id >= 0 &&
                ggml_backend_supports_op(sched->backends[gpu_backend_id], node);
            const bool gpu_offload = gpu_backend_id >= 0 &&
                ggml_backend_offload_op(sched->backends[gpu_backend_id], node);
            GGML_LOG_DEBUG(
                "## NODE_FULL\t%llu\t%d\t%d\t%s\t%s\t%s\t%d\t%d\t%zu\t%lld\t%u\t%d\t%s\t%s\n",
                (unsigned long long) graph->uid, i, active_split,
                tensor_backend != nullptr ? ggml_backend_name(tensor_backend) : "NULL",
                GET_CAUSE(node), ggml_op_name(node->op), gpu_supported ? 1 : 0, gpu_offload ? 1 : 0,
                ggml_nbytes(node), (long long) ggml_nelements(node), (unsigned) node->flags,
                ggml_is_view_op(node->op) ? 1 : 0,
                node_buffer != nullptr ? ggml_backend_buffer_name(node_buffer) : "",
                node->name);
            for (int src_index = 0; src_index < GGML_MAX_SRC; ++src_index) {
                ggml_tensor * src = node->src[src_index];
                if (src == nullptr) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                ggml_backend_buffer_t src_buffer = src->view_src != nullptr ? src->view_src->buffer : src->buffer;
                GGML_LOG_DEBUG(
                    "## SRC_FULL\t%llu\t%d\t%d\t%s\t%s\t%zu\t%lld\t%u\t%d\t%s\t%s\n",
                    (unsigned long long) graph->uid, i, src_index,
                    src_backend != nullptr ? ggml_backend_name(src_backend) : "NULL",
                    GET_CAUSE(src), ggml_nbytes(src), (long long) ggml_nelements(src), (unsigned) src->flags,
                    ggml_is_view_op(src->op) ? 1 : 0,
                    src_buffer != nullptr ? ggml_backend_buffer_name(src_buffer) : "",
                    src->name);
            }
        }
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_name(node->op), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static int ggml_backend_sched_backend_from_non_weight_src(
        ggml_backend_sched_t sched,
        ggml_tensor * tensor,
        int max_backend_id) {
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        ggml_tensor * src = tensor->src[i];
        if (src == nullptr) {
            continue;
        }
        ggml_backend_buffer_t src_buffer = src->view_src != nullptr ? src->view_src->buffer : src->buffer;
        if (src_buffer != nullptr && src_buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }

        int src_backend_id = tensor_backend_id(src);
        if (src_backend_id == -1 && src->view_src != nullptr) {
            src_backend_id = tensor_backend_id(src->view_src);
        }
        if (src_backend_id < 0 || src_backend_id >= max_backend_id) {
            continue;
        }
        if (ggml_backend_supports_op(sched->backends[src_backend_id], tensor) &&
                ggml_backend_offload_op(sched->backends[src_backend_id], tensor)) {
            return src_backend_id;
        }
    }
    return -1;
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        if (!ggml_backend_sched_buffer_eligible(sched->backends[backend_id], buf)) {
            return false;
        }
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static ggml_backend_buffer_type_t ggml_backend_sched_tensor_buft(
        ggml_backend_sched_t sched, struct ggml_tensor * t, int * out_alloc_backend_id = nullptr) {
    struct ggml_tensor * base = t->view_src ? t->view_src : t;
    if (base->buffer != NULL) {
        if (out_alloc_backend_id != nullptr) {
            *out_alloc_backend_id = -1;
        }
        return base->buffer->buft;
    }
    int alloc_id = tensor_alloc_backend_id(base);
    if (alloc_id == -1) {
        alloc_id = tensor_backend_id(base);
    }
    if (out_alloc_backend_id != nullptr) {
        *out_alloc_backend_id = alloc_id;
    }
    return alloc_id != -1 ? sched->bufts[alloc_id] : NULL;
}

// Whether backend_id can read tensor `src` directly in place without allocating an input_cpy.
// This covers native buffer support (including host tensors placed in a UMA GPU's shared compute buffer
// by pass 4c) as well as host backends directly reading tensors in host-accessible unified-memory buffers.
static bool ggml_backend_sched_can_read_in_place(
        ggml_backend_sched_t sched, struct ggml_tensor * src, int backend_id) {
    const struct ggml_tensor * base = src->view_src ? src->view_src : src;
    if (base->buffer != NULL && !ggml_backend_sched_buffer_eligible(sched->backends[backend_id], base->buffer)) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_sched_tensor_buft(sched, src);
    if (buft == NULL) {
        return false;
    }
    if (ggml_backend_supports_buft(sched->backends[backend_id], buft)) {
        return true;
    }
    if (ggml_backend_buft_is_host(sched->bufts[backend_id]) &&
        ggml_backend_buft_is_host_accessible(buft)) {
        if (base->buffer != NULL &&
            (((uintptr_t) base->data % TENSOR_ALIGNMENT) != 0 ||
             ggml_backend_buft_get_alignment(buft) < TENSOR_ALIGNMENT)) {
            return false;
        }
        return true;
    }
    return false;
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// a GPU split reads a copy of a streamed weight: the copy is an item (the first split that reads it copies it), and
// the split is the last to read it so far
static void ggml_backend_sched_stream_read(ggml_backend_sched_t sched, struct ggml_tensor * copy, int split_id) {
    for (int k = sched->n_stream - 1; k >= 0; k--) {
        if (sched->stream_copies[k] == copy) {
            sched->stream_last_split[k] = split_id;
            return;
        }
    }
    if (sched->n_stream == sched->stream_capacity) {
        sched->stream_capacity = sched->stream_capacity ? 2*sched->stream_capacity : 64;
        sched->stream_weights = (const struct ggml_tensor **) realloc(sched->stream_weights,
            sched->stream_capacity * sizeof(sched->stream_weights[0]));
        sched->stream_copies = (struct ggml_tensor **) realloc(sched->stream_copies,
            sched->stream_capacity * sizeof(sched->stream_copies[0]));
        sched->stream_last_split = (int *) realloc(sched->stream_last_split,
            sched->stream_capacity * sizeof(sched->stream_last_split[0]));
        GGML_ASSERT(sched->stream_weights && sched->stream_copies && sched->stream_last_split);
    }
    sched->stream_weights[sched->n_stream] = nullptr; // set once the splits are known
    sched->stream_copies[sched->n_stream] = copy;
    sched->stream_last_split[sched->n_stream] = split_id;
    sched->n_stream++;
}

//
// Cross-backend async layer-ahead spilled KV cache streaming
//

struct ggml_sched_kv_writer_ref {
    struct ggml_tensor * node = nullptr;
    int split_id = -1;
    bool is_set_rows = false;
};

struct ggml_sched_kv_item {
    struct ggml_tensor * input     = nullptr;
    struct ggml_tensor * input_cpy = nullptr;
    struct ggml_tensor * root_base = nullptr;
    size_t slot_offset       = 0;
    size_t nbytes            = 0;
    size_t direct_read_bytes = 0; // <= nbytes; trimmed before deferred dirty tail on non-Windows O_DIRECT/F_NOCACHE
    std::vector<ggml_sched_kv_writer_ref> all_writers;
    std::vector<struct ggml_tensor *> patch_writers;
    std::vector<std::pair<size_t, size_t>> pending_patches;
};

struct ggml_sched_kv_group {
    int copy_split          = -1;
    int last_split          = -1;
    int slot                = 0;
    int ready_after_split   = -1;
    int latest_writer_split = -1;
    size_t total_bytes      = 0;
    std::vector<ggml_sched_kv_item> items;

    // Per-pass runtime state protected by ggml_sched_kv_backend::mtx.
    bool host_read_done = false;
    bool submitted      = false;
    bool skipped_reuse  = false;
    uint64_t ready_token = 0;
};

struct ggml_sched_kv_resident {
    const void * src_ptr            = nullptr;
    size_t slot_offset              = 0;
    size_t nbytes                   = 0;
    size_t direct_read_bytes        = 0;
    const struct ggml_tensor * root_base = nullptr;
};

struct ggml_sched_kv_slot {
    uint64_t release_token        = 0;
    uint64_t release_seq          = 0;
    uint64_t consumed_release_seq = 0;
    int owner_group               = -1;
    int resident_through_split    = -1;
    std::vector<ggml_sched_kv_resident> resident;
};

struct ggml_sched_kv_patch_capture {
    int group_idx = -1;
    int item_idx  = -1;
    struct ggml_tensor * writer = nullptr;
};

static constexpr int    GGML_SCHED_KV_DIRECT_STAGE_SLOTS     = 3;            // triple-buffered staging when layer <= 32 MiB
static constexpr size_t GGML_SCHED_KV_DIRECT_STAGE_ALIGN     = 65536u;       // 64 KiB for O_DIRECT / Apple 16 KiB / Win64 pages
static constexpr size_t GGML_SCHED_KV_DIRECT_STAGE_MAX       = 64ULL << 20;  // 64 MiB cap per host staging slot
static constexpr size_t GGML_SCHED_KV_DIRECT_STAGE_3SLOT_MAX = 32ULL << 20;  // keep total staging <= 96 MiB when using 3 slots
static constexpr size_t GGML_SCHED_KV_DIRECT_CHUNK_BYTES     = 16ULL << 20;  // 16 MiB chunk fallback for items > 64 MiB
static constexpr size_t GGML_SCHED_KV_DIRECT_TAIL_TRIM_MAX   = 512ULL << 10; // max trailing window served via patch_h2d on POSIX

struct ggml_sched_kv_stage_buf {
    void *                ptr                 = nullptr;
    size_t                cap                 = 0;
    uint64_t              pending_ready_token = 0;
    bool                  pinned              = false;
    ggml_backend_buffer_t         host_buf = nullptr;
    ggml_backend_dev_t            pin_dev  = nullptr;
    ggml_backend_kv_unpin_host_fn unpin_fn = nullptr;

    ggml_sched_kv_stage_buf() = default;
    ~ggml_sched_kv_stage_buf() { release(); }
    ggml_sched_kv_stage_buf(const ggml_sched_kv_stage_buf &) = delete;
    ggml_sched_kv_stage_buf & operator=(const ggml_sched_kv_stage_buf &) = delete;
    ggml_sched_kv_stage_buf(ggml_sched_kv_stage_buf && other) noexcept { move_from(other); }
    ggml_sched_kv_stage_buf & operator=(ggml_sched_kv_stage_buf && other) noexcept {
        move_from(other);
        return *this;
    }

    void move_from(ggml_sched_kv_stage_buf & other) noexcept {
        if (this == &other) {
            return;
        }
        release();
        ptr                 = other.ptr;
        cap                 = other.cap;
        pending_ready_token = 0;
        pinned              = other.pinned;
        host_buf            = other.host_buf;
        pin_dev             = other.pin_dev;
        unpin_fn            = other.unpin_fn;
        other.ptr                 = nullptr;
        other.cap                 = 0;
        other.pending_ready_token = 0;
        other.pinned              = false;
        other.host_buf            = nullptr;
        other.pin_dev             = nullptr;
        other.unpin_fn            = nullptr;
    }

    bool unpin(size_t align = GGML_SCHED_KV_DIRECT_STAGE_ALIGN) noexcept {
        if (host_buf) {
            if (!pinned) {
                return true;
            }
            const size_t a = std::max<size_t>(align, size_t(4096));
            void * pageable = alloc_aligned(cap, a);
            if (!pageable) {
                return false;
            }
            if (ptr && cap > 0) {
                memcpy(pageable, ptr, cap);
            }
            ggml_backend_buffer_free(host_buf);
            host_buf = nullptr;
            ptr      = pageable;
            pinned   = false;
            return true;
        }
        if (pinned && ptr && unpin_fn && pin_dev) {
            unpin_fn(pin_dev, ptr);
        }
        pinned   = false;
        pin_dev  = nullptr;
        unpin_fn = nullptr;
        return true;
    }

    void release() noexcept {
        if (host_buf) {
            ggml_backend_buffer_free(host_buf);
            host_buf            = nullptr;
            ptr                 = nullptr;
            cap                 = 0;
            pending_ready_token = 0;
            pinned              = false;
            pin_dev             = nullptr;
            unpin_fn            = nullptr;
            return;
        }
        if (!ptr) {
            return;
        }
        (void) unpin();
#ifdef _WIN32
        _aligned_free(ptr);
#else
        free(ptr);
#endif
        ptr                 = nullptr;
        cap                 = 0;
        pending_ready_token = 0;
    }

    static void * alloc_aligned(size_t bytes, size_t align) noexcept {
        void * p = nullptr;
#ifdef _WIN32
        p = _aligned_malloc(bytes, align);
#else
        if (posix_memalign(&p, align, bytes) != 0) {
            p = nullptr;
        }
#endif
        return p;
    }

    bool ensure(size_t need_bytes, size_t align,
                ggml_backend_dev_t dev = nullptr,
                ggml_backend_kv_pin_host_fn pin_fn = nullptr,
                ggml_backend_kv_unpin_host_fn unpin_cb = nullptr,
                ggml_backend_buffer_type_t host_buft = nullptr,
                size_t min_prev_cap = 0,
                size_t host_init_hint = 0) noexcept {
        if (need_bytes == 0) {
            return true;
        }
        const size_t a = std::max<size_t>(align, size_t(4096));
        if (need_bytes > std::numeric_limits<size_t>::max() - a) {
            return false;
        }
        const size_t padded = (need_bytes + a - 1u) & ~(a - 1u);
        if (ptr && cap >= padded) {
            return true;
        }
        // Grow geometrically once allocated (including across cached scheduler rebuilds) so
        // multi-ubatch prefill does not re-pin on every ubatch. Clamp 3-slot growth at 32 MiB
        // while padded <= 32 MiB so total staging stays <= 96 MiB.
        size_t target = padded;
        const size_t base_cap = ptr ? cap : min_prev_cap;
        const size_t growth_cap = (padded <= GGML_SCHED_KV_DIRECT_STAGE_3SLOT_MAX)
            ? GGML_SCHED_KV_DIRECT_STAGE_3SLOT_MAX
            : GGML_SCHED_KV_DIRECT_STAGE_MAX;
        if (base_cap > 0 && padded <= growth_cap && base_cap < growth_cap) {
            const size_t doubled = base_cap <= (growth_cap / 2u)
                ? (base_cap * 2u)
                : growth_cap;
            const size_t grown = std::max(padded, doubled);
            target = std::min<size_t>(growth_cap, (grown + a - 1u) & ~(a - 1u));
        } else if (host_buft && !ptr && min_prev_cap == 0 &&
                   padded <= GGML_SCHED_KV_DIRECT_STAGE_3SLOT_MAX && host_init_hint > target) {
            // On driver-owned pinned host buffers (Windows WDDM CUDA_Host / ROCm_Host),
            // cudaFreeHost synchronizes against active GPU queues (~8-9 ms/call). Size the
            // initial slot from the backing SSD KV tensor capacity (capped at 32 MiB for 3-slot
            // triple buffering) so cold prefill avoids stepped mid-prefill cudaFreeHost churn.
            const size_t capped_hint = std::min<size_t>(host_init_hint, GGML_SCHED_KV_DIRECT_STAGE_3SLOT_MAX);
            target = (capped_hint + a - 1u) & ~(a - 1u);
        }
        size_t alloc_sz = target;
        if (host_buft) {
            // Release any undersized driver-owned pinned buffer first so we do not transiently
            // hold old + new pinned allocations simultaneously on tight-RAM hosts.
            if (host_buf) {
                release();
            }
            auto try_alloc_host = [&](size_t sz) noexcept -> ggml_backend_buffer_t {
                if (sz > std::numeric_limits<size_t>::max() - a) {
                    return nullptr;
                }
                ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(host_buft, sz + a);
                if (buf && !ggml_backend_buffer_get_base(buf)) {
                    ggml_backend_buffer_free(buf);
                    return nullptr;
                }
                return buf;
            };
            ggml_backend_buffer_t next_buf = try_alloc_host(alloc_sz);
            if (alloc_sz > padded && (!next_buf || ggml_backend_buffer_get_type(next_buf) != host_buft)) {
                if (next_buf) {
                    ggml_backend_buffer_free(next_buf);
                }
                alloc_sz = padded;
                next_buf = try_alloc_host(alloc_sz);
            }
            if (next_buf) {
                const uintptr_t raw = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(next_buf));
                const uintptr_t aligned = (raw + a - 1u) & ~uintptr_t(a - 1u);
                const bool is_pinned = (ggml_backend_buffer_get_type(next_buf) == host_buft);
                release();
                host_buf = next_buf;
                ptr      = reinterpret_cast<void *>(aligned);
                cap      = alloc_sz;
                pinned   = is_pinned;
                return true;
            }
            alloc_sz = target;
        }
        void * next = alloc_aligned(alloc_sz, a);
        if (!next && alloc_sz > padded) {
            alloc_sz = padded;
            next = alloc_aligned(alloc_sz, a);
        }
        if (!next) {
            return false;
        }
        release();
        ptr = next;
        cap = alloc_sz;
        if (dev && pin_fn && unpin_cb) {
            if (pin_fn(dev, ptr, cap)) {
                pinned   = true;
                pin_dev  = dev;
                unpin_fn = unpin_cb;
            }
        }
        return true;
    }
};

struct ggml_sched_kv_cached_stages {
    ggml_backend_dev_t      dev = nullptr;
    ggml_sched_kv_stage_buf slots[GGML_SCHED_KV_DIRECT_STAGE_SLOTS];
    bool                    pin_disabled = false;
};

struct ggml_backend_kv_stage_cache {
    std::mutex mtx;
    std::vector<ggml_sched_kv_cached_stages> entries;
};

static bool ggml_sched_kv_stage_cache_take(
        ggml_backend_kv_stage_cache * cache,
        ggml_backend_dev_t dev,
        int stage_idx,
        size_t padded,
        bool want_host_buft,
        ggml_backend_buffer_type_t host_buft,
        bool want_pin_fn,
        ggml_backend_kv_unpin_host_fn unpin_fn,
        ggml_sched_kv_stage_buf & out_buf,
        bool & out_pin_disabled,
        size_t & out_prev_cap) noexcept {
    out_pin_disabled = false;
    out_prev_cap     = 0;
    if (!cache || !dev) {
        return false;
    }
    ggml_sched_kv_stage_buf cand;
    {
        std::lock_guard<std::mutex> lock(cache->mtx);
        ggml_sched_kv_cached_stages * entry = nullptr;
        for (auto & e : cache->entries) {
            if (e.dev == dev) {
                entry = &e;
                break;
            }
        }
        if (!entry) {
            return false;
        }
        out_pin_disabled = entry->pin_disabled;
        int best = -1;
        if (stage_idx >= 0 && stage_idx < GGML_SCHED_KV_DIRECT_STAGE_SLOTS &&
            entry->slots[stage_idx].ptr && entry->slots[stage_idx].cap >= padded) {
            best = stage_idx;
        }
        if (best < 0) {
            for (int p = 0; p < GGML_SCHED_KV_DIRECT_STAGE_SLOTS; ++p) {
                if (entry->slots[p].ptr && entry->slots[p].cap >= padded &&
                    (best < 0 || entry->slots[p].cap > entry->slots[best].cap)) {
                    best = p;
                }
            }
        }
        if (best < 0 && stage_idx >= 0 && stage_idx < GGML_SCHED_KV_DIRECT_STAGE_SLOTS &&
            entry->slots[stage_idx].ptr) {
            best = stage_idx;
        }
        if (best < 0) {
            for (int p = 0; p < GGML_SCHED_KV_DIRECT_STAGE_SLOTS; ++p) {
                if (entry->slots[p].ptr &&
                    (best < 0 || entry->slots[p].cap > entry->slots[best].cap)) {
                    best = p;
                }
            }
        }
        if (best >= 0) {
            cand.move_from(entry->slots[best]);
        }
    }
    if (!cand.ptr) {
        return false;
    }
    const bool eff_host_buft = want_host_buft && !out_pin_disabled && host_buft != nullptr;
    const bool eff_pin_fn    = want_pin_fn && !out_pin_disabled && unpin_fn != nullptr;
    bool compat = false;
    if (eff_host_buft) {
        compat = cand.host_buf != nullptr && cand.pinned &&
                 ggml_backend_buffer_get_type(cand.host_buf) == host_buft;
    } else if (eff_pin_fn) {
        compat = cand.host_buf == nullptr && cand.pinned &&
                 cand.pin_dev == dev && cand.unpin_fn == unpin_fn;
    } else {
        compat = !cand.pinned;
    }
    if (compat && cand.cap >= padded) {
        out_buf.move_from(cand);
        return true;
    }
    out_prev_cap = cand.cap;
    cand.release();
    return false;
}

struct ggml_sched_kv_dirty_span {
    const void * ptr   = nullptr;
    size_t       bytes = 0;
};

struct ggml_sched_kv_backend {
    const struct ggml_backend_kv_stream_i * api = nullptr;
    void * stream_ctx = nullptr;
    bool probed       = false;
    ggml_backend_dev_t            dev             = nullptr;
    ggml_backend_buffer_type_t    stage_host_buft = nullptr;
    ggml_backend_kv_stage_cache * stage_cache     = nullptr;
    ggml_backend_kv_pin_host_fn   pin_fn          = nullptr;
    ggml_backend_kv_unpin_host_fn unpin_fn        = nullptr;
    bool                          pin_disabled    = false;
    bool                          pin_logged      = false;

    struct ggml_backend_kv_direct_reader direct_reader = {};
    ggml_sched_kv_stage_buf direct_stage[GGML_SCHED_KV_DIRECT_STAGE_SLOTS];
    bool pass_pre_flushed = false;
    bool pending_flush_active      = false;
    bool pending_flush_force_all   = false;
    bool pending_flush_check_clean = false;
    std::vector<std::pair<uintptr_t, uintptr_t>> pending_flush_intervals;
    std::atomic<bool> pass_flush_failed{false};
    std::atomic<bool> pass_mmap_fallback{false};

    ggml_backend_buffer_t ring_buf = nullptr;
    size_t ring_size               = 0;
    int n_slots                    = 0;
    size_t slot_stride             = 0;
    int prev_bound_n_slots         = 0;
    size_t prev_bound_slot_stride  = 0;
    size_t needed_ring_size        = 0;
    bool ring_bound                = false;
    bool has_ready_after           = false;

    std::vector<ggml_sched_kv_group> groups;
    std::unordered_map<const struct ggml_tensor *, std::pair<int, int>> cpy_map;
    std::unordered_map<int, std::vector<int>> split_patch_wait;
    std::unordered_map<int, std::vector<ggml_sched_kv_patch_capture>> split_patch_capture;
    std::unordered_map<int, std::vector<int>> split_release_groups;
    std::vector<ggml_sched_kv_slot> slots;

    std::mutex mtx;
    std::condition_variable cv;
    std::thread worker;
    bool worker_started = false;
    bool shutdown       = false;
    bool pass_active    = false;
    bool abort_pass     = false;
    bool pass_failed    = false;
    uint64_t pass_gen   = 0;
    int completed_split = -1;
};

struct ggml_backend_sched_kv_state {
    int env_slots = -1; // -1 = auto, 0 = disabled, 1 or 2 = fixed slot count
    ggml_backend_kv_stage_cache * stage_cache = nullptr;
    struct ggml_backend_kv_direct_reader direct_reader = {};
    bool pass_pre_flushed       = false;
    bool pass_already_finished  = false;
    bool has_pending_ssd_writes = false;
    bool pending_writes_unknown = false;
    bool pass_had_unknown_write = false;
    bool pass_cpu_read_ssd      = false;
    bool pass_observed          = false;
    std::vector<ggml_sched_kv_dirty_span> dirty_spans;
    std::vector<std::pair<uintptr_t, uintptr_t>> deferred_dirty_spans; // sorted, disjoint [lo, hi)
    std::vector<std::pair<uintptr_t, uintptr_t>> deferred_evict_spans; // clean tail/gap spans read via patch_h2d
    ggml_sched_kv_backend backends[GGML_SCHED_MAX_BACKENDS];
};

static size_t ggml_sched_kv_os_page_size() {
    static const size_t ps = []() -> size_t {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return std::max<size_t>(info.dwPageSize ? static_cast<size_t>(info.dwPageSize) : 4096u, 4096u);
#elif defined(__linux__) || defined(__APPLE__)
        const long v = sysconf(_SC_PAGESIZE);
        return std::max<size_t>(v > 0 ? static_cast<size_t>(v) : 4096u, 4096u);
#else
        return 4096u;
#endif
    }();
    return ps;
}

static inline bool ggml_sched_kv_uses_direct(
        const ggml_backend_kv_direct_reader & reader, const void * ptr, size_t nbytes) {
    if (!reader.owns_range || !ptr || nbytes == 0 || !reader.owns_range(reader.ctx, ptr, nbytes)) {
        return false;
    }
    return !reader.is_page_cache_allowed || !reader.is_page_cache_allowed(reader.ctx, ptr, nbytes);
}

static void ggml_sched_kv_merge_intervals(std::vector<std::pair<uintptr_t, uintptr_t>> & intervals) {
    if (intervals.size() <= 1) {
        return;
    }
    std::sort(intervals.begin(), intervals.end());
    size_t w = 0;
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= intervals[w].second) {
            intervals[w].second = std::max(intervals[w].second, intervals[i].second);
        } else {
            intervals[++w] = intervals[i];
        }
    }
    intervals.resize(w + 1);
}

static bool ggml_sched_kv_append_dirty_spans(
        const std::vector<ggml_sched_kv_dirty_span> & spans,
        std::vector<std::pair<uintptr_t, uintptr_t>> & dst) {
    for (const auto & sp : spans) {
        if (!sp.ptr || sp.bytes == 0) {
            continue;
        }
        const uintptr_t lo = reinterpret_cast<uintptr_t>(sp.ptr);
        const uintptr_t hi = lo + sp.bytes;
        if (hi < lo) {
            return false;
        }
        dst.emplace_back(lo, hi);
    }
    ggml_sched_kv_merge_intervals(dst);
    return true;
}

static size_t ggml_sched_kv_page_aligned_bytes(
        const std::vector<std::pair<uintptr_t, uintptr_t>> & a,
        const std::vector<std::pair<uintptr_t, uintptr_t>> & b) {
    if (a.empty() && b.empty()) {
        return 0;
    }
    const uintptr_t ps = static_cast<uintptr_t>(ggml_sched_kv_os_page_size());
    const uintptr_t mask = ps - 1u;
    std::vector<std::pair<uintptr_t, uintptr_t>> pages;
    pages.reserve(a.size() + b.size());
    auto push_list = [&](const std::vector<std::pair<uintptr_t, uintptr_t>> & src) {
        for (const auto & iv : src) {
            if (iv.second <= iv.first) {
                continue;
            }
            const uintptr_t lo = iv.first & ~mask;
            const uintptr_t hi = (iv.second <= std::numeric_limits<uintptr_t>::max() - mask)
                ? ((iv.second + mask) & ~mask)
                : iv.second;
            pages.emplace_back(lo, hi);
        }
    };
    push_list(a);
    push_list(b);
    ggml_sched_kv_merge_intervals(pages);
    size_t total = 0;
    for (const auto & iv : pages) {
        const size_t len = static_cast<size_t>(iv.second - iv.first);
        if (len > std::numeric_limits<size_t>::max() - total) {
            return std::numeric_limits<size_t>::max();
        }
        total += len;
    }
    return total;
}

static size_t ggml_sched_kv_align_up(size_t v, size_t align) {
    return align > 1 ? ((v + align - 1) / align) * align : v;
}

static struct ggml_tensor * ggml_sched_kv_root(struct ggml_tensor * t) {
    while (t != NULL && t->view_src != NULL) {
        t = t->view_src;
    }
    return t;
}

static void ggml_sched_kv_madvise_willneed(const void * ptr, size_t len) {
#if defined(__linux__) || defined(__APPLE__)
    if (!ptr || len == 0) {
        return;
    }
    static const size_t page_size = []() -> size_t {
        const long ps = sysconf(_SC_PAGESIZE);
        return ps > 0 ? static_cast<size_t>(ps) : 4096u;
    }();
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t end   = start + len;
    if (end < start) {
        return;
    }
    const uintptr_t aligned_start = (start + page_size - 1) & ~(page_size - 1);
    const uintptr_t aligned_end   = end & ~(page_size - 1);
    if (aligned_end > aligned_start) {
        (void) madvise(reinterpret_cast<void *>(aligned_start), aligned_end - aligned_start, MADV_WILLNEED);
    }
#else
    GGML_UNUSED(ptr);
    GGML_UNUSED(len);
#endif
}

static bool ggml_sched_kv_groups_match_reuse(const ggml_sched_kv_group & prev, const ggml_sched_kv_group & next) {
    if (prev.slot != next.slot || prev.items.size() != next.items.size() ||
        next.latest_writer_split > prev.copy_split) {
        return false;
    }
    for (size_t i = 0; i < prev.items.size(); ++i) {
        if (prev.items[i].input->data != next.items[i].input->data ||
            prev.items[i].slot_offset != next.items[i].slot_offset ||
            prev.items[i].nbytes != next.items[i].nbytes ||
            prev.items[i].root_base != next.items[i].root_base) {
            return false;
        }
    }
    return true;
}

static bool ggml_sched_kv_flush_intervals_reader(
        const struct ggml_backend_kv_direct_reader & reader,
        std::vector<std::pair<uintptr_t, uintptr_t>> & intervals,
        bool evict) {
    if (!reader.flush_ranges) {
        return false;
    }
    if (intervals.empty()) {
        return true;
    }
    try {
        ggml_sched_kv_merge_intervals(intervals);
        std::vector<const void *> ptrs(intervals.size());
        std::vector<size_t>       sizes(intervals.size());
        for (size_t i = 0; i < intervals.size(); ++i) {
            ptrs[i]  = reinterpret_cast<const void *>(intervals[i].first);
            sizes[i] = static_cast<size_t>(intervals[i].second - intervals[i].first);
        }
        return reader.flush_ranges(reader.ctx, ptrs.data(), sizes.data(), ptrs.size(), evict);
    } catch (...) {
        return false;
    }
}

static void ggml_sched_kv_worker_loop(ggml_sched_kv_backend * kv_b) {
    struct kv_prefetch_item {
        bool     is_ssd     = false;
        bool     submitted  = false;
        bool     direct_gpu = false;
        size_t   stage_off  = 0;
        uint64_t token      = 0;
    };
    struct kv_prefetch_state {
        int group_idx = -1;
        int stage_idx = -1; // 0..GGML_SCHED_KV_DIRECT_STAGE_SLOTS-1 when staged in direct_stage, -1 when direct into input_cpy->data
        std::vector<kv_prefetch_item> items;
    };

    uint64_t seen_gen = 0;
    for (;;) {
        std::unique_lock<std::mutex> lock(kv_b->mtx);
        kv_b->cv.wait(lock, [&]() {
            return kv_b->shutdown || (kv_b->pass_active && kv_b->pass_gen != seen_gen);
        });
        if (kv_b->shutdown) {
            if (kv_b->pending_flush_active &&
                (kv_b->pending_flush_force_all || !kv_b->pending_flush_intervals.empty())) {
                kv_b->pass_flush_failed.store(true, std::memory_order_release);
            }
            kv_b->pending_flush_active      = false;
            kv_b->pending_flush_force_all   = false;
            kv_b->pending_flush_check_clean = false;
            kv_b->pending_flush_intervals.clear();
            return;
        }
        seen_gen = kv_b->pass_gen;

        const struct ggml_backend_kv_direct_reader reader = kv_b->direct_reader;
        bool pass_pre_flushed = kv_b->pass_pre_flushed;
        const bool do_pending_flush = kv_b->pending_flush_active;
        const bool pf_force_all     = kv_b->pending_flush_force_all;
        const bool pf_check_clean   = kv_b->pending_flush_check_clean;
        std::vector<std::pair<uintptr_t, uintptr_t>> pf_intervals;
        if (do_pending_flush) {
            pf_intervals.swap(kv_b->pending_flush_intervals);
            kv_b->pending_flush_active      = false;
            kv_b->pending_flush_force_all   = false;
            kv_b->pending_flush_check_clean = false;
        }
        if (do_pending_flush) {
            if (kv_b->abort_pass || kv_b->shutdown) {
                if (pf_force_all || !pf_intervals.empty()) {
                    kv_b->pass_flush_failed.store(true, std::memory_order_release);
                }
                pass_pre_flushed = false;
            } else {
                // Flush the previous pass's dirty SSD KV pages off the main thread so NVMe
                // FlushViewOfFile/FlushFileBuffers (or fdatasync) overlaps with early GPU splits.
                lock.unlock();
                bool pending_ok = true;
                if (pf_force_all) {
                    pending_ok = reader.flush_all_dirty != nullptr &&
                                 reader.flush_all_dirty(reader.ctx, /*force=*/true);
                } else if (!pf_intervals.empty()) {
                    pending_ok = ggml_sched_kv_flush_intervals_reader(reader, pf_intervals, /*evict=*/true);
                    if (!pending_ok && reader.flush_all_dirty != nullptr) {
                        pending_ok = reader.flush_all_dirty(reader.ctx, /*force=*/true);
                    }
                }
                if (pending_ok) {
                    pass_pre_flushed = pf_check_clean && reader.flush_all_dirty != nullptr
                        ? reader.flush_all_dirty(reader.ctx, /*force=*/false)
                        : false;
                } else {
                    kv_b->pass_flush_failed.store(true, std::memory_order_release);
                    pass_pre_flushed = false;
                }
                lock.lock();
            }
        }
        const bool has_reader  = reader.owns_range != nullptr && reader.read_range != nullptr;
        const bool has_async   = has_reader && reader.begin_prefetch != nullptr && reader.wait_prefetch != nullptr;
        const bool host_direct = (kv_b->api->flags & GGML_BACKEND_KV_STREAM_FLAG_HOST_DIRECT) != 0;

        const int n_groups = static_cast<int>(kv_b->groups.size());
        kv_prefetch_state pf;
        int next_stage_hint = 0;

        auto stage_slots_for_bytes = [&](size_t total_staged) -> int {
            return (total_staged <= GGML_SCHED_KV_DIRECT_STAGE_3SLOT_MAX && n_groups >= 3)
                ? GGML_SCHED_KV_DIRECT_STAGE_SLOTS
                : 2;
        };

        auto pick_free_stage = [&](int active_stage, int max_slots) -> int {
            const int cap = std::min(max_slots, GGML_SCHED_KV_DIRECT_STAGE_SLOTS);
            // Prefer a free slot with no pending DMA token so prefetch starts with zero host wait.
            for (int step = 0; step < cap; ++step) {
                const int cand = (next_stage_hint + step) % cap;
                if (cand != active_stage && cand != pf.stage_idx &&
                    kv_b->direct_stage[cand].pending_ready_token == 0) {
                    return cand;
                }
            }
            for (int step = 0; step < cap; ++step) {
                const int cand = (next_stage_hint + step) % cap;
                if (cand != active_stage && cand != pf.stage_idx) {
                    return cand;
                }
            }
            return -1;
        };

        auto group_staged_bytes = [&](int target_g, bool & out_any_ssd, bool & out_fits) -> size_t {
            out_any_ssd = false;
            out_fits = true;
            if (!has_reader || target_g < 0 || target_g >= n_groups) {
                return 0;
            }
            size_t total = 0;
            for (const auto & ti : kv_b->groups[target_g].items) {
                const size_t rb = ti.direct_read_bytes;
                if (rb == 0 || !ggml_sched_kv_uses_direct(reader, ti.input->data, rb)) {
                    continue;
                }
                out_any_ssd = true;
                if (rb > GGML_SCHED_KV_DIRECT_STAGE_MAX ||
                    rb > std::numeric_limits<size_t>::max() - GGML_SCHED_KV_DIRECT_STAGE_ALIGN) {
                    out_fits = false;
                    return 0;
                }
                const size_t padded = ggml_sched_kv_align_up(rb, GGML_SCHED_KV_DIRECT_STAGE_ALIGN);
                if (padded > GGML_SCHED_KV_DIRECT_STAGE_MAX - total) {
                    out_fits = false;
                    return 0;
                }
                total += padded;
            }
            return total;
        };

        auto ensure_stage_ready = [&](int stage_idx) -> bool {
            uint64_t tok = kv_b->direct_stage[stage_idx].pending_ready_token;
            if (tok != 0) {
                kv_b->direct_stage[stage_idx].pending_ready_token = 0;
                if (kv_b->api->wait_host_read && !kv_b->api->wait_host_read(kv_b->stream_ctx, tok)) {
                    return false;
                }
            }
            return true;
        };

        auto group_root_stage_hint = [&](const ggml_sched_kv_group & tg) -> size_t {
            if (!kv_b->stage_host_buft || host_direct || !has_reader) {
                return 0;
            }
            size_t total = 0;
            for (const auto & ti : tg.items) {
                if (!ti.input || !ti.input->data || ti.direct_read_bytes == 0 ||
                    !ggml_sched_kv_uses_direct(reader, ti.input->data, ti.direct_read_bytes)) {
                    continue;
                }
                const struct ggml_tensor * root = ggml_sched_kv_root(ti.input);
                const size_t rn = root ? ggml_nbytes(root) : ti.direct_read_bytes;
                const size_t capped = std::min<size_t>(rn, GGML_SCHED_KV_DIRECT_STAGE_3SLOT_MAX);
                const size_t pad = ggml_sched_kv_align_up(capped, GGML_SCHED_KV_DIRECT_STAGE_ALIGN);
                if (pad >= GGML_SCHED_KV_DIRECT_STAGE_3SLOT_MAX - total) {
                    return GGML_SCHED_KV_DIRECT_STAGE_3SLOT_MAX;
                }
                total += pad;
            }
            return total;
        };

        auto ensure_stage_alloc = [&](int stage_idx, size_t need_bytes, size_t host_init_hint = 0) -> bool {
            if (!ensure_stage_ready(stage_idx)) {
                return false;
            }
            auto & st = kv_b->direct_stage[stage_idx];
            bool reused = false;
            size_t prev_cached_cap = 0;
            if (!st.ptr && need_bytes > 0 && kv_b->stage_cache && kv_b->dev) {
                const size_t a = GGML_SCHED_KV_DIRECT_STAGE_ALIGN;
                if (need_bytes <= std::numeric_limits<size_t>::max() - a) {
                    const size_t padded = (need_bytes + a - 1u) & ~(a - 1u);
                    const bool cand_pin_fn = !host_direct && !kv_b->pin_disabled &&
                                             kv_b->pin_fn != nullptr && kv_b->unpin_fn != nullptr;
                    const bool cand_host_buft = !host_direct && !kv_b->pin_disabled &&
                                                kv_b->stage_host_buft != nullptr;
                    bool cached_pin_disabled = false;
                    reused = ggml_sched_kv_stage_cache_take(
                        kv_b->stage_cache, kv_b->dev, stage_idx, padded,
                        cand_host_buft, kv_b->stage_host_buft,
                        cand_pin_fn, kv_b->unpin_fn,
                        st, cached_pin_disabled, prev_cached_cap);
                    if (cached_pin_disabled) {
                        kv_b->pin_disabled = true;
                    }
                }
            }
            if (!reused) {
                const bool want_pin_fn = !host_direct && !kv_b->pin_disabled &&
                                         kv_b->pin_fn != nullptr && kv_b->unpin_fn != nullptr && kv_b->dev != nullptr;
                const bool want_host_buft = !host_direct && !kv_b->pin_disabled &&
                                            kv_b->stage_host_buft != nullptr;
                if (!st.ensure(need_bytes, GGML_SCHED_KV_DIRECT_STAGE_ALIGN,
                               want_pin_fn ? kv_b->dev : nullptr,
                               want_pin_fn ? kv_b->pin_fn : nullptr,
                               want_pin_fn ? kv_b->unpin_fn : nullptr,
                               want_host_buft ? kv_b->stage_host_buft : nullptr,
                               prev_cached_cap,
                               want_host_buft ? host_init_hint : 0)) {
                    return false;
                }
            }
            if (!kv_b->pin_logged && !host_direct) {
                kv_b->pin_logged = true;
                GGML_LOG_INFO("[ssd_kv_stream] direct_stage pinned=%d bytes=%zu dev=%s%s\n",
                              st.pinned ? 1 : 0, st.cap,
                              kv_b->dev ? ggml_backend_dev_name(kv_b->dev) : "unknown",
                              reused ? " reused=1" : "");
            }
            return true;
        };

        auto disable_stage_pinning = [&](int stage_idx, bool sync_stream_first) -> bool {
            if (stage_idx < 0 || stage_idx >= GGML_SCHED_KV_DIRECT_STAGE_SLOTS ||
                !kv_b->direct_stage[stage_idx].pinned) {
                return false;
            }
            if (sync_stream_first && kv_b->api && kv_b->stream_ctx) {
                kv_b->api->synchronize(kv_b->stream_ctx);
            }
            kv_b->pin_disabled = true;
            if (!kv_b->direct_stage[stage_idx].unpin(GGML_SCHED_KV_DIRECT_STAGE_ALIGN)) {
                return false;
            }
            GGML_LOG_WARN("[ssd_kv_stream] direct_stage read failed while pinned; retrying unpinned\n");
            return true;
        };

        // Must be called with `lock` unlocked.
        auto drain_prefetch = [&]() {
            if (pf.group_idx < 0) {
                return;
            }
            if (reader.wait_prefetch) {
                for (auto & pi : pf.items) {
                    if (pi.submitted && pi.token != 0) {
                        (void) reader.wait_prefetch(reader.ctx, pi.token);
                        pi.token     = 0;
                        pi.submitted = false;
                    }
                }
            }
            pf.items.clear();
            pf.group_idx = -1;
            pf.stage_idx = -1;
        };

        // Must be called with `lock` unlocked.
        auto try_start_prefetch = [&](int target_g, int stage_idx, bool allow_direct_gpu) {
            if (!has_async || pf.group_idx >= 0 || target_g < 0 || target_g >= n_groups) {
                return;
            }
            const auto & tg = kv_b->groups[target_g];
            if (tg.items.empty()) {
                return;
            }
            std::vector<kv_prefetch_item> plan(tg.items.size());
            bool any_ssd = false;
            bool all_direct_ok = allow_direct_gpu;
            size_t total_staged = 0;
            bool fits_stage = true;

            for (size_t i = 0; i < tg.items.size(); ++i) {
                const auto & ti = tg.items[i];
                const size_t rb = ti.direct_read_bytes;
                if (rb == 0 || !ggml_sched_kv_uses_direct(reader, ti.input->data, rb)) {
                    continue;
                }
                plan[i].is_ssd = true;
                any_ssd = true;
                if (!ti.input_cpy || !ti.input_cpy->data) {
                    all_direct_ok = false;
                }
                if (fits_stage) {
                    if (rb > GGML_SCHED_KV_DIRECT_STAGE_MAX ||
                        rb > std::numeric_limits<size_t>::max() - GGML_SCHED_KV_DIRECT_STAGE_ALIGN) {
                        fits_stage = false;
                    } else {
                        const size_t padded = ggml_sched_kv_align_up(rb, GGML_SCHED_KV_DIRECT_STAGE_ALIGN);
                        if (padded > GGML_SCHED_KV_DIRECT_STAGE_MAX - total_staged) {
                            fits_stage = false;
                        } else {
                            plan[i].stage_off = total_staged;
                            total_staged += padded;
                        }
                    }
                }
            }
            if (!any_ssd) {
                return;
            }

            const bool pf_already_flushed = pass_pre_flushed && (tg.ready_after_split < 0);

            if (all_direct_ok) {
                bool any_submitted = false;
                for (size_t i = 0; i < tg.items.size(); ++i) {
                    if (!plan[i].is_ssd) {
                        continue;
                    }
                    const auto & ti = tg.items[i];
                    const uint64_t tok = reader.begin_prefetch(
                        reader.ctx, ti.input->data, ti.input_cpy->data, ti.direct_read_bytes, pf_already_flushed);
                    if (tok != 0) {
                        plan[i].submitted  = true;
                        plan[i].direct_gpu = true;
                        plan[i].token      = tok;
                        any_submitted      = true;
                    }
                }
                if (any_submitted) {
                    pf.group_idx = target_g;
                    pf.stage_idx = -1;
                    pf.items     = std::move(plan);
                }
                return;
            }

            if (!fits_stage || total_staged == 0 || stage_idx < 0 || stage_idx >= GGML_SCHED_KV_DIRECT_STAGE_SLOTS) {
                return;
            }
            const size_t init_hint = (!kv_b->direct_stage[stage_idx].ptr && kv_b->stage_host_buft)
                ? group_root_stage_hint(tg) : 0;
            if (!ensure_stage_alloc(stage_idx, total_staged, init_hint)) {
                return;
            }
            uint8_t * stage_base = static_cast<uint8_t *>(kv_b->direct_stage[stage_idx].ptr);
            bool any_submitted = false;
            for (size_t i = 0; i < tg.items.size(); ++i) {
                if (!plan[i].is_ssd) {
                    continue;
                }
                const auto & ti = tg.items[i];
                const uint64_t tok = reader.begin_prefetch(
                    reader.ctx, ti.input->data, stage_base + plan[i].stage_off, ti.direct_read_bytes, pf_already_flushed);
                if (tok != 0) {
                    plan[i].submitted  = true;
                    plan[i].direct_gpu = false;
                    plan[i].token      = tok;
                    any_submitted      = true;
                }
            }
            if (any_submitted) {
                pf.group_idx = target_g;
                pf.stage_idx = stage_idx;
                pf.items     = std::move(plan);
            }
        };

        // Must be called with `lock` held.
        auto can_direct_prefetch_group_locked = [&](int cur_slot, int target_g) -> bool {
            if (!host_direct || kv_b->n_slots < 2 || target_g < 0 || target_g >= n_groups) {
                return false;
            }
            const auto & tg = kv_b->groups[target_g];
            if (tg.slot == cur_slot || tg.slot < 0 || static_cast<size_t>(tg.slot) >= kv_b->slots.size()) {
                return false;
            }
            const auto & next_sl = kv_b->slots[static_cast<size_t>(tg.slot)];
            return next_sl.owner_group == -1 && next_sl.consumed_release_seq == next_sl.release_seq;
        };

        for (int g = 0; g < n_groups; ++g) {
            if (kv_b->abort_pass || kv_b->shutdown) {
                break;
            }
            auto & grp = kv_b->groups[g];
            auto & sl  = kv_b->slots[static_cast<size_t>(grp.slot)];

            if (grp.ready_after_split >= 0) {
                kv_b->cv.wait(lock, [&]() {
                    return kv_b->shutdown || kv_b->abort_pass ||
                           kv_b->completed_split >= grp.ready_after_split;
                });
                if (kv_b->abort_pass || kv_b->shutdown) {
                    break;
                }
            }

            // Even when ready_after_split prevented prefetching during group g-1, start prefetching
            // group g into host staging while waiting for the GPU ring slot to be released.
            if (has_async && pf.group_idx < 0 && sl.owner_group != -1) {
                lock.unlock();
                bool tmp_any = false, tmp_fits = false;
                const size_t tmp_sz = group_staged_bytes(g, tmp_any, tmp_fits);
                if (tmp_any && tmp_fits && tmp_sz > 0) {
                    const int sidx = pick_free_stage(-1, stage_slots_for_bytes(tmp_sz));
                    if (sidx >= 0) {
                        try_start_prefetch(g, sidx, /*allow_direct_gpu=*/false);
                    }
                }
                lock.lock();
                if (kv_b->abort_pass || kv_b->shutdown) {
                    break;
                }
            }

            kv_b->cv.wait(lock, [&]() {
                return kv_b->shutdown || kv_b->abort_pass || sl.owner_group == -1;
            });
            if (kv_b->abort_pass || kv_b->shutdown) {
                break;
            }

            bool can_reuse = !sl.resident.empty() &&
                             sl.resident.size() == grp.items.size() &&
                             grp.latest_writer_split <= sl.resident_through_split;
            if (can_reuse) {
                for (size_t i = 0; i < grp.items.size(); ++i) {
                    const auto & item = grp.items[i];
                    const auto & res  = sl.resident[i];
                    if (res.src_ptr != item.input->data ||
                        res.slot_offset != item.slot_offset ||
                        res.nbytes != item.nbytes ||
                        res.direct_read_bytes != item.direct_read_bytes ||
                        res.root_base != item.root_base) {
                        can_reuse = false;
                        break;
                    }
                }
            }

            sl.owner_group = g;
            uint64_t rel_tok = 0;
            if (!can_reuse) {
                if (sl.consumed_release_seq != sl.release_seq) {
                    rel_tok = sl.release_token;
                    sl.consumed_release_seq = sl.release_seq;
                }
                sl.resident.clear();
                sl.resident_through_split = -1;
            }
            const bool can_direct_next = can_direct_prefetch_group_locked(grp.slot, g + 1);

            lock.unlock();

            if (pf.group_idx >= 0 && pf.group_idx != g) {
                drain_prefetch();
            }

            bool ok = true;
            uint64_t ready_tok = 0;
            if (can_reuse) {
                if (pf.group_idx == g) {
                    drain_prefetch();
                }
            } else {
                const size_t n_items = grp.items.size();
                std::vector<uint8_t> is_ssd(n_items, 0);
                std::vector<uint8_t> item_ready_in_gpu(n_items, 0);
                std::vector<uint8_t> item_ready_in_stage(n_items, 0);
                std::vector<size_t>  item_stage_off(n_items, 0);
                bool any_ssd = false;
                bool has_oversize_ssd = false;
                int  used_stage = -1;
                int  active_max_slots = 2;
                bool waited_release = false;
                bool issued_stage_copy = false;

                if (has_reader) {
                    for (size_t i = 0; i < n_items; ++i) {
                        const auto & item = grp.items[i];
                        const size_t rb = item.direct_read_bytes;
                        if (rb > 0 && ggml_sched_kv_uses_direct(reader, item.input->data, rb)) {
                            is_ssd[i] = 1;
                            any_ssd   = true;
                            if (rb > GGML_SCHED_KV_DIRECT_STAGE_MAX) {
                                has_oversize_ssd = true;
                            }
                        } else if (rb == 0) {
                            item_ready_in_gpu[i] = 1;
                        }
                    }
                }

                const bool grp_already_flushed = pass_pre_flushed && (grp.ready_after_split < 0);

                auto launch_next_staged_prefetch = [&](int exclude_stage) {
                    if (!has_async || host_direct || pf.group_idx >= 0 || g + 1 >= n_groups) {
                        return;
                    }
                    const auto & next_grp = kv_b->groups[g + 1];
                    if (next_grp.ready_after_split >= 0 || ggml_sched_kv_groups_match_reuse(grp, next_grp)) {
                        return;
                    }
                    bool next_any = false, next_fits = false;
                    const size_t next_sz = group_staged_bytes(g + 1, next_any, next_fits);
                    if (!next_any || !next_fits || next_sz == 0) {
                        return;
                    }
                    const int slots_cap = std::min(active_max_slots, stage_slots_for_bytes(next_sz));
                    const int pf_stage = pick_free_stage(exclude_stage, slots_cap);
                    if (pf_stage >= 0) {
                        try_start_prefetch(g + 1, pf_stage, /*allow_direct_gpu=*/false);
                    }
                };

                // If group g was not prefetched yet on a discrete GPU, kick off group g via async
                // direct I/O first so we can immediately pipeline group g+1 behind it before blocking.
                if (pf.group_idx != g && has_async && any_ssd && !host_direct && !has_oversize_ssd) {
                    bool cur_any = false, cur_fits = false;
                    const size_t cur_sz = group_staged_bytes(g, cur_any, cur_fits);
                    if (cur_any && cur_fits && cur_sz > 0) {
                        active_max_slots = stage_slots_for_bytes(cur_sz);
                        const int sidx = pick_free_stage(-1, active_max_slots);
                        if (sidx >= 0) {
                            try_start_prefetch(g, sidx, /*allow_direct_gpu=*/false);
                        }
                    }
                }

                // Consume an in-flight prefetch for group g first when staged on host: immediately
                // submit group g+1 into another staging slot so NVMe never drains to QD=0 between
                // layers, and overlap each completed item's async H2D DMA with the remaining items.
                if (pf.group_idx == g) {
                    kv_prefetch_state cur_pf = std::move(pf);
                    pf.group_idx = -1;
                    pf.stage_idx = -1;
                    pf.items.clear();

                    if (cur_pf.stage_idx >= 0) {
                        used_stage = cur_pf.stage_idx;
                        {
                            bool cur_any = false, cur_fits = false;
                            const size_t cur_sz = group_staged_bytes(g, cur_any, cur_fits);
                            active_max_slots = (cur_any && cur_fits) ? stage_slots_for_bytes(cur_sz) : 2;
                        }
                        uint8_t * stage_base = static_cast<uint8_t *>(kv_b->direct_stage[used_stage].ptr);

                        // Keep two consecutive groups simultaneously queued in the NVMe ring
                        // before waiting on group g (zero queue-drain bubbles across layers).
                        launch_next_staged_prefetch(used_stage);

                        // On discrete GPUs (CUDA / Vulkan), wait_release chains copy_stream after
                        // compute_stream asynchronously on the device (no CPU block), letting us
                        // overlap item i's H2D DMA (e.g. K) with item i+1's NVMe read (e.g. V).
                        if (!host_direct && rel_tok != 0) {
                            ok = kv_b->api->wait_release(kv_b->stream_ctx, rel_tok);
                            waited_release = true;
                        }

                        // Wait all in-flight prefetches targeting used_stage before any retry/unpin.
                        for (size_t i = 0; i < n_items && i < cur_pf.items.size(); ++i) {
                            auto & pi = cur_pf.items[i];
                            if (!is_ssd[i] || !pi.submitted || pi.token == 0) {
                                continue;
                            }
                            const bool read_ok = reader.wait_prefetch(reader.ctx, pi.token);
                            pi.token     = 0;
                            pi.submitted = false;
                            if (read_ok) {
                                item_ready_in_stage[i] = 1;
                                item_stage_off[i]      = pi.stage_off;
                                if (ok && !host_direct && stage_base != nullptr) {
                                    const auto & item = grp.items[i];
                                    if (kv_b->api->copy_h2d(kv_b->stream_ctx, item.input_cpy, 0,
                                                            stage_base + pi.stage_off, item.direct_read_bytes)) {
                                        item_ready_in_gpu[i] = 1;
                                        issued_stage_copy    = true;
                                    } else {
                                        ok = false;
                                    }
                                }
                            }
                        }
                        if (stage_base != nullptr) {
                            bool any_retry_failed = false;
                            for (size_t i = 0; i < n_items && i < cur_pf.items.size(); ++i) {
                                if (!is_ssd[i] || item_ready_in_stage[i]) {
                                    continue;
                                }
                                const size_t soff = cur_pf.items[i].stage_off;
                                if (reader.read_range(reader.ctx, grp.items[i].input->data,
                                                      stage_base + soff, grp.items[i].direct_read_bytes, grp_already_flushed)) {
                                    item_ready_in_stage[i] = 1;
                                    item_stage_off[i]      = soff;
                                } else {
                                    any_retry_failed = true;
                                }
                            }
                            if (any_retry_failed && disable_stage_pinning(used_stage, issued_stage_copy)) {
                                issued_stage_copy = false;
                                stage_base = static_cast<uint8_t *>(kv_b->direct_stage[used_stage].ptr);
                                for (size_t i = 0; i < n_items && i < cur_pf.items.size(); ++i) {
                                    if (!is_ssd[i] || item_ready_in_stage[i]) {
                                        continue;
                                    }
                                    const size_t soff = cur_pf.items[i].stage_off;
                                    if (reader.read_range(reader.ctx, grp.items[i].input->data,
                                                          stage_base + soff, grp.items[i].direct_read_bytes, grp_already_flushed)) {
                                        item_ready_in_stage[i] = 1;
                                        item_stage_off[i]      = soff;
                                    }
                                }
                            }
                        }
                    } else {
                        // Direct-into-shared-memory prefetch (Metal HOST_DIRECT with idle slot).
                        if (rel_tok != 0) {
                            ok = kv_b->api->wait_release(kv_b->stream_ctx, rel_tok);
                            waited_release = true;
                        }
                        for (size_t i = 0; i < n_items && i < cur_pf.items.size(); ++i) {
                            auto & pi = cur_pf.items[i];
                            if (pi.submitted && pi.token != 0) {
                                const bool read_ok = reader.wait_prefetch(reader.ctx, pi.token);
                                pi.token     = 0;
                                pi.submitted = false;
                                if (read_ok && pi.direct_gpu) {
                                    item_ready_in_gpu[i] = 1;
                                }
                            }
                        }
                    }
                } else if (any_ssd && !host_direct && !has_oversize_ssd) {
                    // Synchronous fallback staging when async prefetch callbacks are unavailable.
                    size_t total_staged = 0;
                    bool fits = true;
                    for (size_t i = 0; i < n_items; ++i) {
                        if (!is_ssd[i]) {
                            continue;
                        }
                        const size_t rb = grp.items[i].direct_read_bytes;
                        if (rb > std::numeric_limits<size_t>::max() - GGML_SCHED_KV_DIRECT_STAGE_ALIGN) {
                            fits = false;
                            break;
                        }
                        const size_t padded = ggml_sched_kv_align_up(rb, GGML_SCHED_KV_DIRECT_STAGE_ALIGN);
                        if (padded > GGML_SCHED_KV_DIRECT_STAGE_MAX - total_staged) {
                            fits = false;
                            break;
                        }
                        item_stage_off[i] = total_staged;
                        total_staged += padded;
                    }
                    active_max_slots = fits ? stage_slots_for_bytes(total_staged) : 2;
                    const int sidx = pick_free_stage(-1, active_max_slots);
                    const size_t sync_hint = (sidx >= 0 && !kv_b->direct_stage[sidx].ptr && kv_b->stage_host_buft)
                        ? group_root_stage_hint(grp) : 0;
                    if (fits && total_staged > 0 && sidx >= 0 && ensure_stage_alloc(sidx, total_staged, sync_hint)) {
                        used_stage = sidx;
                        uint8_t * stage_base = static_cast<uint8_t *>(kv_b->direct_stage[sidx].ptr);
                        bool any_retry_failed = false;
                        for (size_t i = 0; i < n_items; ++i) {
                            if (!is_ssd[i] || item_ready_in_stage[i]) {
                                continue;
                            }
                            if (reader.read_range(reader.ctx, grp.items[i].input->data,
                                                  stage_base + item_stage_off[i], grp.items[i].direct_read_bytes,
                                                  grp_already_flushed)) {
                                item_ready_in_stage[i] = 1;
                            } else {
                                any_retry_failed = true;
                            }
                        }
                        if (any_retry_failed && disable_stage_pinning(sidx, false)) {
                            stage_base = static_cast<uint8_t *>(kv_b->direct_stage[sidx].ptr);
                            for (size_t i = 0; i < n_items; ++i) {
                                if (!is_ssd[i] || item_ready_in_stage[i]) {
                                    continue;
                                }
                                if (reader.read_range(reader.ctx, grp.items[i].input->data,
                                                      stage_base + item_stage_off[i], grp.items[i].direct_read_bytes,
                                                      grp_already_flushed)) {
                                    item_ready_in_stage[i] = 1;
                                }
                            }
                        }
                    }
                }

                if (ok && !waited_release && rel_tok != 0) {
                    ok = kv_b->api->wait_release(kv_b->stream_ctx, rel_tok);
                    waited_release = true;
                }

                // Direct-into-shared-memory fast path for unprefetched SSD items on HOST_DIRECT (Metal).
                if (ok && any_ssd && host_direct) {
                    std::vector<uint64_t> direct_toks(n_items, 0);
                    if (has_async) {
                        for (size_t i = 0; i < n_items; ++i) {
                            if (is_ssd[i] && !item_ready_in_gpu[i] && !item_ready_in_stage[i] &&
                                grp.items[i].input_cpy && grp.items[i].input_cpy->data) {
                                direct_toks[i] = reader.begin_prefetch(
                                    reader.ctx, grp.items[i].input->data,
                                    grp.items[i].input_cpy->data, grp.items[i].direct_read_bytes, grp_already_flushed);
                            }
                        }
                    }
                    for (size_t i = 0; i < n_items; ++i) {
                        if (!is_ssd[i] || item_ready_in_gpu[i] || item_ready_in_stage[i] ||
                            !grp.items[i].input_cpy || !grp.items[i].input_cpy->data) {
                            continue;
                        }
                        bool read_ok = false;
                        if (direct_toks[i] != 0) {
                            read_ok = reader.wait_prefetch(reader.ctx, direct_toks[i]);
                        }
                        if (!read_ok) {
                            read_ok = reader.read_range(
                                reader.ctx, grp.items[i].input->data,
                                grp.items[i].input_cpy->data, grp.items[i].direct_read_bytes, grp_already_flushed);
                        }
                        if (read_ok) {
                            item_ready_in_gpu[i] = 1;
                        }
                    }
                }

                if (ok) {
                    bool any_copy_h2d_needed = false;
                    bool any_chunked_needed  = false;
                    for (size_t i = 0; i < n_items; ++i) {
                        if (!item_ready_in_gpu[i]) {
                            any_copy_h2d_needed = true;
                            if (is_ssd[i] && !item_ready_in_stage[i]) {
                                any_chunked_needed = true;
                            }
                        }
                    }

                    if (g + 1 < n_groups) {
                        const auto & next_grp = kv_b->groups[g + 1];
                        if (next_grp.ready_after_split < 0) {
                            // Never call madvise(MADV_WILLNEED) on SSD-backed ranges (it pollutes OS page cache / UBC).
                            for (const auto & ni : next_grp.items) {
                                const bool owned = has_reader && ni.direct_read_bytes > 0 &&
                                                   ggml_sched_kv_uses_direct(reader, ni.input->data, ni.direct_read_bytes);
                                if (!owned) {
                                    ggml_sched_kv_madvise_willneed(ni.input->data, std::min<size_t>(ni.nbytes, 32ULL << 20));
                                }
                            }
                            // Overlap next group's SSD read with this group's copy_h2d and GPU compute.
                            // For zero-copy HOST_DIRECT groups (no copy_h2d left), launch right after notifying GPU.
                            if (has_async && pf.group_idx < 0 && any_copy_h2d_needed && !any_chunked_needed &&
                                !ggml_sched_kv_groups_match_reuse(grp, next_grp)) {
                                if (can_direct_next) {
                                    try_start_prefetch(g + 1, -1, true);
                                } else {
                                    launch_next_staged_prefetch(used_stage);
                                }
                            }
                        }
                    }

                    int chunk_stage = -1;
                    for (size_t i = 0; i < n_items && ok; ++i) {
                        const auto & item = grp.items[i];
                        if (item_ready_in_gpu[i]) {
                            continue;
                        }
                        if (item_ready_in_stage[i] && used_stage >= 0) {
                            const uint8_t * src = static_cast<const uint8_t *>(kv_b->direct_stage[used_stage].ptr) +
                                                  item_stage_off[i];
                            if (!kv_b->api->copy_h2d(kv_b->stream_ctx, item.input_cpy, 0, src, item.direct_read_bytes)) {
                                ok = false;
                            } else {
                                issued_stage_copy = true;
                            }
                            continue;
                        }
                        if (is_ssd[i]) {
                            // Bounded 16 MiB aligned streaming fallback for > 64 MiB items (or failed bulk staging).
                            const int cs = pick_free_stage(used_stage, 2);
                            const size_t rb = item.direct_read_bytes;
                            const size_t want_bytes = std::min<size_t>(rb, GGML_SCHED_KV_DIRECT_CHUNK_BYTES);
                            if (cs >= 0 && ensure_stage_alloc(cs, want_bytes)) {
                                chunk_stage = cs;
                                void * cbuf = kv_b->direct_stage[cs].ptr;
                                const uint8_t * src_base = static_cast<const uint8_t *>(item.input->data);
                                size_t off = 0;
                                while (off < rb) {
                                    const size_t chunk = std::min<size_t>(rb - off, want_bytes);
                                    bool got = reader.read_range(reader.ctx, src_base + off, cbuf, chunk, grp_already_flushed);
                                    if (!got && disable_stage_pinning(cs, false)) {
                                        cbuf = kv_b->direct_stage[cs].ptr;
                                        got = reader.read_range(reader.ctx, src_base + off, cbuf, chunk, grp_already_flushed);
                                    }
                                    if (!got) {
                                        kv_b->pass_mmap_fallback.store(true, std::memory_order_relaxed);
                                    }
                                    const void * copy_src = got ? static_cast<const void *>(cbuf)
                                                                : static_cast<const void *>(src_base + off);
                                    if (!kv_b->api->copy_h2d(kv_b->stream_ctx, item.input_cpy, off, copy_src, chunk)) {
                                        ok = false;
                                        break;
                                    }
                                    if (got && off + chunk < rb && kv_b->api->wait_host_read) {
                                        const uint64_t mid_tok = kv_b->api->record_ready(kv_b->stream_ctx);
                                        if (mid_tok == 0 || !kv_b->api->wait_host_read(kv_b->stream_ctx, mid_tok)) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    off += chunk;
                                }
                                continue;
                            }
                            kv_b->pass_mmap_fallback.store(true, std::memory_order_relaxed);
                        }
                        // Non-SSD Tier-2 HOST item, or last-resort fallback if direct read / staging allocation failed.
                        if (!kv_b->api->copy_h2d(kv_b->stream_ctx, item.input_cpy, 0, item.input->data, item.direct_read_bytes)) {
                            ok = false;
                        }
                    }

                    if (ok) {
                        ready_tok = kv_b->api->record_ready(kv_b->stream_ctx);
                        if (ready_tok == 0) {
                            ok = false;
                        } else if (kv_b->api->wait_host_read) {
                            if (used_stage >= 0 && issued_stage_copy) {
                                kv_b->direct_stage[used_stage].pending_ready_token = ready_tok;
                            }
                            if (chunk_stage >= 0) {
                                kv_b->direct_stage[chunk_stage].pending_ready_token = ready_tok;
                            }
                        }
                    }
                    if (used_stage >= 0) {
                        next_stage_hint = (used_stage + 1) % active_max_slots;
                    } else if (chunk_stage >= 0) {
                        next_stage_hint = (chunk_stage + 1) % active_max_slots;
                    }
                }

                if (!ok) {
                    drain_prefetch();
                }
            }

            lock.lock();
            if (!ok) {
                kv_b->pass_failed  = true;
                sl.owner_group     = -1;
                grp.host_read_done = true;
                grp.submitted      = true;
                kv_b->cv.notify_all();
                break;
            }
            if (!can_reuse) {
                sl.resident.resize(grp.items.size());
                for (size_t i = 0; i < grp.items.size(); ++i) {
                    sl.resident[i] = {
                        grp.items[i].input->data,
                        grp.items[i].slot_offset,
                        grp.items[i].nbytes,
                        grp.items[i].direct_read_bytes,
                        grp.items[i].root_base,
                    };
                }
                sl.resident_through_split = grp.copy_split;
            }
            grp.skipped_reuse  = can_reuse;
            grp.ready_token    = ready_tok;
            grp.host_read_done = true;
            grp.submitted      = true;
            kv_b->cv.notify_all();

            // Launch prefetch for g+1 right after notifying the GPU when it wasn't started before copy_h2d
            // (zero-copy HOST_DIRECT, reused slot, or chunked > 64 MiB groups).
            if (has_async && pf.group_idx < 0 && !kv_b->abort_pass && !kv_b->shutdown && g + 1 < n_groups) {
                const auto & next_grp = kv_b->groups[g + 1];
                if (next_grp.ready_after_split < 0 && !ggml_sched_kv_groups_match_reuse(grp, next_grp)) {
                    const bool direct_next_now = can_direct_prefetch_group_locked(grp.slot, g + 1);
                    lock.unlock();
                    if (direct_next_now) {
                        try_start_prefetch(g + 1, -1, true);
                    } else {
                        bool na = false, nf = false;
                        const size_t nsz = group_staged_bytes(g + 1, na, nf);
                        if (na && nf && nsz > 0) {
                            const int pf_stage_now = pick_free_stage(-1, stage_slots_for_bytes(nsz));
                            if (pf_stage_now >= 0) {
                                try_start_prefetch(g + 1, pf_stage_now, false);
                            }
                        }
                    }
                    lock.lock();
                }
            }
        }

        if (pf.group_idx >= 0) {
            lock.unlock();
            drain_prefetch();
            lock.lock();
        }
        kv_b->pass_active = false;
        kv_b->cv.notify_all();
    }
}

static bool ggml_backend_sched_kv_ensure_backend(ggml_backend_sched_t sched, int b) {
    if (!sched->kv_stream || sched->kv_stream->env_slots == 0) {
        return false;
    }
    if (b < 0 || b >= sched->n_backends - 1) {
        return false;
    }
    auto & kv_b = sched->kv_stream->backends[b];
    if (kv_b.probed) {
        return kv_b.api != nullptr && kv_b.stream_ctx != nullptr;
    }
    kv_b.probed = true;
    ggml_backend_t backend = sched->backends[b];
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : NULL;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
    if (!reg) {
        return false;
    }
    auto get_api = reinterpret_cast<ggml_backend_kv_stream_get_fn>(
        ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_KV_STREAM_PROC_NAME));
    if (!get_api) {
        return false;
    }
    const struct ggml_backend_kv_stream_i * api = get_api();
    if (!api || api->version != GGML_BACKEND_KV_STREAM_VERSION || api->size < sizeof(*api) ||
        !api->create || !api->destroy || !api->record_release || !api->wait_release ||
        !api->copy_h2d || !api->record_ready || !api->wait_ready || !api->patch_h2d || !api->synchronize) {
        return false;
    }
    void * ctx = api->create(backend, sched->bufts[b]);
    if (!ctx) {
        return false;
    }
    kv_b.api        = api;
    kv_b.stream_ctx = ctx;
    kv_b.dev        = dev;
    const bool is_host_direct = (api->flags & GGML_BACKEND_KV_STREAM_FLAG_HOST_DIRECT) != 0 ||
                                ggml_backend_buft_is_host_accessible(sched->bufts[b]);
    if (!is_host_direct && api->wait_host_read != nullptr) {
#if !defined(_WIN32)
        // On POSIX discrete GPUs, pin aligned direct_stage[0..2] for zero-copy async H2D DMA.
        kv_b.pin_fn = reinterpret_cast<ggml_backend_kv_pin_host_fn>(
            ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_KV_PIN_HOST_PROC_NAME));
        kv_b.unpin_fn = reinterpret_cast<ggml_backend_kv_unpin_host_fn>(
            ggml_backend_reg_get_proc_address(reg, GGML_BACKEND_KV_UNPIN_HOST_PROC_NAME));
        if (!kv_b.pin_fn || !kv_b.unpin_fn) {
            kv_b.pin_fn   = nullptr;
            kv_b.unpin_fn = nullptr;
        }
#else
        // On Windows WDDM, avoid cudaHostRegister/Unregister (ExistingSysMem) churn on transient
        // direct_stage buffers across scheduler rebuilds; allocate driver-owned pinned host memory
        // (CUDA_Host / ROCm_Host) instead and align inside for FILE_FLAG_NO_BUFFERING / IoRing.
        ggml_backend_buffer_type_t hbuft = ggml_backend_dev_host_buffer_type(dev);
        const char * hname = hbuft ? ggml_backend_buft_name(hbuft) : nullptr;
        if (hname && (strcmp(hname, "CUDA_Host") == 0 || strcmp(hname, "ROCm_Host") == 0)) {
            kv_b.stage_host_buft = hbuft;
        }
#endif
    }
    return true;
}

static bool ggml_sched_kv_flush_intervals(
        ggml_backend_sched_kv_state * kvs,
        std::vector<std::pair<uintptr_t, uintptr_t>> & intervals,
        bool evict) {
    return ggml_sched_kv_flush_intervals_reader(kvs->direct_reader, intervals, evict);
}

static void ggml_sched_kv_consume_flush_failure(ggml_backend_sched_t sched) {
    if (!sched || !sched->kv_stream) {
        return;
    }
    auto * kvs = sched->kv_stream;
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        if (kvs->backends[b].pass_flush_failed.exchange(false, std::memory_order_acq_rel)) {
            kvs->pending_writes_unknown = true;
            kvs->pass_had_unknown_write = true;
        }
    }
}

static bool ggml_sched_kv_flush_pending_writes(ggml_backend_sched_kv_state * kvs, bool evict) {
    if (!kvs) {
        return true;
    }
    if (!kvs->has_pending_ssd_writes && kvs->dirty_spans.empty() &&
        kvs->deferred_dirty_spans.empty() && kvs->deferred_evict_spans.empty()) {
        return true;
    }
    const auto & reader = kvs->direct_reader;
    if (kvs->pending_writes_unknown) {
        const bool ok = reader.flush_all_dirty != nullptr && reader.flush_all_dirty(reader.ctx, /*force=*/true);
        kvs->dirty_spans.clear();
        kvs->deferred_dirty_spans.clear();
        kvs->deferred_evict_spans.clear();
        if (ok) {
            kvs->has_pending_ssd_writes = false;
            kvs->pending_writes_unknown = false;
        }
        return ok;
    }
    std::vector<std::pair<uintptr_t, uintptr_t>> merged;
    merged.reserve(kvs->dirty_spans.size() + kvs->deferred_dirty_spans.size() + kvs->deferred_evict_spans.size());
    merged.insert(merged.end(), kvs->deferred_dirty_spans.begin(), kvs->deferred_dirty_spans.end());
    merged.insert(merged.end(), kvs->deferred_evict_spans.begin(), kvs->deferred_evict_spans.end());
    bool spans_ok = ggml_sched_kv_append_dirty_spans(kvs->dirty_spans, merged);
    kvs->dirty_spans.clear();
    kvs->deferred_dirty_spans.clear();
    kvs->deferred_evict_spans.clear();
    if (!merged.empty() || !spans_ok) {
        bool ok = false;
        if (spans_ok && reader.flush_ranges != nullptr) {
            ok = ggml_sched_kv_flush_intervals(kvs, merged, evict);
        }
        if (!ok && reader.flush_all_dirty != nullptr) {
            ok = reader.flush_all_dirty(reader.ctx, /*force=*/true);
        }
        if (ok) {
            kvs->has_pending_ssd_writes = false;
        } else {
            kvs->pending_writes_unknown = true;
            kvs->pass_had_unknown_write = true;
        }
        return ok;
    }
    kvs->has_pending_ssd_writes = false;
    return true;
}

static void ggml_backend_sched_kv_quiesce(ggml_backend_sched_t sched, bool abort_running) {
    if (!sched || !sched->kv_stream) {
        return;
    }
    for (int b = 0; b < sched->n_backends; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        if (!kv_b.worker_started) {
            continue;
        }
        std::unique_lock<std::mutex> lock(kv_b.mtx);
        if (abort_running && kv_b.pass_active) {
            kv_b.abort_pass = true;
            kv_b.cv.notify_all();
        }
        kv_b.cv.wait(lock, [&]() { return !kv_b.pass_active; });
        kv_b.abort_pass = false;
        for (auto & sl : kv_b.slots) {
            sl.owner_group = -1;
        }
    }
}

static void ggml_backend_sched_kv_sync_streams(ggml_backend_sched_t sched) {
    if (!sched || !sched->kv_stream) {
        return;
    }
    for (int b = 0; b < sched->n_backends; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        if (kv_b.api && kv_b.stream_ctx) {
            kv_b.api->synchronize(kv_b.stream_ctx);
        }
        for (int p = 0; p < GGML_SCHED_KV_DIRECT_STAGE_SLOTS; ++p) {
            kv_b.direct_stage[p].pending_ready_token = 0;
        }
        for (auto & sl : kv_b.slots) {
            sl.release_token        = 0;
            sl.release_seq          = 0;
            sl.consumed_release_seq = 0;
            sl.owner_group          = -1;
            sl.resident.clear();
            sl.resident_through_split = -1;
        }
    }
}

static void ggml_backend_sched_kv_clear_plan(ggml_backend_sched_t sched) {
    if (!sched || !sched->kv_stream) {
        return;
    }
    ggml_backend_sched_kv_quiesce(sched, true);
    for (int b = 0; b < sched->n_backends; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        kv_b.groups.clear();
        kv_b.cpy_map.clear();
        kv_b.split_patch_wait.clear();
        kv_b.split_patch_capture.clear();
        kv_b.split_release_groups.clear();
        kv_b.n_slots          = 0;
        kv_b.slot_stride      = 0;
        kv_b.needed_ring_size = 0;
        kv_b.ring_bound       = false;
        kv_b.has_ready_after  = false;
    }
}

static void ggml_backend_sched_kv_stash_or_release(
        ggml_backend_sched_kv_state * kvs,
        ggml_sched_kv_backend & kv_b) noexcept {
    ggml_backend_kv_stage_cache * cache = kvs ? kvs->stage_cache : nullptr;
    if (!cache || !kv_b.dev) {
        for (int p = 0; p < GGML_SCHED_KV_DIRECT_STAGE_SLOTS; ++p) {
            kv_b.direct_stage[p].release();
        }
        return;
    }
    bool any_buf = kv_b.pin_disabled;
    for (int p = 0; p < GGML_SCHED_KV_DIRECT_STAGE_SLOTS; ++p) {
        if (kv_b.direct_stage[p].ptr) {
            any_buf = true;
            break;
        }
    }
    if (!any_buf) {
        return;
    }
    // Release displaced/evicted buffers strictly outside cache->mtx so driver frees run unlocked.
    ggml_sched_kv_stage_buf evicted[GGML_SCHED_KV_DIRECT_STAGE_SLOTS * 2];
    int n_evicted = 0;
    {
        std::lock_guard<std::mutex> lock(cache->mtx);
        ggml_sched_kv_cached_stages * entry = nullptr;
        for (auto & e : cache->entries) {
            if (e.dev == kv_b.dev) {
                entry = &e;
                break;
            }
        }
        if (!entry) {
            try {
                cache->entries.emplace_back();
                entry = &cache->entries.back();
                entry->dev = kv_b.dev;
            } catch (...) {
                for (int p = 0; p < GGML_SCHED_KV_DIRECT_STAGE_SLOTS; ++p) {
                    if (kv_b.direct_stage[p].ptr) {
                        evicted[n_evicted++].move_from(kv_b.direct_stage[p]);
                    }
                }
                return;
            }
        }
        if (kv_b.pin_disabled) {
            entry->pin_disabled = true;
        }
        for (int p = 0; p < GGML_SCHED_KV_DIRECT_STAGE_SLOTS; ++p) {
            if (entry->pin_disabled && entry->slots[p].ptr && entry->slots[p].pinned) {
                evicted[n_evicted++].move_from(entry->slots[p]);
            }
            auto & src = kv_b.direct_stage[p];
            if (!src.ptr) {
                continue;
            }
            if (entry->pin_disabled && src.pinned) {
                evicted[n_evicted++].move_from(src);
            } else if (!entry->slots[p].ptr || src.cap >= entry->slots[p].cap) {
                if (entry->slots[p].ptr) {
                    evicted[n_evicted++].move_from(entry->slots[p]);
                }
                entry->slots[p].move_from(src);
            } else {
                evicted[n_evicted++].move_from(src);
            }
        }
    }
}

static void ggml_backend_sched_kv_free(ggml_backend_sched_t sched) {
    if (!sched || !sched->kv_stream) {
        return;
    }
    ggml_backend_sched_kv_quiesce(sched, true);
    for (int b = 0; b < sched->n_backends; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        if (kv_b.worker_started) {
            {
                std::lock_guard<std::mutex> lock(kv_b.mtx);
                kv_b.shutdown = true;
                kv_b.abort_pass = true;
            }
            kv_b.cv.notify_all();
            if (kv_b.worker.joinable()) {
                kv_b.worker.join();
            }
            kv_b.worker_started = false;
        }
        if (kv_b.api && kv_b.stream_ctx) {
            kv_b.api->synchronize(kv_b.stream_ctx);
        }
        ggml_backend_sched_kv_stash_or_release(sched->kv_stream, kv_b);
        if (kv_b.api && kv_b.stream_ctx) {
            kv_b.api->destroy(kv_b.stream_ctx);
            kv_b.stream_ctx = nullptr;
        }
        if (kv_b.ring_buf) {
            ggml_backend_buffer_free(kv_b.ring_buf);
            kv_b.ring_buf  = nullptr;
            kv_b.ring_size = 0;
        }
    }
    ggml_sched_kv_consume_flush_failure(sched);
    (void) ggml_sched_kv_flush_pending_writes(sched->kv_stream, /*evict=*/true);
    delete sched->kv_stream;
    sched->kv_stream = nullptr;
}

static size_t ggml_backend_sched_kv_ring_size(ggml_backend_sched_t sched, int b) {
    if (!sched || !sched->kv_stream || b < 0 || b >= sched->n_backends) {
        return 0;
    }
    return sched->kv_stream->backends[b].ring_size;
}

static bool ggml_sched_kv_assign_slots_and_deps(ggml_sched_kv_backend & kv_b, int desired_slots) {
    if (kv_b.groups.empty() || desired_slots <= 0) {
        return false;
    }
    const int n_slots = std::min<int>(desired_slots, static_cast<int>(kv_b.groups.size()));
    std::vector<int> slot_busy_until(static_cast<size_t>(n_slots), -1);
    std::vector<int> slot_last_group(static_cast<size_t>(n_slots), -1);

    for (int g = 0; g < static_cast<int>(kv_b.groups.size()); ++g) {
        auto & grp = kv_b.groups[g];
        int latest_w = -1;
        for (const auto & item : grp.items) {
            for (const auto & w : item.all_writers) {
                latest_w = std::max(latest_w, w.split_id);
            }
        }

        // Prefer a free slot that already holds the exact same shared KV inputs with no intervening
        // writes (e.g., Gemma 4 shared full-attention KV layers), avoiding redundant PCIe transfers.
        int best_slot = -1;
        for (int s = 0; s < n_slots; ++s) {
            const int prev_g = slot_last_group[static_cast<size_t>(s)];
            if (prev_g < 0 || slot_busy_until[static_cast<size_t>(s)] >= grp.copy_split) {
                continue;
            }
            const auto & prev = kv_b.groups[prev_g];
            if (prev.items.size() != grp.items.size() || latest_w > prev.copy_split) {
                continue;
            }
            bool same = true;
            for (size_t i = 0; i < grp.items.size(); ++i) {
                if (prev.items[i].input->data != grp.items[i].input->data ||
                    prev.items[i].slot_offset != grp.items[i].slot_offset ||
                    prev.items[i].nbytes != grp.items[i].nbytes ||
                    prev.items[i].root_base != grp.items[i].root_base) {
                    same = false;
                    break;
                }
            }
            if (same) {
                best_slot = s;
                break;
            }
        }

        if (best_slot < 0) {
            int best_end = INT_MAX;
            for (int s = 0; s < n_slots; ++s) {
                if (slot_busy_until[static_cast<size_t>(s)] < grp.copy_split &&
                    slot_busy_until[static_cast<size_t>(s)] < best_end) {
                    best_end  = slot_busy_until[static_cast<size_t>(s)];
                    best_slot = s;
                }
            }
        }
        if (best_slot < 0) {
            return false;
        }
        grp.slot = best_slot;
        slot_busy_until[static_cast<size_t>(best_slot)] = grp.last_split;
        slot_last_group[static_cast<size_t>(best_slot)] = g;
    }

    kv_b.n_slots          = n_slots;
    kv_b.needed_ring_size = kv_b.slot_stride * static_cast<size_t>(n_slots);
    kv_b.split_patch_wait.clear();
    kv_b.split_patch_capture.clear();
    kv_b.split_release_groups.clear();
    kv_b.has_ready_after = false;

    std::vector<int> slot_last_split(static_cast<size_t>(n_slots), -1);
    int prev_worker_blocked = -1;

    for (int g = 0; g < static_cast<int>(kv_b.groups.size()); ++g) {
        auto & grp = kv_b.groups[g];
        grp.ready_after_split   = -1;
        grp.latest_writer_split = -1;

        for (auto & item : grp.items) {
            item.patch_writers.clear();
            for (const auto & w : item.all_writers) {
                grp.latest_writer_split = std::max(grp.latest_writer_split, w.split_id);
                if (!w.is_set_rows) {
                    grp.ready_after_split = std::max(grp.ready_after_split, w.split_id);
                }
            }
        }

        // Fixed-point deadlock-freedom check: a SET_ROWS writer at split S_w may only wait
        // on group g's host_read_done if S_w > worker_blocked_until[g]. Any earlier writer
        // runs before the worker can even reach group g, so it folds into ready_after_split.
        int blocked_until = std::max(prev_worker_blocked, slot_last_split[static_cast<size_t>(grp.slot)]);
        blocked_until     = std::max(blocked_until, grp.ready_after_split);
        bool changed = true;
        while (changed) {
            changed = false;
            for (const auto & item : grp.items) {
                for (const auto & w : item.all_writers) {
                    if (w.is_set_rows && w.split_id <= blocked_until && w.split_id > grp.ready_after_split) {
                        grp.ready_after_split = w.split_id;
                        blocked_until = std::max(blocked_until, grp.ready_after_split);
                        changed = true;
                    }
                }
            }
        }

        for (int i = 0; i < static_cast<int>(grp.items.size()); ++i) {
            auto & item = grp.items[i];
            for (const auto & w : item.all_writers) {
                if (w.is_set_rows && w.split_id > blocked_until) {
                    item.patch_writers.push_back(w.node);
                    auto & wait_vec = kv_b.split_patch_wait[w.split_id];
                    if (std::find(wait_vec.begin(), wait_vec.end(), g) == wait_vec.end()) {
                        wait_vec.push_back(g);
                    }
                    kv_b.split_patch_capture[w.split_id].push_back({g, i, w.node});
                }
            }
        }

        if (grp.ready_after_split >= 0) {
            kv_b.has_ready_after = true;
        }
        kv_b.split_release_groups[grp.last_split].push_back(g);
        slot_last_split[static_cast<size_t>(grp.slot)] = grp.last_split;
        prev_worker_blocked = blocked_until;
    }

    if (kv_b.slots.size() < static_cast<size_t>(n_slots)) {
        kv_b.slots.resize(static_cast<size_t>(n_slots));
    }
    return true;
}

static bool ggml_sched_kv_bind_ring_tensors(ggml_backend_sched_t sched, int b, ggml_sched_kv_backend & kv_b) {
    if (!kv_b.ring_buf || kv_b.ring_size < kv_b.needed_ring_size || kv_b.groups.empty()) {
        return false;
    }
    if (kv_b.prev_bound_n_slots != kv_b.n_slots || kv_b.prev_bound_slot_stride != kv_b.slot_stride) {
        bool any_unconsumed = false;
        for (const auto & sl : kv_b.slots) {
            if (sl.consumed_release_seq != sl.release_seq) {
                any_unconsumed = true;
                break;
            }
        }
        if (any_unconsumed) {
            ggml_backend_synchronize(sched->backends[b]);
            if (kv_b.api && kv_b.stream_ctx) {
                kv_b.api->synchronize(kv_b.stream_ctx);
            }
            for (auto & sl : kv_b.slots) {
                sl.release_token        = 0;
                sl.release_seq          = 0;
                sl.consumed_release_seq = 0;
                sl.owner_group          = -1;
                sl.resident.clear();
                sl.resident_through_split = -1;
            }
        }
    }
    char * base = static_cast<char *>(ggml_backend_buffer_get_base(kv_b.ring_buf));
    if (!base) {
        return false;
    }
    for (auto & grp : kv_b.groups) {
        const size_t slot_base = static_cast<size_t>(grp.slot) * kv_b.slot_stride;
        for (auto & item : grp.items) {
            if (ggml_backend_tensor_alloc(kv_b.ring_buf, item.input_cpy, base + slot_base + item.slot_offset) != GGML_STATUS_SUCCESS) {
                for (auto & g2 : kv_b.groups) {
                    for (auto & i2 : g2.items) {
                        i2.input_cpy->buffer = NULL;
                        i2.input_cpy->data   = NULL;
                    }
                }
                kv_b.ring_bound = false;
                return false;
            }
        }
    }
    kv_b.prev_bound_n_slots     = kv_b.n_slots;
    kv_b.prev_bound_slot_stride = kv_b.slot_stride;
    kv_b.ring_bound = true;
    return true;
}

static void ggml_backend_sched_kv_plan(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    if (!sched->kv_stream || sched->kv_stream->env_slots == 0 || sched->n_copies != 1) {
        return;
    }

    // Track last split reading every input_cpy across all splits.
    std::unordered_map<const struct ggml_tensor *, int> cpy_last_split;
    for (int s = 0; s < sched->n_splits; ++s) {
        const auto & split = sched->splits[s];
        for (int n = split.i_start; n < split.i_end; ++n) {
            const struct ggml_tensor * node = graph->nodes[n];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (node->src[j] != NULL) {
                    cpy_last_split[node->src[j]] = s;
                }
            }
        }
    }

    // Collect candidate SSD_KV groups per GPU backend.
    for (int s = 0; s < sched->n_splits; ++s) {
        const auto & split = sched->splits[s];
        const int b = split.backend_id;
        if (b < 0 || b >= sched->n_backends - 1 || split.n_inputs == 0) {
            continue;
        }
        if (!ggml_backend_sched_kv_ensure_backend(sched, b)) {
            continue;
        }
        auto & kv_b = sched->kv_stream->backends[b];
        ggml_backend_buffer_type_t buft = sched->bufts[b];
        size_t min_align = 256u;
        if (sched->kv_stream->direct_reader.owns_range != nullptr &&
            (kv_b.api->flags & GGML_BACKEND_KV_STREAM_FLAG_HOST_DIRECT) != 0) {
            // Keep shared GPU ring tensor offsets 4096-byte aligned for zero-copy read_ring targets.
            min_align = 4096u;
        }
        const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), min_align);

        ggml_sched_kv_group grp;
        grp.copy_split = s;
        grp.last_split = s;
        size_t offset  = 0;

        for (int j = 0; j < split.n_inputs; ++j) {
            struct ggml_tensor * input = split.inputs[j];
            if (!input || (input->flags & GGML_TENSOR_FLAG_INPUT) || !ggml_backend_tensor_is_ssd_kv(input)) {
                continue;
            }
            struct ggml_tensor * root_base = ggml_sched_kv_root(input);
            if (!root_base || !root_base->buffer || !ggml_backend_buffer_is_host(root_base->buffer) || !input->data) {
                continue;
            }
            struct ggml_tensor * input_cpy = tensor_id_copy(hash_id(input), b, sched->cur_copy);
            if (!input_cpy || input_cpy->buffer != NULL || !ggml_are_same_layout(input, input_cpy)) {
                continue;
            }
            const size_t nbytes = ggml_nbytes(input);
            if (nbytes == 0) {
                continue;
            }
            const size_t alloc_sz = ggml_sched_kv_align_up(ggml_backend_buft_get_alloc_size(buft, input_cpy), align);
            auto it_last = cpy_last_split.find(input_cpy);
            const int item_last = it_last != cpy_last_split.end() ? std::max(s, it_last->second) : s;
            grp.last_split = std::max(grp.last_split, item_last);

            ggml_sched_kv_item item;
            item.input       = input;
            item.input_cpy   = input_cpy;
            item.root_base   = root_base;
            item.slot_offset = offset;
            item.nbytes      = nbytes;
            offset += alloc_sz;
            grp.items.push_back(std::move(item));
        }

        if (!grp.items.empty()) {
            grp.total_bytes = offset;
            kv_b.slot_stride = std::max(kv_b.slot_stride, offset);
            kv_b.groups.push_back(std::move(grp));
        }
    }

    // Collect all earlier writers to SSD_KV buffers across the graph once.
    bool any_groups = false;
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        if (!sched->kv_stream->backends[b].groups.empty()) {
            any_groups = true;
            break;
        }
    }
    if (!any_groups) {
        return;
    }

    struct writer_entry {
        struct ggml_tensor * node      = nullptr;
        struct ggml_tensor * root_base = nullptr;
        ggml_backend_buffer_t buffer   = nullptr;
        int split_id                   = -1;
        bool is_patchable_set_rows     = false;
    };
    std::vector<writer_entry> writers;
    const int cpu_backend_id = sched->n_backends - 1;

    for (int s = 0; s < sched->n_splits; ++s) {
        const auto & split = sched->splits[s];
        for (int n = split.i_start; n < split.i_end; ++n) {
            struct ggml_tensor * node = graph->nodes[n];
            if (ggml_is_view_op(node->op) || node->op == GGML_OP_NONE) {
                continue;
            }
            struct ggml_tensor * mutated = NULL;
            if (node->view_src != NULL) {
                mutated = ggml_sched_kv_root(node);
            } else if (node->buffer != NULL) {
                mutated = node;
            } else if (node->op == GGML_OP_GATED_DELTA_NET && node->src[6] != NULL) {
                mutated = ggml_sched_kv_root(node->src[6]);
            } else if ((node->op == GGML_OP_OPT_STEP_ADAMW || node->op == GGML_OP_OPT_STEP_SGD) && node->src[0] != NULL) {
                mutated = ggml_sched_kv_root(node->src[0]);
            }
            if (!mutated || !mutated->buffer || mutated->buffer->usage != GGML_BACKEND_BUFFER_USAGE_SSD_KV) {
                continue;
            }
            bool patchable = false;
            if (node->op == GGML_OP_SET_ROWS &&
                split.backend_id == cpu_backend_id &&
                node->src[0] != NULL && node->src[1] != NULL &&
                (node->src[1]->type == GGML_TYPE_I64 || node->src[1]->type == GGML_TYPE_I32) &&
                ggml_is_contiguous_rows(node) &&
                node->data != NULL &&
                node->ne[1] > 0) {
                const int64_t total_rows = node->src[0]->ne[1] * node->src[0]->ne[2] * node->src[0]->ne[3];
                if (total_rows > 0 && total_rows <= 4096) {
                    patchable = true;
                }
            }
            writers.push_back({node, mutated, mutated->buffer, s, patchable});
        }
    }

    for (int b = 0; b < sched->n_backends - 1; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        if (kv_b.groups.empty()) {
            continue;
        }
        // Attach writers to items.
        for (auto & grp : kv_b.groups) {
            for (auto & item : grp.items) {
                const uint8_t * i_lo = static_cast<const uint8_t *>(item.input->data);
                const uint8_t * i_hi = i_lo + item.nbytes;
                for (const auto & w : writers) {
                    if (w.split_id >= grp.copy_split) {
                        break;
                    }
                    bool aliases = (w.root_base == item.root_base);
                    if (!aliases && w.buffer == item.root_base->buffer && w.root_base->data) {
                        const uint8_t * w_lo = static_cast<const uint8_t *>(w.root_base->data);
                        const uint8_t * w_hi = w_lo + ggml_nbytes(w.root_base);
                        aliases = (w_hi > i_lo && w_lo < i_hi);
                    }
                    if (aliases) {
                        item.all_writers.push_back({w.node, w.split_id, w.is_patchable_set_rows});
                    }
                }
            }
        }

        // Choose slot count (default 1 = minimal VRAM so extra staging never evicts a resident KV
        // layer; 2 when explicitly requested or when ample free headroom remains).
        int desired_slots = 1;
        if (kv_b.groups.size() >= 2) {
            if (sched->kv_stream->env_slots > 0) {
                desired_slots = std::min<int>(sched->kv_stream->env_slots, 2);
            } else if (kv_b.ring_buf && kv_b.ring_size >= 2 * kv_b.slot_stride) {
                desired_slots = 2;
            } else if (sched->auto_reserve) {
                ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[b]);
                size_t dev_free = 0, dev_total = 0;
                if (dev) {
                    ggml_backend_dev_memory(dev, &dev_free, &dev_total);
                }
                const size_t two_slots = 2 * kv_b.slot_stride;
                const size_t reserve   = std::max<size_t>(2048ULL << 20, dev_total / 8);
                if (dev_total > 0 && two_slots <= dev_total / 4 &&
                    dev_free + kv_b.ring_size >= two_slots + reserve) {
                    desired_slots = 2;
                }
            }
        }

        if (!ggml_sched_kv_assign_slots_and_deps(kv_b, desired_slots)) {
            if (desired_slots == 1 || !ggml_sched_kv_assign_slots_and_deps(kv_b, 1)) {
                kv_b.groups.clear();
                kv_b.slot_stride      = 0;
                kv_b.needed_ring_size = 0;
                continue;
            }
        }

        kv_b.cpy_map.clear();
        for (int g = 0; g < static_cast<int>(kv_b.groups.size()); ++g) {
            for (int i = 0; i < static_cast<int>(kv_b.groups[g].items.size()); ++i) {
                kv_b.cpy_map[kv_b.groups[g].items[i].input_cpy] = {g, i};
            }
        }

        // Bind immediately only when an existing ring buffer already fits (zero new allocation
        // during prepare_graph / reserve_size).
        if (kv_b.ring_buf && kv_b.ring_size >= kv_b.needed_ring_size) {
            (void) ggml_sched_kv_bind_ring_tensors(sched, b, kv_b);
        }
    }
}

static void ggml_backend_sched_kv_adjust_sizes(ggml_backend_sched_t sched, size_t * sizes) {
    if (!sched->kv_stream || !sizes) {
        return;
    }
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        const auto & kv_b = sched->kv_stream->backends[b];
        if (kv_b.ring_bound || kv_b.groups.empty()) {
            sizes[b] += kv_b.ring_size;
        } else {
            // An unbound dry-run in galloc may overlap input_cpy with a larger peak tensor
            // elsewhere in the graph (such as prefill attention/FFN), so binding the separate
            // KV ring buffer can add up to the full ring allocation on top of galloc.
            sizes[b] += std::max(kv_b.ring_size, kv_b.needed_ring_size);
        }
    }
}

static bool ggml_backend_sched_kv_alloc_and_bind(ggml_backend_sched_t sched) {
    if (!sched->kv_stream) {
        return false;
    }
    bool changed = false;
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        if (kv_b.groups.empty() || kv_b.ring_bound) {
            continue;
        }
        if (!kv_b.ring_buf || kv_b.ring_size < kv_b.needed_ring_size) {
            if (kv_b.n_slots > 1) {
                ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[b]);
                size_t dev_free = 0, dev_total = 0;
                if (dev) {
                    ggml_backend_dev_memory(dev, &dev_free, &dev_total);
                }
                if (dev_total > 0 && dev_free + kv_b.ring_size < kv_b.needed_ring_size + (64ULL << 20)) {
                    (void) ggml_sched_kv_assign_slots_and_deps(kv_b, 1);
                }
            }
        }
        if (!kv_b.ring_buf || kv_b.ring_size < kv_b.needed_ring_size) {
            ggml_backend_sched_kv_quiesce(sched, true);
            ggml_backend_synchronize(sched->backends[b]);
            if (kv_b.api && kv_b.stream_ctx) {
                kv_b.api->synchronize(kv_b.stream_ctx);
            }
            if (kv_b.ring_buf) {
                ggml_backend_buffer_free(kv_b.ring_buf);
                kv_b.ring_buf  = nullptr;
                kv_b.ring_size = 0;
            }
            for (auto & sl : kv_b.slots) {
                sl.release_token        = 0;
                sl.release_seq          = 0;
                sl.consumed_release_seq = 0;
                sl.owner_group          = -1;
                sl.resident.clear();
                sl.resident_through_split = -1;
            }

            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(sched->bufts[b], kv_b.needed_ring_size);
            if (!buf && kv_b.n_slots > 1) {
                // Gracefully fall back from 2-slot double buffering to 1-slot (+0 MiB VRAM).
                if (ggml_sched_kv_assign_slots_and_deps(kv_b, 1)) {
                    buf = ggml_backend_buft_alloc_buffer(sched->bufts[b], kv_b.needed_ring_size);
                }
            }
            if (!buf) {
                kv_b.groups.clear();
                kv_b.cpy_map.clear();
                kv_b.split_patch_wait.clear();
                kv_b.split_patch_capture.clear();
                kv_b.split_release_groups.clear();
                kv_b.n_slots          = 0;
                kv_b.slot_stride      = 0;
                kv_b.needed_ring_size = 0;
                kv_b.has_ready_after  = false;
                continue;
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            kv_b.ring_buf  = buf;
            kv_b.ring_size = ggml_backend_buffer_get_size(buf);
        }

        if (!ggml_sched_kv_bind_ring_tensors(sched, b, kv_b)) {
            kv_b.groups.clear();
            kv_b.cpy_map.clear();
            kv_b.split_patch_wait.clear();
            kv_b.split_patch_capture.clear();
            kv_b.split_release_groups.clear();
            kv_b.n_slots          = 0;
            kv_b.slot_stride      = 0;
            kv_b.needed_ring_size = 0;
            kv_b.has_ready_after  = false;
        } else {
            changed = true;
        }
    }
    return changed;
}

static struct ggml_tensor * ggml_sched_kv_mutated_root(struct ggml_tensor * node) {
    if (!node) {
        return NULL;
    }
    if (node->view_src != NULL) {
        return ggml_sched_kv_root(node);
    }
    if (node->buffer != NULL) {
        return node;
    }
    if (node->op == GGML_OP_GATED_DELTA_NET && node->src[6] != NULL) {
        return ggml_sched_kv_root(node->src[6]);
    }
    if ((node->op == GGML_OP_OPT_STEP_ADAMW || node->op == GGML_OP_OPT_STEP_SGD) && node->src[0] != NULL) {
        return ggml_sched_kv_root(node->src[0]);
    }
    return NULL;
}

static bool ggml_sched_kv_is_patchable_set_rows(const struct ggml_tensor * node, int split_backend_id, int cpu_backend_id) {
    if (!node || node->op != GGML_OP_SET_ROWS || split_backend_id != cpu_backend_id ||
        node->src[0] == NULL || node->src[1] == NULL ||
        (node->src[1]->type != GGML_TYPE_I64 && node->src[1]->type != GGML_TYPE_I32) ||
        !ggml_is_contiguous_rows(node) || node->data == NULL || node->ne[1] <= 0) {
        return false;
    }
    const int64_t total_rows = node->src[0]->ne[1] * node->src[0]->ne[2] * node->src[0]->ne[3];
    return total_rows > 0 && total_rows <= 4096;
}

template <typename Fn>
static void ggml_sched_kv_for_each_set_rows_span(const struct ggml_tensor * W, Fn && fn) {
    if (!W || !W->data || !W->src[0] || !W->src[1] || !W->src[1]->data) {
        return;
    }
    const struct ggml_tensor * src0 = W->src[0];
    const struct ggml_tensor * src1 = W->src[1];
    const size_t row_bytes = ggml_row_size(W->type, W->ne[0]);
    const uint8_t * w_base = static_cast<const uint8_t *>(W->data);

    for (int64_t i03 = 0; i03 < src0->ne[3]; ++i03) {
        const int64_t i12 = i03 % src1->ne[2];
        for (int64_t i02 = 0; i02 < src0->ne[2]; ++i02) {
            const int64_t i11 = i02 % src1->ne[1];
            for (int64_t i = 0; i < src0->ne[1]; ++i) {
                const uint8_t * idx_ptr = static_cast<const uint8_t *>(src1->data) +
                    static_cast<size_t>(i) * src1->nb[0] +
                    static_cast<size_t>(i11) * src1->nb[1] +
                    static_cast<size_t>(i12) * src1->nb[2];
                int64_t row_idx = 0;
                if (src1->type == GGML_TYPE_I64) {
                    memcpy(&row_idx, idx_ptr, sizeof(int64_t));
                } else if (src1->type == GGML_TYPE_I32) {
                    int32_t tmp = 0;
                    memcpy(&tmp, idx_ptr, sizeof(int32_t));
                    row_idx = tmp;
                } else {
                    continue;
                }
                if (row_idx < 0 || row_idx >= W->ne[1]) {
                    continue;
                }
                const uint8_t * row_start = w_base +
                    static_cast<size_t>(row_idx) * W->nb[1] +
                    static_cast<size_t>(i02) * W->nb[2] +
                    static_cast<size_t>(i03) * W->nb[3];
                fn(row_start, row_bytes);
            }
        }
    }
}

static void ggml_sched_kv_capture_set_rows(ggml_sched_kv_item & item, const struct ggml_tensor * W) {
    if (!item.input || !item.input->data) {
        return;
    }
    const uint8_t * in_start = static_cast<const uint8_t *>(item.input->data);
    const uint8_t * in_end   = in_start + item.nbytes;
    ggml_sched_kv_for_each_set_rows_span(W, [&](const uint8_t * row_start, size_t row_bytes) {
        const uint8_t * row_end = row_start + row_bytes;
        if (row_end > in_start && row_start < in_end) {
            const size_t lo = static_cast<size_t>(std::max(row_start, in_start) - in_start);
            const size_t hi = static_cast<size_t>(std::min(row_end,   in_end)   - in_start);
            item.pending_patches.emplace_back(lo, hi);
        }
    });
}

static void ggml_sched_kv_record_split_ssd_access(ggml_backend_sched_t sched, int split_id) {
    if (!sched || !sched->kv_stream || !sched->kv_stream->direct_reader.owns_range) {
        return;
    }
    auto * kvs = sched->kv_stream;
    const auto & reader = kvs->direct_reader;
    const auto & split  = sched->splits[split_id];
    const int cpu_backend_id = sched->n_backends - 1;

    auto is_ssd_owned = [&](const struct ggml_tensor * t) -> bool {
        if (!t || !t->data) {
            return false;
        }
        const struct ggml_tensor * root = ggml_sched_kv_root(const_cast<struct ggml_tensor *>(t));
        if (!root || !root->buffer || root->buffer->usage != GGML_BACKEND_BUFFER_USAGE_SSD_KV) {
            return false;
        }
        const size_t nb = ggml_nbytes(t);
        return nb > 0 && ggml_sched_kv_uses_direct(reader, t->data, nb);
    };

    for (int n = 0; n < split.graph.n_nodes; ++n) {
        struct ggml_tensor * node = split.graph.nodes[n];
        if (!node || ggml_is_view_op(node->op) || node->op == GGML_OP_NONE) {
            continue;
        }
        struct ggml_tensor * mutated = ggml_sched_kv_mutated_root(node);
        if (is_ssd_owned(mutated)) {
            if (ggml_sched_kv_is_patchable_set_rows(node, split.backend_id, cpu_backend_id) &&
                node->src[1]->data != NULL) {
                kvs->has_pending_ssd_writes = true;
                // is_ssd_owned(mutated) already verified [mut_lo, mut_hi) belongs to the SSD
                // reader; avoid locking g_spill_registry_mutex per row (380K+ calls in a 27K
                // prefill) and coalesce contiguous row runs inline before pushing dirty_spans.
                const uintptr_t mut_lo = reinterpret_cast<uintptr_t>(mutated->data);
                const size_t    mut_nb = ggml_nbytes(mutated);
                const uintptr_t mut_hi = mut_lo + mut_nb;
                uintptr_t run_lo = 0;
                uintptr_t run_hi = 0;
                bool has_run = false;
                ggml_sched_kv_for_each_set_rows_span(node, [&](const uint8_t * row_start, size_t row_bytes) {
                    if (row_bytes == 0) {
                        return;
                    }
                    const uintptr_t r_lo = reinterpret_cast<uintptr_t>(row_start);
                    const bool in_mut = (mut_hi >= mut_lo) && r_lo >= mut_lo && r_lo <= mut_hi &&
                                        row_bytes <= static_cast<size_t>(mut_hi - r_lo);
                    if (!in_mut && !ggml_sched_kv_uses_direct(reader, row_start, row_bytes)) {
                        kvs->pending_writes_unknown = true;
                        kvs->pass_had_unknown_write = true;
                        return;
                    }
                    const uintptr_t r_hi = r_lo + row_bytes;
                    if (has_run && r_lo <= run_hi && r_hi >= run_lo) {
                        if (r_lo < run_lo) { run_lo = r_lo; }
                        if (r_hi > run_hi) { run_hi = r_hi; }
                    } else {
                        if (has_run) {
                            kvs->dirty_spans.push_back({
                                reinterpret_cast<const void *>(run_lo),
                                static_cast<size_t>(run_hi - run_lo),
                            });
                        }
                        run_lo  = r_lo;
                        run_hi  = r_hi;
                        has_run = true;
                    }
                });
                if (has_run) {
                    kvs->dirty_spans.push_back({
                        reinterpret_cast<const void *>(run_lo),
                        static_cast<size_t>(run_hi - run_lo),
                    });
                }
            } else {
                const bool zero_row_set_rows =
                    node->op == GGML_OP_SET_ROWS && split.backend_id == cpu_backend_id &&
                    node->src[0] != NULL &&
                    (node->src[0]->ne[1] == 0 || node->src[0]->ne[2] == 0 || node->src[0]->ne[3] == 0);
                if (!zero_row_set_rows) {
                    kvs->has_pending_ssd_writes = true;
                    kvs->pending_writes_unknown = true;
                    kvs->pass_had_unknown_write = true;
                }
            }
        }

        if (split.backend_id == cpu_backend_id) {
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const struct ggml_tensor * src = node->src[j];
                if (!src) {
                    continue;
                }
                // ggml_set_rows stores the mutated destination tensor in src[2] without bulk-reading it.
                if (node->op == GGML_OP_SET_ROWS && j == 2 &&
                    ggml_sched_kv_root(const_cast<struct ggml_tensor *>(src)) == mutated) {
                    continue;
                }
                if (is_ssd_owned(src)) {
                    kvs->pass_cpu_read_ssd = true;
                }
            }
        }
    }
}

static bool ggml_sched_kv_apply_patches(
        ggml_backend_sched_kv_state * kvs,
        ggml_sched_kv_backend & kv_b,
        ggml_backend_t compute_backend,
        ggml_sched_kv_item & item) {
    const uint8_t * in_start = item.input ? static_cast<const uint8_t *>(item.input->data) : nullptr;
    const bool track_ssd = kvs && kvs->direct_reader.owns_range != nullptr && in_start != nullptr;
    const bool had_deferred = track_ssd && (!kvs->deferred_dirty_spans.empty() || item.direct_read_bytes < item.nbytes);
    if (had_deferred) {
#if defined(_WIN32)
        // Windows companion FILE_FLAG_NO_BUFFERING handle reads directly past dirty MapViewOfFile
        // pages; overlay exact deferred dirty spans on top of the streamed GPU ring copy.
        const uintptr_t in_lo = reinterpret_cast<uintptr_t>(in_start);
        const uintptr_t in_hi = in_lo + item.nbytes;
        const auto & defs = kvs->deferred_dirty_spans;
        auto it = std::lower_bound(defs.begin(), defs.end(), std::make_pair(in_lo, in_lo),
            [](const std::pair<uintptr_t, uintptr_t> & a, const std::pair<uintptr_t, uintptr_t> & b) {
                return a.second <= b.first;
            });
        for (; it != defs.end() && it->first < in_hi; ++it) {
            if (it->second > in_lo) {
                const size_t lo = static_cast<size_t>(std::max(it->first, in_lo) - in_lo);
                const size_t hi = static_cast<size_t>(std::min(it->second, in_hi) - in_lo);
                if (hi > lo) {
                    item.pending_patches.emplace_back(lo, hi);
                }
            }
        }
#else
        if (item.direct_read_bytes < item.nbytes) {
            item.pending_patches.emplace_back(item.direct_read_bytes, item.nbytes);
        }
#endif
    }
    if (item.pending_patches.empty()) {
        return true;
    }
    auto & ranges = item.pending_patches;
    std::sort(ranges.begin(), ranges.end());
    auto record_patch_span = [&](size_t lo, size_t hi) {
        if (track_ssd && hi > lo) {
            const size_t len = hi - lo;
            if (ggml_sched_kv_uses_direct(kvs->direct_reader, in_start + lo, len)) {
                if (had_deferred) {
                    const uintptr_t a = reinterpret_cast<uintptr_t>(in_start + lo);
                    kvs->deferred_evict_spans.emplace_back(a, a + len);
                } else {
                    kvs->dirty_spans.push_back({ in_start + lo, len });
                }
            }
        }
    };

    size_t cur_lo = ranges[0].first;
    size_t cur_hi = ranges[0].second;
    constexpr size_t kCoalesceGap = 4096;

    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first <= cur_hi + kCoalesceGap) {
            cur_hi = std::max(cur_hi, ranges[i].second);
        } else {
            record_patch_span(cur_lo, cur_hi);
            if (!kv_b.api->patch_h2d(kv_b.stream_ctx, compute_backend, item.input_cpy, cur_lo, in_start + cur_lo, cur_hi - cur_lo)) {
                ranges.clear();
                return false;
            }
            cur_lo = ranges[i].first;
            cur_hi = ranges[i].second;
        }
    }
    record_patch_span(cur_lo, cur_hi);
    const bool ok = kv_b.api->patch_h2d(kv_b.stream_ctx, compute_backend, item.input_cpy, cur_lo, in_start + cur_lo, cur_hi - cur_lo);
    ranges.clear();
    return ok;
}

static bool ggml_sched_kv_begin_pass(ggml_backend_sched_t sched) {
    if (!sched->kv_stream) {
        return false;
    }
    auto * kvs = sched->kv_stream;
    const auto & reader = kvs->direct_reader;

    int n_active = 0;
    int single_active_b = -1;
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        auto & kv_b = kvs->backends[b];
        if (!kv_b.ring_bound || kv_b.groups.empty()) {
            continue;
        }
        ++n_active;
        single_active_b = b;
        for (auto & grp : kv_b.groups) {
            for (auto & item : grp.items) {
                item.direct_read_bytes = item.nbytes;
            }
        }
    }

    ggml_sched_kv_consume_flush_failure(sched);

    bool pre_flushed = false;
    bool offload_flush = false;
    bool offload_force_all = false;
    bool offload_check_clean = false;
    std::vector<std::pair<uintptr_t, uintptr_t>> offload_intervals;
    if (reader.owns_range != nullptr) {
        kvs->pass_already_finished = false;
        const bool has_pending = kvs->has_pending_ssd_writes || !kvs->dirty_spans.empty() || kvs->pending_writes_unknown;
        // When exactly one GPU streaming backend is active, run the pending dirty-page flush on
        // its worker thread before the first direct SSD read instead of stalling the main GPU
        // dispatch thread between consecutive prefill ubatches.
        if (n_active == 1 && (has_pending || (kvs->deferred_dirty_spans.empty() && reader.flush_all_dirty != nullptr))) {
            offload_flush = true;
            offload_check_clean = reader.flush_all_dirty != nullptr;
            if (has_pending) {
                if (kvs->pending_writes_unknown) {
                    offload_force_all = true;
                    kvs->dirty_spans.clear();
                    kvs->deferred_dirty_spans.clear();
                    kvs->deferred_evict_spans.clear();
                    kvs->has_pending_ssd_writes = false;
                    kvs->pending_writes_unknown = false;
                } else {
                    try {
                        offload_intervals.reserve(
                            kvs->dirty_spans.size() + kvs->deferred_dirty_spans.size() + kvs->deferred_evict_spans.size());
                        offload_intervals.insert(
                            offload_intervals.end(), kvs->deferred_dirty_spans.begin(), kvs->deferred_dirty_spans.end());
                        offload_intervals.insert(
                            offload_intervals.end(), kvs->deferred_evict_spans.begin(), kvs->deferred_evict_spans.end());
                        const bool spans_ok = ggml_sched_kv_append_dirty_spans(kvs->dirty_spans, offload_intervals);
                        if (!spans_ok || (!offload_intervals.empty() && reader.flush_ranges == nullptr)) {
                            offload_force_all = true;
                            offload_intervals.clear();
                        }
                    } catch (...) {
                        offload_force_all = true;
                        offload_intervals.clear();
                    }
                    kvs->dirty_spans.clear();
                    kvs->deferred_dirty_spans.clear();
                    kvs->deferred_evict_spans.clear();
                    kvs->has_pending_ssd_writes = false;
                }
            }
            kvs->pass_pre_flushed = false;
            kvs->pass_observed    = true;
        } else {
            // Flush any dirty pages left over from an earlier pass that has not yet called finish_ssd_pass
            // (0 active workers, multi-GPU, or 1-token decode carrying deferred dirty tail spans).
            bool pending_ok = true;
            if (has_pending) {
                pending_ok = ggml_sched_kv_flush_pending_writes(kvs, /*evict=*/true);
            } else if (!kvs->deferred_dirty_spans.empty()) {
#if !defined(_WIN32)
                // On Linux O_DIRECT and macOS F_NOCACHE, trim each direct read right before the first
                // deferred dirty OS page so the kernel never triggers synchronous dirty writeback inside
                // io_uring/pread; fall back to flushing deferred spans for non-tail or page-0 writes.
                const size_t ps = ggml_sched_kv_os_page_size();
                const size_t mask = ps - 1u;
                bool need_flush_deferred = false;
                std::vector<std::pair<uintptr_t, uintptr_t>> staged_evicts;
                const auto & defs = kvs->deferred_dirty_spans;
                for (int b = 0; b < sched->n_backends - 1 && !need_flush_deferred; ++b) {
                    auto & kv_b = kvs->backends[b];
                    if (!kv_b.ring_bound || kv_b.groups.empty()) {
                        continue;
                    }
                    for (auto & grp : kv_b.groups) {
                        if (need_flush_deferred) {
                            break;
                        }
                        for (auto & item : grp.items) {
                            if (!item.input || !item.input->data || item.nbytes == 0 ||
                                !ggml_sched_kv_uses_direct(reader, item.input->data, item.nbytes)) {
                                continue;
                            }
                            const uintptr_t in_lo = reinterpret_cast<uintptr_t>(item.input->data);
                            const uintptr_t in_hi = in_lo + item.nbytes;
                            auto it = std::lower_bound(defs.begin(), defs.end(), std::make_pair(in_lo, in_lo),
                                [](const std::pair<uintptr_t, uintptr_t> & a, const std::pair<uintptr_t, uintptr_t> & b) {
                                    return a.second <= b.first;
                                });
                            if (it != defs.end() && it->first < in_hi && it->second > in_lo) {
                                const uintptr_t ov_lo = std::max(it->first, in_lo);
                                const size_t rel = static_cast<size_t>(ov_lo - in_lo);
                                const size_t trim_off = rel & ~mask;
                                if (trim_off == 0 || (item.nbytes - trim_off) > GGML_SCHED_KV_DIRECT_TAIL_TRIM_MAX) {
                                    need_flush_deferred = true;
                                    break;
                                }
                                item.direct_read_bytes = trim_off;
                                staged_evicts.emplace_back(in_lo + trim_off, in_hi);
                            }
                        }
                    }
                }
                if (need_flush_deferred) {
                    pending_ok = ggml_sched_kv_flush_pending_writes(kvs, /*evict=*/true);
                    for (int b = 0; b < sched->n_backends - 1; ++b) {
                        auto & kv_b = kvs->backends[b];
                        if (!kv_b.ring_bound) {
                            continue;
                        }
                        for (auto & grp : kv_b.groups) {
                            for (auto & item : grp.items) {
                                item.direct_read_bytes = item.nbytes;
                            }
                        }
                    }
                } else if (!staged_evicts.empty()) {
                    kvs->deferred_evict_spans.insert(
                        kvs->deferred_evict_spans.end(), staged_evicts.begin(), staged_evicts.end());
                    ggml_sched_kv_merge_intervals(kvs->deferred_evict_spans);
                }
#endif
            }
            if (pending_ok && reader.flush_all_dirty != nullptr) {
                pre_flushed = reader.flush_all_dirty(reader.ctx, /*force=*/false);
            }
            kvs->pass_pre_flushed = pre_flushed;
            kvs->pass_observed    = true;
        }
    }

    bool any_active = false;
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        auto & kv_b = kvs->backends[b];
        if (!kv_b.ring_bound || kv_b.groups.empty()) {
            continue;
        }
        if (!kv_b.worker_started) {
            kv_b.shutdown = false;
            kv_b.worker = std::thread(ggml_sched_kv_worker_loop, &kv_b);
            kv_b.worker_started = true;
        }
        {
            std::unique_lock<std::mutex> lock(kv_b.mtx);
            kv_b.cv.wait(lock, [&]() { return !kv_b.pass_active; });
            kv_b.abort_pass       = false;
            kv_b.pass_failed      = false;
            kv_b.completed_split  = -1;
            kv_b.pass_pre_flushed = pre_flushed;
            if (offload_flush && b == single_active_b) {
                kv_b.pending_flush_active      = true;
                kv_b.pending_flush_force_all   = offload_force_all;
                kv_b.pending_flush_check_clean = offload_check_clean;
                kv_b.pending_flush_intervals.swap(offload_intervals);
            } else {
                kv_b.pending_flush_active      = false;
                kv_b.pending_flush_force_all   = false;
                kv_b.pending_flush_check_clean = false;
                kv_b.pending_flush_intervals.clear();
            }
            for (auto & sl : kv_b.slots) {
                sl.owner_group = -1;
                // Residency reuse is strictly intra-pass so prior tokens or cache edits are never stale.
                sl.resident.clear();
                sl.resident_through_split = -1;
            }
            for (auto & grp : kv_b.groups) {
                grp.host_read_done = false;
                grp.submitted      = false;
                grp.skipped_reuse  = false;
                grp.ready_token    = 0;
                for (auto & item : grp.items) {
                    item.pending_patches.clear();
                }
            }
            kv_b.pass_gen++;
            kv_b.pass_active = true;
        }
        kv_b.cv.notify_all();
        any_active = true;
    }
    return any_active;
}

static bool ggml_backend_sched_kv_unbind_and_free_rings(ggml_backend_sched_t sched) {
    if (!sched || !sched->kv_stream) {
        return false;
    }
    bool freed_any = false;
    ggml_backend_sched_kv_quiesce(sched, true);
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        if (!kv_b.ring_bound && !kv_b.ring_buf) {
            continue;
        }
        if (kv_b.ring_bound) {
            for (auto & grp : kv_b.groups) {
                for (auto & item : grp.items) {
                    item.input_cpy->buffer = NULL;
                    item.input_cpy->data   = NULL;
                }
            }
            kv_b.ring_bound = false;
        }
        if (kv_b.ring_buf) {
            ggml_backend_synchronize(sched->backends[b]);
            if (kv_b.api && kv_b.stream_ctx) {
                kv_b.api->synchronize(kv_b.stream_ctx);
            }
            ggml_backend_buffer_free(kv_b.ring_buf);
            kv_b.ring_buf  = nullptr;
            kv_b.ring_size = 0;
            freed_any = true;
        }
        for (int p = 0; p < GGML_SCHED_KV_DIRECT_STAGE_SLOTS; ++p) {
            kv_b.direct_stage[p].release();
        }
        for (auto & sl : kv_b.slots) {
            sl.release_token        = 0;
            sl.release_seq          = 0;
            sl.consumed_release_seq = 0;
            sl.owner_group          = -1;
            sl.resident.clear();
            sl.resident_through_split = -1;
        }
        kv_b.groups.clear();
        kv_b.cpy_map.clear();
        kv_b.split_patch_wait.clear();
        kv_b.split_patch_capture.clear();
        kv_b.split_release_groups.clear();
        kv_b.n_slots                = 0;
        kv_b.slot_stride            = 0;
        kv_b.prev_bound_n_slots     = 0;
        kv_b.prev_bound_slot_stride = 0;
        kv_b.needed_ring_size       = 0;
        kv_b.has_ready_after        = false;
    }
    return freed_any;
}

static bool ggml_sched_kv_wait_patch_writers(ggml_backend_sched_t sched, int split_id) {
    if (!sched->kv_stream) {
        return true;
    }
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        if (!kv_b.ring_bound || kv_b.split_patch_wait.empty()) {
            continue;
        }
        auto it = kv_b.split_patch_wait.find(split_id);
        if (it == kv_b.split_patch_wait.end()) {
            continue;
        }
        std::vector<uint64_t> tokens_to_sync;
        {
            std::unique_lock<std::mutex> lock(kv_b.mtx);
            for (int g : it->second) {
                kv_b.cv.wait(lock, [&]() {
                    return kv_b.groups[g].submitted || kv_b.pass_failed || kv_b.abort_pass;
                });
                if (kv_b.pass_failed) {
                    return false;
                }
                if (!kv_b.groups[g].skipped_reuse && kv_b.groups[g].ready_token != 0 && kv_b.api->wait_host_read) {
                    tokens_to_sync.push_back(kv_b.groups[g].ready_token);
                }
            }
        }
        for (uint64_t tok : tokens_to_sync) {
            if (!kv_b.api->wait_host_read(kv_b.stream_ctx, tok)) {
                return false;
            }
        }
    }
    return true;
}

static void ggml_sched_kv_capture_split_patches(ggml_backend_sched_t sched, int split_id) {
    if (!sched->kv_stream) {
        return;
    }
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        if (!kv_b.ring_bound || kv_b.split_patch_capture.empty()) {
            continue;
        }
        auto it = kv_b.split_patch_capture.find(split_id);
        if (it == kv_b.split_patch_capture.end()) {
            continue;
        }
        for (const auto & cap : it->second) {
            ggml_sched_kv_capture_set_rows(kv_b.groups[cap.group_idx].items[cap.item_idx], cap.writer);
        }
    }
}

static bool ggml_sched_kv_release_split(ggml_backend_sched_t sched, int split_backend_id, int split_id) {
    if (!sched->kv_stream || split_backend_id < 0 || split_backend_id >= sched->n_backends - 1) {
        return true;
    }
    auto & kv_b = sched->kv_stream->backends[split_backend_id];
    if (!kv_b.ring_bound || kv_b.split_release_groups.empty()) {
        return true;
    }
    auto it = kv_b.split_release_groups.find(split_id);
    if (it == kv_b.split_release_groups.end()) {
        return true;
    }
    const uint64_t tok = kv_b.api->record_release(kv_b.stream_ctx, sched->backends[split_backend_id]);
    if (tok == 0) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(kv_b.mtx);
        for (int g : it->second) {
            auto & sl = kv_b.slots[static_cast<size_t>(kv_b.groups[g].slot)];
            sl.release_token = tok;
            sl.release_seq++;
            if (sl.owner_group == g) {
                sl.owner_group = -1;
            }
        }
    }
    kv_b.cv.notify_all();
    return true;
}

static void ggml_sched_kv_notify_split_done(ggml_backend_sched_t sched, int split_id) {
    if (!sched->kv_stream) {
        return;
    }
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        auto & kv_b = sched->kv_stream->backends[b];
        if (!kv_b.ring_bound || !kv_b.has_ready_after) {
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(kv_b.mtx);
            if (split_id > kv_b.completed_split) {
                kv_b.completed_split = split_id;
            }
        }
        kv_b.cv.notify_all();
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend; stops after
// the first pass when a pre-allocated tensor cannot be placed (sched->unplaceable)
static void ggml_backend_sched_split_graph_impl(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    sched->prepared_graph = nullptr;
    sched->prepared_reserved = false;
    sched->unplaceable = NULL;
    // reset splits
    ggml_backend_sched_kv_clear_plan(sched);
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->n_stream = 0;
    sched->stream_placed = false;
    sched->stream_cursor = 0;
    sched->is_reset = false;
    sched->is_split = true;

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }
    if (sched->unplaceable != NULL) {
        return;
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 4b: an op that writes through a view (set_rows, the _inplace ops) writes into its view_src's storage, so
    // it runs on the backend that holds that storage: on any other it writes to a copy, or into memory it does not
    // own. If that backend refuses the op, storage not allocated yet moves to the op's backend, with its views.
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (node->view_src == NULL || ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        int * view_src_backend_id = &tensor_backend_id(node->view_src);
        if (*view_src_backend_id == -1 || *view_src_backend_id == *node_backend_id) {
            continue;
        }
        if (ggml_backend_supports_op(sched->backends[*view_src_backend_id], node)) {
            *node_backend_id = *view_src_backend_id;
            SET_CAUSE(node, "4.ipl");
        } else if (node->view_src->buffer == NULL) {
            *view_src_backend_id = *node_backend_id;
            SET_CAUSE(node->view_src, "4.ipl");
            for (int j = 0; j < graph->n_nodes; j++) {
                if (graph->nodes[j]->view_src == node->view_src) {
                    tensor_backend_id(graph->nodes[j]) = *node_backend_id;
                }
            }
        }
    }

    // pass 4c: UMA cross-split storage placement (host -> unified-memory GPU).
    // Keep each tensor's execution backend unchanged (hv_tensor_backend_ids), but when an unallocated
    // host-computed tensor (not a view, not a graph input) is consumed by a GPU whose compute buffer type
    // is directly host-accessible, allocate its storage in that GPU's shared compute buffer so both the
    // host producer and GPU consumer access it in place with zero copy.
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        tensor_alloc_backend_id(leaf) = tensor_backend_id(leaf);
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        tensor_alloc_backend_id(node) = tensor_backend_id(node);
    }
    {
        bool has_uma_gpu = false;
        for (int b = 0; b < sched->n_backends; b++) {
            if (!ggml_backend_buft_is_host(sched->bufts[b]) &&
                ggml_backend_buft_is_host_accessible(sched->bufts[b])) {
                has_uma_gpu = true;
                break;
            }
        }
        if (has_uma_gpu) {
            for (int i = 0; i < graph->n_nodes; i++) {
                struct ggml_tensor * node = graph->nodes[i];
                if (ggml_is_view_op(node->op)) {
                    continue;
                }
                const int consumer_backend_id = tensor_backend_id(node);
                if (consumer_backend_id < 0 ||
                    ggml_backend_buft_is_host(sched->bufts[consumer_backend_id]) ||
                    !ggml_backend_buft_is_host_accessible(sched->bufts[consumer_backend_id])) {
                    continue;
                }
                const ggml_backend_buffer_type_t gpu_buft = sched->bufts[consumer_backend_id];
                const size_t gpu_max_size = ggml_backend_buft_get_max_size(gpu_buft);
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    struct ggml_tensor * base = src->view_src ? src->view_src : src;
                    const bool is_uma_input = sched->uma_input_zero_copy && sched->n_copies == 1 &&
                        (base->flags & GGML_TENSOR_FLAG_INPUT) != 0;
                    if (base->buffer != NULL || base->data != NULL ||
                        (base->op == GGML_OP_NONE && !is_uma_input) ||
                        ((base->flags & GGML_TENSOR_FLAG_INPUT) != 0 && !is_uma_input)) {
                        continue;
                    }
                    const int base_exec_id = tensor_backend_id(base);
                    if (base_exec_id < 0 || base_exec_id == consumer_backend_id ||
                        !ggml_backend_buft_is_host(sched->bufts[base_exec_id])) {
                        continue;
                    }
                    if (tensor_alloc_backend_id(base) != base_exec_id) {
                        continue;
                    }
                    const size_t nbytes = ggml_nbytes(base);
                    if (nbytes == 0 ||
                        ggml_backend_buft_get_alloc_size(gpu_buft, base) != nbytes ||
                        nbytes > gpu_max_size) {
                        continue;
                    }
                    tensor_alloc_backend_id(base) = consumer_backend_id;
                }
            }
            for (int i = 0; i < graph->n_nodes; i++) {
                struct ggml_tensor * node = graph->nodes[i];
                if (node->view_src != NULL) {
                    tensor_alloc_backend_id(node) = tensor_alloc_backend_id(node->view_src);
                }
            }
        }
    }

    // The context of the copies pass 5 makes: for each edge into a node from a tensor on another backend, at most a copy
    // per copy slot and a view of the input for its split, and with several copies the other copies of the graph
    // inputs. Sized for this graph rather than for every node a split with the most inputs, which a long prompt's
    // graph would make gigabytes, committed at once where the OS charges commit on allocation.
    {
        size_t edges = 0;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            const int node_backend_id = tensor_backend_id(node);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src != NULL &&
                    (tensor_backend_id(src) != node_backend_id ||
                     tensor_alloc_backend_id(src) != node_backend_id)) {
                    edges++;
                }
            }
        }
        const size_t objects = edges*(sched->n_copies + 1) + GGML_SCHED_MAX_SPLIT_INPUTS*(sched->n_copies - 1);
        const size_t size = std::max<size_t>(objects, 1)*ggml_tensor_overhead();
        ggml_free(sched->ctx);
        sched->ctx = NULL;
        if (size > sched->context_buffer_size) {
            free(sched->context_buffer);
            sched->context_buffer = (char *) malloc(size);
            if (sched->context_buffer == NULL) {
                GGML_ABORT("%s: failed to allocate %zu bytes for the context\n", __func__, size);
            }
            sched->context_buffer_size = size;
        }
        struct ggml_init_params params = {
            /* .mem_size =   */ sched->context_buffer_size,
            /* .mem_buffer = */ sched->context_buffer,
            /* .no_alloc =   */ true
        };
        sched->ctx = ggml_init(params);
        if (sched->ctx == NULL) {
            GGML_ABORT("%s: failed to initialize context\n", __func__);
        }
    }

    // pass 5: split graph, find tensors that need to be copied
    std::vector<std::vector<struct ggml_tensor *>> split_shared_srcs(1);
    size_t n_overlap_deps = 0;
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        split->n_zero_copy = 0;
        split->has_compute = false;
        split->has_foreign_src = false;
        split->overlap_next = false;
        split->wait_backend_mask = 0;
        int cur_backend_id = split->backend_id;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            bool need_new_split = false;
            if (sched->cpu_gpu_overlap &&
                node_backend_id == cur_backend_id &&
                i_split > 0 &&
                sched->splits[i_split - 1].backend_id == sched->n_backends - 1 &&
                cur_backend_id != sched->n_backends - 1 &&
                split->n_inputs == 0 &&
                split->has_compute &&
                !split->has_foreign_src) {
                // Separate an independent GPU compute prefix (e.g. MoE shared experts) right after a CPU split
                // from the first GPU node that consumes a cross-backend input (e.g. add(moe_out, ffn_shexp))
                // so the prefix can execute asynchronously on GPU while the CPU split runs.
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    const int src_backend_id = tensor_backend_id(src);
                    if (src_backend_id != cur_backend_id) {
                        need_new_split = true;
                        break;
                    }
                }
            }
            if (node_backend_id == cur_backend_id && !need_new_split && split->n_inputs > 0) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // a streamed weight, or a reshape of one (a view: it has no buffer of its own yet), is copied in
                    // a GPU split of its own: the split's work waits for its copy alone
                    if (cur_backend_id != sched->n_backends - 1 && ggml_backend_sched_stream_home(sched, src) != nullptr) {
                        need_new_split = true;
                        break;
                    }
                    // Start a split before copying a new weight or spilled KV view. The next split
                    // can reuse the allocations of operands whose last consumer was in this split.
                    if ((src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) ||
                            ggml_backend_tensor_is_ssd_kv(src)) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_can_read_in_place(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                    // check if the split has too many inputs
                    // FIXME: count the number of inputs instead of only checking when full
                    if (split->n_inputs == GGML_SCHED_MAX_SPLIT_INPUTS) {
                        const size_t id = hash_id(src);
                        int src_backend_id = sched->hv_tensor_backend_ids[id];
                        bool supported = ggml_backend_sched_can_read_in_place(sched, src, cur_backend_id);
                        if (src_backend_id != cur_backend_id && tensor_id_copy(id, cur_backend_id, 0) == NULL && !supported) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                }
                split_shared_srcs.emplace_back();
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                split->n_zero_copy = 0;
                split->has_compute = false;
                split->has_foreign_src = false;
                split->overlap_next = false;
                split->wait_backend_mask = 0;
                cur_backend_id = node_backend_id;
            }

            if (!ggml_is_view_op(node->op) && node->op != GGML_OP_NONE) {
                split->has_compute = true;
            }

            // If this node's output storage lives in another backend's shared compute buffer (pass 4c),
            // synchronize that backend before this split writes into it in case gallocr reused memory from
            // an earlier split on that backend.
            const int node_alloc_id = tensor_alloc_backend_id(node);
            if (node_alloc_id >= 0 && node_alloc_id != cur_backend_id) {
                split->wait_backend_mask |= (1u << node_alloc_id);
            }

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id) {
                    split->has_foreign_src = true;
                }

                if (src->flags & GGML_TENSOR_FLAG_INPUT && sched->n_copies > 1) {
                    if (tensor_id_copy(src_id, src_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[src_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy;
                            if (c == sched->cur_copy) {
                                tensor_copy = src; // use the original tensor as the current copy
                            } else {
                                tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            }
                            ggml_set_input(tensor_copy);
                            ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            tensor_id_copy(src_id, src_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_graph_inputs = sched->n_graph_inputs++;
                        GGML_ASSERT(n_graph_inputs < GGML_SCHED_MAX_SPLIT_INPUTS);
                        sched->graph_inputs[n_graph_inputs] = src;
                    }
                }

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_can_read_in_place(sched, src, cur_backend_id)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        GGML_ASSERT(n_inputs < GGML_SCHED_MAX_SPLIT_INPUTS);
                        split->inputs[n_inputs] = src;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                    if (cur_backend_id != sched->n_backends - 1 && ggml_backend_sched_stream_home(sched, src) != nullptr) {
                        ggml_backend_sched_stream_read(sched, node->src[j], i_split);
                    }
                } else {
                    int src_alloc_id = -1;
                    ggml_backend_sched_tensor_buft(sched, src, &src_alloc_id);
                    const ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
                    const bool is_weight = src_buf != NULL && src_buf->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
                    if (src_backend_id != cur_backend_id) {
                        split->n_zero_copy++;
                        if (!is_weight) {
                            split->wait_backend_mask |= (1u << src_backend_id);
                        }
                    }
                    if (!is_weight && src_alloc_id >= 0 && src_alloc_id != cur_backend_id) {
                        split->wait_backend_mask |= (1u << src_alloc_id);
                    }
                    if (cur_backend_id == sched->n_backends - 1 && !is_weight &&
                        (src_backend_id != cur_backend_id || (src_alloc_id >= 0 && src_alloc_id != cur_backend_id))) {
                        auto & shared = split_shared_srcs[i_split];
                        if (std::find(shared.begin(), shared.end(), src) == shared.end()) {
                            shared.push_back(src);
                        }
                    }
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;

        auto has_overlap_write_conflict = [&](int cpu_split_id, int gpu_split_id) -> bool {
            const auto & shared = split_shared_srcs[cpu_split_id];
            if (shared.empty()) {
                return false;
            }
            const struct ggml_backend_sched_split * next = &sched->splits[gpu_split_id];
            for (int k = next->i_start; k < next->i_end; k++) {
                const struct ggml_tensor * n = graph->nodes[k];
                if (ggml_is_view_op(n->op)) {
                    continue;
                }
                const struct ggml_tensor * mutated = nullptr;
                if (n->view_src != NULL) {
                    mutated = n->view_src;
                } else if (n->buffer != NULL) {
                    mutated = n;
                } else if (n->op == GGML_OP_GATED_DELTA_NET && n->src[6] != NULL) {
                    mutated = n->src[6]->view_src ? n->src[6]->view_src : n->src[6];
                } else if (n->op == GGML_OP_OPT_STEP_ADAMW || n->op == GGML_OP_OPT_STEP_SGD) {
                    mutated = n->src[0] ? (n->src[0]->view_src ? n->src[0]->view_src : n->src[0]) : nullptr;
                }
                if (mutated == nullptr) {
                    continue;
                }
                for (const struct ggml_tensor * s : shared) {
                    const struct ggml_tensor * s_base = s->view_src ? s->view_src : s;
                    if (s_base == mutated) {
                        return true;
                    }
                }
            }
            return false;
        };

        for (int s = 0; s + 1 < sched->n_splits; s++) {
            struct ggml_backend_sched_split * cur  = &sched->splits[s];
            struct ggml_backend_sched_split * next = &sched->splits[s + 1];
            cur->overlap_next =
                sched->cpu_gpu_overlap &&
                cur->backend_id == sched->n_backends - 1 &&
                next->backend_id != cur->backend_id &&
                next->n_inputs == 0 &&
                next->has_compute &&
                !next->has_foreign_src &&
                (next->wait_backend_mask & ~(1u << next->backend_id)) == 0 &&
                !has_overlap_write_conflict(s, s + 1);
            if (cur->overlap_next) {
                n_overlap_deps += split_shared_srcs[s].size();
            }
        }
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + sched->n_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sched->n_copies + (int) n_overlap_deps;

    // remember the actual graph_size for performing reallocation checks later [GGML_SCHED_DEBUG_REALLOC]
    sched->debug_prev_graph_size = sched->debug_graph_size;
    sched->debug_graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    if (sched->backend_ids_size < (size_t) graph_size) {
        int ** arrays[] = { &sched->node_backend_ids, &sched->leaf_backend_ids,
                            &sched->prev_node_backend_ids, &sched->prev_leaf_backend_ids };
        for (int ** array : arrays) {
            *array = (int *) realloc(*array, graph_size * sizeof(int));
            GGML_ASSERT(*array != NULL);
            memset(*array + sched->backend_ids_size, 0, (graph_size - sched->backend_ids_size) * sizeof(int));
        }
        sched->backend_ids_size = graph_size;
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        // Optimize this split of the graph. This needs to happen before we make graph_copy,
        // so they are in sync.
        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph);

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            const int input_alloc_id = sched->hv_tensor_alloc_backend_ids[input_id] != -1
                ? sched->hv_tensor_alloc_backend_ids[input_id]
                : sched->hv_tensor_backend_ids[input_id];
            sched->node_backend_ids[graph_copy->n_nodes] = input_alloc_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            assert(graph_copy->size > graph_copy->n_nodes);
            const size_t node_id = hash_id(graph->nodes[j]);
            const int node_alloc_id = sched->hv_tensor_alloc_backend_ids[node_id] != -1
                ? sched->hv_tensor_alloc_backend_ids[node_id]
                : sched->hv_tensor_backend_ids[node_id];
            sched->node_backend_ids[graph_copy->n_nodes] = node_alloc_id;
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];
        }

        // If the immediately preceding CPU split overlaps concurrently with this GPU split,
        // extend the lifetime of all zero-copy non-weight tensors read by that CPU split past
        // this GPU split so gallocr neither reuses their memory nor overwrites them in place.
        if (i > 0 && sched->splits[i - 1].overlap_next) {
            for (struct ggml_tensor * src : split_shared_srcs[i - 1]) {
                assert(graph_copy->size > graph_copy->n_nodes);
                struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, src);
                dep->src[0] = src;
                const size_t src_id = hash_id(src);
                const int src_alloc_id = sched->hv_tensor_alloc_backend_ids[src_id] != -1
                    ? sched->hv_tensor_alloc_backend_ids[src_id]
                    : sched->hv_tensor_backend_ids[src_id];
                sched->node_backend_ids[graph_copy->n_nodes] = src_alloc_id;
                graph_copy->nodes[graph_copy->n_nodes++] = dep;
            }
        }
    }

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        const size_t leaf_id = hash_id(leaf);
        const int leaf_alloc_id = sched->hv_tensor_alloc_backend_ids[leaf_id] != -1
            ? sched->hv_tensor_alloc_backend_ids[leaf_id]
            : sched->hv_tensor_backend_ids[leaf_id];
        sched->leaf_backend_ids[graph_copy->n_leafs] = leaf_alloc_id;
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }

    // the streamed weights in the order the splits copy them, each read first by the split whose input it is; their
    // copies placed by the runtime when the splits copy them one at a time on one GPU
    if (sched->n_stream > 0) {
        int found = 0;
        int stream_backend_id = -1;
        for (int i = 0; i < sched->n_splits; i++) {
            const struct ggml_backend_sched_split * split = &sched->splits[i];
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * copy = tensor_id_copy(hash_id(split->inputs[j]), split->backend_id, sched->cur_copy);
                for (int k = 0; k < sched->n_stream; k++) {
                    if (sched->stream_copies[k] == copy) {
                        sched->stream_weights[k] = ggml_backend_sched_stream_home(sched, split->inputs[j]);
                        stream_backend_id = stream_backend_id == -1 || stream_backend_id == split->backend_id ?
                            split->backend_id : -2;
                        found++;
                        break;
                    }
                }
            }
        }
        // the items in copy order (a copy is read first by the split that copies it, so the reads list them so)
        if (found == sched->n_stream && stream_backend_id >= 0 && sched->n_copies == 1) {
            sched->stream_placed = sched->ssd_hooks->stream_place(sched->ssd_userdata,
                sched->backends[stream_backend_id], sched->stream_weights, sched->stream_copies, sched->n_stream);
        }
    }

    ggml_backend_sched_kv_plan(sched, graph);
}

// Whether the last split placed every tensor; when it did not, the graph is refused: the scheduler is reset and the
// call that split it fails.
static bool ggml_backend_sched_placed(ggml_backend_sched_t sched) {
    const struct ggml_tensor * tensor = sched->unplaceable;
    if (tensor == NULL) {
        return true;
    }
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_LOG_WARN("%s: pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s): the graph is refused\n",
        __func__, tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    ggml_backend_sched_reset(sched);
    return false;
}

// A caller that has no failure to return cannot run a graph it cannot place.
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    ggml_backend_sched_split_graph_impl(sched, graph);
    if (sched->unplaceable != NULL) {
        const struct ggml_tensor * tensor = sched->unplaceable;
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
        if (!sched->auto_reserve) {
            GGML_LOG_ERROR("%s: explicit graph reservation required\n", __func__);
            return false;
        }
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && sched->debug_prev_graph_size == sched->debug_graph_size;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->debug_graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            if (ggml_backend_sched_kv_unbind_and_free_rings(sched)) {
                ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
            }
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

void ggml_backend_sched_set_ssd_runtime(ggml_backend_sched_t sched,
        const struct ggml_backend_sched_ssd_hooks * hooks, void * userdata) {
    GGML_ASSERT(sched && !sched->is_alloc);
    GGML_ASSERT(!hooks || (hooks->version == 2 && hooks->size == sizeof(*hooks) && hooks->stream_home &&
        hooks->stream_place && hooks->stream_copy && hooks->stream_release && hooks->phase && hooks->stats &&
        hooks->reset));
    sched->ssd_hooks = hooks;
    sched->ssd_userdata = userdata;
}

void ggml_backend_sched_set_kv_direct_reader(ggml_backend_sched_t sched,
        const struct ggml_backend_kv_direct_reader * reader) {
    if (!sched || !sched->kv_stream) {
        return;
    }
    ggml_backend_sched_kv_quiesce(sched, true);
    ggml_sched_kv_consume_flush_failure(sched);
    auto * kvs = sched->kv_stream;
    const bool prev_flushed = ggml_sched_kv_flush_pending_writes(kvs, /*evict=*/true);
    kvs->dirty_spans.clear();
    kvs->deferred_dirty_spans.clear();
    kvs->deferred_evict_spans.clear();
    kvs->has_pending_ssd_writes = false;
    kvs->pending_writes_unknown = false;
    kvs->pass_had_unknown_write = false;
    kvs->pass_cpu_read_ssd      = false;
    kvs->pass_observed          = false;
    kvs->pass_pre_flushed       = false;

    struct ggml_backend_kv_direct_reader next = {};
    const bool enable = reader != NULL && reader->owns_range != NULL && reader->read_range != NULL;
    if (enable) {
        next = *reader;
    }
    // No compute pass has executed under the newly attached reader yet, and any prior pending
    // writes were flushed above, so an intervening synchronize before the first pass is a no-op.
    kvs->pass_already_finished = enable && prev_flushed;
    kvs->direct_reader = next;
    for (int b = 0; b < sched->n_backends; ++b) {
        auto & kv_b = kvs->backends[b];
        {
            std::lock_guard<std::mutex> lock(kv_b.mtx);
            kv_b.direct_reader = next;
        }
        kv_b.pass_flush_failed.store(false, std::memory_order_relaxed);
        kv_b.pass_mmap_fallback.store(false, std::memory_order_relaxed);
        if (!enable) {
            for (int p = 0; p < GGML_SCHED_KV_DIRECT_STAGE_SLOTS; ++p) {
                const uint64_t tok = kv_b.direct_stage[p].pending_ready_token;
                if (tok != 0 && kv_b.api && kv_b.stream_ctx) {
                    if (kv_b.api->wait_host_read) {
                        (void) kv_b.api->wait_host_read(kv_b.stream_ctx, tok);
                    } else {
                        kv_b.api->synchronize(kv_b.stream_ctx);
                    }
                }
                kv_b.direct_stage[p].pending_ready_token = 0;
            }
            ggml_backend_sched_kv_stash_or_release(kvs, kv_b);
        }
    }
}

ggml_backend_kv_stage_cache_t ggml_backend_kv_stage_cache_new(void) {
    return new (std::nothrow) ggml_backend_kv_stage_cache();
}

void ggml_backend_kv_stage_cache_clear(ggml_backend_kv_stage_cache_t cache) {
    if (!cache) {
        return;
    }
    std::vector<ggml_sched_kv_cached_stages> dead;
    {
        std::lock_guard<std::mutex> lock(cache->mtx);
        dead.swap(cache->entries);
    }
}

void ggml_backend_kv_stage_cache_free(ggml_backend_kv_stage_cache_t cache) {
    if (!cache) {
        return;
    }
    ggml_backend_kv_stage_cache_clear(cache);
    delete cache;
}

void ggml_backend_sched_set_kv_stage_cache(
        ggml_backend_sched_t sched,
        ggml_backend_kv_stage_cache_t cache) {
    if (!sched || !sched->kv_stream) {
        return;
    }
    ggml_backend_sched_kv_quiesce(sched, true);
    sched->kv_stream->stage_cache = cache;
    for (int b = 0; b < sched->n_backends; ++b) {
        sched->kv_stream->backends[b].stage_cache = cache;
    }
}

bool ggml_backend_sched_kv_has_direct_stream(
        ggml_backend_sched_t sched,
        const struct ggml_tensor * tensor) {
    if (!sched || !sched->kv_stream || sched->kv_stream->env_slots == 0 || sched->n_copies != 1) {
        return false;
    }
    const auto & reader = sched->kv_stream->direct_reader;
    if (!reader.owns_range || !reader.read_range || !tensor || !tensor->data) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(tensor);
    if (nbytes == 0 || !ggml_sched_kv_uses_direct(reader, tensor->data, nbytes)) {
        return false;
    }
    if (reader.is_direct_io && !reader.is_direct_io(reader.ctx, tensor->data, nbytes)) {
        return false;
    }
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        if (ggml_backend_sched_kv_ensure_backend(sched, b)) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_sched_kv_finish_ssd_pass_deferred(
        ggml_backend_sched_t sched,
        size_t max_defer_bytes) {
    if (!sched || !sched->kv_stream) {
        return false;
    }
    auto * kvs = sched->kv_stream;
    const auto & reader = kvs->direct_reader;
    if (!reader.owns_range || !reader.flush_ranges) {
        kvs->dirty_spans.clear();
        kvs->deferred_dirty_spans.clear();
        kvs->deferred_evict_spans.clear();
        kvs->has_pending_ssd_writes = false;
        kvs->pending_writes_unknown = false;
        kvs->pass_had_unknown_write = false;
        kvs->pass_cpu_read_ssd      = false;
        kvs->pass_observed          = false;
        kvs->pass_already_finished  = false;
        return false;
    }
    ggml_backend_sched_kv_quiesce(sched, false);
    ggml_sched_kv_consume_flush_failure(sched);
    bool any_mmap_fallback = false;
    for (int b = 0; b < sched->n_backends - 1; ++b) {
        if (kvs->backends[b].pass_mmap_fallback.exchange(false, std::memory_order_acq_rel)) {
            any_mmap_fallback = true;
        }
    }
    const bool observed     = kvs->pass_observed;
    const bool had_unknown  = kvs->pass_had_unknown_write || kvs->pending_writes_unknown;
    const bool cpu_read_ssd = kvs->pass_cpu_read_ssd || any_mmap_fallback;

    kvs->pass_observed          = false;
    kvs->pass_had_unknown_write = false;
    kvs->pending_writes_unknown = false;
    kvs->pass_cpu_read_ssd      = false;

    const bool has_deferred = !kvs->deferred_dirty_spans.empty() || !kvs->deferred_evict_spans.empty();

    // Repeated finish calls with no intervening compute pass (e.g. decode(n_outputs == 0)
    // followed by llama_context::synchronize()) are clean no-ops unless an immediate flush
    // (max_defer_bytes == 0) was requested while deferred spans are still buffered.
    if (!observed && kvs->pass_already_finished && !had_unknown && !cpu_read_ssd &&
            !kvs->has_pending_ssd_writes && kvs->dirty_spans.empty()) {
        if (max_defer_bytes == 0 && has_deferred) {
            std::vector<std::pair<uintptr_t, uintptr_t>> all;
            all.reserve(kvs->deferred_dirty_spans.size() + kvs->deferred_evict_spans.size());
            all.insert(all.end(), kvs->deferred_dirty_spans.begin(), kvs->deferred_dirty_spans.end());
            all.insert(all.end(), kvs->deferred_evict_spans.begin(), kvs->deferred_evict_spans.end());
            const bool flushed = ggml_sched_kv_flush_intervals(kvs, all, /*evict=*/true);
            kvs->deferred_dirty_spans.clear();
            kvs->deferred_evict_spans.clear();
            kvs->pass_already_finished = flushed;
            return flushed;
        }
        return true;
    }

    if (!observed || had_unknown || cpu_read_ssd) {
        kvs->dirty_spans.clear();
        kvs->deferred_dirty_spans.clear();
        kvs->deferred_evict_spans.clear();
        kvs->has_pending_ssd_writes = false;
        kvs->pass_already_finished  = false;
        return false;
    }

    if (!ggml_sched_kv_append_dirty_spans(kvs->dirty_spans, kvs->deferred_dirty_spans)) {
        kvs->dirty_spans.clear();
        kvs->deferred_dirty_spans.clear();
        kvs->deferred_evict_spans.clear();
        kvs->has_pending_ssd_writes = false;
        kvs->pass_already_finished  = false;
        return false;
    }
    kvs->dirty_spans.clear();
    kvs->has_pending_ssd_writes = false;

    if (kvs->deferred_dirty_spans.empty() && kvs->deferred_evict_spans.empty()) {
        kvs->pass_already_finished = true;
        return true;
    }

    if (max_defer_bytes > 0) {
        ggml_sched_kv_merge_intervals(kvs->deferred_evict_spans);
        const size_t deferred_bytes = ggml_sched_kv_page_aligned_bytes(
            kvs->deferred_dirty_spans, kvs->deferred_evict_spans);
        if (deferred_bytes <= max_defer_bytes) {
            kvs->pass_already_finished = true;
            return true;
        }
    }

    std::vector<std::pair<uintptr_t, uintptr_t>> all;
    all.reserve(kvs->deferred_dirty_spans.size() + kvs->deferred_evict_spans.size());
    all.insert(all.end(), kvs->deferred_dirty_spans.begin(), kvs->deferred_dirty_spans.end());
    all.insert(all.end(), kvs->deferred_evict_spans.begin(), kvs->deferred_evict_spans.end());
    const bool flushed = ggml_sched_kv_flush_intervals(kvs, all, /*evict=*/true);
    kvs->deferred_dirty_spans.clear();
    kvs->deferred_evict_spans.clear();
    kvs->pass_already_finished = flushed;
    return flushed;
}

bool ggml_backend_sched_kv_finish_ssd_pass(ggml_backend_sched_t sched) {
    return ggml_backend_sched_kv_finish_ssd_pass_deferred(sched, 0);
}

void ggml_backend_sched_ssd_set_profile_phase(ggml_backend_sched_t sched, int phase) {
    if (sched && sched->ssd_hooks) { sched->ssd_hooks->phase(sched->ssd_userdata, phase); }
}

void ggml_backend_sched_ssd_set_dense_decode(ggml_backend_sched_t sched, bool decode) {
    (void) sched; (void) decode; // The supported dense layout applies to both phases.
}

void ggml_backend_sched_ssd_copy_stats_get(ggml_backend_sched_t sched,
        struct ggml_backend_sched_ssd_copy_stats * stats) {
    if (!stats) { return; }
    *stats = {};
    if (sched && sched->ssd_hooks) { sched->ssd_hooks->stats(sched->ssd_userdata, stats); }
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;

    const bool kv_pass_active = ggml_sched_kv_begin_pass(sched);
    const bool has_ssd_reader = sched->kv_stream && sched->kv_stream->direct_reader.owns_range != nullptr;
    struct kv_pass_guard {
        ggml_backend_sched_t sched;
        bool active;
        bool has_reader;
        bool succeeded;
        ~kv_pass_guard() {
            if (active) {
                ggml_backend_sched_kv_quiesce(sched, true);
            }
            if (!succeeded && has_reader && sched->kv_stream) {
                sched->kv_stream->has_pending_ssd_writes = true;
                sched->kv_stream->pending_writes_unknown = true;
                sched->kv_stream->pass_had_unknown_write = true;
                sched->kv_stream->pass_already_finished  = false;
            }
        }
    } kv_guard{sched, kv_pass_active, has_ssd_reader, false};

    struct stream_release_guard {
        ggml_backend_sched_t sched;
        std::vector<ggml_backend_t> copied;
        explicit stream_release_guard(ggml_backend_sched_t s) : sched(s) {
            if (s->stream_placed && s->n_stream > 0) {
                copied.assign((size_t) s->n_stream, NULL);
            }
        }
        void mark_copied(int k, ggml_backend_t backend) {
            if (k >= 0 && (size_t) k < copied.size()) {
                copied[(size_t) k] = backend;
            }
        }
        void release(int k, ggml_backend_t backend) {
            sched->ssd_hooks->stream_release(sched->ssd_userdata, backend, k);
            if (k >= 0 && (size_t) k < copied.size()) {
                copied[(size_t) k] = NULL;
            }
        }
        ~stream_release_guard() {
            if (!sched->stream_placed || !sched->ssd_hooks) {
                return;
            }
            for (size_t k = 0; k < copied.size(); ++k) {
                if (copied[k] != NULL) {
                    sched->ssd_hooks->stream_release(sched->ssd_userdata, copied[k], (int) k);
                }
            }
        }
    } stream_guard(sched);

    ggml_tensor * prev_ids_tensor = nullptr;
    std::vector<int32_t> ids;
    std::vector<ggml_bitset_t> used_ids;

    int prev_backend_id = -1;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        if (sched->abort_callback && sched->abort_callback(sched->abort_callback_data)) {
            return GGML_STATUS_ABORTED;
        }
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];

        // Ensure any producer or shared-buffer backend has finished async work before this split
        // reads zero-copy inputs or writes into reused/shared memory regions.
        uint32_t wait_mask = split->wait_backend_mask;
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            wait_mask |= (1u << prev_backend_id);
        }
        wait_mask &= ~(1u << split_backend_id);
        if (wait_mask != 0) {
            const bool split_is_host = ggml_backend_buft_is_host(sched->bufts[split_backend_id]);
            for (int b = 0; b < sched->n_backends; b++) {
                if ((wait_mask & (1u << b)) == 0) {
                    continue;
                }
                if (!split_is_host && sched->events[b][sched->cur_copy] != NULL) {
                    ggml_backend_event_synchronize(sched->events[b][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(sched->backends[b]);
                }
            }
        }

        // the backends whose reads of this split's inputs are queued, synchronized once each before the split runs
        ggml_backend_t queued_reads[GGML_SCHED_MAX_BACKENDS];
        int n_queued_reads = 0;
        int waited_kv_group = -1;

        // copy the input tensors to the split backend
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
            struct ggml_tensor * input = split->inputs[input_id];
            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

            if (input->flags & GGML_TENSOR_FLAG_INPUT) {
                // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
                if (has_ssd_reader && input->data) {
                    const size_t nb = ggml_nbytes(input);
                    if (nb > 0 && ggml_sched_kv_uses_direct(sched->kv_stream->direct_reader, input->data, nb)) {
                        sched->kv_stream->pass_cpu_read_ssd = true;
                    }
                }
                ggml_backend_buffer_t in_buf = input->view_src ? input->view_src->buffer : input->buffer;
                if (sched->stage_h2d[split_backend_id] != NULL &&
                    in_buf != NULL && ggml_backend_buffer_is_host(in_buf) &&
                    input->data != NULL && input_cpy->data != NULL &&
                    ggml_are_same_layout(input, input_cpy)) {
                    if (input_backend != NULL) {
                        ggml_backend_synchronize(input_backend);
                    }
                    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                        ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                    }
                    if (sched->stage_h2d[split_backend_id](split_backend, input_cpy, 0, input->data, ggml_nbytes(input))) {
                        continue;
                    }
                }
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }
                ggml_backend_tensor_copy(input, input_cpy);
            } else {
                // a streamed weight's placed copy: the runtime orders its bytes before the split's work, and the
                // memory it lands in is the runtime's, which no earlier work of the split backend reads
                const int stream_item = ggml_backend_sched_stream_item(sched, input_cpy);
                if (stream_item >= 0) {
                    if (!sched->ssd_hooks->stream_copy(sched->ssd_userdata, split_backend, stream_item)) {
                        return GGML_STATUS_FAILED;
                    }
                    stream_guard.mark_copied(stream_item, split_backend);
                    continue;
                }

                // Async layer-ahead streamed spilled KV input placed in the backend's KV ring.
                if (kv_pass_active && split_backend_id < sched->n_backends - 1) {
                    auto & kv_b = sched->kv_stream->backends[split_backend_id];
                    if (kv_b.ring_bound && !kv_b.cpy_map.empty()) {
                        auto it_kv = kv_b.cpy_map.find(input_cpy);
                        if (it_kv != kv_b.cpy_map.end()) {
                            const int g_idx = it_kv->second.first;
                            const int i_idx = it_kv->second.second;
                            auto & grp = kv_b.groups[g_idx];
                            if (waited_kv_group != g_idx) {
                                uint64_t ready_tok = 0;
                                bool reused = false;
                                {
                                    std::unique_lock<std::mutex> lock(kv_b.mtx);
                                    kv_b.cv.wait(lock, [&]() {
                                        return grp.submitted || kv_b.pass_failed || kv_b.abort_pass;
                                    });
                                    if (kv_b.pass_failed) {
                                        return GGML_STATUS_FAILED;
                                    }
                                    ready_tok = grp.ready_token;
                                    reused    = grp.skipped_reuse;
                                }
                                if (!reused && ready_tok != 0) {
                                    if (!kv_b.api->wait_ready(kv_b.stream_ctx, split_backend, ready_tok)) {
                                        return GGML_STATUS_FAILED;
                                    }
                                }
                                waited_kv_group = g_idx;
                            }
                            if (!grp.skipped_reuse) {
                                if (!ggml_sched_kv_apply_patches(sched->kv_stream, kv_b, split_backend, grp.items[i_idx])) {
                                    return GGML_STATUS_FAILED;
                                }
                            } else {
                                grp.items[i_idx].pending_patches.clear();
                            }
                            continue;
                        }
                    }
                }

                // Any non-ring copy of an SSD-owned input reads through the host mmap view.
                if (has_ssd_reader && input->data) {
                    const struct ggml_tensor * in_root = ggml_sched_kv_root(input);
                    if (in_root && in_root->buffer && in_root->buffer->usage == GGML_BACKEND_BUFFER_USAGE_SSD_KV) {
                        const size_t nb = ggml_nbytes(input);
                        if (nb > 0 && ggml_sched_kv_uses_direct(
                                sched->kv_stream->direct_reader, input->data, nb)) {
                            sched->kv_stream->pass_cpu_read_ssd = true;
                        }
                    }
                }

                // Check whether this input uses the MoE sparse expert-subset copy path.
                ggml_tensor * node = split->graph.n_nodes > 0 ? split->graph.nodes[0] : nullptr;
                const bool is_moe_expert_copy =
                    node != nullptr &&
                    input->buffer != NULL &&
                    ggml_backend_buffer_get_usage(input->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    ggml_backend_buffer_is_host(input->buffer) &&
                    node->src[0] == input_cpy && node->op == GGML_OP_MUL_MAT_ID;

                // Fast eager-staged H2D copy for small host->device split transfers (e.g. CPU->GPU
                // embedding/activation handoffs) ordered directly on split_backend's compute stream.
                if (!is_moe_expert_copy && sched->stage_h2d[split_backend_id] != NULL) {
                    ggml_backend_buffer_t in_buf = input->view_src ? input->view_src->buffer : input->buffer;
                    if (in_buf != NULL && ggml_backend_buffer_is_host(in_buf) &&
                        input->data != NULL && input_cpy->data != NULL &&
                        ggml_are_same_layout(input, input_cpy)) {
                        if (input_backend != NULL) {
                            ggml_backend_synchronize(input_backend);
                        }
                        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                            ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                        }
                        if (sched->stage_h2d[split_backend_id](split_backend, input_cpy, 0, input->data, ggml_nbytes(input))) {
                            continue;
                        }
                    }
                }

                // Non-ring fast H2D copy for discrete GPU backends (e.g., packed sparse KV rows):
                // uses compute-stream pinned-bounce DMA without draining the GPU.
                if (!is_moe_expert_copy &&
                    sched->kv_stream && sched->kv_stream->env_slots != 0 &&
                    split_backend_id < sched->n_backends - 1) {
                    ggml_backend_buffer_t in_buf = input->view_src ? input->view_src->buffer : input->buffer;
                    const size_t nbytes = ggml_nbytes(input);
                    auto & kv_b_probe = sched->kv_stream->backends[split_backend_id];
                    // Non-ring patch_h2d uses a compact pinned bump-ring suited for small/medium
                    // packed transfers (<= 8 MiB); larger fallback copies use direct tensor_copy.
                    const bool worth_stream = nbytes <= (8ULL << 20) &&
                        (kv_b_probe.stream_ctx != nullptr || nbytes >= (256ULL << 10));
                    if (worth_stream && in_buf && ggml_backend_buffer_is_host(in_buf) &&
                        input->data && input_cpy->buffer &&
                        ggml_backend_buffer_get_type(input_cpy->buffer) == sched->bufts[split_backend_id] &&
                        ggml_are_same_layout(input, input_cpy) &&
                        ggml_backend_sched_kv_ensure_backend(sched, split_backend_id)) {
                        auto & kv_b = sched->kv_stream->backends[split_backend_id];
                        const bool is_host_direct =
                            (kv_b.api->flags & GGML_BACKEND_KV_STREAM_FLAG_HOST_DIRECT) != 0 ||
                            ggml_backend_buft_is_host_accessible(sched->bufts[split_backend_id]);
                        if (!is_host_direct) {
                            ggml_backend_synchronize(input_backend);
                            if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                                ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                            }
                            if (kv_b.api->patch_h2d(kv_b.stream_ctx, split_backend, input_cpy, 0, input->data, nbytes)) {
                                continue;
                            }
                        }
                    }
                }

                // wait for the split backend to finish using the input before overwriting it
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                } else {
                    ggml_backend_synchronize(split_backend);
                }

                // when offloading MoE weights, we can reduce the amount of data copied by copying only the experts that are used
                if (is_moe_expert_copy) {

                    const int64_t n_expert   = node->op == GGML_OP_MUL_MAT_ID ? input->ne[2] : input->ne[1];
                    const size_t expert_size = node->op == GGML_OP_MUL_MAT_ID ? input->nb[2] : input->nb[1];

                    ggml_backend_synchronize(input_backend);

                    // get the ids
                    ggml_tensor * ids_tensor = node->src[2];
                    ggml_backend_t ids_backend = split_backend;

                    // if the ids tensor is also an input of the split, it may not have been copied yet to the split backend
                    // in that case, we use the original ids tensor
                    for (int i = input_id + 1; i < split->n_inputs; i++) {
                        if (ids_tensor == tensor_copy(split->inputs[i], split_backend_id, sched->cur_copy)) {
                            ids_tensor = split->inputs[i];
                            ids_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[i]);
                            break;
                        }
                    }

                    if (ids_tensor != prev_ids_tensor) {
                        ids.resize(ggml_nbytes(ids_tensor) / sizeof(int32_t));
                        ggml_backend_tensor_get_async(ids_backend, ids_tensor, ids.data(), 0, ggml_nbytes(ids_tensor));
                        ggml_backend_synchronize(ids_backend);

                        // find the used experts
                        used_ids.clear();
                        used_ids.resize(ggml_bitset_size(n_expert));
                        for (int64_t i1 = 0; i1 < ids_tensor->ne[1]; i1++) {
                            for (int64_t i0 = 0; i0 < ids_tensor->ne[0]; i0++) {
                                int32_t id = ids[i1 * ids_tensor->nb[1]/sizeof(int32_t) + i0 * ids_tensor->nb[0]/sizeof(int32_t)];
                                GGML_ASSERT(id >= 0 && id < n_expert);
                                ggml_bitset_set(used_ids.data(), id);
                            }
                        }

                        prev_ids_tensor = ids_tensor;
                    }

                    // group consecutive experts and copy them together
                    auto copy_experts = [&](int32_t first_id, int32_t last_id) {
                        const size_t expert_offset = first_id * expert_size;
                        const size_t expert_size_copy =  (last_id - first_id + 1) * expert_size;
                        const size_t padding = std::min<size_t>(expert_size, 512);
                        const size_t padding_end = last_id < n_expert - 1 ? padding : 0;

                        ggml_backend_tensor_set_async(split_backend,
                            input_cpy,
                            (const uint8_t *)input->data + expert_offset, expert_offset,
                            // copy a bit extra at the to ensure there are no NaNs in the padding of the last expert
                            // this is necessary for MMQ in the CUDA backend
                            expert_size_copy + padding_end);
                    };

                    int id = 0;
                    while (!ggml_bitset_get(used_ids.data(), id)) {
                        id++;
                    }
                    int32_t first_id = id;
                    int32_t last_id = first_id;

                    for (++id; id < n_expert; ++id) {
                        if (!ggml_bitset_get(used_ids.data(), id)) {
                            continue;
                        }

                        if (id == last_id + 1) {
                            last_id = id;
                            continue;
                        }

                        copy_experts(first_id, last_id);

                        first_id = id;
                        last_id = id;
                    }
                    copy_experts(first_id, last_id);
                } else {
                    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
                    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
                    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                        // Into host memory from the input backend's own buffer: the read is queued on that backend, which
                        // is synchronized once for all of the split's inputs before it runs, where a synchronous read
                        // waits for each (on Vulkan a submission and a fence wait a read).
                        const bool queued = input_backend->iface.get_tensor_async != NULL && input->buffer != NULL &&
                            input_cpy->buffer != NULL && ggml_backend_buffer_is_host(input_cpy->buffer) &&
                            ggml_backend_buffer_get_type(input->buffer) == ggml_backend_get_default_buffer_type(input_backend);
                        if (!queued) {
                            ggml_backend_synchronize(input_backend);
                        }
                        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
                        } else {
                            ggml_backend_synchronize(split_backend);
                        }
                        if (queued) {
                            input_backend->iface.get_tensor_async(input_backend, input, input_cpy->data, 0, ggml_nbytes(input));
                            bool listed = false;
                            for (int i = 0; i < n_queued_reads; i++) {
                                listed = listed || queued_reads[i] == input_backend;
                            }
                            if (!listed) {
                                queued_reads[n_queued_reads++] = input_backend;
                            }
                        } else {
                            ggml_backend_tensor_copy(input, input_cpy);
                        }
                    }
                }
            }
        }

        for (int i = 0; i < n_queued_reads; i++) {
            ggml_backend_synchronize(queued_reads[i]);
        }

        // Before a CPU split mutates a prefetched SSD_KV buffer via SET_ROWS, wait until the KV
        // worker has finished reading host memory for the affected group(s).
        if (kv_pass_active && !ggml_sched_kv_wait_patch_writers(sched, split_id)) {
            return GGML_STATUS_FAILED;
        }

        if (!sched->callback_eval) {
            if (split->overlap_next && split_id + 1 < sched->n_splits) {
                struct ggml_backend_sched_split * next = &splits[split_id + 1];
                ggml_backend_t next_backend = sched->backends[next->backend_id];

                // All inputs of this CPU split have been copied to host memory and synchronized.
                // Launch the immediately following independent GPU split asynchronously before
                // running the synchronous CPU split so GPU work (e.g. shared experts) overlaps CPU/SSD work.
                enum ggml_status ec_next = ggml_backend_graph_compute_async(next_backend, &next->graph);
                if (ec_next != GGML_STATUS_SUCCESS) {
                    return ec_next;
                }
                if (sched->stream_placed) {
                    for (int k = 0; k < sched->n_stream; k++) {
                        if (sched->stream_last_split[k] == split_id + 1) {
                            stream_guard.release(k, next_backend);
                        }
                    }
                }
                if (kv_pass_active && !ggml_sched_kv_release_split(sched, next->backend_id, split_id + 1)) {
                    return GGML_STATUS_FAILED;
                }
                if (sched->events[next->backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_record(sched->events[next->backend_id][sched->cur_copy], next_backend);
                }

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
                if (ec != GGML_STATUS_SUCCESS) {
                    ggml_backend_synchronize(next_backend);
                    return ec;
                }
                if (has_ssd_reader) {
                    ggml_sched_kv_record_split_ssd_access(sched, split_id);
                    ggml_sched_kv_record_split_ssd_access(sched, split_id + 1);
                }
                if (kv_pass_active) {
                    ggml_sched_kv_capture_split_patches(sched, split_id);
                }
                if (sched->stream_placed) {
                    for (int k = 0; k < sched->n_stream; k++) {
                        if (sched->stream_last_split[k] == split_id) {
                            stream_guard.release(k, split_backend);
                        }
                    }
                }
                if (kv_pass_active) {
                    ggml_sched_kv_notify_split_done(sched, split_id + 1);
                }
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
                }

                prev_backend_id = next->backend_id;
                split_id++;
                continue;
            }

            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv;
                struct ggml_cgraph * run_graph = &split->graph;
                if (j0 > 0 || j1 < split->graph.n_nodes - 1) {
                    gv = ggml_graph_view(&split->graph, j0, j1 + 1);
                    run_graph = &gv;
                }

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, run_graph);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                if (need) {
                    // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                    ggml_backend_synchronize(split_backend);

                    if (!sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                        return GGML_STATUS_ABORTED;
                    }
                }

                j0 = j1;
            }
        }

        if (has_ssd_reader) {
            ggml_sched_kv_record_split_ssd_access(sched, split_id);
        }
        if (kv_pass_active) {
            ggml_sched_kv_capture_split_patches(sched, split_id);
        }

        // the work that reads these streamed copies is all queued
        if (sched->stream_placed) {
            for (int k = 0; k < sched->n_stream; k++) {
                if (sched->stream_last_split[k] == split_id) {
                    stream_guard.release(k, split_backend);
                }
            }
        }
        if (kv_pass_active) {
            if (!ggml_sched_kv_release_split(sched, split_backend_id, split_id)) {
                return GGML_STATUS_FAILED;
            }
            ggml_sched_kv_notify_split_done(sched, split_id);
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        prev_backend_id = split_backend_id;
    }

    if (kv_pass_active) {
        ggml_backend_sched_kv_quiesce(sched, false);
        kv_guard.active = false;
    }
    kv_guard.succeeded = true;

    return GGML_STATUS_SUCCESS;
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->auto_reserve = true;
    sched->cpu_gpu_overlap = true;
    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids       = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_alloc_backend_ids = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_alloc_backend_ids[0]));
    sched->hv_tensor_copies            = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
    sched->debug_causes = sched->debug > 1 ?
        (char (*)[64]) calloc(sched->hash_set.size, sizeof(sched->debug_causes[0])) : nullptr;

    // the backend ids of the graph copy and the context of its input copies grow with the graphs split (split_graph)
    sched->node_backend_ids = (int *) calloc(graph_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(graph_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(graph_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(graph_size, sizeof(sched->prev_leaf_backend_ids[0]));
    sched->backend_ids_size = graph_size;

    sched->debug_graph_size = 0;
    sched->debug_prev_graph_size = 0;

    sched->context_buffer_size = 0;
    sched->context_buffer = NULL;

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));
        sched->stage_h2d[b] = NULL;
        if (backends[b]->device != NULL && backends[b]->device->reg != NULL &&
            !ggml_backend_buft_is_host(sched->bufts[b])) {
            sched->stage_h2d[b] = (ggml_backend_stage_h2d_fn)
                ggml_backend_reg_get_proc_address(backends[b]->device->reg, GGML_BACKEND_STAGE_H2D_PROC_NAME);
        }

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;
    sched->kv_stream = new ggml_backend_sched_kv_state();
    if (const char * kv_slots_env = getenv("GGML_SCHED_KV_STREAM_SLOTS")) {
        sched->kv_stream->env_slots = atoi(kv_slots_env);
    }
    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    ggml_backend_sched_kv_free(sched);
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
    }

    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    free(sched->splits);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_alloc_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->debug_causes);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched->stream_weights);
    free(sched->stream_copies);
    free(sched->stream_last_split);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_kv_clear_plan(sched);
    sched->prepared_graph = nullptr;
    sched->prepared_reserved = false;
    memset(sched->prepared_needs_realloc, 0, sizeof(sched->prepared_needs_realloc));
    sched->is_split = false;
    if (sched->ssd_hooks) { sched->ssd_hooks->reset(sched->ssd_userdata); }

    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids,       -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_alloc_backend_ids, -1, sched->hash_set.size * sizeof(sched->hv_tensor_alloc_backend_ids[0]));
        memset(sched->hv_tensor_copies,             0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        if (sched->debug_causes != nullptr) {
            memset(sched->debug_causes, 0, sched->hash_set.size * sizeof(sched->debug_causes[0]));
        }
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
    ggml_backend_sched_kv_adjust_sizes(sched, sizes);
}

static bool ggml_backend_sched_reserve_backend_scratch(ggml_backend_sched_t sched) {
    // each backend sizes its scratch memory for its splits now, rather than while the graph runs
    bool ok = true;
    std::vector<struct ggml_cgraph *> graphs;
    for (int b = 0; b < sched->n_backends && ok; b++) {
        ggml_backend_t backend = sched->backends[b];
        if (backend->iface.graph_reserve == NULL) {
            continue;
        }
        graphs.clear();
        for (int i = 0; i < sched->n_splits; i++) {
            if (sched->splits[i].backend_id == b) {
                graphs.push_back(&sched->splits[i].graph);
            }
        }
        ok = backend->iface.graph_reserve(backend, graphs.data(), (int) graphs.size());
    }

    return ok;
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    ggml_backend_sched_synchronize(sched);
    ggml_backend_sched_split_graph_impl(sched, measure_graph);
    if (!ggml_backend_sched_placed(sched)) {
        return false;
    }
    ggml_backend_sched_kv_alloc_and_bind(sched);
    bool galloc_ok = ggml_gallocr_reserve_n(sched->galloc, &sched->graph,
        sched->node_backend_ids, sched->leaf_backend_ids);
    if (!galloc_ok && ggml_backend_sched_kv_unbind_and_free_rings(sched)) {
        galloc_ok = ggml_gallocr_reserve_n(sched->galloc, &sched->graph,
            sched->node_backend_ids, sched->leaf_backend_ids);
    }
    const bool ok = galloc_ok && ggml_backend_sched_reserve_backend_scratch(sched);
    if (!ok) {
        // Release dedicated KV stream rings on failed reserve so a ring allocated before
        // backend scratch reservation cannot stay pinned across caller recovery retries,
        // without silently downgrading to unpipelined mmap copies before KV spill runs.
        (void) ggml_backend_sched_kv_unbind_and_free_rings(sched);
    }
    ggml_backend_sched_reset(sched);
    return ok;
}

bool ggml_backend_sched_prepare_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph, size_t * sizes) {
    GGML_ASSERT(sched && graph && sizes);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    // Explicit assignments mark is_reset=false without creating any copies.
    // They must survive; only an actual previous split prevents preparation.
    if (sched->is_alloc || sched->is_split || sched->prepared_graph) {
        if (sched->prepared_graph) { ggml_backend_sched_reset(sched); }
        return false;
    }
    if (sched->n_copies > 1) {
        ggml_backend_sched_synchronize(sched);
    }
    // Copies are selected before the sole split and stay fixed through compute.
    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;
    ggml_backend_sched_split_graph_impl(sched, graph);
    if (!ggml_backend_sched_placed(sched)) {
        return false;
    }
    memset(sched->prepared_needs_realloc, 0, sizeof(sched->prepared_needs_realloc));
    ggml_gallocr_probe_n_size(sched->galloc, &sched->graph,
        sched->node_backend_ids, sched->leaf_backend_ids, sizes, sched->prepared_needs_realloc);
    ggml_backend_sched_kv_adjust_sizes(sched, sizes);
    sched->prepared_graph = graph;
    sched->prepared_uid = graph->uid;
    return true;
}

bool ggml_backend_sched_prepared_needs_realloc(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    if (!sched->prepared_graph || !backend) {
        return false;
    }
    const int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    return sched->prepared_needs_realloc[backend_index];
}

static bool ggml_backend_sched_is_prepared(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    return !sched->is_alloc && sched->prepared_graph == graph && graph && graph->uid == sched->prepared_uid;
}

bool ggml_backend_sched_reserve_prepared(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!ggml_backend_sched_is_prepared(sched, graph) || sched->prepared_reserved) {
        if (sched->prepared_graph) { ggml_backend_sched_reset(sched); }
        return false;
    }
    const bool kv_changed = ggml_backend_sched_kv_alloc_and_bind(sched);
    bool any_realloc = kv_changed;
    for (int b = 0; b < sched->n_backends && !any_realloc; ++b) {
        any_realloc = sched->prepared_needs_realloc[b];
    }
    if (any_realloc) {
        ggml_backend_sched_synchronize(sched);
    }
    bool galloc_ok = kv_changed
        ? ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)
        : ggml_gallocr_alloc_reserved(sched->galloc);
    if (!galloc_ok && ggml_backend_sched_kv_unbind_and_free_rings(sched)) {
        ggml_backend_sched_synchronize(sched);
        galloc_ok = ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
    }
    if (!galloc_ok || !ggml_backend_sched_reserve_backend_scratch(sched)) {
        (void) ggml_backend_sched_kv_unbind_and_free_rings(sched);
        ggml_backend_sched_reset(sched);
        return false;
    }
    sched->prepared_reserved = true;
    return true;
}

bool ggml_backend_sched_alloc_prepared(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!ggml_backend_sched_is_prepared(sched, graph) || !sched->prepared_reserved) {
        if (sched->prepared_graph) { ggml_backend_sched_reset(sched); }
        return false;
    }
    if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
        ggml_backend_sched_reset(sched);
        return false;
    }
    // An explicit assignment or an in-place op can give a GPU node a destination in another memory domain.
    // Check the actual buffers once when binding a prepared graph, before any split executes or begins capture.
    for (int i = 0; i < sched->n_splits; ++i) {
        const auto & split = sched->splits[i];
        ggml_backend_t backend = sched->backends[split.backend_id];
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        const auto default_buft = ggml_backend_get_default_buffer_type(backend);
        for (int j = split.i_start; j < split.i_end; ++j) {
            const ggml_tensor * node = graph->nodes[j];
            if (!node->buffer || node->buffer->buft == default_buft || !(node->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                    node->op == GGML_OP_NONE || ggml_is_view_op(node->op) || ggml_is_empty(node) ||
                    ggml_backend_supports_buft(backend, node->buffer->buft)) {
                continue;
            }
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            GGML_LOG_ERROR("%s: %s cannot write %s (%s) in buffer %s; %zu of %zu MiB free on this device\n",
                __func__, ggml_backend_name(backend), node->name, ggml_op_name(node->op),
                ggml_backend_buffer_name(node->buffer), free >> 20, total >> 20);
            ggml_backend_sched_reset(sched);
            return false;
        }
    }
    sched->prepared_graph = nullptr;
    sched->prepared_reserved = false;
    sched->is_alloc = true;
    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);
    if (sched->prepared_graph) {
        ggml_backend_sched_reset(sched);
        return false;
    }

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph_impl(sched, graph);
    if (!ggml_backend_sched_placed(sched)) {
        return false;
    }

    ggml_backend_sched_kv_alloc_and_bind(sched);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (sched->prepared_graph) {
        ggml_backend_sched_reset(sched);
        return GGML_STATUS_ALLOC_FAILED;
    }
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    const enum ggml_status status = ggml_backend_sched_compute_splits(sched);

    return status;
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);

    ggml_backend_sched_kv_quiesce(sched, false);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    ggml_backend_sched_kv_sync_streams(sched);
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_abort_callback(ggml_backend_sched_t sched, ggml_abort_callback abort_callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->abort_callback = abort_callback;
    sched->abort_callback_data = user_data;
}

void ggml_backend_sched_set_cpu_gpu_overlap(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->cpu_gpu_overlap = enable;
}

void ggml_backend_sched_set_uma_input_zero_copy(ggml_backend_sched_t sched, bool enable) {
    GGML_ASSERT(sched);
    sched->uma_input_zero_copy = enable;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index) +
           ggml_backend_sched_kv_ring_size(sched, backend_index);
}

void ggml_backend_sched_set_host_prefault(ggml_backend_sched_t sched, size_t page_size) {
    GGML_ASSERT(sched);
    ggml_gallocr_set_host_prefault(sched->galloc, page_size);
}

void ggml_backend_sched_set_auto_reserve(ggml_backend_sched_t sched, bool enabled) {
    GGML_ASSERT(sched);
    sched->auto_reserve = enabled;
    ggml_gallocr_set_auto_reserve(sched->galloc, enabled);
}

struct ggml_backend_sched_plan {
    uint64_t galloc_epoch;
    bool is_reset;
    bool is_alloc;
    bool is_split;

    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids;
    int                 * hv_tensor_alloc_backend_ids;
    struct ggml_tensor ** hv_tensor_copies;

    int  * node_backend_ids;
    int  * leaf_backend_ids;
    int  * prev_node_backend_ids;
    int  * prev_leaf_backend_ids;
    size_t backend_ids_size;

    struct ggml_cgraph graph;

    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    struct ggml_tensor * graph_inputs[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_graph_inputs;

    struct ggml_context * ctx;
    char                * context_buffer;
    size_t                context_buffer_size;

    int debug_graph_size;
    int debug_prev_graph_size;
};

static bool ggml_backend_sched_kv_plan_active(ggml_backend_sched_t sched) {
    if (sched == NULL || sched->kv_stream == NULL) {
        return false;
    }
    for (int b = 0; b < sched->n_backends; ++b) {
        const auto & kv_b = sched->kv_stream->backends[b];
        if (kv_b.ring_bound || !kv_b.groups.empty()) {
            return true;
        }
    }
    return false;
}

static bool ggml_backend_sched_plan_eligible(ggml_backend_sched_t sched) {
    return sched != NULL &&
        sched->n_copies == 1 &&
        sched->n_stream == 0 &&
        !sched->stream_placed &&
        sched->prepared_graph == NULL &&
        !sched->prepared_reserved &&
        sched->debug_causes == NULL &&
        sched->galloc != NULL &&
        !ggml_backend_sched_kv_plan_active(sched) &&
        ggml_gallocr_buffers_stateless(sched->galloc);
}

ggml_backend_sched_plan_t ggml_backend_sched_plan_detach(ggml_backend_sched_t sched) {
    if (!ggml_backend_sched_plan_eligible(sched) || !sched->is_alloc) {
        return NULL;
    }

    struct ggml_backend_sched_plan * plan = (struct ggml_backend_sched_plan *) calloc(1, sizeof(*plan));
    if (!plan) {
        return NULL;
    }

    const size_t hash_size  = sched->hash_set.size;
    const size_t graph_size = sched->backend_ids_size;

    // Transfer current split state to plan
    plan->galloc_epoch                = ggml_gallocr_get_buffer_epoch(sched->galloc);
    plan->is_reset                    = sched->is_reset;
    plan->is_alloc                    = sched->is_alloc;
    plan->is_split                    = sched->is_split;
    plan->hash_set                    = sched->hash_set;
    plan->hv_tensor_backend_ids       = sched->hv_tensor_backend_ids;
    plan->hv_tensor_alloc_backend_ids = sched->hv_tensor_alloc_backend_ids;
    plan->hv_tensor_copies            = sched->hv_tensor_copies;
    plan->node_backend_ids            = sched->node_backend_ids;
    plan->leaf_backend_ids            = sched->leaf_backend_ids;
    plan->prev_node_backend_ids       = sched->prev_node_backend_ids;
    plan->prev_leaf_backend_ids       = sched->prev_leaf_backend_ids;
    plan->backend_ids_size            = sched->backend_ids_size;
    plan->graph                       = sched->graph;
    plan->splits                      = sched->splits;
    plan->n_splits                    = sched->n_splits;
    plan->splits_capacity             = sched->splits_capacity;
    memcpy(plan->graph_inputs, sched->graph_inputs, sizeof(plan->graph_inputs));
    plan->n_graph_inputs              = sched->n_graph_inputs;
    plan->ctx                         = sched->ctx;
    plan->context_buffer              = sched->context_buffer;
    plan->context_buffer_size         = sched->context_buffer_size;
    plan->debug_graph_size            = sched->debug_graph_size;
    plan->debug_prev_graph_size       = sched->debug_prev_graph_size;

    // Re-initialize empty split state on sched (same layout as ggml_backend_sched_new)
    sched->hash_set                    = ggml_hash_set_new(hash_size);
    sched->hv_tensor_backend_ids       = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_alloc_backend_ids = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_alloc_backend_ids[0]));
    sched->hv_tensor_copies            = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
    sched->node_backend_ids            = (int *) calloc(graph_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids            = (int *) calloc(graph_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids       = (int *) calloc(graph_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids       = (int *) calloc(graph_size, sizeof(sched->prev_leaf_backend_ids[0]));
    sched->backend_ids_size            = graph_size;
    memset(&sched->graph, 0, sizeof(sched->graph));
    const int initial_splits_capacity  = 16;
    sched->splits                      = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->n_splits                    = 0;
    sched->splits_capacity             = initial_splits_capacity;
    memset(sched->graph_inputs, 0, sizeof(sched->graph_inputs));
    sched->n_graph_inputs              = 0;
    sched->ctx                         = NULL;
    sched->context_buffer              = NULL;
    sched->context_buffer_size         = 0;
    sched->debug_graph_size            = 0;
    sched->debug_prev_graph_size       = 0;
    sched->unplaceable                 = NULL;
    sched->stream_cursor               = 0;
    sched->is_reset                    = false;
    ggml_backend_sched_reset(sched);

    return plan;
}

bool ggml_backend_sched_plan_swap(ggml_backend_sched_t sched, ggml_backend_sched_plan_t plan) {
    if (!ggml_backend_sched_plan_eligible(sched) || !plan || !plan->is_alloc) {
        return false;
    }
    const uint64_t cur_epoch = ggml_gallocr_get_buffer_epoch(sched->galloc);
    if (plan->galloc_epoch != cur_epoch) {
        return false;
    }

    plan->galloc_epoch = cur_epoch;
    std::swap(sched->is_reset,                    plan->is_reset);
    std::swap(sched->is_alloc,                    plan->is_alloc);
    std::swap(sched->is_split,                    plan->is_split);
    std::swap(sched->hash_set,                    plan->hash_set);
    std::swap(sched->hv_tensor_backend_ids,       plan->hv_tensor_backend_ids);
    std::swap(sched->hv_tensor_alloc_backend_ids, plan->hv_tensor_alloc_backend_ids);
    std::swap(sched->hv_tensor_copies,            plan->hv_tensor_copies);
    std::swap(sched->node_backend_ids,            plan->node_backend_ids);
    std::swap(sched->leaf_backend_ids,            plan->leaf_backend_ids);
    std::swap(sched->prev_node_backend_ids,       plan->prev_node_backend_ids);
    std::swap(sched->prev_leaf_backend_ids,       plan->prev_leaf_backend_ids);
    std::swap(sched->backend_ids_size,            plan->backend_ids_size);
    std::swap(sched->graph,                       plan->graph);
    std::swap(sched->splits,                      plan->splits);
    std::swap(sched->n_splits,                    plan->n_splits);
    std::swap(sched->splits_capacity,             plan->splits_capacity);
    for (int i = 0; i < GGML_SCHED_MAX_SPLIT_INPUTS; ++i) {
        std::swap(sched->graph_inputs[i],         plan->graph_inputs[i]);
    }
    std::swap(sched->n_graph_inputs,              plan->n_graph_inputs);
    std::swap(sched->ctx,                         plan->ctx);
    std::swap(sched->context_buffer,              plan->context_buffer);
    std::swap(sched->context_buffer_size,         plan->context_buffer_size);
    std::swap(sched->debug_graph_size,            plan->debug_graph_size);
    std::swap(sched->debug_prev_graph_size,       plan->debug_prev_graph_size);

    sched->prepared_graph    = NULL;
    sched->prepared_reserved = false;
    memset(sched->prepared_needs_realloc, 0, sizeof(sched->prepared_needs_realloc));
    sched->unplaceable       = NULL;
    sched->stream_cursor     = 0;

    return true;
}

void ggml_backend_sched_plan_free(ggml_backend_sched_plan_t plan) {
    if (plan == NULL) {
        return;
    }
    ggml_free(plan->ctx);
    ggml_hash_set_free(&plan->hash_set);
    free(plan->splits);
    free(plan->hv_tensor_backend_ids);
    free(plan->hv_tensor_alloc_backend_ids);
    free(plan->hv_tensor_copies);
    free(plan->node_backend_ids);
    free(plan->leaf_backend_ids);
    free(plan->prev_node_backend_ids);
    free(plan->prev_leaf_backend_ids);
    free(plan->context_buffer);
    free(plan->graph.nodes);
    free(plan->graph.leafs);
    free(plan);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_usage       = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_usage       = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name         = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer     = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ NULL, // defaults to ggml_nbytes
            /* .is_host          = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
