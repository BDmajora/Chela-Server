// SPDX-License-Identifier: Apache-2.0
#include "options.h"
#include "ggml-ssd/gpu/provider.h"
#include "ggml-ssd/gpu/transport.h"
#if defined(LLAMA_SSD_STORE)
#include "ggml-ssd/store/index.h"
#include "../../ggml/src/ggml-impl.h"
#endif

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <limits>
#if defined(__APPLE__)
#include <crt_externs.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
extern char ** environ;
#endif

namespace {
// One factory in the llama DSO. Backend copies of core code never create a
// process singleton; every executor borrows this context's registration.
std::shared_ptr<ssd::host::process_arbiter> host_owner() {
    static std::mutex mutex;
    static std::weak_ptr<ssd::host::process_arbiter> current;
    std::lock_guard<std::mutex> lock(mutex);
    auto owner = current.lock();
    if (!owner) { owner = std::make_shared<ssd::host::process_arbiter>(); current = owner; }
    return owner;
}

void error_text(char * output, size_t size, const char * message) noexcept {
    if (output && size) { std::snprintf(output, size, "%s", message); }
}

// Inspect names only. Never copy or report environment values.
ssd::result<void> check_environment() {
    std::vector<std::string> names;
#if defined(_WIN32)
    struct environment {
        char * value = GetEnvironmentStringsA();
        ~environment() { if (value) { FreeEnvironmentStringsA(value); } }
    } block;
    if (!block.value) { return {ssd::status::io, "cannot enumerate environment names"}; }
    for (const char * entry = block.value; *entry; entry += std::strlen(entry) + 1) {
        const char * equals = std::strchr(entry, '=');
        if (equals && equals != entry) { names.emplace_back(entry, size_t(equals - entry)); }
    }
#else
#if defined(__APPLE__)
    char ** entries = *_NSGetEnviron();
#else
    char ** entries = environ;
#endif
    for (; entries && *entries; ++entries) {
        const char * equals = std::strchr(*entries, '=');
        if (equals) { names.emplace_back(*entries, size_t(equals - *entries)); }
    }
#endif
    return ssd::settings::reject_retired_environment(names);
}
} // namespace

llama_ssd_options * llama_ssd_options_create(const char * file,
        const llama_ssd_override * overrides, size_t count, const char * telemetry,
        char * error, size_t error_size) {
    error_text(error, error_size, "");
    try {
        if (count && !overrides) { throw std::invalid_argument("missing SSD overrides"); }
        const auto environment = check_environment();
        if (!environment) { error_text(error, error_size, environment.error.c_str()); return nullptr; }
        std::vector<ssd::settings::override_value> values;
        for (size_t i = 0; i < count; ++i) {
            if (!overrides[i].key || !overrides[i].value) { throw std::invalid_argument("null SSD override"); }
            values.push_back({overrides[i].key, overrides[i].value});
        }
#if defined(__APPLE__)
        const char * platform = "darwin";
#elif defined(_WIN32)
        const char * platform = "windows";
#else
        const char * platform = "linux";
#endif
        auto parsed = ssd::settings::load(file ? file : "", values, platform);
        if (!parsed) { error_text(error, error_size, parsed.error.c_str()); return nullptr; }
        auto debug = ssd::telemetry::read_debug_environment();
        if (!debug) { error_text(error, error_size, debug.error.c_str()); return nullptr; }
        return new llama_ssd_options{std::move(parsed.value), std::move(debug.value), telemetry ? telemetry : ""};
    } catch (const std::exception & exception) {
        error_text(error, error_size, exception.what());
    } catch (...) {
        error_text(error, error_size, "SSD options failed");
    }
    return nullptr;
}

void llama_ssd_options_set_layer_events(llama_ssd_options * options, bool enabled) {
    if (options) { options->layer_events = enabled; }
}

void llama_ssd_options_set_probe(llama_ssd_options * options, bool enabled) {
    if (options) { options->probe_mode = enabled; }
}

void llama_ssd_options_free(llama_ssd_options * options) { delete options; }

bool llama_ssd_options_has_experts(const llama_ssd_options * options) {
    return options && !options->settings.sources()->empty();
}

bool llama_ssd_check_environment(char * error, size_t size) {
    error_text(error, size, "");
    try {
        const auto checked = check_environment();
        if (checked) { return true; }
        error_text(error, size, checked.error.c_str());
    } catch (const std::exception & exception) {
        error_text(error, size, exception.what());
    } catch (...) {
        error_text(error, size, "environment name check failed");
    }
    return false;
}

size_t llama_ssd_schema_json(char * output, size_t size) {
    if (output && size) { output[0] = '\0'; }
    const auto schema = ssd::settings::schema_json();
    if (!schema || schema.value.size() == SIZE_MAX) { return 0; }
    const size_t required = schema.value.size() + 1;
    if (output && size >= required) { std::memcpy(output, schema.value.c_str(), required); }
    return required;
}

llama_ssd_context::llama_ssd_context(const llama_ssd_options & options)
    : settings(options.settings), debug(options.debug), probe_mode(options.probe_mode), stream(services) {
    // Every SSD context measures host memory, with routed experts or without: the context size
    // the engine fits (llama_context::fit_context) and the expert caches both take its reading.
    host_owner = ::host_owner();
    auto registered = host_owner->make_client();
    if (!registered) { throw std::runtime_error(registered.error); }
    host = std::move(registered.value);
    if (!settings.sources()->empty()) {
#if defined(LLAMA_SSD_STORE)
        auto opened = ssd::store::source_index::open(*settings.sources());
        if (!opened) { throw std::runtime_error(opened.error); }
        sources = opened.value->view();
        source_owner = std::unique_ptr<void, llama_ssd_source_delete>(opened.value.release(),
            llama_ssd_source_delete{[](void * value) noexcept { delete static_cast<ssd::store::source_index *>(value); }});
#else
        throw std::runtime_error("SSD experts require LLAMA_SSD_STORE=ON");
#endif
    }
    if (!options.telemetry_file.empty()) {
        auto opened = ssd::telemetry::writer::open(options.telemetry_file);
        if (!opened) { throw std::runtime_error(opened.error); }
        events = std::move(opened.value);
        const auto published = events->settings(settings);
        if (!published) { throw std::runtime_error(published.error); }
        const auto contract = events->event("ssd.controller.begin", "{\"schema\":1}");
        if (!contract) { throw std::runtime_error(contract.error); }
    }
    // Without layer events the writer has done its part: the settings and the contract line. The executors then get
    // no writer, and skip the measuring that only their events use. A debug channel still writes what it traces.
    auto * const observed = options.layer_events || debug.trace || debug.profile ? events.get() : nullptr;
    const auto diagnostics_bound = diagnostics.bind(debug, observed);
    if (!diagnostics_bound) { throw std::runtime_error(diagnostics_bound.error); }
    const auto effective = settings.json();
    if (!effective) { throw std::runtime_error(effective.error); }
    GGML_LOG_INFO("[ssd.settings] %s\n", effective.value.c_str());
    services = {observed, &debug, host.get()};
    services.source = &sources;
    const auto * reserve_mib = settings.integer("vram.reserve_mib");
    constexpr size_t mib = size_t{1} << 20;
    if (!reserve_mib || *reserve_mib > std::numeric_limits<size_t>::max() / mib) {
        throw std::runtime_error("GPU allocation reserve is not representable in bytes");
    }
    services.gpu_reserve_bytes = static_cast<size_t>(*reserve_mib) * mib;
}

void llama_ssd_context::attach_backend(ggml_backend_t backend, llama_split_mode mode) {
    const auto dev = ggml_backend_get_device(backend);
    // The host ledger reads the video memory of the discrete GPUs the context allocates on, not of every one in the
    // machine (gpu_set). An integrated GPU's memory is host memory, which the ledger reads as such.
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        ggml_backend_dev_props props {};
        ggml_backend_dev_get_props(dev, &props);
        const auto used = host->use_gpu(props.device_id);
        if (!used) { throw std::runtime_error(used.error); }
    }
    const auto registry = ggml_backend_dev_backend_reg(dev);
    const auto get_dev = reinterpret_cast<ssd::gpu::get_dev_provider_v1>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_dev_provider_v1"));
    const auto get = reinterpret_cast<ssd::gpu::get_provider_v1>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_provider_v1"));
    // A backend without the provider (the CPU) has no GPU tier: a GPU there runs
    // the dense layers, and the CPU sink every routed expert.
    if (!get_dev && !get) { return; }
    const auto * provider = get_dev ? get_dev(dev) : get();
    if (!provider || provider->version != 2 || provider->size != sizeof(*provider) ||
            !provider->device_is_unified || !provider->device_ordinal || !provider->attach_services || !provider->stream) {
        throw std::runtime_error("GPU backend has no compatible SSD provider table");
    }
    const auto * transport = provider->transport;
    if (transport && (transport->version != 3 || transport->size != sizeof(*transport) ||
            transport->runtime_services_size != sizeof(services) || !transport->create ||
            !transport->quiesce || !transport->destroy || !transport->stream_plan || !transport->stream_use ||
            !transport->stream_release || !transport->stream_files)) {
        throw std::runtime_error("GPU backend has no compatible context transport table");
    }
    // Without routed experts a GPU that has no transport adds nothing: the backend's own rules place the weights.
    if (!sources.resolve && !transport) { return; }
    const int device = provider->device_ordinal(backend);
    // This device of the backend has no expert executor (the graph lane needs host memory it can read).
    if (device < 0 && !transport) { return; }
    if (device < 0) { throw std::runtime_error("SSD GPU device is unavailable"); }
    auto * bound = &services;
    auto * owned_transport = &gpu_transport;
    if (services.gpu) {
        if (!sources.resolve) { throw std::runtime_error("dense SSD weight streaming supports one GPU per context"); }
        if (mode != LLAMA_SPLIT_MODE_LAYER || provider != services.gpu || !transport ||
                provider->device_is_unified(device) || provider->device_is_unified(services.gpu_device)) {
            throw std::runtime_error("multiple SSD expert executors require discrete GPUs of one backend and layer split");
        }
        auto & binding = additional_devices[ggml_backend_get_device(backend)];
        auto registered = host_owner->make_client();
        if (!registered) { throw std::runtime_error(registered.error); }
        binding.host = std::move(registered.value);
        binding.services = services;
        binding.services.host = binding.host.get();
        binding.services.gpu_transport = nullptr;
        bound = &binding.services;
        owned_transport = &binding.transport;
    }
    bound->gpu = provider;
    bound->gpu_device = device;
    using supports_ungated = bool (*)(ggml_backend_dev_t);
    const auto ungated = reinterpret_cast<supports_ungated>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_dev_ungated_relu_sqr"));
    const auto ungated_prefill = reinterpret_cast<supports_ungated>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_dev_ungated_relu_sqr_prefill"));
    bound->gpu_ungated_relu_sqr = provider->residency
        ? ungated_prefill && ungated_prefill(dev)
        : provider->device_is_unified(device) && ungated && ungated(dev);
    const auto ungated_decode = reinterpret_cast<supports_ungated>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_ssd_dev_ungated_relu_sqr_decode"));
    bound->gpu_ungated_relu_sqr_decode = provider->residency && ungated_decode && ungated_decode(dev);
    char error[512] {};
    // The transport streams the weights the context keeps in host memory to the GPU, with routed experts or without.
    if (transport) {
        *owned_transport = std::unique_ptr<void, llama_ssd_source_delete>(
            transport->create(bound, device, error, sizeof(error)),
            llama_ssd_source_delete{transport->destroy});
        if (!*owned_transport) { throw std::runtime_error(error[0] ? error : "cannot create context GPU transport"); }
        bound->gpu_transport = owned_transport->get();
    }
    if (!provider->attach_services(backend, bound, error, sizeof(error))) {
        throw std::runtime_error(error[0] ? error : "cannot attach context GPU transport");
    }
}

const ssd::runtime_services & llama_ssd_context::services_for(ggml_backend_dev_t dev) const {
    const auto found = additional_devices.find(dev);
    return found != additional_devices.end() ? found->second.services : services;
}
