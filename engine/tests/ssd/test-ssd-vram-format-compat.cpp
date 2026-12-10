#include "explicit-fixture-inputs.h"
// A retired ABI slot (Q2's cold admission) must reject callers while draining actual
// explicit-format CUDA work before releasing its cache-owned weights.
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gpu-services.h"
#include "vram-tier.cpp"
#include "test-ssd-vram-format-fixture.h"
#include "ergo-iq2s-fixture.h"
#include <cstdio>

namespace {
void require(bool ok,const char * message){if(!ok)throw std::runtime_error(message);}

struct prefill_ring_receipt {
    std::array<int, 2> acquired = {}, returned = {};

    static int stage(void * context, int32_t request, int phase) {
        auto & self = *static_cast<prefill_ring_receipt *>(context);
        if (request < 0 || request >= int(self.acquired.size())) { return 0; }
        if (phase == 2) { return 1; }
        if (phase == 0 && !self.acquired[request]) { ++self.acquired[request]; return 1; }
        if (phase == 1 && self.acquired[request] && !self.returned[request]) { ++self.returned[request]; return 1; }
        return 0;
    }
};

void ungated_decode(fixture_inputs & inputs) {
    constexpr int width = ergo_width, count = 2;
    constexpr uint64_t role_bytes = ergo_role_bytes;
    constexpr size_t elements = ergo_elements;
    const auto dequantize = ggml_get_type_traits(GGML_TYPE_IQ2_S)->to_float;
    require(dequantize != nullptr, "IQ2_S CPU reference unavailable");
    ssd_expert_format format = {};
    format.role[SSD_EXPERT_UP] = format.role[SSD_EXPERT_DOWN] =
        {GGML_TYPE_IQ2_S, width, width, sizeof(block_iq2_s), role_bytes};
    const ssd_expert_layer layer = {63, 0, nullptr}; // the final Ergo routed layer sees one output row
    ssd_expert_layout layout = {};
    layout.version = SSD_EXPERT_LAYOUT_VERSION;
    layout.size = sizeof(layout);
    layout.latent = layout.hidden = width;
    layout.experts = count;
    layout.n_formats = layout.n_layers = 1;
    layout.formats = &format;
    layout.layers = &layer;
    tier t(32ULL << 20, inputs.tier_policy());
    t.declare(layout);
    t.reserve();
    require(!t.table && !t.arena && !t.decode_engine_device, "ungated residency was allocated during load");

    block_iq2_s * source = nullptr;
    cuda_check(cudaMallocHost(reinterpret_cast<void **>(&source), count * 2 * role_bytes));
    const std::unique_ptr<block_iq2_s, decltype(&cudaFreeHost)> pinned(source, cudaFreeHost);
    std::vector<float> reference(count * 2 * elements);
    std::array<ssd_vram_request, count> requests = {};
    std::vector<float> input(width), output(count * width), expected(output.size());
    for (int i = 0; i < width; ++i) { input[i] = std::cos(float(i + 5) * 0.13f); }
    for (int e = 0; e < count; ++e) {
        auto & req = requests[e];
        req.layer = layer.id;
        req.expert = e;
        req.weight = 1.f;
        req.role[SSD_EXPERT_UP] = {1, 2, 4 * role_bytes, 2 * e * role_bytes, role_bytes, 3, 4, 5, 6};
        req.role[SSD_EXPERT_DOWN] = {1, 2, 4 * role_bytes, (2 * e + 1) * role_bytes, role_bytes, 3, 4, 5, 6};
        float * up = reference.data() + 2 * e * elements, * down = up + elements;
        ergo_iq2s_matrix(source + 2 * e * width, up, 2 * e, dequantize);
        ergo_iq2s_matrix(source + (2 * e + 1) * width, down, 2 * e + 1, dequantize);
        ergo_raw_output(up, down, input.data(), expected.data() + size_t(e) * width);
    }
    const ssd_vram_activation activation = {SSD_VRAM_ACTIVATION_RELU_SQR, 0, 0, 0};
    constexpr size_t stride = width * sizeof(float);
    int slots[count] = {};

    // As in a real prompt, reserve for five rows, then run the final layer with only the output token.
    t.begin(37, 0, false);
    t.reserve_prefill_pass(5);
    t.prepare_prefill(requests.data(), count, slots);
    ssd_vram_prefill_lane lane = {};
    t.lane(lane);
    require(lane.engine == SSD_VRAM_PREFILL_ENGINE_BATCHED && !lane.vector_tokens &&
            t.transient_prefill_available() && !t.decode_engine_device && !t.table,
            "lazy ungated prefill did not prepare its independent batched engine");
    require(slots[0] < 0 && slots[1] < 0, "ungated prompt unexpectedly allocated cache residency");
    prefill_ring_receipt ring;
    const ssd_vram_prefill_transient transient[count] = {
        {1, SSD_VRAM_PREFILL_TRANSIENT_SSD, {source + 2 * width, nullptr, source + 3 * width}, ring.stage, &ring},
        {0, SSD_VRAM_PREFILL_TRANSIENT_SSD, {source, nullptr, source + width}, ring.stage, &ring},
    };
    const int32_t route[count] = {1, 0};
    const float weights[count] = {0.6f, 0.3f};
    std::array<float, count * width> norms = {};
    for (int i = 0; i < count * width; ++i) { norms[i] = 1.f + 0.4f * std::sin(float(i) * 0.07f); }
    constexpr float epsilon = 1e-5f;
    const ssd_vram_prefill_launch prefill = {activation, norms.data(), epsilon, 0};
    std::array<float, width> grouped = {}, grouped_reference = {};
    t.launch_prefill(input.data(), stride, route, weights, count, 1, transient, count, &prefill);
    ssd_vram_prefill_stats prefill_stats = {};
    t.finish_prefill(grouped.data(), width, &prefill_stats);
    for (int i = 0; i < count; ++i) {
        const int expert = route[i];
        const float * raw = expected.data() + size_t(expert) * width;
        double squares = 0;
        for (int j = 0; j < width; ++j) { squares += double(raw[j]) * raw[j]; }
        const float inv_rms = 1.f / std::sqrt(float(squares / width) + epsilon);
        for (int j = 0; j < width; ++j) { grouped_reference[j] += raw[j] * inv_rms * norms[expert * width + j] * weights[i]; }
    }
    require(prefill_stats.ssd_transient_experts == count && prefill_stats.ssd_transient_routes == count &&
            ring.acquired == std::array<int, count>{1, 1} && ring.returned == ring.acquired &&
            ergo_output_nmse(grouped.data(), grouped_reference.data()) < 0.001,
            "ungated one-row prefill did not apply the expert norm and release both SSD transfers");
    require(!t.decode_engine_device && !t.table, "ungated prefill allocated a decode engine");
    t.phase_complete(true);
    require(!t.prefill_transient_arena && !t.group_rows, "phase boundary retained prefill scratch");
    t.begin(37, 1, true);
    require(!t.table && !t.arena && !t.decode_engine_device, "ungated residency was allocated before decode prepare");

    t.prepare_format(requests.data(), 1, slots);
    require(t.table && t.decode_engine_device && slots[0] == -1, "ungated lazy cache did not initialize");
    t.launch_activation(input.data(), stride, &activation);
    const void * first_roles[] = {source, nullptr, source + width};
    t.admit(requests[0], first_roles, true);
    t.finish(output.data(), width);

    t.begin(37, 2, true);
    t.prepare_format(requests.data(), count, slots);
    require(slots[0] >= 0 && slots[1] == -1, "ungated resident slot was not reused");
    t.launch_activation(input.data(), stride, &activation);
    const ssd_vram_host_job job = {1, 1.f, {source + 2 * width, nullptr, source + 3 * width}};
    int accepted = 0;
    t.launch_host(&job, 1, &accepted);
    require(accepted == 1, "ungated host expert was not accepted");
    t.finish(output.data(), width);
    const double resident_nmse = ergo_output_nmse(output.data(), expected.data());
    const double pinned_nmse = ergo_output_nmse(output.data() + width, expected.data() + width);
    // The CUDA lane quantizes both activations to Q8; the reference uses dequantized weights and FP32 operands.
    require(resident_nmse < 0.001 && pinned_nmse < 0.001, "incorrect unweighted two-role IQ2_S expert contribution");
    std::printf("REAL_CUDA_ERGO_UNGATED_DECODE_PASS resident=1 host=1 type=iq2_s nmse=%.9g/%.9g\n", resident_nmse, pinned_nmse);
}
}
int main(int argc,char ** argv){
    fixture_inputs inputs; inputs.set_runtime_services(test_gpu_services());try{
    inputs.set("tier.min_count", "0");
    inputs.set("tier.policy", "lru");
    if(argc==2 && std::strcmp(argv[1],"--ergo-ungated-decode")==0){ungated_decode(inputs);return 0;}
    const auto role=lifecycle_role_bytes();std::vector<unsigned char> payload(role,0);
    const void * data[]={payload.data(),payload.data(),payload.data()};
    ssd_vram_request request={};request.layer=1;request.expert=0;request.weight=1;
    for(int i=0;i<3;++i)request.role[i]={1,2,1000000,uint64_t(i)*role,role,3,4,5,6};
    tier t(32ULL<<20, inputs.tier_policy());int slot=-1;std::vector<float> input(256,0),output(256);char error[256]={};
    auto warm=[&]{t.begin(17,1,true);lifecycle_prepare(t,&request,1,&slot);t.admit(request,data,true);t.finish(output.data(),256);};
    warm();require(t.table && t.arena,"explicit cache was not allocated");
    t.begin(17,2,true);lifecycle_prepare(t,&request,1,&slot);require(slot>=0,"explicit cache hit absent");
    lifecycle_launch(t,input);
    int admitted=99;
    require(prefill_cold_admission_active(&t)==0 &&
        prefill_admit_cold(&t,&request,data[0],data[1],data[2],&admitted,error,sizeof(error))!=0 &&
        !admitted && std::strstr(error,"Q2 cold admission retired") && !t.table && !t.arena && t.done && t.pending_uploads.empty(),
        "retired cold admission returned with CUDA work or cache still live");
    std::puts("REAL_CUDA_FORMAT_COMPAT_DRAIN_PASS checks=3");return 0;
}catch(const std::exception & e){std::fprintf(stderr,"FORMAT_COMPAT_DRAIN_FAIL: %s\n",e.what());return 1;}}
