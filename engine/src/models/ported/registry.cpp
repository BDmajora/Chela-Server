#include "models.h"

std::unique_ptr<llama_model_base> llama_model_ported(llm_arch arch, llama_model & model) {
    switch (arch) {
        case LLM_ARCH_BEAM: return std::make_unique<llama_model_beam>(model);
        case LLM_ARCH_KOLIBRI1: // its name in older files
        case LLM_ARCH_BIENENELFE1: return std::make_unique<llama_model_bienenelfe1>(model);
        case LLM_ARCH_DOMYN_EDGE: return std::make_unique<llama_model_domyn_edge>(model);
        case LLM_ARCH_FLINT: return std::make_unique<llama_model_flint>(model);
        case LLM_ARCH_GEMMA_EMBEDDING2: return std::make_unique<llama_model_gemma_embedding2>(model);
        case LLM_ARCH_GRANITE_SWA: return std::make_unique<llama_model_granite_swa>(model);
        case LLM_ARCH_HRM_TEXT: return std::make_unique<llama_model_hrm_text>(model);
        case LLM_ARCH_K2_HORIZON: return std::make_unique<llama_model_k2_horizon>(model);
        case LLM_ARCH_LAGUNA: return std::make_unique<llama_model_laguna>(model);
        case LLM_ARCH_LIMITE: return std::make_unique<llama_model_limite>(model);
        case LLM_ARCH_MAION_CODER: return std::make_unique<llama_model_maion_coder>(model);
        case LLM_ARCH_MAPLE: return std::make_unique<llama_model_maple>(model);
        case LLM_ARCH_MELLUM: return std::make_unique<llama_model_mellum>(model);
        case LLM_ARCH_MUSE_GLIMMER: return std::make_unique<llama_model_muse_glimmer>(model);
        case LLM_ARCH_NANBEIGE: return std::make_unique<llama_model_nanbeige>(model);
        case LLM_ARCH_RICURSIVE: return std::make_unique<llama_model_ricursive>(model);
        case LLM_ARCH_SPARK2_5: return std::make_unique<llama_model_spark2_5>(model);
        case LLM_ARCH_TALKIE: return std::make_unique<llama_model_talkie>(model);
        case LLM_ARCH_ZAYA1: return std::make_unique<llama_model_zaya1>(model);
        default: return nullptr;
    }
}
