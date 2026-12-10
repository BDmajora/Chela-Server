#pragma once

// The models in this folder, as llama.cpp declares them (src/models/models.h).

#include "base.h"

#include "../../llama-kv-cache.h"
#include "../../llama-kv-cache-iswa.h"
#include "../../llama-memory-hybrid.h"
#include "../../llama-memory-hybrid-iswa.h"
#include "../../llama-memory-recurrent.h"

#define llm_graph_context llm_graph_context_ported

struct llama_model_beam : public llama_model_base {
    explicit llama_model_beam(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_bienenelfe1 : public llama_model_base {
    explicit llama_model_bienenelfe1(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_domyn_edge : public llama_model_base {
    explicit llama_model_domyn_edge(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_flint : public llama_model_base {
    explicit llama_model_flint(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_granite_swa : public llama_model_base {
    explicit llama_model_granite_swa(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

    private:
        ggml_tensor * build_attention_layer(
                  ggml_tensor                  * cur,
                  ggml_tensor                  * inp_pos,
                  llm_graph_input_attn_kv_iswa * inp_attn,
            const int64_t                        n_embd_head,
            const int                            il);

        ggml_tensor * build_layer_ffn(
                  ggml_tensor * cur,
                  ggml_tensor * inpSA,
            const int           il);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_hrm_text : public llama_model_base {
    explicit llama_model_hrm_text(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 64; }

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_stack(
                llm_graph_input_attn_kv * inp_attn,
                        ggml_tensor * inp_pos,
                        ggml_tensor * cur,
                                int   slot_base) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_k2_horizon : public llama_model_base {
    explicit llama_model_k2_horizon(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_routed_value(const llama_layer & layer, ggml_tensor * cur, int il) const;
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_laguna : public llama_model_base {
    explicit llama_model_laguna(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_limite : public llama_model_base {
    explicit llama_model_limite(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_maion_coder : public llama_model_base {
    explicit llama_model_maion_coder(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_maple : public llama_model_base {
    explicit llama_model_maple(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_mellum : public llama_model_base {
    explicit llama_model_mellum(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };


    llama_rope_params get_rope_params(const llama_cparams & cparams, int il) const override;
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_muse_glimmer : public llama_model_base {
    explicit llama_model_muse_glimmer(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_nanbeige : public llama_model_base {
    explicit llama_model_nanbeige(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }

    int  n_loops = 1;
    int  n_layer_phys = 0;
    bool skip_loop_final_norm = false;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_ricursive : public llama_model_base {
    explicit llama_model_ricursive(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_spark2_5 : public llama_model_base {
    explicit llama_model_spark2_5(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_talkie : public llama_model_base {
    explicit llama_model_talkie(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_zaya1 : public llama_model_base {
    explicit llama_model_zaya1(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llama_model & model, const llm_graph_params & params);

        ggml_tensor * build_cca_block(const llama_model & model, ggml_tensor * cur, ggml_tensor * inp_pos,
                llm_graph_input_mem_hybrid * inp, int il);
        ggml_tensor * build_router_moe(const llama_model & model, ggml_tensor * cur, ggml_tensor *& router_state, int il);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_gemma_embedding2 : public llama_model_base {
    explicit llama_model_gemma_embedding2(llama_model & model) : llama_model_base(model) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;

    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_inp_per_layer(ggml_tensor * inpL);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};
