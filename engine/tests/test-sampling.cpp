#include "ggml.h"
#include "llama.h"
#include "sampling.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

extern struct llama_sampler * llama_sampler_init_dry_testing(int32_t context_size, float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n, const std::vector<std::vector<llama_token>>& seq_breakers);

static void dump(const llama_token_data_array * cur_p) {
    for (size_t i = 0; i < cur_p->size; i++) {
        printf("%d: %f (%f)\n", cur_p->data[i].id, cur_p->data[i].p, cur_p->data[i].logit);
    }
}

#define DUMP(__cur_p) do { printf("%s:%d (%s)\n", __FILE__, __LINE__, __func__); dump((__cur_p)); printf("-\n"); } while(0)

struct sampler_tester {
    sampler_tester(size_t n_vocab) {
        cur.reserve(n_vocab);
        for (llama_token token_id = 0; token_id < (llama_token)n_vocab; token_id++) {
            const float logit = logf(token_id);
            cur.emplace_back(llama_token_data{token_id, logit, 0.0f});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    sampler_tester(const std::vector<float> & probs, const std::vector<float> & probs_expected) : probs_expected(probs_expected) {
        cur.reserve(probs.size());
        for (llama_token token_id = 0; token_id < (llama_token)probs.size(); token_id++) {
            const float logit = logf(probs[token_id]);
            cur.emplace_back(llama_token_data{token_id, logit, probs[token_id]});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    void apply(llama_sampler * sampler) {
        llama_sampler_apply(sampler, &cur_p);
        llama_sampler_free(sampler);
    }

    void check() {
        GGML_ASSERT(cur_p.size == probs_expected.size());
        for (size_t i = 0; i < cur_p.size; i++) {
            GGML_ASSERT(fabs(cur_p.data[i].p - probs_expected[i]) < 1e-5);
        }
    }

    llama_token_data_array cur_p;

private:
    const std::vector<float> probs_expected;

    std::vector<llama_token_data> cur;
};

static void test_temp(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp(temp));
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_temp_ext(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp, float delta, float exponent) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp_ext(temp, delta, exponent));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_k(const std::vector<float> & probs, const std::vector<float> & probs_expected, int k) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_k(k));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_min_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_min_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_xtc(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p, float t) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_xtc(p, t, 0, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_typical(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_typical(p, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_penalties(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & probs_expected, float repeat_penalty, float alpha_frequency, float alpha_presence
) {
    GGML_ASSERT(probs.size() == probs_expected.size());

    sampler_tester tester(probs, probs_expected);

    auto * sampler = llama_sampler_init_penalties(last_tokens.size(), repeat_penalty, alpha_frequency, alpha_presence);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_dry(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & expected_probs, float dry_multiplier, float dry_base,
    int dry_allowed_length, int dry_penalty_last_n,
    const std::vector<std::vector<llama_token>> & seq_breakers
) {
    GGML_ASSERT(probs.size() == expected_probs.size());

    sampler_tester tester(probs, expected_probs);

    auto * sampler = llama_sampler_init_dry_testing(1024, dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);
    tester.check();
}

static void test_top_n_sigma(const std::vector<float> & probs, const std::vector<float> & probs_expected, int n) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_n_sigma(n));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_sampler_queue(const size_t n_vocab, const std::string & samplers_sequence, const int top_k, const float top_p, const float min_p
) {
    sampler_tester tester(n_vocab);

          llama_token min_token_id = 0;
    const llama_token max_token_id = n_vocab - 1;

    for (auto s : samplers_sequence) {
        switch (s) {
            case 'k': tester.apply(llama_sampler_init_top_k(top_k)); break;
            case 'y': GGML_ABORT("typical test not implemented");
            case 'p': tester.apply(llama_sampler_init_top_p(top_p, 1)); break;
            case 'm': tester.apply(llama_sampler_init_min_p(min_p, 1)); break;
            case 't': GGML_ABORT("temperature test not implemented");
            default : GGML_ABORT("Unknown sampler");
        }

        tester.apply(llama_sampler_init_dist(0));

        auto & cur_p = tester.cur_p;

        const int size = cur_p.size;

        if (s == 'k') {
            const int expected_size = std::min(size, top_k);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - top_k));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(cur_p.data[0].id == max_token_id);
            GGML_ASSERT(cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'p') {
            const int softmax_divisor = n_vocab * (n_vocab-1) / 2 - min_token_id * (min_token_id-1) / 2;
            const int softmax_numerator_target = ceilf(top_p * softmax_divisor);

                min_token_id  = n_vocab;
            int expected_size = 0;
            int cumsum        = 0;
            do { // do-while because always at least one token is sampled
                min_token_id--;
                expected_size++;

                cumsum += min_token_id;
            } while (cumsum < softmax_numerator_target);

            // token 0 has p == 0, need special consideration for cumsum because top_p immediately returns
            if (min_token_id == 1) {
                min_token_id--;
                expected_size += 1;
            }

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'm') {
            int expected_size = ceilf((1.0f - min_p) * n_vocab);
            expected_size = std::max(expected_size, 1);
            expected_size = std::min(expected_size, size);

            min_token_id = floorf(min_p * n_vocab);
            min_token_id = std::max(min_token_id, 1);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - size));
            min_token_id = std::min(min_token_id, (llama_token)(n_vocab - 1));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else {
            GGML_ABORT("fatal error");
        }
    }

    printf("Sampler queue %3s OK with n_vocab=%05zu top_k=%5d top_p=%f min_p=%f\n",
           samplers_sequence.c_str(), n_vocab, top_k, top_p, min_p);
}

static void bench(llama_sampler * cnstr, const char * cnstr_name, const std::vector<llama_token_data> & data, int n_iter) {
    std::vector<llama_token_data> cur(data.size());
    std::copy(data.begin(), data.end(), cur.begin());
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(cnstr, &cur_p);
    llama_sampler_reset(cnstr);
    const int64_t t_start = ggml_time_us();
    for (int i = 0; i < n_iter; i++) {
        std::copy(data.begin(), data.end(), cur.begin());
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(cnstr, &cur_p);
        llama_sampler_reset(cnstr);
    }
    const int64_t t_end = ggml_time_us();
    llama_sampler_free(cnstr);
    printf("%-43s: %8.3f us/iter\n", cnstr_name, (t_end - t_start) / (float)n_iter);
}

#define BENCH(__cnstr, __data, __n_iter) bench((__cnstr), #__cnstr, (__data), (__n_iter))

static void test_perf() {
    const int n_vocab = 1 << 17;

    std::vector<llama_token_data> data;

    data.reserve(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
        const float logit = 2.0f*((double)(rand())/RAND_MAX - 0.5);
        data.emplace_back(llama_token_data{i, logit, 0.0f});
    }

    BENCH(llama_sampler_init_top_k  (40),                     data, 32);
    BENCH(llama_sampler_init_top_p  (0.8f, 1),                data, 32);
    BENCH(llama_sampler_init_min_p  (0.2f, 1),                data, 32);
    BENCH(llama_sampler_init_typical(0.5f, 1),                data, 32);
    BENCH(llama_sampler_init_xtc    (1.0f, 0.1f, 1, 1),       data, 32);
}

static void test_pure_greedy_fast_path() {
    auto make_greedy = []() {
        common_params_sampling p;
        p.temp  = 0.0f;
        p.top_k = 20;
        p.top_p = 0.95f;
        p.min_p = 0.05f;
        return p;
    };

    // Eligible pure greedy configurations
    {
        const common_params_sampling p = make_greedy();
        GGML_ASSERT(common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.temp = -1.0f;
        GGML_ASSERT(common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.top_k    = 1;
        p.top_p    = 0.0f;
        p.min_p    = 1.0f;
        p.min_keep = 0;
        GGML_ASSERT(common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.top_k = 0;
        p.top_p = 1.0f;
        p.min_p = 0.0f;
        GGML_ASSERT(common_sampler_params_is_pure_greedy(p));
    }
    {
        // preserved_tokens only affects token-to-piece formatting, not logit sampling
        auto p = make_greedy();
        p.preserved_tokens = { 1, 2 };
        GGML_ASSERT(common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.penalty_repeat = 1.2f;
        p.penalty_last_n = 0;
        GGML_ASSERT(common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.dry_multiplier     = 0.8f;
        p.dry_penalty_last_n = 0;
        GGML_ASSERT(common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.xtc_probability = 0.5f;
        p.xtc_threshold   = 0.6f; // > 0.5 disables XTC
        GGML_ASSERT(common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.reasoning_budget_start  = { 1 };
        p.reasoning_budget_end    = { 2 };
        p.reasoning_budget_tokens = -1;
        p.grammar_lazy            = false;
        GGML_ASSERT(common_sampler_params_is_pure_greedy(p));
    }

    // Fallback (must return false)
    {
        common_params_sampling p; // default temp = 0.8f
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.temp = 0.01f;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.dynatemp_range = 0.5f;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.penalty_repeat = 1.1f;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.penalty_freq = 0.1f;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.penalty_present = 0.1f;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.dry_multiplier = 0.8f;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.xtc_probability = 0.5f;
        p.xtc_threshold   = 0.1f;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.typ_p = 0.9f;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.top_n_sigma = 1.0f;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.logit_bias.push_back({ 0, -INFINITY });
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.n_probs = 1;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.mirostat = 1;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= \"a\"");
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "call", 0 });
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.reasoning_budget_start  = { 1 };
        p.reasoning_budget_end    = { 2 };
        p.reasoning_budget_tokens = 32;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.reasoning_budget_start  = { 1 };
        p.reasoning_budget_end    = { 2 };
        p.reasoning_budget_tokens = -1;
        p.grammar_lazy            = true;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.samplers = { COMMON_SAMPLER_TYPE_TOP_K }; // missing TEMPERATURE
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.samplers.push_back(COMMON_SAMPLER_TYPE_INFILL);
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.samplers.push_back(COMMON_SAMPLER_TYPE_ADAPTIVE_P);
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.temp = NAN;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.dynatemp_range = NAN;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.typ_p = NAN;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.xtc_probability = NAN;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.top_p = NAN;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }
    {
        auto p = make_greedy();
        p.min_p = NAN;
        GGML_ASSERT(!common_sampler_params_is_pure_greedy(p));
    }

    // Auto GPU greedy backend-sampling eligibility
    {
        const common_params_sampling p = make_greedy();
        GGML_ASSERT(common_sampler_should_use_backend_greedy(p, /*is_speculative=*/false, /*output_dev_supports_exact_argmax=*/true));
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p, /*is_speculative=*/true,  /*output_dev_supports_exact_argmax=*/true));
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p, /*is_speculative=*/false, /*output_dev_supports_exact_argmax=*/false));
    }
    {
        // Explicit opt-out (--no-backend-sampling / {"backend_sampling": false}) disables auto-enable
        auto p = make_greedy();
        p.backend_sampling          = false;
        p.backend_sampling_disabled = true;
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p, false, true));
    }
    {
        // Explicit --backend-sampling on pure-greedy still prefers the 1-node greedy chain
        auto p = make_greedy();
        p.backend_sampling          = true;
        p.backend_sampling_disabled = false;
        GGML_ASSERT(common_sampler_should_use_backend_greedy(p, false, true));
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p, true, true));
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p, false, false));
    }
    {
        // Non-greedy, n_probs, grammar, logit bias, and active penalties stay ineligible
        common_params_sampling p_stoch;
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p_stoch, false, true));

        auto p_probs = make_greedy();
        p_probs.n_probs = 5;
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p_probs, false, true));

        auto p_bias = make_greedy();
        p_bias.logit_bias.push_back({ 2, -INFINITY });
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p_bias, false, true));

        auto p_grmr = make_greedy();
        p_grmr.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, "root ::= \"x\"");
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p_grmr, false, true));

        auto p_pen = make_greedy();
        p_pen.penalty_present = 0.2f;
        GGML_ASSERT(!common_sampler_should_use_backend_greedy(p_pen, false, true));
    }
    GGML_ASSERT(!common_sampler_is_pure_greedy(nullptr));

    // Argmax edge cases: tie-breaking, negative logits, +/-0.0, +/-inf, NaN, all modulo-4 tails
    auto run_greedy_ref = [](const std::vector<float> & logits) -> llama_token {
        std::vector<llama_token_data> cur(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            cur[i] = { (llama_token) i, logits[i], 0.0f };
        }
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler * g = llama_sampler_init_greedy();
        llama_sampler_apply(g, &cur_p);
        const llama_token id = cur_p.data[cur_p.selected].id;
        llama_sampler_free(g);
        return id;
    };

    auto run_chain_ref = [](const std::vector<float> & logits) -> llama_token {
        std::vector<llama_token_data> cur(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) {
            cur[i] = { (llama_token) i, logits[i], 0.0f };
        }
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 0));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 0));
        llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(0.0f, 0.0f, 1.0f));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(0));
        llama_sampler_apply(chain, &cur_p);
        const llama_token id = cur_p.data[cur_p.selected].id;
        llama_sampler_free(chain);
        return id;
    };

    const std::vector<std::vector<float>> edge_cases = {
        { 42.0f },
        { -100.0f, -5.5f, -5.25f, -99.0f, -5.25f, -10.0f },
        { 3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f },
        { -1.0f, 2.0f, 2.0f, -1.0f, -1.0f, 2.0f },
        { -1.0f, -1.0f, -1.0f, 5.0f, 5.0f, -1.0f, 5.0f },
        { -1.0f, -0.0f, +0.0f, -1.0f, -1.0f },
        { -1.0f, +0.0f, -0.0f, -1.0f, -1.0f },
        { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY },
        { -INFINITY, 1.0f, INFINITY, INFINITY, 2.0f, INFINITY },
        { NAN, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f },
        { -1.0f, NAN, NAN, NAN, NAN, 7.0f, 6.0f, 5.0f, 4.0f },
        { -1.0f, NAN, 2.0f, NAN, 3.0f, NAN, 9.0f, NAN, 8.0f },
    };
    for (const auto & v : edge_cases) {
        const llama_token got = common_sampler_argmax(v.data(), (int) v.size());
        const llama_token exp = run_greedy_ref(v);
        GGML_ASSERT(got == exp);
    }

    // Distinct-max equivalence across block boundaries and > 1024 adaptive top_p bucket sort
    const int sizes[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 63, 64, 65, 127, 128, 129, 2048 };
    for (int n : sizes) {
        for (int peak : { 0, n / 2, n - 1 }) {
            std::vector<float> logits(n);
            for (int i = 0; i < n; ++i) {
                logits[i] = -20.0f + 0.001f * (float) ((i * 37) % n);
            }
            logits[peak] = -2.5f; // unique max, still negative
            const llama_token got = common_sampler_argmax(logits.data(), n);
            GGML_ASSERT(got == peak);
            GGML_ASSERT(got == run_greedy_ref(logits));
            GGML_ASSERT(got == run_chain_ref(logits));
        }
    }

    // Multi-block NaN + tie-breaking across block boundaries (block size = 64)
    {
        std::vector<float> logits(200, -10.0f);
        logits[63]  = NAN;
        logits[64]  = NAN;
        logits[65]  = 4.0f;
        logits[128] = 4.0f;
        logits[199] = 4.0f;
        GGML_ASSERT(common_sampler_argmax(logits.data(), (int) logits.size()) == 65);
        logits[0] = NAN;
        GGML_ASSERT(common_sampler_argmax(logits.data(), (int) logits.size()) == 0);
    }

    printf("Pure greedy fast-path OK\n");
}

int main(void) {
    ggml_time_init();

    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);
    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f);

    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f, 0.0f, 1.0f);
    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f, 0.0f, 1.0f);

    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 1);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 3);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f, 0.3f, 0.2f, 0.1f}, 4);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0);

    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 0);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.571429f, 0.428571f}, 0.7f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 0.8f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);

    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.24f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.26f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.49f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.51f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.74f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  0.76f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.05f);

    printf("XTC should:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.1f},                                0.99f, 0.09f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.2f, 0.1f},                          0.99f, 0.19f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.3f, 0.2f, 0.1f},                    0.99f, 0.29f);

    printf("XTC should not:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.4f, 0.3f, 0.2f, 0.1f},              0.99f, 0.39f);

    test_typical({0.97f, 0.01f, 0.01f, 0.01f}, {0.97f},            0.5f);
    test_typical({0.4f, 0.2f, 0.2f, 0.2f},     {0.2f, 0.2f, 0.2f}, 0.5f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0}, {0, 0.25f, 0.25f, 0.25f, 0.25f},   50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2}, {0, 0, 0, 0.5f, 0.5f},       50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0, 0, 0, 0.5f, 0.5f}, 50.0f, 0.0f, 0.0f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0},             {0.000011f, 0.249997f, 0.249997f, 0.249997f, 0.249997f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2},       {0.000023f, 0.000023f, 0.000023f, 0.499966f, 0.499966f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0.000000f, 0.000023f, 0.000023f, 0.499977f, 0.499977f}, 1.0f, 5.0f, 5.0f);


    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1}, {0.25f, 0.25f, 0.25f, 0.25f}, 1.0f, 1.1f, 2, 4, {});
    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1, 2, 0, 1}, {0.296923f, 0.296923f, 0.109232f, 0.296923f}, 1.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 2, 6, {{3}});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 1}, {0.241818f, 0.241818f, 0.032727f, 0.241818f, 0.241818f}, 2.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 4, 7, {});

    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.571429f, 0.428571f, 0.0f, 0.0f}, 1.00f);
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0.00f); // top_n_sigma == 0 now represents a no-op rather than greedy decoding as of PR#13345
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f, 0.3f, 0.2f, 0.1f}, 3.00f);

    test_sampler_queue(10000, "k", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "k",     1, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1e-12);

    test_sampler_queue(10000, "k",   100, 1.0000f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0003f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.8000f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 0.1f);

    test_sampler_queue(10000, "kp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "km", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 0.1f);

    test_sampler_queue(10000, "kpm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "kmp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pkm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pmk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mkp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mpk", 100, 0.8f, 0.1f);

    test_pure_greedy_fast_path();

    printf("OK\n");

    test_perf();

    return 0;
}
