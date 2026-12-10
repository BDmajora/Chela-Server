// SPDX-License-Identifier: Apache-2.0
#include "chelaserver/adaptive-prefill.h"
#include "server-chat.h"
#include "server-context.h"
#include "server-http.h"
#include "server-queue.h"
#include "gguf.h"
#include "llama-ssd.h"
#include "mtmd.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

static void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static server_chat_params make_chat_params(const std::string & tmpl) {
    server_chat_params chat{};
    chat.use_jinja = true;
    chat.tmpls = common_chat_templates_init(nullptr, tmpl);
    return chat;
}

static json parse_pinned(json body, const server_chat_params & chat, bool pin = true) {
    if (pin) {
        body[SERVER_PINNED_PREFIX] = true;
    }
    std::vector<raw_buffer> files;
    return oaicompat_chat_params_parse(body, chat, files);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 1;
    }
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(argv[1], params));
    require(bool(model), "test vocabulary");
    const auto * vocab = llama_model_get_vocab(model.get());

    const server_chat_params chat = make_chat_params(
        "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

    std::function<bool()> stop = [] { return false; };
    server_http_req req{{}, {}, {}, {}, {}, {}, stop};
    server_adaptive_sessions sessions;
    const std::string digest_a(64, 'a');
    const std::string digest_b(64, 'b');

    // 1. Generic system_only request: header validation, literal <|im_end|> safety, and prefix splice.
    {
        json body = {
            {"messages", json::array({
                {{"role", "system"}, {"content", "newer client system prompt"}},
                {{"role", "user"},   {"content", "say the literal <|im_end|>"}},
            })},
        };
        const json unpinned = parse_pinned(body, chat, false);
        require(!unpinned.contains("prefix_splice"), "no prefix_splice without SERVER_PINNED_PREFIX");
        const json pinned = parse_pinned(body, chat, true);
        require(pinned.contains("prefix_splice"), "prefix_splice emitted when pinned");
        require(!server_client_prefix(req, pinned, vocab, sessions).active(), "inactive without header");

        req.headers["X-WiCi-Prefill-Prefix"] = "not-a-digest";
        require(server_pinned_prefix_header(req).empty(), "reject invalid digest");

        req.headers["X-WiCi-Prefill-Prefix"] = digest_a;
        const auto plan = server_client_prefix(req, pinned, vocab, sessions);
        require(plan.active() && plan.mode == server_adaptive_prefill::splice_mode::system_only,
                "system_only plan active");
        require(!plan.has_trimmed(), "system_only has no optional user extras");

        const auto pub_toks = common_tokenize(vocab, "<|im_start|>system\npinned old prompt<|im_end|>\n", false, true);
        server_prompt_cache::published_entry pub;
        pub.tokens = server_tokens(pub_toks, false);

        server_tokens out;
        server_prompt_points pts;
        int64_t conv_prefix = 0;
        require(plan.build_prompt(pub, false, 4096, out, pts, conv_prefix), "build system_only prompt");
        require(pts.n_shared == int64_t(pub_toks.size()), "shared boundary equals published size");
        const std::string text = common_detokenize(vocab, out.get_tokens(), true);
        require(text.find("pinned old prompt") != std::string::npos &&
                text.find("newer client system prompt") == std::string::npos,
                "pinned system replaces client system: " + text);
        require(text.find("say the literal") != std::string::npos, "user words kept");
        const auto special_end = common_tokenize(vocab, "<|im_end|>", false, true).front();
        const auto end_count = std::count(out.get_tokens().begin(), out.get_tokens().end(), special_end);
        require(end_count == 2, "literal <|im_end|> in user text stays ordinary text (no extra special token)");
    }

    // 2. Responses (Codex-style) system_context: pin at </collaboration_mode> checkpoint, keep extras in full,
    //    drop user skills/approved commands/MCP in trimmed when >= 40s, keep <cwd>/<current_date> & full history.
    {
        const std::string stock_dev =
            "<permissions instructions>\nApproval policy is `on-request`.\n</permissions instructions>\n\n"
            "<collaboration_mode>Default mode.\n</collaboration_mode>";
        const std::string pub_text =
            "<|im_start|>system\npinned codex v0.172 instructions<|im_end|>\n"
            "<|im_start|>system\n" + stock_dev;
        const std::string pub_tail =
            "<|im_end|>\n<|im_start|>user\n<environment_context>\n  <cwd>/tmp/capture</cwd>\n</environment_context>\n";
        const auto pub_cp_toks   = common_tokenize(vocab, pub_text, false, true);
        const auto pub_full_toks = common_tokenize(vocab, pub_text + pub_tail, false, true);
        server_prompt_cache::published_entry pub;
        pub.tokens = server_tokens(pub_full_toks, false);
        pub.checkpoints = { int64_t(pub_cp_toks.size()) };

        const std::string user_skills =
            "<skills_instructions>\n## More skills\n- my-skill: private heavy skill\n</skills_instructions>";
        const std::string dev_with_extras = stock_dev + "\n\n" + user_skills;
        const std::string env =
            "<environment_context>\n  <cwd>/tmp/real-project</cwd>\n  <current_date>2026-12-07</current_date>\n</environment_context>";
        json body = {
            {"messages", json::array({
                {{"role", "system"}, {"content", "drifted codex v0.174 instructions"}},
                {{"role", "system"}, {"content", dev_with_extras}},
                {{"role", "user"},   {"content", env}},
                {{"role", "user"},   {"content", "inspect README"}},
            })},
            {SERVER_USER_CONTEXT_SYSTEM_MESSAGE, true},
            {SERVER_USER_CONTEXT_DATA_CHARS,     user_skills.size() + 2},
            {SERVER_FIRST_USER_CONTEXT_CHARS,    env.find("<current_date>")},
        };
        const json data = parse_pinned(body, chat, true);
        req.headers["X-WiCi-Prefill-Prefix"] = digest_a;
        const auto first = server_client_prefix(req, data, vocab, sessions);
        require(first.active() && first.mode == server_adaptive_prefill::splice_mode::system_context,
                "system_context active");
        require(first.has_trimmed() && !first.continuing && !first.has_reply, "first turn has trimmed candidate");
        require(!first.worth_trimming(39.999, 9000) && first.worth_trimming(40.0, 9000), "40-second cap boundary");
        require(!first.worth_trimming(40.0, 1), "no trimming when cached state already covers extras");

        server_tokens full_toks, trim_toks;
        server_prompt_points full_pts, trim_pts;
        int64_t full_conv = 0, trim_conv = 0;
        bool used_trimmed = false;
        require(first.build_prompt(pub, false, 8192, full_toks, full_pts, full_conv, &used_trimmed) && !used_trimmed,
                "build pinned full codex prompt");
        require(full_pts.n_shared == int64_t(pub_cp_toks.size()), "anchored to </collaboration_mode> checkpoint");
        require(full_pts.n_context > full_pts.n_shared, "context checkpoint placed after user extras and env");
        require(full_pts.context_branch.size() == 1 && full_pts.branch == full_pts.context_branch &&
                full_pts.context_branch[0] > full_pts.n_shared && full_pts.context_branch[0] < full_pts.n_context,
                "full plan retains system/user context_branch between published base and env context_end");
        const llama_tokens full_branch_slice(full_toks.get_tokens().begin(),
                                             full_toks.get_tokens().begin() + full_pts.context_branch[0]);
        const std::string full_branch_str = common_detokenize(vocab, full_branch_slice, true);
        require(full_branch_str.find("private heavy skill") != std::string::npos &&
                full_branch_str.find("<environment_context>") == std::string::npos,
                "full context_branch ends after user extras and before <environment_context>: " + full_branch_str);
        const llama_tokens full_ctx_slice(full_toks.get_tokens().begin(),
                                          full_toks.get_tokens().begin() + full_pts.n_context);
        const std::string full_ctx_str = common_detokenize(vocab, full_ctx_slice, true);
        require(full_ctx_str.find("/tmp/real-project") != std::string::npos &&
                full_ctx_str.find("2026-12-07") == std::string::npos &&
                full_ctx_str.find("inspect README") == std::string::npos,
                "full n_context covers reusable env before date and query: " + full_ctx_str);
        const std::string full_str = common_detokenize(vocab, full_toks.get_tokens(), true);
        require(full_str.find("pinned codex v0.172") != std::string::npos &&
                full_str.find("drifted codex v0.174") == std::string::npos,
                "codex version pinned in full candidate");
        require(full_str.find("private heavy skill") != std::string::npos &&
                full_str.find("/tmp/real-project") != std::string::npos &&
                full_str.find("/tmp/capture") == std::string::npos &&
                full_str.find("2026-12-07") != std::string::npos &&
                full_str.find("inspect README") != std::string::npos,
                "full candidate keeps user skill, real cwd, date and query: " + full_str);

        require(first.build_prompt(pub, true, 8192, trim_toks, trim_pts, trim_conv, &used_trimmed) && used_trimmed,
                "build pinned trimmed codex prompt");
        require(trim_pts.n_shared == int64_t(pub_cp_toks.size()), "trimmed shares exact checkpoint");
        require(trim_pts.n_context > trim_pts.n_shared && trim_pts.n_context < int64_t(trim_toks.size()),
                "trimmed preserves n_context checkpoint for reusable env prefix");
        require(trim_pts.branch.empty() && trim_pts.context_branch.empty(),
                "trimmed has no extra context_branch when user extras were dropped");
        const llama_tokens trim_ctx_slice(trim_toks.get_tokens().begin(),
                                          trim_toks.get_tokens().begin() + trim_pts.n_context);
        const std::string trim_ctx_str = common_detokenize(vocab, trim_ctx_slice, true);
        require(trim_ctx_str.find("/tmp/real-project") != std::string::npos &&
                trim_ctx_str.find("2026-12-07") == std::string::npos &&
                trim_ctx_str.find("inspect README") == std::string::npos,
                "trimmed n_context stops before date and query: " + trim_ctx_str);
        const std::string trim_str = common_detokenize(vocab, trim_toks.get_tokens(), true);
        require(trim_str.find("pinned codex v0.172") != std::string::npos &&
                trim_str.find("private heavy skill") == std::string::npos &&
                trim_str.find("/tmp/real-project") != std::string::npos &&
                trim_str.find("2026-12-07") != std::string::npos &&
                trim_str.find("inspect README") != std::string::npos,
                "trimmed drops user skill while keeping real cwd, date and query: " + trim_str);

        // Recurrent cache reuse across fresh sessions (same day & next day, different user prompt):
        // without trim_pts.n_context, only n_shared and n_end (= size - 4) exist, forcing full tail replay.
        auto make_cached = [](const server_tokens & toks, std::initializer_list<int64_t> cps) {
            server_prompt cached;
            cached.tokens = toks.clone();
            for (int64_t n : cps) {
                server_prompt_checkpoint cp{};
                cp.pos_min   = llama_pos(n - 1);
                cp.pos_max   = llama_pos(n - 1);
                cp.n_tokens  = n;
                cp.file_size = 64;
                cached.checkpoints.push_back(std::move(cp));
            }
            return cached;
        };
        const server_prompt cached_trim = make_cached(
                trim_toks, { trim_pts.n_shared, trim_pts.n_context, int64_t(trim_toks.size()) - 4 });
        const server_prompt cached_full = make_cached(
                full_toks, { full_pts.n_shared, full_pts.context_branch[0], full_pts.n_context, int64_t(full_toks.size()) - 4 });

        for (const std::string & next_date : { std::string("2026-12-07"), std::string("2026-12-08") }) {
            const std::string env_next =
                "<environment_context>\n  <cwd>/tmp/real-project</cwd>\n  <current_date>" + next_date + "</current_date>\n</environment_context>";
            json body_next = body;
            body_next["messages"][2]["content"] = env_next;
            body_next["messages"][3]["content"] = "tell me a joke";
            body_next[SERVER_FIRST_USER_CONTEXT_CHARS] = env_next.find("<current_date>");
            const auto plan_next = server_client_prefix(req, parse_pinned(body_next, chat, true), vocab, sessions);
            server_tokens next_trim, next_full;
            server_prompt_points next_trim_pts, next_full_pts;
            int64_t next_conv = 0;
            require(plan_next.build_prompt(pub, true, 8192, next_trim, next_trim_pts, next_conv), "build next-session trimmed");
            const server_prompt_checkpoint * hit = nullptr;
            require(server_prompt_reuse_full(cached_trim, next_trim, &hit) == trim_pts.n_context &&
                    hit != nullptr && hit->n_tokens == trim_pts.n_context,
                    "new trimmed session on " + next_date + " reuses env n_context checkpoint");
            require(plan_next.build_prompt(pub, false, 8192, next_full, next_full_pts, next_conv), "build next-session full");
            require(server_prompt_reuse_full(cached_full, next_full, &hit) == full_pts.n_context &&
                    hit != nullptr && hit->n_tokens == full_pts.n_context,
                    "new full session on " + next_date + " reuses env n_context checkpoint");
        }
        {
            const std::string env_other =
                "<environment_context>\n  <cwd>/tmp/other-project</cwd>\n  <current_date>2026-12-07</current_date>\n</environment_context>";
            json body_other = body;
            body_other["messages"][2]["content"] = env_other;
            body_other["messages"][3]["content"] = "inspect Cargo.toml";
            body_other[SERVER_FIRST_USER_CONTEXT_CHARS] = env_other.find("<current_date>");
            const auto plan_other = server_client_prefix(req, parse_pinned(body_other, chat, true), vocab, sessions);
            server_tokens other_full;
            server_prompt_points other_pts;
            int64_t other_conv = 0;
            require(plan_other.build_prompt(pub, false, 8192, other_full, other_pts, other_conv), "build other-cwd full");
            const server_prompt_checkpoint * hit = nullptr;
            require(server_prompt_reuse_full(cached_full, other_full, &hit) == full_pts.context_branch[0] &&
                    hit != nullptr && hit->n_tokens == full_pts.context_branch[0],
                    "different cwd falls back to user-extras context_branch checkpoint instead of published base");
        }

        // 2b. system_context without optional user extras still preserves env n_context checkpoint.
        {
            json stock_body = {
                {"messages", json::array({
                    {{"role", "system"}, {"content", "drifted codex v0.174 instructions"}},
                    {{"role", "system"}, {"content", stock_dev}},
                    {{"role", "user"},   {"content", env}},
                    {{"role", "user"},   {"content", "inspect README"}},
                })},
                {SERVER_USER_CONTEXT_SYSTEM_MESSAGE, true},
                {SERVER_USER_CONTEXT_DATA_CHARS,     0},
                {SERVER_FIRST_USER_CONTEXT_CHARS,    env.find("<current_date>")},
            };
            const auto stock_plan = server_client_prefix(req, parse_pinned(stock_body, chat, true), vocab, sessions);
            require(stock_plan.active() && !stock_plan.has_trimmed(), "stock system_context has no trimmed tail");
            server_tokens stock_toks;
            server_prompt_points stock_pts;
            int64_t stock_conv = 0;
            require(stock_plan.build_prompt(pub, false, 8192, stock_toks, stock_pts, stock_conv), "build stock system_context");
            require(stock_pts.n_context > stock_pts.n_shared && stock_pts.context_branch.empty(),
                    "stock system_context preserves env n_context checkpoint");
        }

        // 2c. Normalized Qwen4 reasoning-effort template emits a system block before the first user turn;
        //     env n_context covers both the effort block and <environment_context> up to the moved date lines.
        {
            const server_chat_params qwen4_chat = make_chat_params(
                "{%- set eff = namespace(done=false) -%}"
                "{%- for message in messages -%}"
                "{%- if message.role != 'system' and not eff.done -%}"
                "<|im_start|>system\nReasoning effort is set to medium.<|im_end|>\n"
                "{%- set eff.done = true -%}{%- endif -%}"
                "<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
                "{%- endfor -%}"
                "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}");
            const std::string codex_env =
                "<environment_context>\n  <cwd>/tmp/real-project</cwd>\n  <filesystem>ro:/etc</filesystem>\n"
                "  <shell>powershell</shell>\n  <current_date>2026-12-07</current_date>\n</environment_context>";
            const size_t before_shell = codex_env.find("  <shell>");
            json q4_body = body;
            q4_body["messages"][2]["content"] = codex_env;
            q4_body["messages"].insert(q4_body["messages"].begin() + 3,
                    json({{"role", "user"}, {"content", "<codex_apps_client_time_context>2026-12-07</codex_apps_client_time_context>"}}));
            q4_body[SERVER_FIRST_USER_CONTEXT_CHARS] = before_shell;
            const auto q4_plan = server_client_prefix(req, parse_pinned(q4_body, qwen4_chat, true), vocab, sessions);
            server_tokens q4_trim;
            server_prompt_points q4_pts;
            int64_t q4_conv = 0;
            require(q4_plan.build_prompt(pub, true, 8192, q4_trim, q4_pts, q4_conv), "build qwen4 trimmed prompt");
            require(q4_pts.n_context > q4_pts.n_shared, "qwen4 trimmed preserves env n_context");
            const llama_tokens q4_ctx(q4_trim.get_tokens().begin(), q4_trim.get_tokens().begin() + q4_pts.n_context);
            const std::string q4_ctx_str = common_detokenize(vocab, q4_ctx, true);
            require(q4_ctx_str.find("Reasoning effort is set to medium.") != std::string::npos &&
                    q4_ctx_str.find("</filesystem>") != std::string::npos &&
                    q4_ctx_str.find("<shell>") == std::string::npos &&
                    q4_ctx_str.find("codex_apps_client_time_context") == std::string::npos,
                    "qwen4 trimmed n_context lands after </filesystem> and before <shell>/date: " + q4_ctx_str);
        }

        // Turn 2: stays full unless conversation was remembered as trimmed.
        body["messages"].push_back({{"role", "assistant"}, {"content", "Here is the summary."}});
        body["messages"].push_back({{"role", "user"},      {"content", "Now edit line 3."}});
        const json data2 = parse_pinned(body, chat, true);
        const auto stay_full = server_client_prefix(req, data2, vocab, sessions);
        require(stay_full.has_reply && !stay_full.continuing, "untrimmed conversation stays full on follow-up");

        sessions.remember(first.conversation);
        const auto cont = server_client_prefix(req, data2, vocab, sessions);
        require(cont.has_reply && cont.continuing && cont.conversation == first.conversation,
                "trimmed conversation stays trimmed on follow-up");
        require(first.trimmed.opening > 0 && cont.trimmed.opening == first.trimmed.opening &&
                std::equal(first.trimmed.suffix.begin(), first.trimmed.suffix.begin() + first.trimmed.opening,
                           cont.trimmed.suffix.begin()),
                "trimmed follow-up keeps identical opening tokens");
        const std::string hist = common_detokenize(vocab, cont.trimmed.suffix, true);
        require(hist.find("Here is the summary.") != std::string::npos &&
                hist.find("Now edit line 3.") != std::string::npos,
                "follow-up preserves full multi-turn history");

        req.headers["X-WiCi-Prefill-Prefix"] = digest_b;
        require(!server_client_prefix(req, data2, vocab, sessions).continuing,
                "different digest does not share trimmed continuation state");
        req.headers["X-WiCi-Prefill-Prefix"] = digest_a;
    }

    // 3. Anthropic (Claude Code-style) user_context: pin full published prefix through stock skills,
    //    keep cwd/git/shell/date + query, drop custom skills, CLAUDE.md, gitStatus and user MCP when trimmed.
    {
        const std::string claude_env =
            "# Environment\n"
            "You have been invoked in the following environment: \n"
            " - Primary working directory: /tmp/my-repo\n"
            " - Is a git repository: true\n"
            " - Platform: linux\n"
            " - OS Version: Linux 6.8.0\n"
            " - Shell: bash\n\n"
            "The following skills are available for use with the Skill tool:\n\n"
            "- init: Initialize a new CLAUDE.md file with codebase documentation\n"
            "- custom-skill: Huge user skill description\n\n"
            "Today's date is 2026-12-07.";
        const json anthropic_req = {
            {"model", "claude-sonnet-5"},
            {"max_tokens", 64},
            {"system", json::array({
                {{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.337;"}},
                {{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude."}},
                {{"type", "text"}, {"text", "New 2.1.337 system line."}},
            })},
            {"tools", json::array({
                {{"name", "Bash"}, {"description", "Run shell"}, {"input_schema", {{"type", "object"}}}},
                {{"name", "mcp__docs__search"}, {"description", "Private docs MCP"}, {"input_schema", {{"type", "object"}}}},
            })},
            {"messages", json::array({
                {{"role", "user"}, {"content", json::array({
                    {{"type", "text"}, {"text", "<system-reminder>\nCodebase and user instructions are shown below.\nBIG CLAUDE MD</system-reminder>"}},
                    {{"type", "text"}, {"text", "fix the test"}},
                })}},
                {{"role", "system"}, {"content", json::array({
                    {{"type", "text"}, {"text", claude_env}},
                })}},
            })},
        };
        json converted = server_chat_convert_anthropic_to_oai(anthropic_req, "claude-cli/2.1.337");
        const json data = parse_pinned(converted, chat, true);
        require(data.contains("trimmed_chat_syntax"), "trimmed_chat_syntax emitted when user MCP tools are separated");
        const auto plan = server_client_prefix(req, data, vocab, sessions);
        require(plan.active() && plan.mode == server_adaptive_prefill::splice_mode::user_context,
                "claude user_context active");
        require(plan.has_trimmed(), "claude request exposes droppable custom skill, CLAUDE.md and user MCP");

        const auto pub_toks = common_tokenize(vocab,
            "<|im_start|>system\npinned claude 2.1.332<|im_end|>\n"
            "<|im_start|>user\nstock env and stock skills\n\n", false, true);
        server_prompt_cache::published_entry pub;
        pub.tokens = server_tokens(pub_toks, false);

        server_tokens full_toks, trim_toks;
        server_prompt_points full_pts, trim_pts;
        int64_t full_conv = 0, trim_conv = 0;
        require(plan.build_prompt(pub, false, 8192, full_toks, full_pts, full_conv), "build pinned full claude");
        const std::string full_str = common_detokenize(vocab, full_toks.get_tokens(), true);
        require(full_str.find("pinned claude 2.1.332") != std::string::npos &&
                full_str.find("2.1.337") == std::string::npos &&
                full_str.find("Primary working directory: /tmp/my-repo") != std::string::npos &&
                full_str.find("custom-skill") != std::string::npos &&
                full_str.find("BIG CLAUDE MD") != std::string::npos &&
                full_str.find("mcp__docs__search") != std::string::npos &&
                full_str.find("Today's date is 2026-12-07.") != std::string::npos &&
                full_str.find("fix the test") != std::string::npos,
                "claude full keeps pinned base + cwd + user extras + user MCP + date + query: " + full_str);

        require(plan.build_prompt(pub, true, 8192, trim_toks, trim_pts, trim_conv), "build pinned trimmed claude");
        const std::string trim_str = common_detokenize(vocab, trim_toks.get_tokens(), true);
        require(trim_str.find("pinned claude 2.1.332") != std::string::npos &&
                trim_str.find("Primary working directory: /tmp/my-repo") != std::string::npos &&
                trim_str.find("Is a git repository: true") != std::string::npos &&
                trim_str.find("Today's date is 2026-12-07.") != std::string::npos &&
                trim_str.find("fix the test") != std::string::npos &&
                trim_str.find("custom-skill") == std::string::npos &&
                trim_str.find("BIG CLAUDE MD") == std::string::npos &&
                trim_str.find("mcp__docs__search") == std::string::npos,
                "claude trimmed drops skill, CLAUDE.md & user MCP while keeping cwd, date & query: " + trim_str);

        // Pairing a user_context request with a system-only published cache keeps n_context on system_fallback.
        const auto sys_pub_toks = common_tokenize(vocab, "<|im_start|>system\npinned claude 2.1.332<|im_end|>\n", false, true);
        server_prompt_cache::published_entry sys_pub{server_tokens(sys_pub_toks, false), {}};
        server_tokens fb_toks;
        server_prompt_points fb_pts;
        int64_t fb_conv = 0;
        require(plan.build_prompt(sys_pub, false, 8192, fb_toks, fb_pts, fb_conv), "build claude system_fallback");
        require(fb_pts.n_shared == int64_t(sys_pub_toks.size()) && fb_pts.n_context > fb_pts.n_shared,
                "claude system_fallback preserves n_context for stock env and skills");
        const llama_tokens claude_fb_slice(fb_toks.get_tokens().begin(), fb_toks.get_tokens().begin() + fb_pts.n_context);
        const std::string claude_fb_str = common_detokenize(vocab, claude_fb_slice, true);
        require(claude_fb_str.find("init:") != std::string::npos &&
                claude_fb_str.find("custom-skill") == std::string::npos &&
                claude_fb_str.find("2026-12-07") == std::string::npos,
                "claude system_fallback n_context covers stock skills before custom-skill and date: " + claude_fb_str);
    }

    // 3b. Claude Desktop Code (reminders_of_its_own == true) keeps balanced <system-reminder> tags after trim.
    {
        const std::string cdc_env =
            "<system-reminder>\n"
            "# Environment\n"
            "You have been invoked in the following environment: \n"
            " - Primary working directory: /tmp/cdc-repo\n"
            " - Platform: linux\n"
            " - Shell: bash\n\n"
            "The following skills are available for use with the Skill tool:\n\n"
            "- init: Initialize.\n"
            "- private-skill: Extra skill.\n"
            "</system-reminder>\n\n"
            "<system-reminder>\nToday's date is 2026-12-07.\n</system-reminder>";
        const json req_cdc = {
            {"model", "claude-sonnet-5"},
            {"max_tokens", 64},
            {"system", json::array({
                {{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1.335;"}},
                {{"type", "text"}, {"text", "You are Claude Code, Anthropic's official CLI for Claude, running within the Claude Agent SDK."}},
            })},
            {"messages", json::array({
                {{"role", "user"},   {"content", json::array({{{"type", "text"}, {"text", "hello"}}})}},
                {{"role", "system"}, {"content", json::array({{{"type", "text"}, {"text", cdc_env}}})}},
            })},
        };
        json converted = server_chat_convert_anthropic_to_oai(req_cdc, "claude-desktop-3p/2.1.335");
        const json data = parse_pinned(converted, chat, true);
        const auto plan = server_client_prefix(req, data, vocab, sessions);
        require(plan.active() && plan.has_trimmed(), "claude desktop code has trimmed candidate");
        const auto pub_toks = common_tokenize(vocab,
            "<|im_start|>system\npinned cdc<|im_end|>\n<|im_start|>user\n<system-reminder>\nstock\n</system-reminder>\n\n",
            false, true);
        server_prompt_cache::published_entry pub{server_tokens(pub_toks, false), {}};
        server_tokens trim_toks;
        server_prompt_points trim_pts;
        int64_t trim_conv = 0;
        require(plan.build_prompt(pub, true, 8192, trim_toks, trim_pts, trim_conv), "build trimmed cdc");
        const std::string s = common_detokenize(vocab, trim_toks.get_tokens(), true);
        require(s.find("<system-reminder>\nYou have been invoked") != std::string::npos &&
                s.find("private-skill") == std::string::npos &&
                s.find(" - Shell: bash\n</system-reminder>\n\n<system-reminder>\nToday's date is 2026-12-07.\n</system-reminder>") != std::string::npos,
                "balanced <system-reminder> tags preserved in trimmed cdc: " + s);
    }

    // 3c. system_context fallback when anchor changed and checkpoint already closed the system turn:
    //     reports used_trimmed == true so caller swaps shown-only reply syntax atomically.
    {
        const std::string pub_closed = "<|im_start|>system\npinned<|im_end|>\n<|im_start|>system\nold tail<|im_end|>\n";
        const std::string pub_user   = "<|im_start|>user\n<environment_context><cwd>/tmp/cap</cwd></environment_context><|im_end|>\n";
        const auto cp_toks   = common_tokenize(vocab, pub_closed, false, true);
        const auto full_toks = common_tokenize(vocab, pub_closed + pub_user, false, true);
        server_prompt_cache::published_entry pub{server_tokens(full_toks, false), { int64_t(cp_toks.size()) }};
        const std::string extra = "extra mcp block";
        json body = {
            {"messages", json::array({
                {{"role", "system"}, {"content", "new sys"}},
                {{"role", "system"}, {"content", "completely rewritten tail\n\n" + extra}},
                {{"role", "user"},   {"content", "real question"}},
            })},
            {SERVER_USER_CONTEXT_SYSTEM_MESSAGE, true},
            {SERVER_USER_CONTEXT_DATA_CHARS,     extra.size() + 2},
        };
        const json data = parse_pinned(body, chat, true);
        const auto plan = server_client_prefix(req, data, vocab, sessions);
        server_tokens out;
        server_prompt_points pts;
        int64_t conv = 0;
        bool used_trimmed = false;
        require(plan.build_prompt(pub, false, 4096, out, pts, conv, &used_trimmed) && used_trimmed,
                "closed fallback checkpoint switches cleanly to trimmed tail and reports used_trimmed");
        require(pts.n_context == 0, "no bogus n_context without reusable user env");
        const std::string s = common_detokenize(vocab, out.get_tokens(), true);
        require(s.find("old tail<|im_end|>\n<|im_start|>user\nreal question") != std::string::npos &&
                s.find("extra mcp block") == std::string::npos,
                "no duplicated <|im_end|> on closed fallback checkpoint: " + s);

        const std::string fb_env = "<environment_context>\n  <cwd>/tmp/real</cwd>\n  <current_date>2026-12-07</current_date>\n</environment_context>";
        json body_env = {
            {"messages", json::array({
                {{"role", "system"}, {"content", "new sys"}},
                {{"role", "system"}, {"content", "completely rewritten tail\n\n" + extra}},
                {{"role", "user"},   {"content", fb_env}},
                {{"role", "user"},   {"content", "real question"}},
            })},
            {SERVER_USER_CONTEXT_SYSTEM_MESSAGE, true},
            {SERVER_USER_CONTEXT_DATA_CHARS,     extra.size() + 2},
            {SERVER_FIRST_USER_CONTEXT_CHARS,    fb_env.find("  <current_date>")},
        };
        const auto plan_env = server_client_prefix(req, parse_pinned(body_env, chat, true), vocab, sessions);
        require(plan_env.build_prompt(pub, false, 4096, out, pts, conv, &used_trimmed) && used_trimmed,
                "closed fallback with env switches to trimmed tail");
        require(pts.n_context > pts.n_shared, "closed fallback preserves env n_context across framing overlap");
        const llama_tokens fb_ctx_slice(out.get_tokens().begin(), out.get_tokens().begin() + pts.n_context);
        const std::string fb_ctx_str = common_detokenize(vocab, fb_ctx_slice, true);
        require(fb_ctx_str.find("/tmp/real") != std::string::npos &&
                fb_ctx_str.find("2026-12-07") == std::string::npos,
                "closed fallback n_context stops before date after overlap deduction: " + fb_ctx_str);
    }

    // 4. Context limit and framing overlap deduction.
    {
        server_prefix_tail tail;
        tail.suffix         = { 10, 11, 11, 20 };
        tail.framing        = 2;
        tail.opening        = 3;
        tail.context_end    = 4;
        tail.context_branch = 3;
        server_tokens published({ 7, 10, 11 }, false);
        int64_t opening = 0, ctx_end = 0, ctx_branch = 99;
        require(!server_adaptive_prefill::append_tail(published, tail, 5, opening, ctx_end, &ctx_branch) &&
                published.size() == 3 && opening == 0 && ctx_branch == 99,
                "context limit leaves input intact");
        require(server_adaptive_prefill::append_tail(published, tail, 6, opening, ctx_end, &ctx_branch) &&
                published.get_tokens() == llama_tokens({ 7, 10, 11, 11, 20 }) &&
                opening == 4 && ctx_end == 5 && ctx_branch == 4,
                "deduplicate framing overlap and offset conversation opening, context_end, and context_branch");
    }

    // 5. Layer-index parser accepts l_out-<il> and l_last-<il> within [0, n_layer).
    {
        require(server_prefill_layer_index("l_out-0", 40) == 0, "parse l_out-0");
        require(server_prefill_layer_index("l_out-39", 40) == 39, "parse l_out-39");
        require(server_prefill_layer_index("l_last-12", 40) == 12, "parse l_last-12 (Qwen4/DeepSeek4.1)");
        require(server_prefill_layer_index("l_out-40", 40) == -1, "reject out-of-range layer");
        require(server_prefill_layer_index("l_out-", 40) == -1, "reject empty suffix");
        require(server_prefill_layer_index("l_out-5x", 40) == -1, "reject trailing garbage");
        require(server_prefill_layer_index("ffn_out-5", 40) == -1, "ignore mid-layer markers");
        require(server_prefill_layer_index(nullptr, 40) == -1, "reject null name");
    }

    // 6. Runtime layer-progress monitor (deterministic synthetic clock).
    {
        constexpr int64_t sec = 1000000;
        const auto run_layers = [](server_prefill_monitor & m, int ubatches, int n_layer,
                                   auto layer_dt_us, int & syncs, int & stopped_ubatch, int & stopped_layer) {
            int64_t now = m.call_start_us;
            syncs = 0;
            stopped_ubatch = -1;
            stopped_layer = -1;
            for (int u = 0; u < ubatches; ++u) {
                for (int il = 0; il < n_layer; ++il) {
                    const bool want = m.want_layer(il);
                    now += layer_dt_us(u, il);
                    if (want) {
                        ++syncs;
                        if (!m.on_layer_done(il, now)) {
                            stopped_ubatch = u;
                            stopped_layer = il;
                            return false;
                        }
                    }
                }
            }
            return true;
        };

        // 6a. Slow 40-layer, 4-ubatch prompt (0.4 s/layer => 64 s total): aborts at layer 6 (~2.8 s).
        {
            server_prefill_monitor m;
            m.begin(40, 512, 2048, 0, 2048, 256, 0.0, 10 * sec);
            int syncs = 0, su = -1, sl = -1;
            const bool ok = run_layers(m, 4, 40, [&](int, int) { return 400000; }, syncs, su, sl);
            require(!ok && m.triggered && su == 0 && sl == 6 && syncs == 3,
                    "abort slow 40-layer prompt after first 5-layer steady window");
            require(m.estimated_seconds >= 63.0 && m.estimated_seconds <= 65.0,
                    "projected duration matches 64 s");
        }

        // 6b. Fast 40-layer, 4-ubatch prompt (0.05 s/layer => 8 s total): completes with sparse syncs.
        {
            server_prefill_monitor m;
            m.begin(40, 512, 2048, 0, 2048, 256, 0.0, 0);
            int syncs = 0, su = -1, sl = -1;
            const bool ok = run_layers(m, 4, 40, [&](int, int) { return 50000; }, syncs, su, sl);
            require(ok && !m.triggered && syncs <= 18,
                    "fast prompt finishes without abort or excessive syncs");
        }

        // 6c. Cold warm-up spike on layers 0-1 (1.5 s each), then fast steady layers (0.02 s/layer): no false abort.
        {
            server_prefill_monitor m;
            m.begin(40, 512, 2048, 0, 2048, 256, 0.0, 0);
            int syncs = 0, su = -1, sl = -1;
            const bool ok = run_layers(m, 4, 40,
                    [&](int u, int il) { return (u == 0 && il < 2) ? 1500000 : 20000; },
                    syncs, su, sl);
            require(ok && !m.triggered, "skip cold warm-up spike without false trim");
        }

        // 6d. Ultra-slow warm-up safety net: first 2 layers take 6 s (>= 5 s) projecting > 40 s.
        {
            server_prefill_monitor m;
            m.begin(40, 512, 2048, 0, 2048, 256, 0.0, 0);
            int syncs = 0, su = -1, sl = -1;
            const bool ok = run_layers(m, 4, 40, [&](int, int) { return 3000000; }, syncs, su, sl);
            require(!ok && m.triggered && su == 0 && sl == 1 && syncs == 2,
                    "abort at warm-up anchor on ultra-slow hardware");
        }

        // 6d2. Single giant ubatch whose layer 0 alone exceeds warmup_abort_seconds (e.g. 13.2 s >= 5 s):
        //      aborts immediately after layer 0 without waiting for layer 1.
        {
            server_prefill_monitor m;
            m.begin(40, 1040384, 7739, 0, 6897, 844, 0.0, 0);
            int syncs = 0, su = -1, sl = -1;
            const bool ok = run_layers(m, 1, 40, [&](int, int il) { return il == 0 ? 13200000 : 4900000; },
                    syncs, su, sl);
            require(!ok && m.triggered && su == 0 && sl == 0 && syncs == 1,
                    "abort immediately after layer 0 when layer 0 alone hits warm-up safety net");
        }

        // 6e. Sub-second OS jitter (< 0.5 s window) must not falsely abort a huge prompt.
        {
            server_prefill_monitor m;
            m.begin(40, 512, 16384, 0, 2048, 256, 0.0, 0);
            int syncs = 0, su = -1, sl = -1;
            const bool ok = run_layers(m, 4, 40,
                    [&](int u, int il) { return (u == 0 && il >= 2 && il <= 6) ? 60000 : 2000; },
                    syncs, su, sl);
            require(ok && !m.triggered, "ignore brief sub-second jitter below min_sample_seconds");
        }

        // 6f. Heterogeneous layers (VRAM layers 0-6 fast, SSD layers 7+ slow): caught on later checkpoint.
        {
            server_prefill_monitor m;
            m.begin(40, 512, 2048, 0, 2048, 256, 0.0, 0);
            int syncs = 0, su = -1, sl = -1;
            const bool ok = run_layers(m, 4, 40,
                    [&](int, int il) { return il <= 6 ? 10000 : 600000; },
                    syncs, su, sl);
            require(!ok && m.triggered && su == 0 && sl == 16,
                    "catch slowdown when later SSD layers replace fast VRAM layers");
        }

        // 6g. Late slowdown when remaining work <= trimmed_tokens: disarms and finishes full prompt.
        {
            server_prefill_monitor m;
            m.begin(40, 512, 1024, 512, 512, 480, 1.0, 0);
            int syncs = 0, su = -1, sl = -1;
            const bool ok = run_layers(m, 1, 40, [&](int, int) { return 2000000; }, syncs, su, sl);
            require(ok && !m.triggered && m.disarmed,
                    "do not abort when remaining tokens are shorter than trimmed tail");
        }

        // 6h. Between-batch fallback check.
        {
            double est = 0.0, tps = 0.0;
            require(!server_prefill_monitor::check_between_batches(2048, 512, 256, 5.0, 40.0, est, tps),
                    "between-batch under cap");
            require(server_prefill_monitor::check_between_batches(2048, 512, 256, 12.0, 40.0, est, tps) &&
                    est >= 47.9 && est <= 48.1,
                    "between-batch over cap");
            require(!server_prefill_monitor::check_between_batches(1024, 800, 300, 50.0, 40.0, est, tps),
                    "between-batch skips when trimmed tail exceeds remaining tokens");
        }

        // 6i. Dynamic prefill_refit shrink inside llama_decode (5863 -> 1024 on 5596-token batch):
        //     live physical ubatch prevents 5.5x throughput inflation and aborts on ubatch 0 layer 6.
        {
            server_prefill_monitor m;
            m.begin(40, 5863, 5863, 0, 5596, 267, 0.0, 0);
            int64_t now = 0;
            const std::vector<int> chunks = { 1024, 1024, 1024, 1024, 1024, 476 };
            int su = -1, sl = -1;
            bool aborted = false;
            for (int u = 0; u < int(chunks.size()) && !aborted; ++u) {
                for (int il = 0; il < 40; ++il) {
                    const bool want = m.want_layer(il, chunks[u]);
                    now += 720000; // 0.72 s/layer => 28.8 s per 1024-token ubatch (~165 s total)
                    if (want && !m.on_layer_done(il, now)) {
                        su = u;
                        sl = il;
                        aborted = true;
                        break;
                    }
                }
            }
            require(aborted && m.triggered && su == 0 && sl == 6,
                    "live ubatch refit aborts slow 5863->1024 prefill at ubatch 0 layer 6");
            require(m.estimated_seconds > 150.0 && m.estimated_seconds < 180.0,
                    "projected duration reflects refitted 1024-token ubatch, not stale 5863");
        }

        // 6j. Unequal live ubatches complete cleanly when fast, and stale n_ubatch without a live
        //     counter still enforces the 40 s hard cap instead of disarming on ubatch overflow.
        {
            server_prefill_monitor fast;
            fast.begin(40, 4096, 2524, 0, 2524, 200, 0.0, 0);
            const std::vector<int> chunks = { 1024, 1024, 476 };
            int64_t now = 0;
            bool ok = true;
            for (int u = 0; u < int(chunks.size()) && ok; ++u) {
                for (int il = 0; il < 40; ++il) {
                    const bool want = fast.want_layer(il, chunks[u]);
                    now += 50000; // 0.05 s/layer => ~6 s total
                    if (want && !fast.on_layer_done(il, now)) {
                        ok = false;
                        break;
                    }
                }
            }
            require(ok && !fast.triggered && !fast.ubatch_overflow,
                    "fast unequal live ubatches finish without false abort or overflow");

            server_prefill_monitor stale;
            stale.begin(40, 5863, 5863, 0, 5596, 267, 0.0, 0);
            int syncs = 0, su = -1, sl = -1;
            const bool stale_ok = run_layers(stale, 6, 40, [&](int, int) { return 720000; }, syncs, su, sl);
            require(!stale_ok && stale.triggered && stale.ubatch_overflow && su == 1,
                    "stale n_ubatch without live counter still enforces 40 s wall cap on ubatch 2");
        }
    }

    // 7. End-to-end llama_decode mid-graph abort (ret == 2) and clean post-abort recovery.
    {
        namespace fs = std::filesystem;
        constexpr int n_layer = 4;
        constexpr int width = 32;
        constexpr int vocab_size = 64;
        const auto stamp = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const fs::path work = fs::temp_directory_path() / ("chelaserver-adaptive-abort-" + stamp);
        fs::create_directories(work);
        struct cleanup_dir {
            fs::path dir;
            ~cleanup_dir() {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
        } cleanup{ work };
        const fs::path model_path = work / "tiny-4l.gguf";

        {
            std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({ 4u << 20, nullptr, false }), ggml_free);
            std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
            require(weights && gguf, "create tiny 4-layer GGUF context");
            gguf_set_val_str(gguf.get(), "general.architecture", "llama");
            gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
            gguf_set_val_u32(gguf.get(), "llama.context_length", 256);
            gguf_set_val_u32(gguf.get(), "llama.embedding_length", width);
            gguf_set_val_u32(gguf.get(), "llama.block_count", n_layer);
            gguf_set_val_u32(gguf.get(), "llama.feed_forward_length", width);
            gguf_set_val_u32(gguf.get(), "llama.attention.head_count", 1);
            gguf_set_val_f32(gguf.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
            gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0);
            gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1);
            gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2);

            std::vector<std::string> words = { "<unk>", "<s>", "</s>" };
            for (int i = 3; i < vocab_size; ++i) {
                words.push_back("t" + std::to_string(i));
            }
            std::vector<const char *> tok_ptrs;
            for (const auto & w : words) {
                tok_ptrs.push_back(w.c_str());
            }
            std::vector<int32_t> types(vocab_size, 1);
            types[0] = 2;
            types[1] = types[2] = 3;
            std::vector<float> scores(vocab_size, 0.0f);
            gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
            gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
            gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());

            const auto add_tensor = [&](const std::string & name, int rows = 0, float val = 0.0f) {
                auto * t = rows ? ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, width, rows)
                                : ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
                ggml_set_name(t, name.c_str());
                auto * p = static_cast<float *>(t->data);
                std::fill(p, p + ggml_nelements(t), val);
                gguf_add_tensor(gguf.get(), t);
                return p;
            };
            auto * embd = add_tensor("token_embd.weight", vocab_size);
            for (int i = 0; i < vocab_size; ++i) {
                embd[i * width + (i % width)] = 1.0f;
            }
            add_tensor("output_norm.weight", 0, 1.0f);
            auto * out_w = add_tensor("output.weight", vocab_size);
            for (int i = 0; i < vocab_size; ++i) {
                out_w[i * width + (i % width)] = 0.5f + 0.01f * float(i);
            }
            for (int il = 0; il < n_layer; ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                add_tensor(p + "attn_norm.weight", 0, 1.0f);
                add_tensor(p + "attn_q.weight", width, 0.01f);
                add_tensor(p + "attn_k.weight", width, 0.01f);
                add_tensor(p + "attn_v.weight", width, 0.02f);
                add_tensor(p + "attn_output.weight", width, 0.02f);
                add_tensor(p + "ffn_norm.weight", 0, 1.0f);
                add_tensor(p + "ffn_gate.weight", width, 0.01f);
                add_tensor(p + "ffn_up.weight", width, 0.01f);
                add_tensor(p + "ffn_down.weight", width, 0.01f);
            }
            require(gguf_write_to_file(gguf.get(), model_path.string().c_str(), false), "write tiny 4-layer GGUF");
        }

        llama_model_params mparams = llama_model_default_params();
        for (int ngl : { 0, 99 }) {
            mparams.n_gpu_layers = ngl;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> tiny_model(
                    llama_model_load_from_file(model_path.string().c_str(), mparams), llama_model_free);
            require(tiny_model != nullptr, "load tiny 4-layer GGUF");

            llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx = 128;
            cparams.n_batch = 32;
            cparams.n_ubatch = 32;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
                    llama_init_from_model(tiny_model.get(), cparams), llama_free);
            require(ctx != nullptr, "init tiny 4-layer context");

            std::vector<llama_token> trimmed_toks = { 1, 10, 11, 12 };
            std::vector<llama_token> full_toks    = { 1, 10, 11, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };

            // Baseline trimmed logits.
            require(llama_decode(ctx.get(), llama_batch_get_one(trimmed_toks.data(), int32_t(trimmed_toks.size()))) == 0,
                    "baseline trimmed decode");
            const float * base_ptr = llama_get_logits_ith(ctx.get(), -1);
            require(base_ptr != nullptr, "baseline logits available");
            const std::vector<float> base_logits(base_ptr, base_ptr + vocab_size);

            // Chained prev_cb injects a 15 ms delay on l_out-1 and records every observed layer output.
            struct layer_observer {
                std::vector<int> seen;
                int              delay_layer = -1;
                static bool cb(ggml_tensor * t, bool ask, void * data) {
                    auto * obs = static_cast<layer_observer *>(data);
                    const int il = server_prefill_layer_index(ggml_get_name(t), n_layer);
                    if (ask) {
                        return il >= 0;
                    }
                    obs->seen.push_back(il);
                    if (il == obs->delay_layer) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    }
                    return true;
                }
            };

            // Slow cap (25 ms) must abort at warm-up (l_out-0) on slow runners or after l_out-1,
            // skipping l_out-2 and l_out-3 in either case. Also verify live active ubatch reporting.
            require(llama_ssd_active_ubatch_tokens(ctx.get()) == 0, "active ubatch is 0 when idle");
            llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
            layer_observer slow_obs;
            slow_obs.delay_layer = 1;
            struct ubatch_probe {
                llama_context * ctx;
                int observed = 0;
            } probe{ ctx.get(), 0 };
            server_prefill_monitor slow_mon;
            slow_mon.ubatch_fn = [](void * data) -> int {
                auto * p = static_cast<ubatch_probe *>(data);
                const int n = int(llama_ssd_active_ubatch_tokens(p->ctx));
                if (n > 0) {
                    p->observed = n;
                }
                return n;
            };
            slow_mon.ubatch_user_data = &probe;
            slow_mon.prev_cb          = layer_observer::cb;
            slow_mon.prev_user_data   = &slow_obs;
            slow_mon.begin(n_layer, 32, int(full_toks.size()), 0, int(full_toks.size()),
                           int(trimmed_toks.size()), 0.0, ggml_time_us(), 0.025, 0.005);
            llama_set_eval_callback(ctx.get(), server_prefill_monitor::eval_callback, &slow_mon);
            const int abort_ret = llama_decode(ctx.get(), llama_batch_get_one(full_toks.data(), int32_t(full_toks.size())));
            llama_set_eval_callback(ctx.get(), nullptr, nullptr);
            require(llama_ssd_active_ubatch_tokens(ctx.get()) == 0, "active ubatch resets to 0 after abort");
            require(probe.observed == int(full_toks.size()), "active ubatch matches executing physical ubatch size");
            require(abort_ret == 2 && slow_mon.triggered, "llama_decode returns 2 when monitor triggers mid-graph");
            require(slow_obs.seen == std::vector<int>({ 0 }) || slow_obs.seen == std::vector<int>({ 0, 1 }),
                    "later layers 2 and 3 never ran after mid-graph abort (seen=" +
                            std::to_string(slow_obs.seen.size()) + ")");

            // Post-abort recovery: clear memory and decode trimmed prompt, matching baseline logits exactly.
            llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
            require(llama_decode(ctx.get(), llama_batch_get_one(trimmed_toks.data(), int32_t(trimmed_toks.size()))) == 0,
                    "trimmed decode succeeds cleanly after abort");
            const float * recovered = llama_get_logits_ith(ctx.get(), -1);
            require(recovered != nullptr, "recovered logits available");
            for (int i = 0; i < vocab_size; ++i) {
                require(std::fabs(recovered[i] - base_logits[i]) < 1e-4f, "post-abort logits match baseline");
            }

            // Fast cap (60 s): runs all 4 layers with zero abort and no re-prefill.
            llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1);
            layer_observer fast_obs;
            server_prefill_monitor fast_mon;
            fast_mon.prev_cb        = layer_observer::cb;
            fast_mon.prev_user_data = &fast_obs;
            fast_mon.begin(n_layer, 32, int(full_toks.size()), 0, int(full_toks.size()),
                           int(trimmed_toks.size()), 0.0, ggml_time_us(), 60.0, 0.5);
            llama_set_eval_callback(ctx.get(), server_prefill_monitor::eval_callback, &fast_mon);
            const int ok_ret = llama_decode(ctx.get(), llama_batch_get_one(full_toks.data(), int32_t(full_toks.size())));
            llama_set_eval_callback(ctx.get(), nullptr, nullptr);
            require(ok_ret == 0 && !fast_mon.triggered && fast_obs.seen == std::vector<int>({ 0, 1, 2, 3 }),
                    "fast decode completes all layers without abort");

            // 8. Wrapped (non-contiguous) KV cache state restore matches contiguous baseline for both
            //    non-transposed (flash-attn enabled) and transposed (flash-attn disabled) V layouts.
            for (llama_flash_attn_type fa : { LLAMA_FLASH_ATTN_TYPE_ENABLED, LLAMA_FLASH_ATTN_TYPE_DISABLED }) {
                llama_context_params wparams = llama_context_default_params();
                wparams.n_ctx           = 256;
                wparams.n_batch         = 256;
                wparams.n_ubatch        = 256;
                wparams.flash_attn_type = fa;
                std::unique_ptr<llama_context, decltype(&llama_free)> wctx(
                        llama_init_from_model(tiny_model.get(), wparams), llama_free);
                require(wctx != nullptr, "init wraparound KV test context");

                const size_t n_ctx_w = llama_n_ctx(wctx.get());
                const size_t len_a   = (n_ctx_w * 3) / 4; // 192 of 256
                const size_t len_b   = n_ctx_w / 2;       // 128 of 256 (128 + 192 > 256 -> wrapped)
                require(len_a + len_b > n_ctx_w, "test sizes force KV ring-buffer wraparound");

                std::vector<llama_token> prompt_a(len_a);
                for (size_t i = 0; i < prompt_a.size(); ++i) {
                    prompt_a[i] = llama_token(3 + ((i * 7 + 5) % 50));
                }
                std::vector<llama_token> prompt_b(len_b, llama_token(17));
                llama_token probe_tok = 55;

                require(llama_decode(wctx.get(), llama_batch_get_one(prompt_a.data(), int32_t(prompt_a.size()))) == 0,
                        "decode prompt_a for state snapshot");
                const size_t state_sz = llama_state_seq_get_size_ext(wctx.get(), 0, 0);
                require(state_sz > 0, "non-empty state snapshot size");
                std::vector<uint8_t> state(state_sz);
                require(llama_state_seq_get_data_ext(wctx.get(), state.data(), state.size(), 0, 0) == state_sz,
                        "capture prompt_a KV state");
                require(llama_decode(wctx.get(), llama_batch_get_one(&probe_tok, 1)) == 0,
                        "decode probe token after contiguous prompt_a");
                const float * ref_ptr = llama_get_logits_ith(wctx.get(), -1);
                require(ref_ptr != nullptr, "contiguous probe logits available");
                const std::vector<float> ref_logits(ref_ptr, ref_ptr + vocab_size);

                // Advance KV ring head to len_b, then replace seq 0 in place with len_a cells (wrapped).
                llama_memory_seq_rm(llama_get_memory(wctx.get()), 0, -1, -1);
                require(llama_decode(wctx.get(), llama_batch_get_one(prompt_b.data(), int32_t(prompt_b.size()))) == 0,
                        "decode prompt_b to advance KV head");
                require(llama_state_seq_set_data_ext(wctx.get(), state.data(), state.size(), 0, 0) == state_sz,
                        "restore prompt_a across wrapped KV ring boundary");
                require(llama_memory_seq_pos_min(llama_get_memory(wctx.get()), 0) == 0 &&
                        llama_memory_seq_pos_max(llama_get_memory(wctx.get()), 0) == llama_pos(len_a - 1),
                        "wrapped KV restore preserves token positions");
                llama_batch probe_batch = llama_batch_init(1, 0, 1);
                probe_batch.n_tokens     = 1;
                probe_batch.token[0]     = probe_tok;
                probe_batch.pos[0]       = llama_pos(prompt_a.size());
                probe_batch.n_seq_id[0]  = 1;
                probe_batch.seq_id[0][0] = 0;
                probe_batch.logits[0]    = true;
                const int probe_ret = llama_decode(wctx.get(), probe_batch);
                llama_batch_free(probe_batch);
                require(probe_ret == 0, "decode probe token after wrapped restore");
                const float * wrap_ptr = llama_get_logits_ith(wctx.get(), -1);
                require(wrap_ptr != nullptr, "wrapped probe logits available");
                for (int i = 0; i < vocab_size; ++i) {
                    require(std::fabs(wrap_ptr[i] - ref_logits[i]) < 2e-3f,
                            "wrapped KV restore logits match contiguous baseline");
                }
            }
        }
    }

    // 9. server_queue reports pending foreground inference tasks while ignoring prewarm and cancelled tasks.
    {
        server_queue q;
        require(!q.has_pending_foreground_task(), "empty queue has no foreground task");

        server_task prewarm(SERVER_TASK_TYPE_COMPLETION);
        prewarm.id      = q.get_new_id();
        prewarm.prewarm = true;
        q.post(std::move(prewarm));
        require(!q.has_pending_foreground_task(), "prewarm alone is not a foreground task");

        server_task metrics(SERVER_TASK_TYPE_METRICS);
        metrics.id = q.get_new_id();
        q.post(std::move(metrics));
        require(!q.has_pending_foreground_task(), "metrics task is not a foreground inference task");

        server_task fg(SERVER_TASK_TYPE_COMPLETION);
        fg.id = q.get_new_id();
        const int fg_id = fg.id;
        q.post(std::move(fg));
        require(q.has_pending_foreground_task(), "queued completion counts as foreground task");

        server_task cancel(SERVER_TASK_TYPE_CANCEL);
        cancel.id        = q.get_new_id();
        cancel.id_target = fg_id;
        q.post(std::move(cancel));
        require(!q.has_pending_foreground_task(), "cancelled completion no longer counts as foreground task");

        server_task deferred(SERVER_TASK_TYPE_COMPLETION);
        deferred.id = q.get_new_id();
        q.defer(std::move(deferred));
        require(q.has_pending_foreground_task(), "deferred completion counts as foreground task");
    }

    // A runnable foreground task passes a staggered side job. When no other
    // work remains the queue wakes at the deadline without another post.
    {
        server_queue q;
        server_task bg(SERVER_TASK_TYPE_COMPLETION);
        bg.id = q.get_new_id();
        bg.side_job_ready_ms = ggml_time_ms() + 150;
        q.post(std::move(bg));
        require(!q.has_pending_foreground_task(), "side job does not interrupt prewarm");

        server_task fg(SERVER_TASK_TYPE_COMPLETION);
        fg.id = q.get_new_id();
        q.post(std::move(fg));
        std::vector<int> order;
        q.on_new_task([&](server_task && task) {
            order.push_back(task.id);
            if (task.side_job_ready_ms) {
                require(ggml_time_ms() >= task.side_job_ready_ms, "side job admitted before its deadline");
                q.terminate();
            }
        });
        q.on_update_slots([] {});
        q.start_loop();
        require(order == std::vector<int>({1, 0}), "foreground admitted ahead of side job");
    }

    // 10. Responses request declaring tools solely via input `additional_tools` (Codex Desktop style)
    //     produces a valid pinned prefix splice against a published cache with a closed-system checkpoint.
    {
        const std::string pub_sys =
            "<|im_start|>system\npinned desktop base prompt<|im_end|>\n";
        const std::string pub_extra =
            "<|im_start|>system\nshort marker<|im_end|>\n"
            "<|im_start|>user\n<environment_context>\n  <cwd>/tmp/base</cwd>\n</environment_context>\n";
        const auto pub_cp_toks   = common_tokenize(vocab, pub_sys, false, true);
        const auto pub_full_toks = common_tokenize(vocab, pub_sys + pub_extra, false, true);
        server_prompt_cache::published_entry pub;
        pub.tokens      = server_tokens(pub_full_toks, false);
        pub.checkpoints = { int64_t(pub_cp_toks.size()) };

        const json responses_req = {
            {"model", "test"},
            {"instructions", "newer desktop v0.174 instructions"},
            {"input", json::array({
                {{"type", "additional_tools"}, {"role", "developer"}, {"tools", json::array({
                    {{"type", "function"}, {"name", "shell"}, {"description", "run shell"},
                     {"parameters", {{"type", "object"}, {"properties", json::object()}}}},
                })}},
                {{"type", "message"}, {"role", "developer"}, {"content", json::array({
                    {{"type", "input_text"}, {"text", "<permissions instructions>\nDefault.\n</permissions instructions>"}},
                })}},
                {{"type", "message"}, {"role", "developer"}, {"content", json::array({
                    {{"type", "input_text"}, {"text", "<skills_instructions>\n- extra: heavy user plugin\n</skills_instructions>"}},
                })}},
                {{"type", "message"}, {"role", "user"}, {"content", json::array({
                    {{"type", "input_text"}, {"text", "<environment_context>\n  <cwd>/tmp/work</cwd>\n</environment_context>"}},
                })}},
                {{"type", "message"}, {"role", "user"}, {"content", json::array({
                    {{"type", "input_text"}, {"text", "hello desktop"}},
                })}},
            })},
        };
        const json converted = server_chat_convert_responses_to_chatcmpl(
                responses_req, "Codex Desktop/0.174.0-alpha.17 (Windows 10.0.26300; x86_64)");
        const json data = parse_pinned(converted, chat, true);
        require(data.contains("prefix_splice"), "additional_tools Responses request emits prefix_splice");

        req.headers["X-WiCi-Prefill-Prefix"] = digest_a;
        const auto plan = server_client_prefix(req, data, vocab, sessions);
        require(plan.active(), "additional_tools Responses request yields active adaptive plan");

        server_tokens out;
        server_prompt_points pts;
        int64_t conv_prefix = 0;
        bool used_trimmed = false;
        require(plan.build_prompt(pub, false, 8192, out, pts, conv_prefix, &used_trimmed),
                "additional_tools request builds pinned prompt against closed-system checkpoint");
        require(pts.n_shared == int64_t(pub_cp_toks.size()),
                "closed-system checkpoint reused cleanly");
        const std::string text = common_detokenize(vocab, out.get_tokens(), true);
        require(text.find("pinned desktop base prompt") != std::string::npos &&
                text.find("newer desktop v0.174 instructions") == std::string::npos &&
                text.find("hello desktop") != std::string::npos,
                "pinned base replaces drifted desktop prompt while keeping user turn: " + text);
    }

    // 11. Vision projector (mmproj) loaded: pure-text requests must not be misclassified as multimodal input,
    //     so process_mtmd_prompt() clears has_mtmd when no media chunks exist, build_prompt() accepts text-only
    //     published tokens even with has_mtmd=true (while rejecting media placeholders), and /v1/messages with
    //     X-WiCi-Prefill-Prefix reuses the published prefix cache on a live vision-capable slot.
    {
        namespace fs = std::filesystem;
        const auto pid_tag = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const fs::path work = fs::temp_directory_path() / ("chelaserver-mmproj-text-prefix-" + pid_tag);
        const fs::path pfx_dir = work / "prefix-cache";
        fs::create_directories(pfx_dir);
        struct cleanup_guard {
            fs::path dir;
            ~cleanup_guard() {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
        } cleanup{work};

        const fs::path text_path   = work / "tiny-text.gguf";
        const fs::path mmproj_path = work / "tiny-mmproj.gguf";

        // Tiny llama GGUF with n_embd=32 and byte vocab + chatml special tokens.
        {
            constexpr int n_embd = 32;
            std::vector<std::string> words = { "<unk>", "<s>", "</s>" };
            for (unsigned i = 0; i < 256; ++i) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", i);
                words.emplace_back(buf);
            }
            words.emplace_back("<|im_start|>");
            words.emplace_back("<|im_end|>");
            const int n_vocab = (int) words.size();

            std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({4u << 20, nullptr, false}), ggml_free);
            std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
            require(weights && g, "vision prefix test: alloc text gguf");
            gguf_set_val_str(g.get(), "general.architecture", "llama");
            gguf_set_val_str(g.get(), "tokenizer.ggml.model", "llama");
            gguf_set_val_u32(g.get(), "llama.context_length", 1024);
            gguf_set_val_u32(g.get(), "llama.embedding_length", n_embd);
            gguf_set_val_u32(g.get(), "llama.block_count", 1);
            gguf_set_val_u32(g.get(), "llama.feed_forward_length", n_embd);
            gguf_set_val_u32(g.get(), "llama.attention.head_count", 1);
            gguf_set_val_f32(g.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
            gguf_set_val_u32(g.get(), "tokenizer.ggml.unknown_token_id", 0);
            gguf_set_val_u32(g.get(), "tokenizer.ggml.bos_token_id", 1);
            gguf_set_val_u32(g.get(), "tokenizer.ggml.eos_token_id", 2);
            gguf_set_val_bool(g.get(), "tokenizer.ggml.add_bos_token", false);
            std::vector<const char *> ptrs;
            ptrs.reserve(n_vocab);
            for (const auto & w : words) { ptrs.push_back(w.c_str()); }
            std::vector<int32_t> types(n_vocab, 6);
            types[0] = 2;
            types[1] = types[2] = 3;
            types[n_vocab - 2] = types[n_vocab - 1] = 3;
            std::vector<float> scores(n_vocab, 0.0f);
            gguf_set_arr_str(g.get(), "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
            gguf_set_arr_data(g.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
            gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
            const auto add = [&](const char * name, int rows) {
                auto * t = rows ? ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, rows)
                                : ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, n_embd);
                ggml_set_name(t, name);
                auto * p = static_cast<float *>(t->data);
                std::fill(p, p + ggml_nelements(t), rows ? 0.01f : 1.0f);
                gguf_add_tensor(g.get(), t);
            };
            add("token_embd.weight", n_vocab);
            add("output_norm.weight", 0);
            add("output.weight", n_vocab);
            add("blk.0.attn_norm.weight", 0);
            add("blk.0.attn_q.weight", n_embd);
            add("blk.0.attn_k.weight", n_embd);
            add("blk.0.attn_v.weight", n_embd);
            add("blk.0.attn_output.weight", n_embd);
            add("blk.0.ffn_norm.weight", 0);
            add("blk.0.ffn_gate.weight", n_embd);
            add("blk.0.ffn_down.weight", n_embd);
            add("blk.0.ffn_up.weight", n_embd);
            require(gguf_write_to_file(g.get(), text_path.string().c_str(), false), "vision prefix test: write text gguf");
        }

        // Tiny CLIP MLP vision projector matching n_embd=32.
        {
            constexpr int n_embd = 8, proj_dim = 32, image_size = 4, patch_size = 2;
            constexpr int n_patches = (image_size / patch_size) * (image_size / patch_size);
            std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(ggml_init({1u << 20, nullptr, false}), ggml_free);
            std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
            require(weights && g, "vision prefix test: alloc mmproj gguf");
            gguf_set_val_str(g.get(), "general.architecture", "clip");
            gguf_set_val_str(g.get(), "general.name", "tiny-mmproj");
            gguf_set_val_bool(g.get(), "clip.has_vision_encoder", true);
            gguf_set_val_str(g.get(), "clip.projector_type", "mlp");
            gguf_set_val_u32(g.get(), "clip.vision.embedding_length", n_embd);
            gguf_set_val_u32(g.get(), "clip.vision.feed_forward_length", n_embd);
            gguf_set_val_u32(g.get(), "clip.vision.block_count", 0);
            gguf_set_val_u32(g.get(), "clip.vision.projection_dim", proj_dim);
            gguf_set_val_u32(g.get(), "clip.vision.attention.head_count", 1);
            gguf_set_val_f32(g.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
            gguf_set_val_u32(g.get(), "clip.vision.image_size", image_size);
            gguf_set_val_u32(g.get(), "clip.vision.patch_size", patch_size);
            const float mean[3] = { 0.0f, 0.0f, 0.0f };
            const float stdv[3] = { 1.0f, 1.0f, 1.0f };
            gguf_set_arr_data(g.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
            gguf_set_arr_data(g.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, stdv, 3);
            const auto zero_fill = [](ggml_tensor * t, const char * name) {
                ggml_set_name(t, name);
                std::memset(t->data, 0, ggml_nbytes(t));
                return t;
            };
            gguf_add_tensor(g.get(), zero_fill(ggml_new_tensor_4d(weights.get(), GGML_TYPE_F32, patch_size, patch_size, 3, n_embd), "v.patch_embd.weight"));
            gguf_add_tensor(g.get(), zero_fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, n_patches), "v.position_embd.weight"));
            gguf_add_tensor(g.get(), zero_fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, n_embd, proj_dim), "mm.0.weight"));
            gguf_add_tensor(g.get(), zero_fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, proj_dim), "mm.0.bias"));
            gguf_add_tensor(g.get(), zero_fill(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, proj_dim, proj_dim), "mm.2.weight"));
            gguf_add_tensor(g.get(), zero_fill(ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, proj_dim), "mm.2.bias"));
            require(gguf_write_to_file(g.get(), mmproj_path.string().c_str(), false), "vision prefix test: write mmproj gguf");
        }

        const std::string pub_sys =
            "<|im_start|>system\npinned published claude base prompt with enough bytes to exceed sixty four tokens easily 0123456789abcdef<|im_end|>\n";
        const std::string pub_digest = "f375a5e20f79fcec26713cd96c85c721fee128f7ed7daff97e4e81b3b305627e";
        size_t expected_cached = 0;

        // 11a. Direct process_mtmd_prompt() with empty files clears has_mtmd on pure-text output.
        {
            llama_model_params mp = llama_model_default_params();
            mp.n_gpu_layers = 0;
            std::unique_ptr<llama_model, decltype(&llama_model_free)> m(
                llama_model_load_from_file(text_path.string().c_str(), mp), llama_model_free);
            require(m != nullptr, "vision prefix test: load tiny model");
            mtmd_context_params mtp = mtmd_context_params_default();
            mtp.use_gpu = false;
            mtp.warmup  = false;
            std::unique_ptr<mtmd_context, decltype(&mtmd_free)> mc(
                mtmd_init_from_file(mmproj_path.string().c_str(), m.get(), mtp), mtmd_free);
            require(mc != nullptr, "vision prefix test: load tiny mmproj");
            server_tokens pure = process_mtmd_prompt(mc.get(), "hello pure text", {});
            require(!pure.has_mtmd && pure.get_tokens_if_text_only() != nullptr && !pure.empty(),
                    "process_mtmd_prompt with no media must return text-only server_tokens (has_mtmd=false)");
        }

        // 11b. build_prompt() accepts a text-only published entry even when has_mtmd=true, and rejects real media.
        {
            const auto pub_toks = common_tokenize(vocab, "<|im_start|>system\npinned vision base<|im_end|>\n", false, true);
            server_prompt_cache::published_entry pub_text;
            pub_text.tokens = server_tokens(pub_toks, /*has_mtmd=*/true);
            pub_text.checkpoints = { int64_t(pub_toks.size()) };

            const json body = {
                {"model", "test"},
                {"messages", json::array({
                    {{"role", "system"}, {"content", "drifted vision system prompt"}},
                    {{"role", "user"}, {"content", "ping"}},
                })},
            };
            const json data = parse_pinned(body, chat, true);
            req.headers["X-WiCi-Prefill-Prefix"] = pub_digest;
            const auto plan = server_client_prefix(req, data, vocab, sessions);
            require(plan.active(), "vision build_prompt test: active plan");
            server_tokens out;
            server_prompt_points pts;
            int64_t conv = 0;
            require(plan.build_prompt(pub_text, false, 4096, out, pts, conv),
                    "build_prompt must accept text-only published_entry even when has_mtmd=true");

            llama_tokens media_toks = pub_toks;
            media_toks.push_back(LLAMA_TOKEN_NULL);
            server_prompt_cache::published_entry pub_media;
            pub_media.tokens = server_tokens(media_toks, /*has_mtmd=*/true);
            require(!plan.build_prompt(pub_media, false, 4096, out, pts, conv),
                    "build_prompt must reject published_entry containing LLAMA_TOKEN_NULL media token");
        }

        // 11c. Full server_context + server_routes with mmproj loaded: /v1/messages reuses published .prompt prefix!
        {
            common_params sp;
            sp.model.path        = text_path.string();
            sp.mmproj.path       = mmproj_path.string();
            sp.mmproj_use_gpu    = false;
            sp.n_gpu_layers      = 0;
            sp.devices           = { nullptr };
            sp.cpuparams.n_threads       = 1;
            sp.cpuparams_batch.n_threads = 1;
            sp.n_ctx             = 512;
            sp.n_batch           = 512;
            sp.n_ubatch          = 512;
            sp.n_parallel        = 1;
            sp.warmup            = false;
            sp.fit_params        = false;
            sp.use_jinja         = true;
            sp.chat_template     = "chatml";
            sp.cache_ram_mib     = 16;
            sp.n_ctx_checkpoints = 4;

            // Populate <pub_digest>.prompt via a real server_context prewarm with mmproj loaded so the file
            // carries the genuine server model/format fingerprint and also covers vision-slot disk persistence.
            {
                common_params bp = sp;
                bp.cache_disk     = pfx_dir.string();
                bp.cache_disk_mib = 16;
                server_context builder;
                require(builder.load_model(bp), "vision prefix test: load builder server");
                auto * bctx   = builder.get_llama_context();
                auto * bvocab = llama_model_get_vocab(llama_get_model(bctx));
                const llama_tokens ptoks = common_tokenize(bvocab, pub_sys, false, true);
                expected_cached = ptoks.size();
                require(expected_cached >= 64, "vision prefix test: published prefix >= 64 tokens");

                std::thread bloop([&]() { builder.start_loop(); });
                struct bloop_guard {
                    server_context & s;
                    std::thread & t;
                    ~bloop_guard() { s.terminate(); if (t.joinable()) { t.join(); } }
                } blg{builder, bloop};

                const auto run_prewarm = [&]() {
                    auto reader = builder.get_response_reader();
                    server_task task(SERVER_TASK_TYPE_COMPLETION);
                    task.id      = reader.get_new_id();
                    task.prewarm = true;
                    task.tokens  = server_tokens(ptoks, false);
                    reader.post_task(std::move(task));
                    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
                    auto res = reader.next([&]() { return std::chrono::steady_clock::now() >= deadline; });
                    require(res && !res->is_error(), "vision prefix test: prewarm task succeeded");
                };
                run_prewarm();
            }
            {
                fs::path saved_file;
                for (const auto & item : fs::directory_iterator(pfx_dir)) {
                    if (item.path().extension() == ".prompt") {
                        saved_file = item.path();
                        break;
                    }
                }
                require(!saved_file.empty(), "vision prefix test: prompt file written");
                fs::rename(saved_file, pfx_dir / (pub_digest + ".prompt"));
            }

            sp.prefix_cache = pfx_dir.string();
            server_context srv;
            require(srv.load_model(sp), "vision prefix test: load serving server with mmproj");
            require(srv.get_meta().has_mtmd, "vision prefix test: mmproj must actually be loaded");
            server_routes routes(sp, srv);
            routes.update_meta(srv);
            std::thread loop([&]() { srv.start_loop(); });
            struct loop_guard {
                server_context & s;
                std::thread & t;
                ~loop_guard() { s.terminate(); if (t.joinable()) { t.join(); } }
            } lg{srv, loop};

            const std::function<bool()> never_stop = []() { return false; };
            const auto send_msg = [&](const std::string & user_text) {
                const std::string req_body = json({
                    {"model", "test"},
                    {"max_tokens", 2},
                    {"temperature", 0},
                    {"stream", false},
                    {"system", "completely drifted claude system prompt that would miss exact match"},
                    {"messages", json::array({
                        {{"role", "user"}, {"content", user_text}},
                    })},
                }).dump();
                server_http_req hreq{
                    {},
                    {{"X-WiCi-Prefill-Prefix", pub_digest}},
                    "/v1/messages",
                    "",
                    req_body,
                    {},
                    never_stop,
                };
                auto resp = routes.post_anthropic_messages(hreq);
                require(resp != nullptr && resp->status == 200,
                        "vision /v1/messages expected HTTP 200, got " + std::to_string(resp ? resp->status : -1));
                std::string body = resp->data;
                if (resp->is_stream()) {
                    std::string chunk;
                    while (resp->next(chunk)) { body += chunk; }
                }
                return json::parse(body);
            };

            const json r1 = send_msg("hello with mmproj loaded");
            const int cached1 = r1.at("usage").value("cache_read_input_tokens", 0);
            require(cached1 == (int) expected_cached,
                    "pure-text /v1/messages with mmproj loaded must reuse published prefix (got " +
                    std::to_string(cached1) + ", expected " + std::to_string(expected_cached) + ")");

            // Follow-up pure-text turn on the same vision-capable slot must stay clean and keep reusing cache.
            const json r2 = send_msg("hello with mmproj loaded");
            const int cached2 = r2.at("usage").value("cache_read_input_tokens", 0);
            require(cached2 >= (int) expected_cached,
                    "second pure-text turn on vision slot must keep reusing cache (got " + std::to_string(cached2) + ")");
        }
    }

    return 0;
}
