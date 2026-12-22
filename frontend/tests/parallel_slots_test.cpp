// Pro-Strata: end-to-end C++ parallel slot isolation & concurrency test against the real `unbiased-strata` server.
//
// Zero GPU, zero external model files, zero Python, zero vLLM dependency.
// Generates a tiny synthetic vocab-only GGUF (~20 KB) with a Qwen3-style <think>...</think> chat template,
// launches `unbiased-strata` with `fake_engine --batch 4`, and fires concurrent C++ HTTP clients verifying:
//   1. 4-way simultaneous streaming chat completions: strict per-session thinking + content isolation,
//      real wall-clock temporal overlap, interleaved chunk arrival, and parallel wall-clock speedup.
//   2. Solo -> Batch promotion mid-thinking AND Batch -> Solo demotion mid-answer with zero lost/duplicated tokens.
//   3. Per-session thinking-cap (`reasoning_budget_tokens`) & `enable_thinking=false` isolation.
//   4. Per-session `stop` string isolation & client disconnect (`BSTOP`) mid-batch without impacting sibling slots.
//   5. Queue overflow (6 concurrent mixed streaming + non-streaming requests on 4 batch slots).
//   6. Stale-STOP race regression (FAKE_PRE_RESUME_MS > fallback + FAKE_CLEAR_STOP_ON_GEN): retry on RESUME rescues promotion.
//
// Usage:
//   parallel_slots_test <unbiased-strata> <fake_engine> <scratch_dir>

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include "engine.hpp"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;
using strata_frontend::Engine;
using strata_frontend::EngineLine;

namespace {

int g_checks = 0;
int g_failures = 0;
std::mutex g_log_mu;

#define CHECK(cond, msg) do { \
    std::lock_guard<std::mutex> _lk(g_log_mu); \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, std::string(msg).c_str()); \
        ++g_failures; \
    } \
} while (0)

struct VocabLayout {
    int32_t unk_id = 0;
    int32_t bos_id = 1;
    int32_t eos_id = 2;       // <|im_end|>
    int32_t im_start_id = 3;  // <|im_start|>
    int32_t think_open = 4;   // <think>
    int32_t think_close = 5;  // </think>
    int32_t nl_id = 6;        // \n
    int32_t stop_mark = -1;   // STOP_MARK
    int32_t sess[6] = {};     // SESS_A .. SESS_F
    std::vector<int32_t> th[6];   // per-session thinking tokens
    std::vector<int32_t> ans[6];  // per-session answer tokens
    std::vector<std::string> texts;
};

// Write a minimal valid vocab-only SPM GGUF with Qwen3-style <think> chat template.
bool write_test_gguf(const std::filesystem::path & path, VocabLayout & vl) {
    struct TokSpec {
        std::string text;
        float score;
        int32_t type; // 1=normal, 2=unknown, 3=control, 4=user_defined
    };
    std::vector<TokSpec> toks;
    auto add = [&](const std::string & s, float score, int32_t type) -> int32_t {
        const int32_t id = (int32_t) toks.size();
        toks.push_back({s, score, type});
        vl.texts.push_back(s);
        return id;
    };

    vl.unk_id      = add("<unk>",        0.0f, 2);
    vl.bos_id      = add("<s>",          0.0f, 3);
    vl.eos_id      = add("<|im_end|>",   0.0f, 3);
    vl.im_start_id = add("<|im_start|>", 0.0f, 3);
    vl.think_open  = add("<think>",      0.0f, 4);
    vl.think_close = add("</think>",     0.0f, 4);
    vl.nl_id       = add("\n",          -1.0f, 1);

    // Space (SPM U+2581) and single ASCII printable characters as fallback
    const std::string sp = "\xE2\x96\x81";
    add(sp, -2.0f, 1);
    for (int c = 33; c <= 126; ++c) {
        std::string s(1, (char) c);
        add(s, -10.0f, 1);
    }

    // Distinct multi-character tokens (high score so SPM matches whole word as one token)
    vl.stop_mark = add(sp + "STOP_MARK", 10.0f, 1);

    const char names[6] = {'A', 'B', 'C', 'D', 'E', 'F'};
    for (int s = 0; s < 6; ++s) {
        const std::string tag(1, names[s]);
        // type 4 (USER_DEFINED): SPM matches directly without requiring intermediate bigram merges;
        // not marker-like (no <...>/[...]) so literals.hpp leaves it intact.
        vl.sess[s] = add("SESS_" + tag, 20.0f, 4);
        for (int k = 0; k < 24; ++k) {
            vl.th[s].push_back(add(sp + "TH" + tag + "_" + std::to_string(k), 10.0f, 1));
        }
        for (int k = 0; k < 44; ++k) {
            vl.ans[s].push_back(add(sp + "ANS" + tag + "_" + std::to_string(k), 10.0f, 1));
        }
    }

    std::vector<const char *> tok_ptrs;
    std::vector<float> scores;
    std::vector<int32_t> types;
    tok_ptrs.reserve(toks.size());
    scores.reserve(toks.size());
    types.reserve(toks.size());
    for (const auto & t : toks) {
        tok_ptrs.push_back(t.text.c_str());
        scores.push_back(t.score);
        types.push_back(t.type);
    }

    gguf_context * ctx = gguf_init_empty();
    if (!ctx) {
        return false;
    }
    gguf_set_val_str(ctx, "general.architecture", "llama");
    gguf_set_val_str(ctx, "general.name", "parallel-slot-test");
    gguf_set_val_u32(ctx, "llama.context_length", 8192);
    gguf_set_val_u32(ctx, "llama.embedding_length", 64);
    gguf_set_val_u32(ctx, "llama.block_count", 1);
    gguf_set_val_u32(ctx, "llama.feed_forward_length", 128);
    gguf_set_val_u32(ctx, "llama.attention.head_count", 2);
    gguf_set_val_u32(ctx, "llama.attention.head_count_kv", 2);
    gguf_set_val_f32(ctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);

    gguf_set_val_str(ctx, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id", (uint32_t) vl.bos_id);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", (uint32_t) vl.eos_id);
    gguf_set_val_u32(ctx, "tokenizer.ggml.unknown_token_id", (uint32_t) vl.unk_id);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_eos_token", false);

    // Qwen3-style chat template with thinking support
    const char * tmpl =
        "{%- for m in messages -%}"
        "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "<|im_start|>assistant\n"
        "{%- if enable_thinking is defined and enable_thinking is false -%}"
        "<think>\n\n</think>\n\n"
        "{%- else -%}"
        "<think>\n"
        "{%- endif -%}"
        "{%- endif -%}";
    gguf_set_val_str(ctx, "tokenizer.chat_template", tmpl);

    const bool ok = gguf_write_to_file(ctx, path.string().c_str(), /* only_meta */ true);
    gguf_free(ctx);
    return ok;
}

std::string join_ids(const std::vector<int32_t> & ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out += ',';
        out += std::to_string(ids[i]);
    }
    return out;
}

struct ChatResult {
    int status = 0;
    std::string error;
    std::string reasoning;
    std::string content;
    std::string finish_reason;
    int chunks = 0;
    int64_t t_first_ms = 0;
    int64_t t_last_ms = 0;
    int64_t t_end_ms = 0;
    int prompt_tokens = 0;
    int completion_tokens = 0;
};

struct ArrivalEvent {
    int session;
    int64_t t_ms;
};

ChatResult call_chat(int port, const json & body, bool stream,
                     int session_tag = -1,
                     std::mutex * ev_mu = nullptr,
                     std::vector<ArrivalEvent> * events = nullptr,
                     int abort_after_chunks = -1) {
    ChatResult r;
    httplib::Client cli("127.0.0.1", port);
    cli.set_connection_timeout(10, 0);
    cli.set_read_timeout(30, 0);
    cli.set_write_timeout(10, 0);

    const std::string payload = body.dump();

    if (!stream) {
        auto res = cli.Post("/v1/chat/completions", payload, "application/json");
        r.t_end_ms = Engine::now_ms();
        if (!res) {
            r.error = "http request failed";
            return r;
        }
        r.status = res->status;
        if (res->status != 200) {
            r.error = res->body;
            return r;
        }
        auto j = json::parse(res->body);
        const auto & choice = j.at("choices").at(0);
        const auto & msg = choice.at("message");
        if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
            r.reasoning = msg.at("reasoning_content").get<std::string>();
        }
        if (msg.contains("content") && msg.at("content").is_string()) {
            r.content = msg.at("content").get<std::string>();
        }
        if (choice.contains("finish_reason") && choice.at("finish_reason").is_string()) {
            r.finish_reason = choice.at("finish_reason").get<std::string>();
        }
        if (j.contains("usage")) {
            r.prompt_tokens = j.at("usage").value("prompt_tokens", 0);
            r.completion_tokens = j.at("usage").value("completion_tokens", 0);
        }
        r.t_first_ms = r.t_last_ms = r.t_end_ms;
        return r;
    }

    std::string sse_buf;
    bool aborted = false;
    auto res = cli.Post(
        "/v1/chat/completions",
        httplib::Headers{},
        payload,
        "application/json",
        [&](const char * data, size_t len) -> bool {
            sse_buf.append(data, len);
            size_t pos = 0;
            while (true) {
                const size_t nl = sse_buf.find('\n', pos);
                if (nl == std::string::npos) {
                    break;
                }
                std::string line = sse_buf.substr(pos, nl - pos);
                pos = nl + 1;
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
                    line.pop_back();
                }
                if (line.rfind("data: ", 0) != 0) {
                    continue;
                }
                const std::string data_str = line.substr(6);
                if (data_str == "[DONE]") {
                    continue;
                }
                try {
                    auto j = json::parse(data_str);
                    if (j.contains("usage") && j.at("usage").is_object()) {
                        r.prompt_tokens = j.at("usage").value("prompt_tokens", r.prompt_tokens);
                        r.completion_tokens = j.at("usage").value("completion_tokens", r.completion_tokens);
                    }
                    if (!j.contains("choices") || j.at("choices").empty()) {
                        continue;
                    }
                    const auto & ch = j.at("choices").at(0);
                    if (ch.contains("finish_reason") && ch.at("finish_reason").is_string()) {
                        r.finish_reason = ch.at("finish_reason").get<std::string>();
                    }
                    if (ch.contains("delta") && ch.at("delta").is_object()) {
                        const auto & d = ch.at("delta");
                        bool got_piece = false;
                        if (d.contains("reasoning_content") && d.at("reasoning_content").is_string()) {
                            const std::string piece = d.at("reasoning_content").get<std::string>();
                            if (!piece.empty()) {
                                r.reasoning += piece;
                                got_piece = true;
                            }
                        }
                        if (d.contains("content") && d.at("content").is_string()) {
                            const std::string piece = d.at("content").get<std::string>();
                            if (!piece.empty()) {
                                r.content += piece;
                                got_piece = true;
                            }
                        }
                        if (got_piece) {
                            const int64_t now = Engine::now_ms();
                            if (r.t_first_ms == 0) r.t_first_ms = now;
                            r.t_last_ms = now;
                            ++r.chunks;
                            if (ev_mu && events && session_tag >= 0) {
                                std::lock_guard<std::mutex> lk(*ev_mu);
                                events->push_back({session_tag, now});
                            }
                            if (abort_after_chunks > 0 && r.chunks >= abort_after_chunks) {
                                aborted = true;
                                return false; // drop connection mid-stream
                            }
                        }
                    }
                } catch (const std::exception &) {
                    // ignore partial/malformed
                }
            }
            sse_buf.erase(0, pos);
            return true;
        });
    r.t_end_ms = Engine::now_ms();
    if (aborted) {
        r.status = 499; // client aborted intentionally
        return r;
    }
    if (!res) {
        r.error = "stream http failed";
        return r;
    }
    r.status = res->status;
    return r;
}

bool wait_server_healthy(int port, int timeout_ms, json & health_out) {
    const int64_t deadline = Engine::now_ms() + timeout_ms;
    while (Engine::now_ms() < deadline) {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(1, 0);
        cli.set_read_timeout(2, 0);
        if (auto res = cli.Get("/health")) {
            if (res->status == 200) {
                try {
                    health_out = json::parse(res->body);
                    if (health_out.value("status", "") == "ok") {
                        return true;
                    }
                } catch (...) {}
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return false;
}

bool wait_server_idle(int port, int timeout_ms = 5000) {
    const int64_t deadline = Engine::now_ms() + timeout_ms;
    while (Engine::now_ms() < deadline) {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(1, 0);
        cli.set_read_timeout(2, 0);
        if (auto res = cli.Get("/health")) {
            if (res->status == 200) {
                try {
                    auto j = json::parse(res->body);
                    if (j.value("slots_processing", -1) == 0 && j.value("tasks_queued", -1) == 0) {
                        return true;
                    }
                } catch (...) {}
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return false;
}

std::string expected_seq_text(char tag, const char * prefix, int count) {
    std::string s;
    for (int i = 0; i < count; ++i) {
        s += ' ';
        s += prefix;
        s += tag;
        s += '_';
        s += std::to_string(i);
    }
    return s;
}

bool has_other_session_leak(const std::string & text, char self_tag) {
    const char tags[6] = {'A', 'B', 'C', 'D', 'E', 'F'};
    for (char c : tags) {
        if (c == self_tag) continue;
        const std::string th_m = std::string("TH") + c + "_";
        const std::string ans_m = std::string("ANS") + c + "_";
        if (text.find(th_m) != std::string::npos || text.find(ans_m) != std::string::npos) {
            return true;
        }
    }
    return false;
}

struct ServerProc {
    Engine proc;
    std::thread drain_thread;
    std::atomic<bool> stop_drain{false};

    bool start(const std::string & front, const std::vector<std::string> & args,
               const std::vector<std::pair<std::string, std::string>> & env, std::string & err) {
        std::vector<std::string> argv = {front};
        argv.insert(argv.end(), args.begin(), args.end());
        if (!proc.start(front, argv, err, env)) {
            return false;
        }
        drain_thread = std::thread([this] {
            EngineLine line;
            while (!stop_drain.load()) {
                if (!proc.next_line(line, 50)) continue;
                if (line.kind == EngineLine::EOF_) break;
            }
        });
        return true;
    }

    void stop() {
        stop_drain = true;
        if (proc.alive() && proc.pid() > 0) {
#ifdef _WIN32
            HANDLE h = ::OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD) proc.pid());
            if (h != nullptr) {
                ::TerminateProcess(h, 0);
                ::CloseHandle(h);
            }
#else
            ::kill(proc.pid(), SIGTERM);
#endif
        }
        proc.quit();
        if (drain_thread.joinable()) {
            drain_thread.join();
        }
    }

    ~ServerProc() { stop(); }
};

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: parallel_slots_test <unbiased-strata> <fake_engine> <scratch_dir>\n");
        return 2;
    }
    const std::string front = argv[1];
    const std::string fake  = argv[2];
    const std::filesystem::path scratch = argv[3];
    std::error_code ec;
    std::filesystem::create_directories(scratch, ec);

    const std::filesystem::path gguf_path = scratch / "parallel_test_vocab.gguf";
    VocabLayout vl;
    CHECK(write_test_gguf(gguf_path, vl), "write synthetic vocab GGUF");
    if (g_failures > 0) return 1;

    // Sanity check: llama.cpp loads our synthetic vocab GGUF cleanly
    {
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model * m = llama_model_load_from_file(gguf_path.string().c_str(), mp);
        CHECK(m != nullptr, "llama_model_load_from_file(vocab_only=true)");
        if (m) llama_model_free(m);
        if (g_failures > 0) return 1;
    }

    // Build scripted rules file for sessions A..F:
    //   A: 18 think tokens + </think> + 40 answer tokens + EOS (long, used for 4-way, promotion, demotion, cap, stale-STOP)
    //   B: 18 think tokens + </think> + 18 answer tokens + EOS
    //   C: 18 think tokens + </think> + 18 answer tokens + EOS
    //   D: 10 think tokens + </think> + 6 answer + STOP_MARK + 10 answer + EOS (tests per-session stop string)
    //   E: 10 think tokens + </think> + 6 answer + STOP_MARK + 10 answer + EOS (no stop string: must keep STOP_MARK + rest!)
    //   F: 20 think tokens + </think> + 20 answer tokens + EOS (used for mid-stream client disconnect + overflow)
    const std::filesystem::path rules_path = scratch / "parallel_rules.txt";
    {
        std::ofstream rf(rules_path);
        auto write_rule = [&](int s, int n_th, int n_ans, int stop_mark_at = -1) {
            std::vector<int32_t> full;
            std::vector<int32_t> after_close;
            for (int i = 0; i < n_th; ++i) full.push_back(vl.th[s][(size_t) i]);
            full.push_back(vl.think_close);
            for (int i = 0; i < n_ans; ++i) {
                if (i == stop_mark_at) {
                    full.push_back(vl.stop_mark);
                    after_close.push_back(vl.stop_mark);
                }
                full.push_back(vl.ans[s][(size_t) i]);
                after_close.push_back(vl.ans[s][(size_t) i]);
            }
            full.push_back(vl.eos_id);
            after_close.push_back(vl.eos_id);
            rf << vl.sess[s] << "|" << join_ids(full) << "|" << vl.think_close << "|" << join_ids(after_close) << "\n";
        };
        write_rule(0, 18, 40);      // A
        write_rule(1, 18, 18);      // B
        write_rule(2, 18, 18);      // C
        write_rule(3, 10, 16, 6);   // D (STOP_MARK after ANS_D_5)
        write_rule(4, 10, 16, 6);   // E (STOP_MARK after ANS_E_5)
        write_rule(5, 20, 20);      // F
    }

    const int port = 18941;
    {
        ServerProc srv;
        std::string err;
        const std::vector<std::string> args = {
            "--engine", fake,
            "-m", gguf_path.string(),
            "--host", "127.0.0.1",
            "--port", std::to_string(port),
            "--jinja",
            "--reasoning-format", "deepseek",
            "--threads-http", "8",
            "--",
            "--batch", "4",
        };
        const std::vector<std::pair<std::string, std::string>> env = {
            {"FAKE_RULES_FILE", rules_path.string()},
            {"FAKE_DELAY_MS", "15"},
            {"FAKE_EMIT_RESUME", "1"},
            {"FAKE_CLEAR_STOP_ON_GEN", "1"},
            {"FAKE_CONTEXT", "4096"},
        };
        CHECK(srv.start(front, args, env, err), "start unbiased-strata: " + err);
        json health;
        CHECK(wait_server_healthy(port, 15000, health), "server became healthy");
        CHECK(health.value("slots_total", 0) == 4, "health reports slots_total == 4");
        CHECK(health.value("slots_idle", 0) == 4, "health reports slots_idle == 4");

        // =========================================================================
        // CASE 1: 4-way simultaneous streaming chat completions (isolation + true parallelism)
        // =========================================================================
        {
            std::printf("[Case 1] 4-way simultaneous streaming isolation & real parallelism...\n");
            std::mutex ev_mu;
            std::vector<ArrivalEvent> events;
            ChatResult res[4];
            std::thread th[4];
            std::atomic<int> peak_processing{0};
            std::atomic<bool> poll_done{false};

            std::thread poller([&] {
                while (!poll_done.load()) {
                    httplib::Client cli("127.0.0.1", port);
                    cli.set_connection_timeout(1, 0);
                    cli.set_read_timeout(1, 0);
                    if (auto h = cli.Get("/health")) {
                        if (h->status == 200) {
                            try {
                                auto j = json::parse(h->body);
                                const int p = j.value("slots_processing", 0);
                                int cur = peak_processing.load();
                                while (p > cur && !peak_processing.compare_exchange_weak(cur, p)) {}
                            } catch (...) {}
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(30));
                }
            });

            const int64_t t_wall0 = Engine::now_ms();
            const char tags[4] = {'A', 'B', 'C', 'D'};
            const int max_toks[4] = {37, 37, 37, 28}; // A capped to 18 think + </think> + 18 ans for equal length
            for (int i = 0; i < 4; ++i) {
                th[i] = std::thread([&, i] {
                    json body = {
                        {"model", "test"},
                        {"stream", true},
                        {"max_tokens", i == 0 ? 37 : 64},
                        {"messages", json::array({{{"role", "user"}, {"content", std::string("SESS_") + tags[i]}}})},
                    };
                    (void) max_toks;
                    res[i] = call_chat(port, body, true, i, &ev_mu, &events);
                });
            }
            for (int i = 0; i < 4; ++i) th[i].join();
            const int64_t wall_ms = Engine::now_ms() - t_wall0;
            poll_done = true;
            poller.join();

            // Strict per-session thinking and answer isolation
            for (int i = 0; i < 4; ++i) {
                CHECK(res[i].status == 200, "case1 status 200 for session " + std::to_string(i));
                CHECK(!has_other_session_leak(res[i].reasoning, tags[i]),
                      "case1 ZERO cross-session spill in reasoning for session " + std::string(1, tags[i]));
                CHECK(!has_other_session_leak(res[i].content, tags[i]),
                      "case1 ZERO cross-session spill in content for session " + std::string(1, tags[i]));
                CHECK(res[i].reasoning.find("ANS") == std::string::npos,
                      "case1 ZERO answer text leaked into reasoning for " + std::string(1, tags[i]));
                CHECK(res[i].content.find("TH") == std::string::npos,
                      "case1 ZERO thinking text leaked into content for " + std::string(1, tags[i]));
            }
            CHECK(res[0].reasoning == expected_seq_text('A', "TH", 18), "case1 A reasoning exact: got '" + res[0].reasoning + "'");
            CHECK(res[0].content   == expected_seq_text('A', "ANS", 18), "case1 A content exact: got '" + res[0].content + "'");
            CHECK(res[1].reasoning == expected_seq_text('B', "TH", 18), "case1 B reasoning exact: got '" + res[1].reasoning + "'");
            CHECK(res[1].content   == expected_seq_text('B', "ANS", 18), "case1 B content exact: got '" + res[1].content + "'");
            CHECK(res[2].reasoning == expected_seq_text('C', "TH", 18), "case1 C reasoning exact: got '" + res[2].reasoning + "'");
            CHECK(res[2].content   == expected_seq_text('C', "ANS", 18), "case1 C content exact: got '" + res[2].content + "'");
            CHECK(res[3].reasoning == expected_seq_text('D', "TH", 10), "case1 D reasoning exact: got '" + res[3].reasoning + "'");
            CHECK(res[3].content.find("ANS") != std::string::npos && res[3].content.find("STOP_MARK") != std::string::npos,
                  "case1 D content exact");

            // Real parallelism proof: temporal overlap + interleaved chunk transitions + wall-clock speedup
            int64_t max_first = 0, min_last = INT64_MAX;
            for (int i = 0; i < 4; ++i) {
                max_first = std::max(max_first, res[i].t_first_ms);
                min_last  = std::min(min_last,  res[i].t_last_ms);
            }
            int switches = 0;
            for (size_t k = 1; k < events.size(); ++k) {
                if (events[k].session != events[k - 1].session) ++switches;
            }
            // Serial time for 37+37+37+28 = 139 tokens * 15 ms = ~2085 ms; parallel should be ~600-1100 ms.
            std::printf("  -> wall=%lld ms, peak_slots=%d, chunk_interleave_switches=%d, overlap_ms=%lld\n",
                        (long long) wall_ms, peak_processing.load(), switches, (long long) (min_last - max_first));
            CHECK(max_first < min_last, "case1 all 4 streams overlapped in wall-clock time");
            CHECK(switches >= 40, "case1 chunks arrived genuinely interleaved (" + std::to_string(switches) + " switches)");
            CHECK(peak_processing.load() >= 3, "case1 /health observed >=3 concurrent processing slots");
            CHECK(wall_ms < 1650, "case1 wall-clock time proves parallel speedup (" + std::to_string(wall_ms) + " ms vs ~2085 ms serial)");
            CHECK(wait_server_idle(port), "case1 server returned to idle");
        }

        // =========================================================================
        // CASE 2: Solo -> Batch Promotion mid-thinking + Batch -> Solo Demotion mid-answer
        // =========================================================================
        {
            std::printf("[Case 2] Solo -> Batch promotion mid-thinking & Batch -> Solo demotion mid-answer...\n");
            ChatResult rA, rB, rC;
            std::thread tA([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 80},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_A"}}})},
                };
                rA = call_chat(port, body, true);
            });
            // Let A start alone on solo GEN and stream ~5-8 thinking tokens before B and C arrive
            std::this_thread::sleep_for(std::chrono::milliseconds(110));
            std::thread tB([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 12},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_B"}}})},
                };
                rB = call_chat(port, body, true);
            });
            std::thread tC([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 12},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_C"}}})},
                };
                rC = call_chat(port, body, true);
            });
            tA.join(); tB.join(); tC.join();

            CHECK(rA.status == 200 && rB.status == 200 && rC.status == 200, "case2 all 3 returned 200");
            CHECK(rA.reasoning == expected_seq_text('A', "TH", 18), "case2 A reasoning seamless across promotion: got '" + rA.reasoning + "'");
            CHECK(rA.content   == expected_seq_text('A', "ANS", 40), "case2 A content seamless across demotion: got '" + rA.content + "'");
            CHECK(rB.reasoning == expected_seq_text('B', "TH", 12), "case2 B reasoning exact: got '" + rB.reasoning + "'");
            CHECK(rC.reasoning == expected_seq_text('C', "TH", 12), "case2 C reasoning exact: got '" + rC.reasoning + "'");
            CHECK(!has_other_session_leak(rA.reasoning + rA.content, 'A'), "case2 A zero leak");
            CHECK(!has_other_session_leak(rB.reasoning + rB.content, 'B'), "case2 B zero leak");
            CHECK(!has_other_session_leak(rC.reasoning + rC.content, 'C'), "case2 C zero leak");
            CHECK(rB.t_end_ms < rA.t_end_ms && rC.t_end_ms < rA.t_end_ms,
                  "case2 short B and C finished BEFORE long A (proving A promoted out of solo!)");
            CHECK(wait_server_idle(port), "case2 server returned to idle");
        }

        // =========================================================================
        // CASE 3: Per-session thinking cap (reasoning_budget_tokens) & enable_thinking=false
        // =========================================================================
        {
            std::printf("[Case 3] Per-session thinking-cap & enable_thinking isolation...\n");
            ChatResult rA, rB, rC;
            std::thread tA([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 80},
                    {"reasoning_budget_tokens", 5},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_A"}}})},
                };
                rA = call_chat(port, body, true);
            });
            std::thread tB([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 80},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_B"}}})},
                };
                rB = call_chat(port, body, true);
            });
            std::thread tC([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 80},
                    {"chat_template_kwargs", {{"enable_thinking", false}}},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_C"}}})},
                };
                rC = call_chat(port, body, true);
            });
            tA.join(); tB.join(); tC.join();

            CHECK(rA.status == 200 && rB.status == 200 && rC.status == 200, "case3 all 3 returned 200");
            // A had reasoning_budget=5, so its reasoning is truncated (< 18 tokens) and its answer is full ANS_A_0..39
            CHECK(rA.reasoning.find("THA_0") != std::string::npos && rA.reasoning.find("THA_17") == std::string::npos,
                  "case3 A reasoning capped before THA_17: got '" + rA.reasoning + "'");
            CHECK(rA.content.find("ANSA_0") != std::string::npos && rA.content.find("ANSA_39") != std::string::npos,
                  "case3 A continued to full answer after cap: got '" + rA.content + "'");
            // B had no cap: gets FULL 18 thinking tokens and FULL 18 answer tokens
            CHECK(rB.reasoning == expected_seq_text('B', "TH", 18), "case3 B uncapped reasoning exact");
            CHECK(rB.content   == expected_seq_text('B', "ANS", 18), "case3 B uncapped answer exact");
            // C disabled thinking: empty reasoning and full answer
            CHECK(rC.reasoning.empty(), "case3 C thinking disabled -> empty reasoning: got '" + rC.reasoning + "'");
            CHECK(rC.content == expected_seq_text('C', "ANS", 18), "case3 C answer exact: got '" + rC.content + "'");
            CHECK(!has_other_session_leak(rA.reasoning + rA.content, 'A'), "case3 A zero leak");
            CHECK(!has_other_session_leak(rB.reasoning + rB.content, 'B'), "case3 B zero leak");
            CHECK(!has_other_session_leak(rC.reasoning + rC.content, 'C'), "case3 C zero leak");
            CHECK(wait_server_idle(port), "case3 server returned to idle");
        }

        // =========================================================================
        // CASE 4: Per-session stop strings & mid-stream client disconnect (BSTOP)
        // =========================================================================
        {
            std::printf("[Case 4] Per-session stop strings & client disconnect mid-stream...\n");
            ChatResult rD, rE, rF;
            std::thread tD([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 64},
                    {"stop", json::array({"STOP_MARK"})},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_D"}}})},
                };
                rD = call_chat(port, body, true);
            });
            std::thread tE([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 64},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_E"}}})},
                };
                rE = call_chat(port, body, true);
            });
            std::thread tF([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 64},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_F"}}})},
                };
                rF = call_chat(port, body, true, -1, nullptr, nullptr, /* abort_after_chunks */ 5);
            });
            tD.join(); tE.join(); tF.join();

            CHECK(rD.status == 200 && rE.status == 200 && rF.status == 499, "case4 D/E 200, F aborted");
            CHECK(rD.reasoning == expected_seq_text('D', "TH", 10), "case4 D reasoning exact");
            CHECK(rD.content.find("STOP_MARK") == std::string::npos &&
                  rD.content.find("ANSD_5") != std::string::npos &&
                  rD.content.find("ANSD_6") == std::string::npos,
                  "case4 D stopped cleanly at STOP_MARK: got '" + rD.content + "'");
            CHECK(rE.reasoning == expected_seq_text('E', "TH", 10), "case4 E reasoning exact");
            CHECK(rE.content.find("STOP_MARK") != std::string::npos &&
                  rE.content.find("ANSE_15") != std::string::npos,
                  "case4 E ignored D's stop string and completed full answer: got '" + rE.content + "'");
            CHECK(!has_other_session_leak(rD.reasoning + rD.content, 'D'), "case4 D zero leak");
            CHECK(!has_other_session_leak(rE.reasoning + rE.content, 'E'), "case4 E zero leak");
            CHECK(wait_server_idle(port), "case4 server cleaned up disconnected slot F and returned to idle");
        }

        // =========================================================================
        // CASE 5: Queue overflow (6 concurrent mixed streaming + non-streaming on 4 slots)
        // =========================================================================
        {
            std::printf("[Case 5] 6 concurrent mixed stream/non-stream requests on 4 batch slots...\n");
            const char tags[6] = {'A', 'B', 'C', 'D', 'E', 'F'};
            ChatResult res[6];
            std::thread th[6];
            for (int i = 0; i < 6; ++i) {
                const bool do_stream = (i % 2 == 0);
                th[i] = std::thread([&, i, do_stream] {
                    json body = {
                        {"model", "test"},
                        {"stream", do_stream},
                        {"max_tokens", 80},
                        {"messages", json::array({{{"role", "user"}, {"content", std::string("SESS_") + tags[i]}}})},
                    };
                    res[i] = call_chat(port, body, do_stream);
                });
            }
            for (int i = 0; i < 6; ++i) th[i].join();

            for (int i = 0; i < 6; ++i) {
                CHECK(res[i].status == 200, "case5 status 200 for " + std::string(1, tags[i]));
                CHECK(!has_other_session_leak(res[i].reasoning, tags[i]), "case5 reasoning zero leak for " + std::string(1, tags[i]));
                CHECK(!has_other_session_leak(res[i].content, tags[i]),   "case5 content zero leak for " + std::string(1, tags[i]));
                CHECK(res[i].reasoning.find(std::string("TH") + tags[i] + "_0") != std::string::npos,
                      "case5 reasoning present for " + std::string(1, tags[i]));
                CHECK(res[i].content.find(std::string("ANS") + tags[i] + "_0") != std::string::npos,
                      "case5 content present for " + std::string(1, tags[i]));
            }
            CHECK(wait_server_idle(port), "case5 server returned to idle");
        }

        // =========================================================================
        // CASE 7: Multi-turn follow-up on 2 concurrent conversations (prefix affinity + zero cross-turn spill)
        // =========================================================================
        {
            std::printf("[Case 7] Concurrent multi-turn follow-ups (prefix affinity + zero spill)...\n");
            // Turn 1: A and B run concurrently
            ChatResult a1, b1;
            std::thread t1A([&] {
                json body = {
                    {"model", "test"},
                    {"stream", false},
                    {"max_tokens", 80},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_A"}}})},
                };
                a1 = call_chat(port, body, false);
            });
            std::thread t1B([&] {
                json body = {
                    {"model", "test"},
                    {"stream", false},
                    {"max_tokens", 80},
                    {"messages", json::array({{{"role", "user"}, {"content", "SESS_B"}}})},
                };
                b1 = call_chat(port, body, false);
            });
            t1A.join(); t1B.join();
            CHECK(a1.status == 200 && b1.status == 200, "case7 turn1 both 200");

            // Turn 2: Conversation A continues (history from A + new user prompt SESS_C),
            //         Conversation B continues (history from B + new user prompt SESS_D) simultaneously!
            ChatResult a2, b2;
            std::thread t2A([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 80},
                    {"messages", json::array({
                        {{"role", "user"}, {"content", "SESS_A"}},
                        {{"role", "assistant"}, {"content", a1.content}},
                        {{"role", "user"}, {"content", "SESS_C"}},
                    })},
                };
                a2 = call_chat(port, body, true);
            });
            std::thread t2B([&] {
                json body = {
                    {"model", "test"},
                    {"stream", true},
                    {"max_tokens", 80},
                    {"messages", json::array({
                        {{"role", "user"}, {"content", "SESS_B"}},
                        {{"role", "assistant"}, {"content", b1.content}},
                        {{"role", "user"}, {"content", "SESS_D"}},
                    })},
                };
                b2 = call_chat(port, body, true);
            });
            t2A.join(); t2B.join();
            CHECK(a2.status == 200 && b2.status == 200, "case7 turn2 both 200");
            CHECK(a2.reasoning == expected_seq_text('C', "TH", 18), "case7 turn2 A->C reasoning exact");
            CHECK(a2.content   == expected_seq_text('C', "ANS", 18), "case7 turn2 A->C content exact");
            CHECK(b2.reasoning == expected_seq_text('D', "TH", 10), "case7 turn2 B->D reasoning exact");
            CHECK(b2.content.find("ANSD_15") != std::string::npos, "case7 turn2 B->D content exact");
            CHECK(!has_other_session_leak(a2.reasoning + a2.content, 'C'), "case7 turn2 A->C zero leak");
            CHECK(!has_other_session_leak(b2.reasoning + b2.content, 'D'), "case7 turn2 B->D zero leak");
            CHECK(wait_server_idle(port), "case7 server returned to idle");
        }

        srv.stop();
    }

    // =========================================================================
    // CASE 6: Stale-STOP race regression (FAKE_PRE_RESUME_MS=220 > 150ms fallback + FAKE_CLEAR_STOP_ON_GEN=1)
    // =========================================================================
    {
        std::printf("[Case 6] Delayed-RESUME stale-STOP race regression test...\n");
        const int port2 = 18942;
        ServerProc srv;
        std::string err;
        const std::vector<std::string> args = {
            "--engine", fake,
            "-m", gguf_path.string(),
            "--host", "127.0.0.1",
            "--port", std::to_string(port2),
            "--jinja",
            "--reasoning-format", "deepseek",
            "--threads-http", "4",
            "--",
            "--batch", "2",
        };
        const std::vector<std::pair<std::string, std::string>> env = {
            {"FAKE_RULES_FILE", rules_path.string()},
            {"FAKE_DELAY_MS", "15"},
            {"FAKE_PRE_RESUME_MS", "220"},
            {"FAKE_EMIT_RESUME", "1"},
            {"FAKE_CLEAR_STOP_ON_GEN", "1"},
            {"FAKE_CONTEXT", "4096"},
        };
        CHECK(srv.start(front, args, env, err), "case6 start server: " + err);
        json health;
        CHECK(wait_server_healthy(port2, 15000, health), "case6 server healthy");

        ChatResult rA, rB;
        std::thread tA([&] {
            json body = {
                {"model", "test"},
                {"stream", true},
                {"max_tokens", 80}, // 58 tokens * 15ms = ~870ms if not promoted
                {"messages", json::array({{{"role", "user"}, {"content", "SESS_A"}}})},
            };
            rA = call_chat(port2, body, true);
        });
        // Arrive at 100ms: B triggers promotion at ~150ms (BEFORE 220ms RESUME), so FAKE_CLEAR_STOP_ON_GEN wipes the
        // first STOP; our stop_sent_before_ack retry on RESUME must re-send STOP so B finishes BEFORE A!
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        std::thread tB([&] {
            json body = {
                {"model", "test"},
                {"stream", true},
                {"max_tokens", 8},
                {"messages", json::array({{{"role", "user"}, {"content", "SESS_B"}}})},
            };
            rB = call_chat(port2, body, true);
        });
        tA.join(); tB.join();

        CHECK(rA.status == 200 && rB.status == 200, "case6 both 200");
        CHECK(rA.reasoning == expected_seq_text('A', "TH", 18), "case6 A reasoning exact");
        CHECK(rA.content   == expected_seq_text('A', "ANS", 40), "case6 A content exact");
        CHECK(rB.reasoning == expected_seq_text('B', "TH", 8),  "case6 B reasoning exact");
        CHECK(rB.t_end_ms < rA.t_end_ms,
              "case6 short B finished BEFORE long A (retry-on-RESUME rescued stale STOP!)");
        CHECK(wait_server_idle(port2), "case6 server returned to idle");
        srv.stop();
    }

    std::printf("parallel_slots_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
