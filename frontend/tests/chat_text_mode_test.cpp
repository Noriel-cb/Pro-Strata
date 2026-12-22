// frontend/tests/chat_text_mode_test.cpp - tests for TEXT MODE fallback in task_result_state::update_chat_msg
// and common_chat_peg_parse (never hold back or drop text the chat reader cannot follow).
// Runs the real llama-common PEG readers and task_result_state::update_chat_msg on token-sized pieces
// across Qwen 4 (qwen3-coder path), Qwen3.8 Flash-Next, and Inkling templates.
#include "chat.h"
#include "log.h"
#include "server-task.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_fail;
    }
}

std::vector<common_chat_tool> make_tools() {
    return {
        {
            "write_file",
            "Write a file",
            R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"line":{"type":"integer"},"append":{"type":"boolean"}},"required":["path","content"]})",
        },
        {
            "read_file",
            "Read a file",
            R"({"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"},"dry_run":{"type":"boolean"}},"required":["path"]})",
        },
        {
            "render",
            "Render a page",
            R"({"type":"object","properties":{"path":{"type":"string"},"steps":{"type":"array","items":{"type":"string"}}},"required":["path"]})",
        },
        {
            "search",
            "Search files",
            R"({"type":"object","properties":{"text":{"type":"string"},"path":{"type":"string"}},"required":["text"]})",
        },
    };
}

// Qwen4 / Qwen3.5 / Qwen3-Coder XML template with <think>
common_chat_templates_ptr make_qwen4_templates() {
    const std::string tmpl =
        "{%- if tools -%}<|im_start|>system\n"
        "<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>"
        "<|im_end|>\n{%- endif -%}"
        "{%- for m in messages -%}"
        "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}"
        "{%- endif -%}";
    return common_chat_templates_init(nullptr, tmpl);
}

// Qwen3.8 Flash-Next XML template (no <think> in generation prompt; optional thinking block)
common_chat_templates_ptr make_qfn_templates() {
    const std::string tmpl =
        "{%- if tools -%}<|im_start|>system\n"
        "<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>"
        "<|im_end|>\n{%- endif -%}"
        "{%- for m in messages -%}"
        "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n{% endif %}";
    return common_chat_templates_init(nullptr, tmpl);
}

// Inkling 2 template
common_chat_templates_ptr make_inkling_templates() {
    const std::string tmpl =
        "{%- for m in messages -%}"
        "{%- if m.role == 'user' -%}<|message_user|><|content_text|>{{ m.content }}<|end_message|>{%- endif -%}"
        "{%- if m.role == 'system' -%}<|message_system|><|content_image|>{{ m.content }}<|end_message|>{%- endif -%}"
        "{%- endfor -%}";
    return common_chat_templates_init(nullptr, tmpl);
}

common_chat_parser_params make_syntax(const common_chat_templates * tmpls,
                                      bool enable_thinking,
                                      common_chat_tool_choice tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO,
                                      const std::string & json_schema = "") {
    common_chat_templates_inputs in;
    common_chat_msg u;
    u.role = "user";
    u.content = "Do the edit";
    in.messages = {u};
    in.use_jinja = true;
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    in.enable_thinking = enable_thinking;
    in.parallel_tool_calls = true;
    in.json_schema = json_schema;
    if (json_schema.empty()) {
        in.tools = make_tools();
        in.tool_choice = tool_choice;
    }

    const common_chat_params params = common_chat_templates_apply(tmpls, in);
    common_chat_parser_params syntax(params);
    syntax.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    syntax.parse_tool_calls = true;
    syntax.parser.load(params.parser);
    return syntax;
}

// Split a string into realistic token-sized pieces (3-5 chars each).
std::vector<std::string> chunk_pieces(const std::string & text, size_t step = 4) {
    std::vector<std::string> out;
    for (size_t i = 0; i < text.size(); i += step) {
        out.push_back(text.substr(i, step));
    }
    return out;
}

struct StreamRun {
    common_chat_msg final_msg;
    std::string joined_content_deltas;
    std::string joined_reasoning_deltas;
    std::vector<size_t> chunks_per_piece;
    std::vector<size_t> tool_call_counts;
    size_t heartbeat_chunks = 0;
    size_t tool_call_deltas_emitted = 0;
    bool threw = false;
    std::string error;
    bool non_suffix_content = false;
    bool shrunk_calls = false;
};

StreamRun run_stream(const common_chat_parser_params & syntax,
                     const std::vector<std::string> & pieces,
                     bool filter_tool_calls = true,
                     bool with_timings_stats = false) {
    StreamRun r;
    task_result_state state(syntax);
    std::string acc_content;
    size_t max_calls = 0;

    try {
        for (size_t i = 0; i < pieces.size(); ++i) {
            std::vector<common_chat_msg_diff> diffs;
            state.update_chat_msg(pieces[i], /*is_partial=*/true, diffs, filter_tool_calls);

            // Count how many OpenAI SSE chunks to_json_oaicompat_chat emits for this piece.
            server_task_result_cmpl_partial partial;
            partial.n_decoded = i + 2; // > 1 so initial role chunk does not mask empty diffs
            partial.oaicompat_msg_diffs = diffs;
            partial.oaicompat_cmpl_id = "chatcmpl-test";
            partial.oaicompat_model = "test";
            if (with_timings_stats) {
                partial.stats.t_start = 1000;
                partial.stats.t_prompt_last = 2000;
                partial.stats.t_gen_last = 2000 + static_cast<int64_t>(partial.n_decoded) * 10000;
                partial.stats.n_prompt_processed = 32;
                partial.stats.n_gen = partial.n_decoded;
            }
            const auto chunks = partial.to_json_oaicompat_chat();
            r.chunks_per_piece.push_back(chunks.size());
            if (diffs.empty() && chunks.size() == 1 && chunks.at(0).contains("timings")) {
                ++r.heartbeat_chunks;
            }

            for (const auto & d : diffs) {
                if (!d.content_delta.empty()) {
                    r.joined_content_deltas += d.content_delta;
                    acc_content += d.content_delta;
                }
                if (!d.reasoning_content_delta.empty()) {
                    r.joined_reasoning_deltas += d.reasoning_content_delta;
                }
                if (d.tool_call_index != std::string::npos) {
                    ++r.tool_call_deltas_emitted;
                }
            }
            if (state.chat_msg.content.size() < acc_content.size() ||
                state.chat_msg.content.rfind(acc_content, 0) != 0) {
                r.non_suffix_content = true;
            }
            if (state.chat_msg.tool_calls.size() < max_calls) {
                r.shrunk_calls = true;
            }
            if (state.chat_msg.tool_calls.size() > max_calls) {
                max_calls = state.chat_msg.tool_calls.size();
            }
            r.tool_call_counts.push_back(state.chat_msg.tool_calls.size());
        }
        std::vector<common_chat_msg_diff> final_diffs;
        r.final_msg = state.update_chat_msg("", /*is_partial=*/false, final_diffs, filter_tool_calls);
        for (const auto & d : final_diffs) {
            if (!d.content_delta.empty()) {
                r.joined_content_deltas += d.content_delta;
                acc_content += d.content_delta;
            }
            if (!d.reasoning_content_delta.empty()) {
                r.joined_reasoning_deltas += d.reasoning_content_delta;
            }
            if (d.tool_call_index != std::string::npos) {
                ++r.tool_call_deltas_emitted;
            }
        }
        if (r.final_msg.tool_calls.size() < max_calls) {
            r.shrunk_calls = true;
        }
        if (r.final_msg.content != acc_content) {
            r.non_suffix_content = true;
        }
    } catch (const std::exception & e) {
        r.threw = true;
        r.error = e.what();
    }
    return r;
}

std::string read_text_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

size_t count_occurrences(const std::string & haystack, const std::string & needle) {
    if (needle.empty()) return 0;
    size_t n = 0, pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        ++n;
        pos += needle.size();
    }
    return n;
}

}  // namespace

int main() {
    const std::string log_path =
        (std::filesystem::temp_directory_path() / "strata_chat_text_mode_test.log").string();
    std::filesystem::remove(log_path);
    common_log_set_file(common_log_main(), log_path.c_str());
    common_log_set_verbosity_thold(4);

    auto qwen4_t = make_qwen4_templates();
    auto qfn_t   = make_qfn_templates();
    auto ink_t   = make_inkling_templates();

    const auto syn_qwen4 = make_syntax(qwen4_t.get(), /*enable_thinking=*/true);
    const auto syn_qfn   = make_syntax(qfn_t.get(),   /*enable_thinking=*/false);
    const auto syn_ink   = make_syntax(ink_t.get(),   /*enable_thinking=*/true);

    auto log_since = [&](size_t offset) {
        common_log_flush(common_log_main());
        std::string all = read_text_file(log_path);
        return offset <= all.size() ? all.substr(offset) : std::string();
    };
    auto log_pos = [&]() {
        common_log_flush(common_log_main());
        std::string all = read_text_file(log_path);
        return all.size();
    };

    // -------------------------------------------------------------------------
    // 1. Well-formed call, stuttered close, and arguments in any order:
    //    must parse cleanly with NO text mode and NO text-mode log line.
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const std::string ok_qwen4 =
            "Plan it.\n</think>\n"
            "Writing file now.\n"
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=append>\ntrue\n</parameter>\n"
            "<parameter=line>\n42\n</parameter>\n"
            "<parameter=content>\nhello world\n</parameter>\n"
            "<parameter=path>\nsrc/a.txt\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto r = run_stream(syn_qwen4, chunk_pieces(ok_qwen4, 4));
        check(!r.threw, "1a qwen4 well-formed no throw: " + r.error);
        check(!r.shrunk_calls, "1a qwen4 well-formed calls never shrink");
        check(!r.non_suffix_content, "1a qwen4 well-formed content suffix");
        check(r.final_msg.tool_calls.size() == 1, "1a qwen4 well-formed 1 tool call");
        if (!r.final_msg.tool_calls.empty()) {
            check(r.final_msg.tool_calls[0].name == "write_file", "1a qwen4 tool name");
            check(r.final_msg.tool_calls[0].arguments.find("\"path\":\"src/a.txt\"") != std::string::npos, "1a path arg");
            check(r.final_msg.tool_calls[0].arguments.find("\"line\":42") != std::string::npos, "1a int arg");
            check(r.final_msg.tool_calls[0].arguments.find("\"append\":true") != std::string::npos, "1a bool arg");
        }
        check(r.final_msg.content == "Writing file now.\n", "1a qwen4 content unchanged");
        const std::string lg = log_since(lp);
        check(lg.find("text mode") == std::string::npos, "1a no text mode logged");
    }
    {
        const size_t lp = log_pos();
        // Qwen3.8 Flash-Next stuttered close tag + arguments in any order
        const std::string stutter_qfn =
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=dry_run>\nfalse\n</parameter>\n"
            "<parameter=limit>\n100\n</parameter>\n"
            "<parameter=path>\nREADME.md\n</parameter>\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto r = run_stream(syn_qfn, chunk_pieces(stutter_qfn, 4));
        check(!r.threw, "1b qfn stuttered no throw: " + r.error);
        check(!r.shrunk_calls, "1b qfn stuttered calls never shrink");
        check(!r.non_suffix_content, "1b qfn stuttered content suffix");
        check(r.final_msg.tool_calls.size() == 1, "1b qfn stuttered 1 tool call");
        check(r.final_msg.content.empty(), "1b qfn stuttered empty content");
        const std::string lg = log_since(lp);
        check(lg.find("text mode") == std::string::npos, "1b no text mode logged");
    }
    {
        const size_t lp = log_pos();
        // Inkling well-formed call (EOG <|content_model_end_sampling|> stops generation before update_chat_msg)
        const std::string ok_ink =
            "<|message_model|><|content_thinking|>Checking<|end_message|>"
            "<|message_model|><|content_text|>On it.<|end_message|>"
            "<|message_model|>read_file<|content_invoke_tool_json|>"
            "{\"name\":\"read_file\",\"args\":{\"path\":\"a.txt\",\"limit\":10,\"dry_run\":true}}"
            "<|end_message|>";
        const auto r = run_stream(syn_ink, chunk_pieces(ok_ink, 5));
        check(!r.threw, "1c inkling well-formed no throw: " + r.error);
        check(!r.shrunk_calls, "1c inkling well-formed calls never shrink");
        check(!r.non_suffix_content, "1c inkling well-formed content suffix");
        check(r.final_msg.tool_calls.size() == 1, "1c inkling 1 tool call");
        const std::string lg = log_since(lp);
        check(lg.find("text mode") == std::string::npos, "1c inkling no text mode logged");
    }

    // -------------------------------------------------------------------------
    // 2. Unknown parameter between path and content:
    //    Qwen XML parser accepts arbitrary <parameter=NAME> keys into the JSON
    //    arguments object without latching Text Mode or corrupting the call.
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const std::string secret_marker = "SECRET_MARKER_UNKNOWN_PARAM_7741";
        const std::string extra_param =
            "Thinking.\n</think>\n"
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\nsrc/main.cpp\n</parameter>\n"
            "<parameter=bogus_flag>\nyes\n</parameter>\n"
            "<parameter=content>\n" + secret_marker + " rest of file\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto pieces = chunk_pieces(extra_param, 4);
        const auto r = run_stream(syn_qwen4, pieces, /*filter_tool_calls=*/false, /*with_timings_stats=*/true);
        check(!r.threw, "2 extra-param no throw: " + r.error);
        check(!r.shrunk_calls, "2 extra-param calls never shrink");
        check(!r.non_suffix_content, "2 extra-param content deltas are suffixes");
        check(r.final_msg.tool_calls.size() == 1, "2 extra-param produces 1 clean tool call");
        check(r.final_msg.content.empty(), "2 extra-param does not spill into content");
        if (r.final_msg.tool_calls.size() == 1) {
            check(r.final_msg.tool_calls[0].name == "write_file", "2 extra-param tool name");
            const auto args = common_json::parse(r.final_msg.tool_calls[0].arguments);
            check(args.at("path") == "src/main.cpp", "2 extra-param path arg");
            check(args.at("bogus_flag") == "yes", "2 extra-param unknown key preserved as string");
            check(args.at("content") == secret_marker + " rest of file", "2 extra-param content arg");
        }
        check(r.heartbeat_chunks > 0, "2 extra-param emits timings_per_token heartbeats while buffering");
        const std::string lg = log_since(lp);
        check(lg.find("text mode") == std::string::npos, "2 extra-param does not latch text mode (got: " + lg + ")");
    }

    // -------------------------------------------------------------------------
    // 3a. Unknown function name (Trigger b: parse succeeds stopping at <tool_call>).
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const std::string marker = "UNKNOWN_FN_BODY_9912";
        const std::string bad_fn =
            "Think.\n</think>\n"
            "Intro.\n"
            "<tool_call>\n"
            "<function=nonexistent_tool>\n"
            "<parameter=x>\n" + marker + "</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto pieces = chunk_pieces(bad_fn, 4);
        const auto r = run_stream(syn_qwen4, pieces);
        check(!r.threw, "3a unknown-fn no throw: " + r.error);
        check(!r.shrunk_calls, "3a unknown-fn calls never shrink");
        check(!r.non_suffix_content, "3a unknown-fn content suffix");
        check(r.final_msg.content.find("<tool_call>") != std::string::npos,
              "3a unknown-fn content carries from <tool_call>");
        check(r.final_msg.content.find(marker) != std::string::npos,
              "3a unknown-fn content carries full body");
        check(r.joined_content_deltas.find(marker) != std::string::npos,
              "3a unknown-fn live deltas carry full body");
        size_t zero_tail_chunks = 0;
        for (size_t i = pieces.size() / 2; i < pieces.size(); ++i) {
            if (r.chunks_per_piece[i] == 0) ++zero_tail_chunks;
        }
        check(zero_tail_chunks == 0, "3a unknown-fn every piece after switch emits >= 1 chunk");
        const std::string lg = log_since(lp);
        check(count_occurrences(lg, "text mode") == 1, "3a unknown-fn logs text mode once");
        check(lg.find(marker) == std::string::npos, "3a unknown-fn log has no model text");
        check(lg.find("nonexistent_tool") == std::string::npos, "3a unknown-fn log has no fn name");
    }

    // -------------------------------------------------------------------------
    // 3b. No newline after <tool_call> (Trigger b on Qwen3.8 Flash-Next template).
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const std::string marker = "NONL_BODY_5521";
        const std::string no_nl =
            "Before.\n"
            "<tool_call><function=write_file>\n"
            "<parameter=path>\na.txt</parameter>\n"
            "<parameter=content>\n" + marker + "</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto pieces = chunk_pieces(no_nl, 4);
        const auto r = run_stream(syn_qfn, pieces);
        check(!r.threw, "3b no-newline no throw: " + r.error);
        check(!r.shrunk_calls, "3b no-newline calls never shrink");
        check(!r.non_suffix_content, "3b no-newline content suffix");
        check(r.final_msg.content.find("<tool_call><function=write_file>") != std::string::npos,
              "3b no-newline content carries from <tool_call>");
        check(r.final_msg.content.find(marker) != std::string::npos,
              "3b no-newline final content carries body");
        check(r.joined_content_deltas.find(marker) != std::string::npos,
              "3b no-newline live deltas carry body");
        size_t zero_tail_chunks = 0;
        for (size_t i = pieces.size() / 2; i < pieces.size(); ++i) {
            if (r.chunks_per_piece[i] == 0) ++zero_tail_chunks;
        }
        check(zero_tail_chunks == 0, "3b no-newline every piece after switch emits >= 1 chunk");
        const std::string lg = log_since(lp);
        check(count_occurrences(lg, "text mode") == 1, "3b no-newline logs text mode once");
        check(lg.find(marker) == std::string::npos, "3b no-newline log has no model text");
    }

    // -------------------------------------------------------------------------
    // 3c. JSON body inside <tool_call> (Trigger b on Qwen4 template).
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const std::string marker = "JSON_BODY_8831";
        const std::string json_body =
            "Reason.\n</think>\n"
            "<tool_call>\n"
            "{\"name\":\"write_file\",\"arguments\":{\"path\":\"b.txt\",\"content\":\"" + marker + "\"}}\n"
            "</tool_call>";
        const auto pieces = chunk_pieces(json_body, 4);
        const auto r = run_stream(syn_qwen4, pieces);
        check(!r.threw, "3c json-body no throw: " + r.error);
        check(!r.shrunk_calls, "3c json-body calls never shrink");
        check(!r.non_suffix_content, "3c json-body content suffix");
        check(r.final_msg.content.find("<tool_call>") != std::string::npos,
              "3c json-body content carries from <tool_call>");
        check(r.final_msg.content.find(marker) != std::string::npos,
              "3c json-body final content carries body");
        check(r.joined_content_deltas.find(marker) != std::string::npos,
              "3c json-body live deltas carry body");
        size_t zero_tail_chunks = 0;
        for (size_t i = pieces.size() / 2; i < pieces.size(); ++i) {
            if (r.chunks_per_piece[i] == 0) ++zero_tail_chunks;
        }
        check(zero_tail_chunks == 0, "3c json-body every piece after switch emits >= 1 chunk");
        const std::string lg = log_since(lp);
        check(count_occurrences(lg, "text mode") == 1, "3c json-body logs text mode once");
        check(lg.find(marker) == std::string::npos, "3c json-body log has no model text");
    }

    // -------------------------------------------------------------------------
    // 3d. Inkling trailing unparsed text after a valid tool call (Trigger b).
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const std::string marker = "INK_TRAIL_6610";
        const std::string ink_trail =
            "<|message_model|><|content_text|>Hello<|end_message|>"
            "UNPARSED_OUTSIDE_BLOCK " + marker + " trailing words";
        const auto pieces = chunk_pieces(ink_trail, 5);
        const auto r = run_stream(syn_ink, pieces);
        check(!r.threw, "3d inkling trailing no throw: " + r.error);
        check(!r.shrunk_calls, "3d inkling trailing calls never shrink");
        check(!r.non_suffix_content, "3d inkling trailing content suffix");
        check(r.final_msg.content.find(marker) != std::string::npos,
              "3d inkling trailing content preserved");
        const std::string lg = log_since(lp);
        check(lg.find(marker) == std::string::npos, "3d inkling log has no model text");
    }

    // -------------------------------------------------------------------------
    // 4a. Gap 1: partial result.fail() with result.end > 0 before any tool call
    //     is created (e.g. valid <think>...</think> prefix followed by a hard
    //     PEG FAIL on a required structured/JSON output). Must latch Text Mode
    //     immediately on the failing piece, emit >= 1 chunk on the failing piece
    //     and every subsequent piece, keep prior reasoning_content, carry the
    //     full tail in live deltas and final_msg.content, and log once with no
    //     model text.
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const std::string schema = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})";
        const auto syn_qwen4_json = make_syntax(qwen4_t.get(), /*enable_thinking=*/true,
                                                COMMON_CHAT_TOOL_CHOICE_NONE, schema);
        const std::string marker = "PARTIAL_FAIL_TAIL_4419";
        const std::string prefix = "Plan.\n</think>\n";
        const std::string tail_text = "Sorry, not valid json: " + marker + " continuing live.";
        const std::vector<std::string> pieces = {
            "Plan", ".\n</", "thin", "k>\n",
            "Sorr", "y, n", "ot v", "alid", " jso", "n: ",
            "PART", "IAL_", "FAIL", "_TAI", "L_44", "19 c", "onti", "nuin", "g li", "ve."
        };
        constexpr size_t fail_idx = 4; // first piece ("Sorr") after valid </think>\n prefix

        // Verify the failing piece genuinely hits result.fail() with result.end > 0
        // (and NOT NEED_MORE_INPUT or SUCCESS).
        {
            const std::string eff = syn_qwen4_json.generation_prompt + prefix + pieces[fail_idx];
            common_peg_parse_context ctx(eff, COMMON_PEG_PARSE_FLAG_LENIENT);
            const auto res = syn_qwen4_json.parser.parse(ctx);
            check(res.fail() && res.end > 0 && res.end < eff.size(),
                  "4a failing prefix hits hard partial FAIL with result.end > 0");
        }

        const auto r = run_stream(syn_qwen4_json, pieces);
        check(!r.threw, "4a partial-fail no throw: " + r.error);
        check(!r.shrunk_calls, "4a partial-fail calls never shrink");
        check(!r.non_suffix_content, "4a partial-fail content suffix");
        check(r.final_msg.tool_calls.empty(), "4a partial-fail 0 tool calls");
        check(r.final_msg.reasoning_content == "Plan.\n",
              "4a partial-fail preserves reasoning_content (got: '" + r.final_msg.reasoning_content + "')");
        check(r.final_msg.content == tail_text,
              "4a partial-fail final content equals full tail (got: '" + r.final_msg.content + "')");
        check(r.joined_content_deltas == tail_text,
              "4a partial-fail live deltas equal full tail (got: '" + r.joined_content_deltas + "')");
        size_t zero_from_fail = 0;
        for (size_t i = fail_idx; i < pieces.size(); ++i) {
            if (r.chunks_per_piece[i] == 0) ++zero_from_fail;
        }
        check(zero_from_fail == 0, "4a partial-fail failing piece and every subsequent piece emit >= 1 chunk");
        const std::string lg = log_since(lp);
        check(count_occurrences(lg, "text mode") == 1, "4a partial-fail logs text mode once (got: " + lg + ")");
        check(lg.find(marker) == std::string::npos, "4a partial-fail log has no model text");
    }

    // -------------------------------------------------------------------------
    // 4b. Partial result.fail() with result.end == 0 throws into catch block
    //     and latches Text Mode cleanly without dropping text or logging model text.
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const std::string schema = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})";
        const auto syn_ink_json = make_syntax(ink_t.get(), /*enable_thinking=*/true,
                                              COMMON_CHAT_TOOL_CHOICE_NONE, schema);
        const std::string marker = "FAIL_AT_ZERO_3318";
        const std::string bad_start = "Plain reply without header: " + marker + " done.";
        const auto pieces = chunk_pieces(bad_start, 4);

        // Verify the first piece genuinely hits result.fail() with result.end == 0.
        {
            const std::string eff = syn_ink_json.generation_prompt + pieces[0];
            common_peg_parse_context ctx(eff, COMMON_PEG_PARSE_FLAG_LENIENT);
            const auto res = syn_ink_json.parser.parse(ctx);
            check(res.fail() && res.end == 0, "4b first piece hits hard FAIL with result.end == 0");
        }

        const auto r = run_stream(syn_ink_json, pieces);
        check(!r.threw, "4b fail-at-zero no throw: " + r.error);
        check(!r.shrunk_calls, "4b fail-at-zero calls never shrink");
        check(!r.non_suffix_content, "4b fail-at-zero content suffix");
        check(r.final_msg.content == bad_start, "4b fail-at-zero final content preserves full text");
        check(r.joined_content_deltas == bad_start, "4b fail-at-zero live deltas preserve full text");
        size_t zero_chunks = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (r.chunks_per_piece[i] == 0) ++zero_chunks;
        }
        check(zero_chunks == 0, "4b fail-at-zero every piece emits >= 1 chunk");
        const std::string lg = log_since(lp);
        check(count_occurrences(lg, "text mode") == 1, "4b fail-at-zero logs text mode once (got: " + lg + ")");
        check(lg.find(marker) == std::string::npos, "4b fail-at-zero log has no model text");
    }

    // -------------------------------------------------------------------------
    // 5. Valid partial tool calls (NEED_MORE_INPUT across split tags/params)
    //    must NEVER latch Text Mode.
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const auto syn_qwen4_req = make_syntax(qwen4_t.get(), /*enable_thinking=*/true, COMMON_CHAT_TOOL_CHOICE_REQUIRED);
        const std::string valid_req =
            "Need file.\n</think>\n"
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\nsrc/ok.txt\n</parameter>\n"
            "<parameter=content>\nhello\n</parameter>\n"
            "</function>\n"
            "</tool_call>";

        // Explicitly confirm incomplete prefixes return NEED_MORE_INPUT (not fail()).
        for (const std::string & partial_prefix : {
                std::string("Need file.\n</think>\n<tool_c"),
                std::string("Need file.\n</think>\n<tool_call>\n<function=write"),
                std::string("Need file.\n</think>\n<tool_call>\n<function=write_file>\n<parameter=pa"),
            }) {
            const std::string eff = syn_qwen4_req.generation_prompt + partial_prefix;
            common_peg_parse_context ctx(eff, COMMON_PEG_PARSE_FLAG_LENIENT);
            const auto res = syn_qwen4_req.parser.parse(ctx);
            check(res.need_more_input() && !res.fail(), "5 valid incomplete prefix returns NEED_MORE_INPUT");
        }

        // Stream 2-char pieces to hit many NEED_MORE_INPUT boundaries.
        const auto r = run_stream(syn_qwen4_req, chunk_pieces(valid_req, 2));
        check(!r.threw, "5 valid partial tool call no throw: " + r.error);
        check(!r.shrunk_calls, "5 valid partial tool call calls never shrink");
        check(!r.non_suffix_content, "5 valid partial tool call content suffix");
        check(r.final_msg.tool_calls.size() == 1, "5 valid partial tool call produces 1 tool call");
        if (!r.final_msg.tool_calls.empty()) {
            check(r.final_msg.tool_calls[0].name == "write_file", "5 valid tool name");
            check(r.final_msg.tool_calls[0].arguments.find("\"path\":\"src/ok.txt\"") != std::string::npos, "5 valid path arg");
            check(r.final_msg.tool_calls[0].arguments.find("\"content\":\"hello\"") != std::string::npos, "5 valid content arg");
        }
        const std::string lg = log_since(lp);
        check(lg.find("text mode") == std::string::npos, "5 valid partial tool call never latches text mode");
    }

    // -------------------------------------------------------------------------
    // 6. Gap 2: to_json_oaicompat_chat() emits throttled empty-delta timings
    //    heartbeat when diffs are empty and stats.is_set() is true (timings_per_token),
    //    and stays empty when stats.is_set() is false.
    // -------------------------------------------------------------------------
    {
        auto make_partial = [](size_t n_decoded, bool with_stats) {
            server_task_result_cmpl_partial p;
            p.n_decoded = n_decoded;
            p.oaicompat_cmpl_id = "chatcmpl-hb";
            p.oaicompat_model = "test-model";
            if (with_stats) {
                p.stats.t_start = 1000;
                p.stats.t_prompt_last = 2000;
                p.stats.t_gen_last = 2000 + static_cast<int64_t>(n_decoded) * 10000;
                p.stats.n_prompt_processed = 32;
                p.stats.n_gen = n_decoded;
            }
            return p;
        };

        // 6a. stats unset -> empty deltas on every token > 1, including cadence multiples
        for (size_t n : {size_t(2), size_t(7), size_t(8), size_t(16), size_t(24)}) {
            auto p = make_partial(n, /*with_stats=*/false);
            const auto chunks = p.to_json_oaicompat_chat();
            check(chunks.empty(), "6a stats unset emits no heartbeat at n_decoded=" + std::to_string(n));
        }

        // 6b. stats set -> empty on off-cadence tokens, 1 empty-delta + timings chunk on multiples of 8
        for (size_t n : {size_t(2), size_t(3), size_t(7), size_t(9), size_t(15)}) {
            auto p = make_partial(n, /*with_stats=*/true);
            const auto chunks = p.to_json_oaicompat_chat();
            check(chunks.empty(), "6b stats set throttled off-cadence at n_decoded=" + std::to_string(n));
        }
        for (size_t n : {size_t(8), size_t(16), size_t(24)}) {
            auto p = make_partial(n, /*with_stats=*/true);
            const auto chunks = p.to_json_oaicompat_chat();
            check(chunks.size() == 1, "6b stats set emits 1 heartbeat at n_decoded=" + std::to_string(n));
            if (chunks.size() == 1) {
                const auto & c = chunks.at(0);
                check(c.at("choices").size() == 1, "6b heartbeat has 1 choice");
                check(c.at("choices").at(0).at("finish_reason").is_null(), "6b heartbeat finish_reason is null");
                check(c.at("choices").at(0).at("delta").is_object() && c.at("choices").at(0).at("delta").empty(),
                      "6b heartbeat delta is empty object");
                check(c.contains("timings"), "6b heartbeat attaches timings");
                if (c.contains("timings")) {
                    check(c.at("timings").at("predicted_n").get<size_t>() == n,
                          "6b heartbeat timings.predicted_n matches n_decoded");
                }
            }
        }

        // 6c. non-empty diff on cadence token does not add an extra heartbeat chunk
        {
            auto p = make_partial(8, /*with_stats=*/true);
            common_chat_msg_diff d;
            d.content_delta = "hi";
            p.oaicompat_msg_diffs.push_back(d);
            const auto chunks = p.to_json_oaicompat_chat();
            check(chunks.size() == 1, "6c non-empty diff on cadence emits only 1 chunk");
            if (chunks.size() == 1) {
                check(chunks.at(0).at("choices").at(0).at("delta").at("content") == "hi",
                      "6c chunk carries real content delta");
                check(chunks.at(0).contains("timings"), "6c chunk attaches timings");
            }
        }
    }

    // -------------------------------------------------------------------------
    // 7. Verification Case A (unknown extra param `index=null` on `render`,
    //    followed by valid `path` + `steps`): clean JSON tool call, zero text
    //    mode, and timings heartbeats active while buffering.
    // -------------------------------------------------------------------------
    for (bool filter_tc : {false, true}) {
        const size_t lp = log_pos();
        const std::string case_a =
            "<tool_call>\n"
            "<function=render>\n"
            "<parameter=index>\nnull\n</parameter>\n"
            "<parameter=path>\nindex.html\n</parameter>\n"
            "<parameter=steps>\n[\"click #btn-start\", \"wait 1300\", \"wait 1200\", \"assert_text #statwave WAVE\"]\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto pieces = chunk_pieces(case_a, 3);
        const auto r = run_stream(syn_qfn, pieces, filter_tc, /*with_timings_stats=*/true);
        const std::string tag = std::string("7 Case A (filter=") + (filter_tc ? "1" : "0") + ")";
        check(!r.threw, tag + " no throw: " + r.error);
        check(!r.shrunk_calls, tag + " calls never shrink");
        check(!r.non_suffix_content, tag + " content suffix");
        check(r.final_msg.content.empty(), tag + " content empty");
        check(r.final_msg.tool_calls.size() == 1, tag + " 1 clean tool call");
        if (r.final_msg.tool_calls.size() == 1) {
            check(r.final_msg.tool_calls[0].name == "render", tag + " name == render");
            const auto args = common_json::parse(r.final_msg.tool_calls[0].arguments);
            check(args.contains("index") && args.at("index").is_null(), tag + " index == null");
            check(args.at("path") == "index.html", tag + " path == index.html");
            check(args.at("steps").is_array() && args.at("steps").size() == 4 &&
                  args.at("steps").at(0) == "click #btn-start",
                  tag + " steps array intact");
        }
        // Buffered until </tool_call>: earlier pieces must not emit premature tool calls
        check(r.tool_call_counts.size() > 10 && r.tool_call_counts[r.tool_call_counts.size() / 2] == 0,
              tag + " tool call buffered until closed");
        check(r.heartbeat_chunks > 0, tag + " timings heartbeats active while buffering");
        const std::string lg = log_since(lp);
        check(lg.find("text mode") == std::string::npos, tag + " no text mode logged");
    }

    // -------------------------------------------------------------------------
    // 8. Verification Case B (dot/hyphen in param name + multi-call):
    //    <parameter=game.js> and second valid call both parse cleanly with zero
    //    dropped prefix and zero text mode.
    // -------------------------------------------------------------------------
    for (bool filter_tc : {false, true}) {
        const size_t lp = log_pos();
        const std::string case_b =
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=game.js>\nshowScreen('start')\n</parameter>\n"
            "</function>\n"
            "</tool_call><tool_call>\n"
            "<function=search>\n"
            "<parameter=text>\naddEventListener\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto r = run_stream(syn_qfn, chunk_pieces(case_b, 4), filter_tc, /*with_timings_stats=*/true);
        const std::string tag = std::string("8a Case B (filter=") + (filter_tc ? "1" : "0") + ")";
        check(!r.threw, tag + " no throw: " + r.error);
        check(!r.shrunk_calls, tag + " calls never shrink");
        check(r.final_msg.content.empty(), tag + " content empty");
        check(r.final_msg.tool_calls.size() == 2, tag + " both calls parsed cleanly");
        if (r.final_msg.tool_calls.size() == 2) {
            check(r.final_msg.tool_calls[0].name == "search", tag + " call[0] name == search");
            const auto a0 = common_json::parse(r.final_msg.tool_calls[0].arguments);
            check(a0.at("game.js") == "showScreen('start')", tag + " call[0] dotted param preserved");
            check(r.final_msg.tool_calls[1].name == "search", tag + " call[1] name == search");
            const auto a1 = common_json::parse(r.final_msg.tool_calls[1].arguments);
            check(a1.at("text") == "addEventListener", tag + " call[1] text param preserved");
        }
        const std::string lg = log_since(lp);
        check(lg.find("text mode") == std::string::npos, tag + " no text mode logged");
    }
    {
        // Capture 2 exact shape: <parameter=game.js> twice + hyphenated key
        const size_t lp = log_pos();
        const std::string cap2 =
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=game.js>\nshowScreen('start')\n</parameter>\n"
            "</function>\n"
            "</tool_call><tool_call>\n"
            "<function=search>\n"
            "<parameter=my-file.js>\naddEventListener\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto r = run_stream(syn_qfn, chunk_pieces(cap2, 3), /*filter_tool_calls=*/false);
        check(!r.threw, "8b Capture 2 no throw: " + r.error);
        check(r.final_msg.tool_calls.size() == 2, "8b Capture 2 both calls parsed cleanly");
        if (r.final_msg.tool_calls.size() == 2) {
            const auto a0 = common_json::parse(r.final_msg.tool_calls[0].arguments);
            const auto a1 = common_json::parse(r.final_msg.tool_calls[1].arguments);
            check(a0.at("game.js") == "showScreen('start')", "8b call[0] game.js");
            check(a1.at("my-file.js") == "addEventListener", "8b call[1] my-file.js");
        }
        check(log_since(lp).find("text mode") == std::string::npos, "8b Capture 2 no text mode");
    }

    // -------------------------------------------------------------------------
    // 9. Verification Case C (genuine syntax corruption mid-call):
    //    Flushes the EXACT prefix <tool_call>\n<function=write_file>\n<parameter=path>a.js
    //    with zero lost bytes and ZERO corrupt delta.tool_calls, across AUTO,
    //    REQUIRED, multi-call partial corruption, and unclosed EOF.
    // -------------------------------------------------------------------------
    {
        // 9a. Qwen4 AUTO with <think> prefix + genuine mid-call corruption
        const size_t lp = log_pos();
        const std::string corrupted_call =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>a.js followed by malformed unclosed prose CORRUPT_9A_MARKER";
        const std::string full = "Plan edit.\n</think>\n" + corrupted_call;
        const auto pieces = chunk_pieces(full, 4);
        const auto r = run_stream(syn_qwen4, pieces, /*filter_tool_calls=*/false, /*with_timings_stats=*/true);
        check(!r.threw, "9a Case C (qwen4 AUTO) no throw: " + r.error);
        check(!r.shrunk_calls, "9a Case C calls never shrink");
        check(!r.non_suffix_content, "9a Case C content suffix");
        check(r.final_msg.reasoning_content == "Plan edit.\n", "9a Case C reasoning preserved");
        check(r.final_msg.tool_calls.empty(), "9a Case C zero corrupt tool_calls");
        check(r.tool_call_deltas_emitted == 0, "9a Case C zero corrupt delta.tool_calls emitted");
        check(r.final_msg.content == corrupted_call,
              "9a Case C exact raw prefix flushed with zero lost chars (got: '" + r.final_msg.content + "')");
        check(r.joined_content_deltas == corrupted_call, "9a Case C live deltas equal exact raw call");
        const std::string lg = log_since(lp);
        check(count_occurrences(lg, "text mode") == 1, "9a Case C logs text mode once");
        check(lg.find("CORRUPT_9A_MARKER") == std::string::npos, "9a Case C no model text in log");
    }
    {
        // 9b. Qwen4 REQUIRED with <think> prefix + genuine mid-call corruption (hits partial hard fail)
        const size_t lp = log_pos();
        const auto syn_qwen4_req = make_syntax(qwen4_t.get(), /*enable_thinking=*/true, COMMON_CHAT_TOOL_CHOICE_REQUIRED);
        const std::string corrupted_call =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>a.js followed by malformed unclosed prose CORRUPT_9B_MARKER";
        const std::string full = "Need edit.\n</think>\n" + corrupted_call;
        const auto pieces = chunk_pieces(full, 4);
        const auto r = run_stream(syn_qwen4_req, pieces, /*filter_tool_calls=*/false);
        check(!r.threw, "9b Case C (qwen4 REQUIRED) no throw: " + r.error);
        check(!r.shrunk_calls, "9b Case C calls never shrink");
        check(!r.non_suffix_content, "9b Case C content suffix");
        check(r.final_msg.reasoning_content == "Need edit.\n", "9b Case C reasoning preserved");
        check(r.final_msg.tool_calls.empty(), "9b Case C zero corrupt tool_calls");
        check(r.tool_call_deltas_emitted == 0, "9b Case C zero corrupt delta.tool_calls emitted");
        check(r.final_msg.content == corrupted_call,
              "9b Case C exact raw prefix flushed with zero lost chars (got: '" + r.final_msg.content + "')");
        check(r.joined_content_deltas == corrupted_call, "9b Case C live deltas equal exact raw call");
        const std::string lg = log_since(lp);
        check(count_occurrences(lg, "text mode") == 1, "9b Case C logs text mode once");
        check(lg.find("CORRUPT_9B_MARKER") == std::string::npos, "9b Case C no model text in log");
    }
    {
        // 9c. Qwen3.8 Flash-Next AUTO with NO prefix + genuine mid-call corruption
        const size_t lp = log_pos();
        const std::string corrupted_call =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>a.js followed by malformed unclosed prose CORRUPT_9C_MARKER";
        const auto pieces = chunk_pieces(corrupted_call, 3);
        const auto r = run_stream(syn_qfn, pieces, /*filter_tool_calls=*/false);
        check(!r.threw, "9c Case C (qfn no prefix) no throw: " + r.error);
        check(!r.non_suffix_content, "9c Case C content suffix");
        check(r.final_msg.tool_calls.empty(), "9c Case C zero corrupt tool_calls");
        check(r.tool_call_deltas_emitted == 0, "9c Case C zero corrupt delta.tool_calls emitted");
        check(r.final_msg.content == corrupted_call,
              "9c Case C exact raw prefix flushed (got: '" + r.final_msg.content + "')");
        check(r.joined_content_deltas == corrupted_call, "9c Case C live deltas exact");
        check(count_occurrences(log_since(lp), "text mode") == 1, "9c Case C logs text mode once");
    }
    {
        // 9d. Multi-call: Call #0 cleanly closed, Call #1 hits mid-call corruption ->
        //     Call #0 preserved cleanly in tool_calls, Call #1 NEVER emitted in tool_calls
        //     and flushed verbatim from its <tool_call> opener into delta.content.
        const size_t lp = log_pos();
        const std::string call0 =
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=text>\nhello\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const std::string call1_bad =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>a.js malformed tail CORRUPT_9D_MARKER";
        const auto r = run_stream(syn_qfn, chunk_pieces(call0 + call1_bad, 4), /*filter_tool_calls=*/false);
        check(!r.threw, "9d multi-call partial corrupt no throw: " + r.error);
        check(!r.shrunk_calls, "9d calls never shrink");
        check(!r.non_suffix_content, "9d content suffix");
        check(r.final_msg.tool_calls.size() == 1, "9d call[0] kept, corrupted call[1] never emitted");
        if (r.final_msg.tool_calls.size() == 1) {
            check(r.final_msg.tool_calls[0].name == "search", "9d call[0] == search");
            const auto a0 = common_json::parse(r.final_msg.tool_calls[0].arguments);
            check(a0.at("text") == "hello", "9d call[0] args exact");
        }
        check(r.final_msg.content == call1_bad,
              "9d corrupted call[1] flushed verbatim from <tool_call> (got: '" + r.final_msg.content + "')");
        check(r.joined_content_deltas == call1_bad, "9d live deltas match call[1] verbatim");
        check(count_occurrences(log_since(lp), "text mode") == 1, "9d logs text mode once");
    }
    {
        // 9e. Truncated/unclosed tool call hitting EOF without closing tags ->
        //     zero corrupt tool_calls and entire raw prefix flushed into content at EOF.
        const size_t lp = log_pos();
        const std::string unclosed =
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\na.js\n</parameter>\n"
            "<parameter=content>\npartial body EOF_9E_MARKER";
        const auto r = run_stream(syn_qfn, chunk_pieces(unclosed, 4), /*filter_tool_calls=*/false, /*with_timings_stats=*/true);
        check(!r.threw, "9e unclosed EOF no throw: " + r.error);
        check(!r.non_suffix_content, "9e content suffix");
        check(r.final_msg.tool_calls.empty(), "9e zero corrupt tool_calls at EOF");
        check(r.tool_call_deltas_emitted == 0, "9e zero corrupt delta.tool_calls emitted");
        check(r.final_msg.content == unclosed,
              "9e entire unclosed raw call flushed at EOF (got: '" + r.final_msg.content + "')");
        check(r.joined_content_deltas == unclosed, "9e live+final deltas equal raw call");
        check(r.heartbeat_chunks > 0, "9e heartbeats fired while buffering");
        check(count_occurrences(log_since(lp), "text mode") == 1, "9e logs text mode once");
    }

    common_log_set_file(common_log_main(), nullptr);
    std::filesystem::remove(log_path);

    if (g_fail) {
        std::fprintf(stderr, "chat_text_mode_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("chat_text_mode_test: ALL PASSED\n");
    return 0;
}
