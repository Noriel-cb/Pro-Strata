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

common_chat_parser_params make_syntax(const common_chat_templates * tmpls, bool enable_thinking) {
    common_chat_templates_inputs in;
    common_chat_msg u;
    u.role = "user";
    u.content = "Do the edit";
    in.messages = {u};
    in.use_jinja = true;
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    in.enable_thinking = enable_thinking;
    in.parallel_tool_calls = true;
    in.tools = make_tools();
    in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;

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
    bool threw = false;
    std::string error;
    bool non_suffix_content = false;
    bool shrunk_calls = false;
};

StreamRun run_stream(const common_chat_parser_params & syntax,
                     const std::vector<std::string> & pieces,
                     bool filter_tool_calls = true) {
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
            const auto chunks = partial.to_json_oaicompat_chat();
            r.chunks_per_piece.push_back(chunks.size());

            for (const auto & d : diffs) {
                if (!d.content_delta.empty()) {
                    r.joined_content_deltas += d.content_delta;
                    acc_content += d.content_delta;
                }
                if (!d.reasoning_content_delta.empty()) {
                    r.joined_reasoning_deltas += d.reasoning_content_delta;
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
    // 2. Unknown parameter between path and content (Trigger a: re-read drops call).
    //    After fix: content carries every later piece live, final has cut call + content,
    //    >= 1 chunk per piece after switch, one log line with no model text.
    // -------------------------------------------------------------------------
    {
        const size_t lp = log_pos();
        const std::string secret_marker = "SECRET_MARKER_UNKNOWN_PARAM_7741";
        const std::string bad_param =
            "Thinking.\n</think>\n"
            "<tool_call>\n"
            "<function=write_file>\n"
            "<parameter=path>\nsrc/main.cpp\n</parameter>\n"
            "<parameter=bogus_flag>\nyes\n</parameter>\n"
            "<parameter=content>\n" + secret_marker + " rest of file\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        const auto pieces = chunk_pieces(bad_param, 4);
        const auto r = run_stream(syn_qwen4, pieces);
        check(!r.threw, "2 unknown-param no throw: " + r.error);
        check(!r.shrunk_calls, "2 unknown-param calls never shrink");
        check(!r.non_suffix_content, "2 unknown-param content deltas are suffixes");
        check(r.final_msg.tool_calls.size() == 1, "2 unknown-param keeps streamed cut call");
        check(r.final_msg.content.find(secret_marker) != std::string::npos,
              "2 unknown-param final content contains text after drop");
        check(r.joined_content_deltas.find(secret_marker) != std::string::npos,
              "2 unknown-param live content deltas contain text after drop");
        // Every piece in the second half (well after switch) must emit >= 1 chunk
        size_t zero_tail_chunks = 0;
        for (size_t i = pieces.size() / 2; i < pieces.size(); ++i) {
            if (r.chunks_per_piece[i] == 0) ++zero_tail_chunks;
        }
        check(zero_tail_chunks == 0, "2 unknown-param every piece after switch emits >= 1 chunk");
        const std::string lg = log_since(lp);
        check(count_occurrences(lg, "text mode") == 1, "2 unknown-param logs text mode once (got: " + lg + ")");
        check(lg.find(secret_marker) == std::string::npos, "2 unknown-param log has no model text");
        check(lg.find("bogus_flag") == std::string::npos, "2 unknown-param log has no param name from model text");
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

    common_log_set_file(common_log_main(), nullptr);
    std::filesystem::remove(log_path);

    if (g_fail) {
        std::fprintf(stderr, "chat_text_mode_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("chat_text_mode_test: ALL PASSED\n");
    return 0;
}
