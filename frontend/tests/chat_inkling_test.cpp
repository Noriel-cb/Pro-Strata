// frontend/tests/chat_inkling_test.cpp - unit test for frontend/chat-inkling.cpp PEG parser.
// Verifies normal Inkling blocks, malformed fallback blocks before valid tool calls (handoff repro),
// path-only recovery for read-only single-param tools and read_file path[:from-to], write/exec safety
// refusals, incremental streaming, required tool_choice, and non-Inkling parser isolation.
#include "chat.h"
#include "json.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using json = common_json;

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

common_chat_templates_ptr make_inkling_templates() {
    // Minimal Jinja template containing Inkling's signature tokens (<|message_user|> + <|content_image|>)
    const std::string tmpl =
        "{%- for m in messages -%}"
        "{%- if m.role == 'user' -%}<|message_user|><|content_text|>{{ m.content }}<|end_message|>{%- endif -%}"
        "{%- if m.role == 'system' -%}<|message_system|><|content_image|>{{ m.content }}<|end_message|>{%- endif -%}"
        "{%- endfor -%}";
    return common_chat_templates_init(nullptr, tmpl);
}

// Mirrors PROMPIT's LOOP_TOOLS schemas (including optional-only `list`, `read_file` with optional from/to,
// single-param read-only tools `outline`/`search`/`skill`/`view`, and mutating/exec tools that must never
// be recovered from bare text).
std::vector<common_chat_tool> make_tools() {
    return {
        {"list", "List a folder", R"({"type":"object","properties":{"path":{"type":"string"}}})"},
        {"read_file", "Read a file", R"({"type":"object","properties":{"path":{"type":"string"},"from":{"type":"integer"},"to":{"type":"integer"}},"required":["path"]})"},
        {"outline", "Outline declarations", R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})"},
        {"search", "Find text", R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"]})"},
        {"skill", "Load skill", R"({"type":"object","properties":{"name":{"type":"string"}},"required":["name"]})"},
        {"view", "Attach image", R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})"},
        {"write_file", "Write a file", R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]})"},
        {"patch_lines", "Patch lines", R"({"type":"object","properties":{"path":{"type":"string"},"from":{"type":"integer"},"to":{"type":"integer"},"content":{"type":"string"}},"required":["path","from","to","content"]})"},
        {"delete", "Delete a file", R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})"},
        {"sandbox", "Run a script", R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})"},
        {"tool", "Run registered tool", R"({"type":"object","properties":{"name":{"type":"string"},"args":{"type":"string"}},"required":["name"]})"},
    };
}

common_chat_params apply_inkling(const common_chat_templates * tmpls,
                                 bool with_tools,
                                 common_chat_tool_choice choice = COMMON_CHAT_TOOL_CHOICE_AUTO,
                                 bool parallel = true) {
    common_chat_templates_inputs in;
    common_chat_msg u;
    u.role = "user";
    u.content = "Check the project";
    in.messages = {u};
    in.use_jinja = true;
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    in.enable_thinking = true;
    in.parallel_tool_calls = parallel;
    if (with_tools) {
        in.tools = make_tools();
        in.tool_choice = choice;
    } else {
        in.tool_choice = COMMON_CHAT_TOOL_CHOICE_NONE;
    }
    return common_chat_templates_apply(tmpls, in);
}

common_chat_parser_params make_syntax(const common_chat_templates * tmpls,
                                      bool with_tools,
                                      common_chat_tool_choice choice = COMMON_CHAT_TOOL_CHOICE_AUTO,
                                      bool parallel = true) {
    const common_chat_params params = apply_inkling(tmpls, with_tools, choice, parallel);
    check(params.format == COMMON_CHAT_FORMAT_PEG_NATIVE, "inkling format is PEG_NATIVE");
    check(!params.parser.empty(), "inkling parser serialized");

    common_chat_parser_params syntax(params);
    syntax.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    syntax.parse_tool_calls = with_tools && choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    syntax.parser.load(params.parser);
    return syntax;
}

bool parse_json_args(const std::string & raw, json & out) {
    try {
        out = json::parse(raw);
        return out.is_object();
    } catch (...) {
        return false;
    }
}

void test_handoff_malformed_before_tool(const common_chat_templates * tmpls) {
    const auto syntax = make_syntax(tmpls, true, COMMON_CHAT_TOOL_CHOICE_AUTO, true);
    const std::string output =
        "<|message_model|><|content_thinking|>Let me look at the project folder first.<|end_message|>"
        "<|message_model|>list\n.<|end_message|>"
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"HANDOFF.md\"}}<|end_message|>"
        "<|content_model_end_sampling|>";

    const common_chat_msg msg = common_chat_parse(output, false, syntax);
    check(msg.reasoning_content == "Let me look at the project folder first.",
          "handoff: thinking preserved");
    check(msg.content.empty(),
          "handoff: recovered bare list block not leaked into content");
    check(msg.tool_calls.size() == 2,
          "handoff: both bare list and valid JSON read_file tool calls recovered");
    if (msg.tool_calls.size() == 2) {
        json a0, a1;
        check(msg.tool_calls[0].name == "list", "handoff: tool[0] name is list");
        check(parse_json_args(msg.tool_calls[0].arguments, a0) && a0.size() == 1 && a0.value("path", "") == ".",
              "handoff: tool[0] args == {\"path\":\".\"}");
        check(msg.tool_calls[1].name == "read_file", "handoff: tool[1] name is read_file");
        check(parse_json_args(msg.tool_calls[1].arguments, a1) && a1.value("path", "") == "HANDOFF.md",
              "handoff: tool[1] args contain HANDOFF.md");
    }

    // Incremental streaming check: ensure valid tool call streams BEFORE <|end_message|> arrives
    const size_t mid_tool = output.find("HANDOFF");
    check(mid_tool != std::string::npos, "handoff: mid_tool offset valid");
    if (mid_tool != std::string::npos) {
        const std::string partial = output.substr(0, mid_tool + 7);
        const common_chat_msg pmsg = common_chat_parse(partial, true, syntax);
        check(pmsg.reasoning_content == "Let me look at the project folder first.",
              "handoff-stream: thinking preserved");
        check(pmsg.content.empty(),
              "handoff-stream: bare list recovered without content leak");
        check(pmsg.tool_calls.size() == 2 &&
              pmsg.tool_calls[0].name == "list" &&
              pmsg.tool_calls[1].name == "read_file",
              "handoff-stream: bare list and streaming read_file both present before end_message");
    }
}

void test_screenshot_bare_path_recovery(const common_chat_templates * tmpls) {
    const auto syntax = make_syntax(tmpls, true, COMMON_CHAT_TOOL_CHOICE_AUTO, true);

    // Case A: text + bare list with subdirectory path (exact screenshot case)
    {
        const std::string output =
            "<|message_model|><|content_text|>Let me check the current render state and the ship file.<|end_message|>"
            "<|message_model|>list\n.prompit_run/render<|end_message|>";
        const common_chat_msg msg = common_chat_parse(output, false, syntax);
        check(msg.content == "Let me check the current render state and the ship file.",
              "screenshot-list: text preserved");
        check(msg.tool_calls.size() == 1, "screenshot-list: 1 tool call recovered");
        if (msg.tool_calls.size() == 1) {
            json a;
            check(msg.tool_calls[0].name == "list", "screenshot-list: tool is list");
            check(parse_json_args(msg.tool_calls[0].arguments, a) &&
                  a.size() == 1 && a.value("path", "") == ".prompit_run/render",
                  "screenshot-list: args == {\"path\":\".prompit_run/render\"}");
        }
    }

    // Case B: multiple bare read_file spans + whole-file read_file + outline (exact screenshot cases)
    {
        const std::string output =
            "<|message_model|><|content_thinking|>Inspecting render code.<|end_message|>"
            "<|message_model|>read_file\njs/main.js:147-192<|end_message|>"
            "<|message_model|>read_file\njs/water.js:61-159<|end_message|>"
            "<|message_model|>read_file\njs/main.js<|end_message|>"
            "<|message_model|>outline\njs/main.js<|end_message|>"
            "<|message_model|>search\ncreateWater<|end_message|>";
        const common_chat_msg msg = common_chat_parse(output, false, syntax);
        check(msg.reasoning_content == "Inspecting render code.", "screenshot-read: thinking preserved");
        check(msg.content.empty(), "screenshot-read: no bare text leaked into content");
        check(msg.tool_calls.size() == 5, "screenshot-read: all 5 bare calls recovered");
        if (msg.tool_calls.size() == 5) {
            json a0, a1, a2, a3, a4;
            check(msg.tool_calls[0].name == "read_file" && parse_json_args(msg.tool_calls[0].arguments, a0) &&
                  a0.value("path", "") == "js/main.js" &&
                  a0.contains("from") && a0["from"].is_number_integer() && a0["from"].get<int>() == 147 &&
                  a0.contains("to") && a0["to"].is_number_integer() && a0["to"].get<int>() == 192,
                  "screenshot-read: read_file js/main.js:147-192 mapped to {path,from,to}");
            check(msg.tool_calls[1].name == "read_file" && parse_json_args(msg.tool_calls[1].arguments, a1) &&
                  a1.value("path", "") == "js/water.js" &&
                  a1.value("from", 0) == 61 && a1.value("to", 0) == 159,
                  "screenshot-read: read_file js/water.js:61-159 mapped to {path,from,to}");
            check(msg.tool_calls[2].name == "read_file" && parse_json_args(msg.tool_calls[2].arguments, a2) &&
                  a2.size() == 1 && a2.value("path", "") == "js/main.js",
                  "screenshot-read: read_file js/main.js mapped to {path}");
            check(msg.tool_calls[3].name == "outline" && parse_json_args(msg.tool_calls[3].arguments, a3) &&
                  a3.size() == 1 && a3.value("path", "") == "js/main.js",
                  "screenshot-read: outline js/main.js mapped to {path}");
            check(msg.tool_calls[4].name == "search" && parse_json_args(msg.tool_calls[4].arguments, a4) &&
                  a4.size() == 1 && a4.value("text", "") == "createWater",
                  "screenshot-read: search createWater mapped to {text}");
        }
    }

    // Case C: Windows drive letter paths with and without span + CRLF/trailing newline
    {
        const std::string output =
            "<|message_model|>read_file\r\nC:\\proj\\main.js:10-20\r\n<|end_message|>"
            "<|message_model|>read_file\nC:\\proj\\main.js\n<|end_message|>";
        const common_chat_msg msg = common_chat_parse(output, false, syntax);
        check(msg.content.empty(), "winpath: no content leak");
        check(msg.tool_calls.size() == 2, "winpath: both read_file calls recovered");
        if (msg.tool_calls.size() == 2) {
            json a0, a1;
            check(parse_json_args(msg.tool_calls[0].arguments, a0) &&
                  a0.value("path", "") == "C:\\proj\\main.js" &&
                  a0.value("from", 0) == 10 && a0.value("to", 0) == 20,
                  "winpath: C:\\proj\\main.js:10-20 preserves drive letter and span");
            check(parse_json_args(msg.tool_calls[1].arguments, a1) &&
                  a1.size() == 1 && a1.value("path", "") == "C:\\proj\\main.js",
                  "winpath: C:\\proj\\main.js preserves drive letter without span");
        }
    }

    // Case D: partial streaming of a bare block before <|end_message|> must not leak premature content or tool calls
    {
        const std::string partial =
            "<|message_model|><|content_thinking|>Think<|end_message|>"
            "<|message_model|>read_file\njs/main.js:147-192";
        const common_chat_msg pmsg = common_chat_parse(partial, true, syntax);
        check(pmsg.reasoning_content == "Think", "bare-partial: thinking preserved");
        check(pmsg.content.empty(), "bare-partial: incomplete bare block does not leak into content");
        check(pmsg.tool_calls.empty(), "bare-partial: incomplete bare block waits for end_message");
    }
}

void test_safety_and_fallback_blocks(const common_chat_templates * tmpls) {
    const auto syntax = make_syntax(tmpls, true, COMMON_CHAT_TOOL_CHOICE_AUTO, true);
    const std::string output =
        "<|message_model|><|content_thinking|>Testing refusals.<|end_message|>"
        "<|message_model|>write_file\nfoo.js<|end_message|>"
        "<|message_model|>delete\nfoo.js<|end_message|>"
        "<|message_model|>sandbox\nrun.js<|end_message|>"
        "<|message_model|>patch_lines\nfoo.js<|end_message|>"
        "<|message_model|>tool\nmy_tool<|end_message|>"
        "<|message_model|>list\n```<|end_message|>"
        "<|message_model|>read_file\njs/main.js\nextra line<|end_message|>"
        "<|message_model|>unknown_tool\nfoo<|end_message|>"
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"HANDOFF.md\"}}<|end_message|>";

    const common_chat_msg msg = common_chat_parse(output, false, syntax);
    check(msg.reasoning_content == "Testing refusals.", "safety: thinking preserved");
    check(msg.content.find("write_file\nfoo.js") != std::string::npos, "safety: write_file fell back to content");
    check(msg.content.find("delete\nfoo.js") != std::string::npos, "safety: delete fell back to content");
    check(msg.content.find("sandbox\nrun.js") != std::string::npos, "safety: sandbox fell back to content");
    check(msg.content.find("patch_lines\nfoo.js") != std::string::npos, "safety: patch_lines fell back to content");
    check(msg.content.find("tool\nmy_tool") != std::string::npos, "safety: 2-prop tool fell back to content");
    check(msg.content.find("list\n```") != std::string::npos, "safety: markdown fence fell back to content");
    check(msg.content.find("read_file\njs/main.js\nextra line") != std::string::npos, "safety: multiline fell back to content");
    check(msg.content.find("unknown_tool\nfoo") != std::string::npos, "safety: unknown tool fell back to content");
    check(msg.tool_calls.size() == 1, "safety: ONLY the valid JSON read_file call was emitted");
    if (msg.tool_calls.size() == 1) {
        check(msg.tool_calls[0].name == "read_file", "safety: trailing valid tool is read_file");
        check(msg.tool_calls[0].arguments.find("HANDOFF.md") != std::string::npos, "safety: trailing valid tool path is HANDOFF.md");
    }
}

void test_multiple_tools_after_malformed(const common_chat_templates * tmpls) {
    const auto syntax = make_syntax(tmpls, true, COMMON_CHAT_TOOL_CHOICE_AUTO, true);
    const std::string output =
        "<|message_model|><|content_thinking|>Inspecting<|end_message|>"
        "<|message_model|>bad_tool<|content_invoke_tool_json|>{\"name\":\"bad_tool\",\"args\":{}}<|end_message|>"
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"a.txt\"}}<|end_message|>"
        "<|message_model|>write_file<|content_invoke_tool_json|>{\"name\":\"write_file\",\"args\":{\"path\":\"b.txt\",\"content\":\"ok\"}}<|end_message|>";

    const common_chat_msg msg = common_chat_parse(output, false, syntax);
    check(msg.reasoning_content == "Inspecting", "multi: thinking preserved");
    check(msg.content.find("bad_tool") != std::string::npos, "multi: unknown tool block emitted as content");
    check(msg.tool_calls.size() == 2, "multi: both read_file and write_file parsed");
    if (msg.tool_calls.size() == 2) {
        check(msg.tool_calls[0].name == "read_file", "multi: first tool is read_file");
        check(msg.tool_calls[1].name == "write_file", "multi: second tool is write_file");
    }
}

void test_normal_blocks_unchanged(const common_chat_templates * tmpls) {
    const common_chat_params params = apply_inkling(tmpls, true, COMMON_CHAT_TOOL_CHOICE_AUTO, true);
    // Lazy grammar must only govern real JSON tool-calls, never bare fallback forms
    check(params.grammar_lazy, "normal: AUTO grammar remains lazy");
    check(params.grammar.find("inkling-bare-tool") == std::string::npos &&
          params.grammar.find("bare-tool") == std::string::npos,
          "normal: lazy GBNF grammar does not include bare-tool rules");

    const auto syntax = make_syntax(tmpls, true, COMMON_CHAT_TOOL_CHOICE_AUTO, true);
    const std::string output =
        "<|message_model|><|content_thinking|>Plan<|end_message|>"
        "<|message_model|><|content_text|>Checking now.<|end_message|>"
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"README.md\"}}<|end_message|>";

    const common_chat_msg msg = common_chat_parse(output, false, syntax);
    check(msg.reasoning_content == "Plan", "normal: thinking preserved");
    check(msg.content == "Checking now.", "normal: text exact");
    check(msg.tool_calls.size() == 1 && msg.tool_calls[0].name == "read_file", "normal: read_file parsed");
}

void test_no_tools_malformed(const common_chat_templates * tmpls) {
    const auto syntax = make_syntax(tmpls, false);
    const std::string output =
        "<|message_model|><|content_thinking|>Think<|end_message|>"
        "<|message_model|>list\n.<|end_message|>"
        "<|message_model|><|content_text|>Final answer.<|end_message|>";

    const common_chat_msg msg = common_chat_parse(output, false, syntax);
    check(msg.reasoning_content == "Think", "notools: thinking preserved");
    check(msg.tool_calls.empty(), "notools: no tool call emitted when tools disabled");
    check(msg.content.find("list\n.") != std::string::npos, "notools: malformed emitted as content");
    check(msg.content.find("Final answer.") != std::string::npos, "notools: trailing text preserved");
}

void test_required_tool_after_malformed(const common_chat_templates * tmpls) {
    const auto syntax = make_syntax(tmpls, true, COMMON_CHAT_TOOL_CHOICE_REQUIRED, true);
    const std::string output =
        "<|message_model|>unknown_junk\nfoo<|end_message|>"
        "<|message_model|>list\n.<|end_message|>"
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"HANDOFF.md\"}}<|end_message|>";

    const common_chat_msg msg = common_chat_parse(output, false, syntax);
    check(msg.content.find("unknown_junk\nfoo") != std::string::npos, "required: unrecoverable block emitted as content");
    check(msg.tool_calls.size() == 2, "required: bare list and valid read_file both parsed");
    if (msg.tool_calls.size() == 2) {
        check(msg.tool_calls[0].name == "list", "required: first tool is list");
        check(msg.tool_calls[1].name == "read_file", "required: second tool is read_file");
    }
}

void test_byte_by_byte_streaming(const common_chat_templates * tmpls) {
    const auto syntax = make_syntax(tmpls, true, COMMON_CHAT_TOOL_CHOICE_AUTO, true);
    const std::string handoff =
        "<|message_model|><|content_thinking|>Let me look at the project folder first.<|end_message|>"
        "<|message_model|>list\n.<|end_message|>"
        "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"HANDOFF.md\"}}<|end_message|>"
        "<|content_model_end_sampling|>";
    for (size_t i = 1; i <= handoff.size(); ++i) {
        const common_chat_msg p = common_chat_parse(handoff.substr(0, i), true, syntax);
        check(p.content.empty(), "byte-stream-handoff: never leaks bare list or JSON tool into content");
    }

    const std::string safety =
        "<|message_model|>write_file\nfoo.js<|end_message|>"
        "<|message_model|>delete\nbar.js<|end_message|>"
        "<|message_model|>read_file\njs/main.js:147-192<|end_message|>";
    for (size_t i = 1; i <= safety.size(); ++i) {
        const common_chat_msg p = common_chat_parse(safety.substr(0, i), true, syntax);
        for (const auto & tc : p.tool_calls) {
            check(tc.name != "write_file" && tc.name != "delete",
                  "byte-stream-safety: never emits write_file or delete from bare text");
        }
        check(p.content.find("read_file\njs/main.js") == std::string::npos,
              "byte-stream-safety: never leaks bare read_file into content");
    }
}

void test_other_model_family_unchanged() {
    // 1. Non-Inkling generic template (ChatML)
    const std::string chatml_tmpl =
        "{%- for m in messages -%}"
        "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
    auto tmpls = common_chat_templates_init(nullptr, chatml_tmpl);
    check(tmpls != nullptr, "other-family: chatml templates initialized");
    if (tmpls) {
        common_chat_templates_inputs in;
        common_chat_msg u;
        u.role = "user";
        u.content = "Hi";
        in.messages = {u};
        in.use_jinja = true;
        in.tools = make_tools();
        in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;

        const common_chat_params params = common_chat_templates_apply(tmpls.get(), in);
        common_chat_parser_params syntax(params);
        if (!params.parser.empty()) {
            syntax.parser.load(params.parser);
            check(!syntax.parser.has_rule("inkling-root"), "other-family: chatml parser does not carry inkling-root");
        }
        const common_chat_msg msg = common_chat_parse("Hello from another model.", false, syntax);
        check(msg.content == "Hello from another model.", "other-family: chatml plain content unchanged");
        check(msg.tool_calls.empty(), "other-family: chatml no stray tool calls");
    }

    // 2. Non-Inkling PEG template (Gemma 4)
    const std::string gemma4_tmpl =
        "{#- OpenAI Chat Completions: minimal Gemma 4 test template -#}"
        "{%- set tc = '<|tool_call>call:' -%}"
        "{%- for m in messages -%}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|turn>model\n{% endif %}";
    auto g4 = common_chat_templates_init(nullptr, gemma4_tmpl);
    check(g4 != nullptr, "other-family: gemma4 templates initialized");
    if (g4) {
        common_chat_templates_inputs in;
        common_chat_msg u;
        u.role = "user";
        u.content = "Read file";
        in.messages = {u};
        in.use_jinja = true;
        in.enable_thinking = true;
        in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        in.tools = make_tools();
        in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;

        const common_chat_params params = common_chat_templates_apply(g4.get(), in);
        check(params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4, "other-family: gemma4 format is PEG_GEMMA4");
        common_chat_parser_params syntax(params);
        syntax.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        syntax.parse_tool_calls = true;
        syntax.parser.load(params.parser);
        check(!syntax.parser.has_rule("inkling-root"), "other-family: gemma4 parser does not carry inkling-root");

        const std::string g4_out =
            "<|channel>thought\nChecking.<channel|>"
            "Reading now."
            "<|tool_call>call:read_file{path:<|\"|>HANDOFF.md<|\"|>}<tool_call|>";
        const common_chat_msg msg = common_chat_parse(g4_out, false, syntax);
        check(msg.reasoning_content == "Checking.", "other-family: gemma4 thinking unchanged");
        check(msg.content == "Reading now.", "other-family: gemma4 text unchanged");
        check(msg.tool_calls.size() == 1 && msg.tool_calls[0].name == "read_file" &&
              msg.tool_calls[0].arguments.find("HANDOFF.md") != std::string::npos,
              "other-family: gemma4 tool call unchanged");
    }
}

}  // namespace

int main() {
    auto tmpls = make_inkling_templates();
    if (!tmpls) {
        std::fprintf(stderr, "FAIL: common_chat_templates_init returned null\n");
        return 1;
    }
    test_handoff_malformed_before_tool(tmpls.get());
    test_screenshot_bare_path_recovery(tmpls.get());
    test_safety_and_fallback_blocks(tmpls.get());
    test_multiple_tools_after_malformed(tmpls.get());
    test_normal_blocks_unchanged(tmpls.get());
    test_no_tools_malformed(tmpls.get());
    test_required_tool_after_malformed(tmpls.get());
    test_byte_by_byte_streaming(tmpls.get());
    test_other_model_family_unchanged();
    if (g_fail) {
        std::printf("chat_inkling_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("chat_inkling_test: ALL PASSED\n");
    return 0;
}
