// frontend/chat-inkling.cpp - Inkling 1 and 2's chat format for the front end's llama.cpp: llama-common, built with
// frontend/chat.cpp, whose template dispatch calls it.  From llama.cpp (MIT, the ggml authors): ggml-org/llama.cpp
// commit 4ddf2b9470, "chat : implement inkling parser" (PR 32381), common/parsers/inkling.cpp, adapted to the
// submodule's older tree: the prompt is one string, so inkling_split_media (which needs the prompt's parts) is not
// here and an image is not given a block of its own (text only); the parser is built into a local and saved into
// data.parser; foreach_function's callback takes only the tool, so the index is counted.
#include "parsers/parsers.h"

#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr const char * INKLING_BARE_TOOL_TAG_PREFIX = "inkling-bare-tool:";

// Split a tool name into lowercase word tokens on non-alphanumeric separators and camelCase transitions.
std::vector<std::string> tokenize_tool_name(const std::string & name) {
    std::vector<std::string> tokens;
    std::string cur;
    for (size_t i = 0; i < name.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(name[i]);
        if (!std::isalnum(ch)) {
            if (!cur.empty()) {
                tokens.push_back(std::move(cur));
                cur.clear();
            }
            continue;
        }
        if (std::isupper(ch) && !cur.empty() && std::islower(static_cast<unsigned char>(name[i - 1]))) {
            tokens.push_back(std::move(cur));
            cur.clear();
        }
        cur.push_back(static_cast<char>(std::tolower(ch)));
    }
    if (!cur.empty()) {
        tokens.push_back(std::move(cur));
    }
    return tokens;
}

// Never synthesize bare arguments for tools that write, delete, move, copy, or execute code.
bool is_mutating_or_exec_tool_name(const std::string & name) {
    static const char * const kBlocked[] = {
        "write", "delete", "del", "remove", "rm", "unlink", "patch", "edit", "modify", "update",
        "create", "mkdir", "rmdir", "move", "mv", "rename", "copy", "cp", "exec", "execute",
        "run", "shell", "bash", "cmd", "sandbox", "eval", "apply", "save", "put", "post",
        "set", "make", "transcribe", "kill", "drop", "truncate", "append", "insert", "replace",
        "commit", "push", "install", "format", "chmod", "chown", "sudo",
    };
    const auto tokens = tokenize_tool_name(name);
    for (const auto & tok : tokens) {
        for (const char * blocked : kBlocked) {
            if (tok == blocked) {
                return true;
            }
        }
    }
    return false;
}

struct inkling_bare_tool_spec {
    std::string param_name;
    bool supports_span = false;
};

// Path-only recovery eligibility:
//  1) Non-writing / non-executing tool name.
//  2) Either a single string property (required = [param] or omitted/empty, e.g. list / outline / search / view),
//     OR read_file-style schema with required string `path` and optional integer `from` and `to` (path[:from-to]).
bool classify_bare_tool(const std::string & name, const json & function, inkling_bare_tool_spec & out) {
    if (is_mutating_or_exec_tool_name(name)) {
        return false;
    }
    if (!function.contains("parameters") || !function.at("parameters").is_object()) {
        return false;
    }
    const auto & params = function.at("parameters");
    if (!params.contains("properties") || !params.at("properties").is_object()) {
        return false;
    }
    const auto & props = params.at("properties");

    std::vector<std::string> required;
    if (params.contains("required")) {
        if (!params.at("required").is_array()) {
            return false;
        }
        for (const auto & r : params.at("required")) {
            if (!r.is_string()) {
                return false;
            }
            required.push_back(r.get<std::string>());
        }
    }

    // Case 1: single string property (required = [prop] or omitted/empty, such as `list` or `outline`).
    if (props.size() == 1) {
        const auto it = props.begin();
        const std::string prop_name = it.key();
        const auto & prop_schema = it.value();
        if (!prop_schema.is_object() || prop_schema.value("type", "") != "string") {
            return false;
        }
        if (required.empty() || (required.size() == 1 && required[0] == prop_name)) {
            out.param_name = prop_name;
            out.supports_span = false;
            return true;
        }
        return false;
    }

    // Case 2: read_file-style schema: required string `path` + optional integer `from` and `to`.
    if (props.size() == 3 && props.contains("path") && props.contains("from") && props.contains("to")) {
        const auto & path_s = props.at("path");
        const auto & from_s = props.at("from");
        const auto & to_s   = props.at("to");
        const auto is_int_type = [](const json & s) {
            if (!s.is_object()) {
                return false;
            }
            const std::string t = s.value("type", "");
            return t == "integer" || t == "number";
        };
        if (path_s.is_object() && path_s.value("type", "") == "string" &&
            is_int_type(from_s) && is_int_type(to_s) &&
            required.size() == 1 && required[0] == "path") {
            out.param_name = "path";
            out.supports_span = true;
            return true;
        }
    }

    return false;
}

std::string_view trim_ascii_hws(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r')) {
        sv.remove_suffix(1);
    }
    return sv;
}

bool parse_positive_int64(std::string_view sv, int64_t & out) {
    if (sv.empty()) {
        return false;
    }
    int64_t val = 0;
    for (char c : sv) {
        if (c < '0' || c > '9') {
            return false;
        }
        const int digit = c - '0';
        if (val > (std::numeric_limits<int64_t>::max() - digit) / 10) {
            return false;
        }
        val = val * 10 + digit;
    }
    if (val < 1) {
        return false;
    }
    out = val;
    return true;
}

// Parse trailing ":from-to" (1-based inclusive line span) from a path while preserving Windows drive letters (e.g. C:\a.js:10-20).
bool split_path_span(std::string_view text, std::string_view & path_out, int64_t & from_out, int64_t & to_out) {
    const size_t colon = text.rfind(':');
    if (colon == std::string_view::npos || colon == 0) {
        return false;
    }
    const std::string_view span = text.substr(colon + 1);
    const size_t dash = span.find('-');
    if (dash == std::string_view::npos || span.find('-', dash + 1) != std::string_view::npos) {
        return false;
    }
    int64_t from_val = 0;
    int64_t to_val   = 0;
    if (!parse_positive_int64(span.substr(0, dash), from_val) ||
        !parse_positive_int64(span.substr(dash + 1), to_val) ||
        to_val < from_val) {
        return false;
    }
    const std::string_view path = trim_ascii_hws(text.substr(0, colon));
    if (path.empty()) {
        return false;
    }
    path_out = path;
    from_out = from_val;
    to_out   = to_val;
    return true;
}

class common_chat_peg_inkling_mapper : public common_chat_peg_mapper {
  public:
    explicit common_chat_peg_inkling_mapper(common_chat_msg & msg) : common_chat_peg_mapper(msg) {}

    void map(const common_peg_ast_node & node) override {
        const size_t prefix_len = std::strlen(INKLING_BARE_TOOL_TAG_PREFIX);
        if (node.tag.rfind(INKLING_BARE_TOOL_TAG_PREFIX, 0) == 0) {
            try {
                const json meta = json::parse(node.tag.substr(prefix_len));
                const std::string name  = meta.at("name").get<std::string>();
                const std::string param = meta.at("param").get<std::string>();
                const bool supports_span = meta.value("span", false);

                const std::string_view arg = trim_ascii_hws(node.text);
                if (arg.empty()) {
                    result.content += name;
                    result.content += '\n';
                    result.content.append(node.text.data(), node.text.size());
                    return;
                }

                json args = json::object();
                std::string_view path_part;
                int64_t from_line = 0;
                int64_t to_line   = 0;
                if (supports_span && split_path_span(arg, path_part, from_line, to_line)) {
                    args[param]  = std::string(path_part);
                    args["from"] = from_line;
                    args["to"]   = to_line;
                } else {
                    args[param] = std::string(arg);
                }

                common_chat_tool_call tc;
                tc.name      = name;
                tc.arguments = args.dump();
                result.tool_calls.push_back(std::move(tc));
                return;
            } catch (...) {
                result.content.append(node.text.data(), node.text.size());
                return;
            }
        }
        common_chat_peg_mapper::map(node);
    }
};

}  // namespace

std::unique_ptr<common_chat_peg_mapper> create_inkling_peg_mapper(common_chat_msg & msg) {
    return std::make_unique<common_chat_peg_inkling_mapper>(msg);
}

bool is_inkling_template(const std::string & src) {
    return src.find("<|message_user|>") != std::string::npos &&
           src.find("<|content_image|>") != std::string::npos;
}

// Inkling 1 and 2 - the assistant turn is a list of blocks, all closed by <|end_message|>:
//   <|message_model|><|content_thinking|>...<|end_message|>
//   <|message_model|><|content_text|>...<|end_message|>
//   <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
common_chat_params common_chat_params_init_inkling(const common_chat_template &          tmpl,
                                                   const autoparser::generation_params & inputs) {
    common_chat_params data;

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    const std::string HEADER    = "<|message_model|>";
    const std::string THINK     = "<|content_thinking|>";
    const std::string TEXT      = "<|content_text|>";
    const std::string TOOL_JSON = "<|content_invoke_tool_json|>";
    const std::string END       = "<|end_message|>";

    data.preserved_tokens = { HEADER, THINK, TEXT, TOOL_JSON, END };

    data.thinking_start_tag = THINK;
    data.thinking_end_tags  = { END };

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, HEADER               },
        { COMMON_CHAT_ROLE_USER,      "<|message_user|>"   },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|message_system|>" },
        { COMMON_CHAT_ROLE_TOOL,      "<|message_tool|>"   },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt.clear();
        if (!msg.reasoning_content.empty()) {
            data.generation_prompt = HEADER + THINK + msg.reasoning_content;
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            if (!data.generation_prompt.empty()) {
                data.generation_prompt += END;
            }
            data.generation_prompt += HEADER + TEXT + msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto use_tools           = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto header = p.literal(HEADER);
        auto end    = p.literal(END);

        auto think    = p.literal(THINK);
        auto thinking = p.rule("thinking", extract_reasoning ? think + p.reasoning(p.until(END)) + end :
                                                               p.atomic(p.content(think)) + p.content(p.until(END) + end));
        auto text     = p.rule("text", p.literal(TEXT) + p.content(p.until(END)) + end);

        if (has_response_format) {
            auto response_format = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
            return p.rule("inkling-root", p.zero_or_more(header + thinking) + header + p.literal(TEXT) + response_format + end);
        }

        if (!use_tools) {
            auto fallback = p.rule("fallback", p.content(p.until(END)) + end);
            return p.rule("inkling-root", p.zero_or_more(header + (thinking | text | fallback)));
        }

        auto tool_choice      = p.choice();
        auto tool_open_guard  = p.choice();
        auto bare_tool_choice = p.choice();
        bool has_bare_tools   = false;
        auto hws              = p.zero_or_more(p.literal(" ") | p.literal("\t"));
        auto nl               = p.literal("\r\n") | p.literal("\n");
        auto bad_bare_start   = p.literal(END) | p.literal("\n") | p.literal("\r") |
                                p.literal("```") | p.literal("<|") | p.literal("{") | p.literal("[");

        size_t tool_index = 0;
        foreach_function(inputs.tools, [&](const json & tool) {
            const auto & function = tool.at("function");
            std::string  name     = function.at("name");

            const std::string json_prefix = "{\"name\":" + json(name).dump() + ",\"args\":";
            auto open = p.tool_name(p.literal(name)) + p.literal(TOOL_JSON) + p.literal(json_prefix);
            auto args = p.tool_args(p.json());

            tool_choice     |= p.rule("tool-" + std::to_string(tool_index), p.tool(p.tool_open(open) + args + p.tool_close(p.literal("}")) + end));
            tool_open_guard |= p.literal(name) + p.literal(TOOL_JSON) + p.literal(json_prefix);

            inkling_bare_tool_spec bare_spec;
            if (classify_bare_tool(name, function, bare_spec)) {
                const std::string bare_tag = std::string(INKLING_BARE_TOOL_TAG_PREFIX) + json{
                    {"name",  name},
                    {"param", bare_spec.param_name},
                    {"span",  bare_spec.supports_span},
                }.dump();
                auto arg_line = p.negate(bad_bare_start) + p.until_one_of({ END, "\n", "\r" });
                bare_tool_choice |= p.atomic(
                    p.literal(name) + hws + nl +
                    p.tag(bare_tag, arg_line) +
                    p.optional(p.literal("\r")) + p.optional(p.literal("\n")) + end);
                has_bare_tools = true;
            }
            ++tool_index;
        });

        // Any block that matches none of thinking / text / a recoverable bare read-only tool / a known JSON tool
        // is emitted as content so parsing continues and later valid tool calls are never silently dropped.
        auto fallback   = p.rule("fallback", p.negate(tool_open_guard) + p.content(p.until(END)) + end);
        auto block_body = has_bare_tools ? (thinking | text | bare_tool_choice | fallback)
                                         : (thinking | text | fallback);
        auto blocks     = p.zero_or_more(header + block_body);

        // tool calls are the last blocks of the turn
        auto calls      = inputs.parallel_tool_calls ? tool_choice + p.zero_or_more(header + tool_choice) : tool_choice;
        auto tool_calls = header + p.trigger_rule("tool-calls", calls);

        if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
            return p.rule("inkling-root", blocks + tool_calls);
        }

        return p.rule("inkling-root", blocks + p.optional(tool_calls));
    });

    data.parser = parser.save();

    if (has_response_format || use_tools) {
        data.grammar_lazy = !has_response_format && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
        });

        if (data.grammar_lazy) {
            // a header followed by text and not by a content token is a tool call, the grammar starts at the name
            data.grammar_triggers = {
                { COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN, "<\\|message_model\\|>([^<])" },
            };
            // Inkling 1: the first header is in the generation prompt, and a lazy grammar does not get the prompt.
            // an output that starts with no content token is a tool call. not for a continuation, it starts with text
            if (!inputs.has_continuation()) {
                data.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL, "[^<]+" });
            }
        }
    }

    return data;
}
