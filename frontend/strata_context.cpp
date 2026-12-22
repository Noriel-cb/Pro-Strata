// UnbiasedStrata: the server context with a Strata engine behind it. See strata_context.hpp.
//
// Where a function here mirrors one in llama.cpp's tools/server/server-context.cpp it says so; those are the places
// to look when the submodule pin moves.

#include "strata_context.hpp"
#include "batch_policy.hpp"
#include "engine.hpp"
#include "literals.hpp"
#include "picture_cache.hpp"
#include "picture_placeholder.hpp"
#include "prompt_timing.hpp"
#include "inkling_media.hpp"
#include "reasoning_cap.hpp"
#include "request_start.hpp"

#include "server-common.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-schema.h"
#include "server-stream.h"

#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <deque>
#include <mutex>
#include <set>
#include <chrono>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif

using strata_frontend::Engine;
using strata_frontend::EngineLine;

namespace {

// how long update_slots() waits for an engine line before returning to the queue (which then sees arrivals/cancels)
constexpr int ENGINE_POLL_MS = 8;

// the engine keeps this many context slots back; a prompt plus max_new may not reach the context (UnbiasedStrata 1,
// REGINA-112: every request without max_tokens got a 500 until the front end counted it)
constexpr int ENGINE_CONTEXT_RESERVE = 8;

// Lifecycle of a single execution slot (solo_slot or one of bslots[0..N-1]).
enum class SlotPhase {
    IDLE,
    SOLO_RUN,       // solo GEN active on control channel
    PROMOTING,      // solo GEN received STOP so it can move to a batch slot on DONE
    RE_ADMIT,       // active request waiting for the control channel to send BGEN (promotion / cap / aborted demote)
    ADMITTING,      // BGEN <id> sent; waiting for T + DONE + BADM <id> <0|1>
    DECODING,       // BADM <id> 1 received; receiving BT <id> <tok> until BDONE <id>
    STOPPING,       // BSTOP <id> sent; draining BT until BDONE <id>
    YIELDED_WAIT,   // BYIELD accepted (YIELDED + DONE + BADM 0); partial prompt waits in engine slot <id> to resume
};

static const char * slot_phase_name(SlotPhase p) {
    switch (p) {
        case SlotPhase::IDLE:         return "idle";
        case SlotPhase::SOLO_RUN:     return "decoding";
        case SlotPhase::PROMOTING:    return "promoting";
        case SlotPhase::RE_ADMIT:     return "queued";
        case SlotPhase::ADMITTING:    return "reading";
        case SlotPhase::DECODING:     return "decoding";
        case SlotPhase::STOPPING:     return "stopping";
        case SlotPhase::YIELDED_WAIT: return "yielded";
    }
    return "idle";
}

// mirrors server_slot in server-context.cpp, for solo_slot (id = -1) and each batch slot (id = 0..N-1)
struct Slot {
    int       id    = -1;
    SlotPhase phase = SlotPhase::IDLE;

    std::unique_ptr<server_task> task;

    bool started    = false; // GEN/BGEN written
    bool cancelled  = false; // the client went away: STOP/BSTOP sent, output is drained, no final result
    bool stop_sent  = false; // STOP/BSTOP sent for our own reason (stop string, limit, promotion); the final result is still sent
    bool engine_acked = false; // engine emitted RESUME/PP/TOKEN for this GEN/BGEN (safe to STOP without stale-STOP race)
    bool stop_sent_before_ack = false; // speculative STOP sent before engine_acked; retry once on RESUME/PP/TOKEN if still stopping
    int64_t t_launched_ms = 0; // Engine::now_ms() when GEN/BGEN was launched (fallback for engines without RESUME)

    std::string  generated_text;
    llama_tokens generated_tokens;
    size_t       n_sent_text = 0;

    server_slot_stats stats;
    stop_type   stop = STOP_TYPE_NONE;
    std::string stopping_word;
    bool        has_new_line = false;
    bool        truncated    = false;
    bool        has_next_token = true;

    int32_t n_predict = -1;

    std::string images_path; // the request's picture rows for GENI/BGENI; unlinked when the slot is released
    std::vector<uint64_t> image_keys; // one per picture, for img_keys= on the GENI/BGENI line (0: none)

    // the thinking cap (reasoning_cap.hpp): null without one. When it runs out the engine's request is stopped
    // (cap_cut) and, at its DONE/BDONE, continued with the forced tokens after every token it wrote, which its live
    // session or batch slot already holds: one reply over several GEN/BGEN lines.
    std::unique_ptr<strata_frontend::ReasoningCap> cap;
    bool cap_cut = false;
    std::vector<int32_t> prompt_ids;   // what the first GEN/BGEN line carried
    std::vector<int32_t> written;      // every token of the reply, the engine's and the forced ones, in order
    long long expect_prompt_n = 0;     // the prompt size the engine's next DONE must report
    int gens = 0;                      // GEN/BGEN admissions sent for this reply
    long long drafts_offered = 0, drafts_accepted = 0;   // over every GEN/BGEN line

    // Batch-slot transition flags
    bool promote_on_done = false;
    bool demote_on_bdone = false;
    bool cap_on_bdone    = false;
    bool yield_sent      = false;
    bool yielded_flag    = false;
    long long yielded_at = 0;
    int yields_done      = 0;
    int demotes_done     = 0;
    bool got_bgen_done   = false;
    bool bgen_had_error  = false;
    EngineLine pending_bgen_done;

    // print_timing(): the last speed line (us), the engine's last PP (prompt tokens read, of how many, its own speed,
    // -1 when the line had none, and whether one came for this request), and the answer's (time in us, tokens) at each
    // line written, for the speed over the last 3 seconds
    int64_t   t_print_last = 0;
    long long pp_done = 0, pp_total = 0;
    double    pp_tps  = -1;
    bool      pp_seen = false;
    std::deque<std::pair<int64_t, uint64_t>> gen_marks;

    // Persistent across release(): remembers the first kSlotPrefixCap tokens held in this engine slot so
    // follow-up turns of the same conversation land on the same batch slot (prefix affinity).
    std::vector<int32_t> cached_prefix;
    uint64_t             last_used_seq = 0;

    bool active() const { return task != nullptr; }
    bool is_idle() const { return phase == SlotPhase::IDLE && task == nullptr; }
    int  display_id() const { return id >= 0 ? id : 0; }

    void remember_prefix(uint64_t seq) {
        if (cancelled || prompt_ids.empty()) {
            return;
        }
        cached_prefix.clear();
        const size_t cap_n = strata_frontend::kSlotPrefixCap;
        const size_t n1 = std::min(prompt_ids.size(), cap_n);
        cached_prefix.assign(prompt_ids.begin(), prompt_ids.begin() + (std::ptrdiff_t) n1);
        if (cached_prefix.size() < cap_n && !written.empty()) {
            const size_t n2 = std::min(written.size(), cap_n - cached_prefix.size());
            cached_prefix.insert(cached_prefix.end(), written.begin(), written.begin() + (std::ptrdiff_t) n2);
        }
        last_used_seq = seq;
    }

    void release(bool unlink_images = true) {
        if (unlink_images && !images_path.empty()) {
#ifdef _WIN32
            strata_frontend::remove_file(images_path);
#else
            ::unlink(images_path.c_str());
#endif
        }
        const int keep_id = id;
        auto keep_prefix = std::move(cached_prefix);
        const uint64_t keep_lru = last_used_seq;
        *this = Slot{};
        id = keep_id;
        cached_prefix = std::move(keep_prefix);
        last_used_seq = keep_lru;
    }

    // Move the active request state into `dst` (e.g. solo -> batch promotion or batch -> solo demotion),
    // preserving both slots' ids and cached prefix metadata.
    void move_request_to(Slot & dst) {
        dst.release();
        dst.task            = std::move(task);
        dst.started         = started;
        dst.cancelled       = cancelled;
        dst.stop_sent       = false;
        dst.generated_text  = std::move(generated_text);
        dst.generated_tokens = std::move(generated_tokens);
        dst.n_sent_text     = n_sent_text;
        dst.stats           = stats;
        dst.stop            = stop;
        dst.stopping_word   = std::move(stopping_word);
        dst.has_new_line    = has_new_line;
        dst.truncated       = truncated;
        dst.has_next_token  = has_next_token;
        dst.n_predict       = n_predict;
        dst.images_path     = std::move(images_path);
        dst.image_keys      = std::move(image_keys);
        dst.cap             = std::move(cap);
        dst.cap_cut         = false;
        dst.prompt_ids      = std::move(prompt_ids);
        dst.written         = std::move(written);
        dst.expect_prompt_n = expect_prompt_n;
        dst.gens            = gens;
        dst.drafts_offered  = drafts_offered;
        dst.drafts_accepted = drafts_accepted;
        dst.yields_done     = yields_done;
        dst.demotes_done    = demotes_done;
        dst.t_print_last    = t_print_last;
        dst.pp_done         = pp_done;
        dst.pp_total        = pp_total;
        dst.pp_tps          = pp_tps;
        dst.pp_seen         = pp_seen;
        dst.gen_marks       = std::move(gen_marks);
        images_path.clear();   // ownership moved to dst
        release(/* unlink_images */ false);
    }

    bool has_budget() const {
        return n_predict < 0 || (int32_t) stats.n_gen < n_predict;
    }

    long long remaining_budget() const {
        return n_predict < 0 ? 1000000LL : std::max<long long>(0, (long long) n_predict - (long long) stats.n_gen);
    }

    // mirrors server_slot::find_stopping_strings
    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) const {
        size_t stop_pos = std::string::npos;
        for (const std::string & word : task->params.antiprompt) {
            size_t pos;
            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;
                pos = text.find(word, from_pos);
            } else {
                pos = string_find_partial_stop(text, word);
            }
            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    const_cast<Slot *>(this)->stop          = STOP_TYPE_WORD;
                    const_cast<Slot *>(this)->stopping_word = word;
                    const_cast<Slot *>(this)->has_next_token = false;
                }
                stop_pos = pos;
            }
        }
        return stop_pos;
    }
};

// mirrors server_res_generator in server-context.cpp
struct res_generator : server_res_spipe {
    server_response_reader rd;
    res_generator(server_queue & queue_tasks, server_response & queue_results)
            : rd(queue_tasks, queue_results, /* polling_interval_seconds */ 1) {}
    void ok(const json & response_data) {
        status = 200;
        data   = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data   = safe_json_to_str({{ "error", error_data }});
    }
};

// mirrors ex_wrapper in server.cpp: a handler never throws; an exception becomes an error response
server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            error   = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            error   = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error   = ERROR_TYPE_SERVER;
            message = "unknown error";
        }
        auto res    = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data   = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

std::string file_stem(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = name.rfind(".gguf");
    if (dot != std::string::npos) {
        name.erase(dot);
    }
    return name;
}

} // namespace

// frontend/chat-inkling.cpp (in llama-common): whether a chat template is Inkling 1 or 2's
bool is_inkling_template(const std::string & src);

struct strata_context_impl {
    common_params params;

    llama_model *       model = nullptr;
    const llama_vocab * vocab = nullptr;

    // images (PLAN.md step 8): the model's vision encoder and projector (--mmproj) run in this process on the CPU
    // through llama.cpp's mtmd, as upstream's strata-vision did in a child; the rows go to the engine in a file named
    // by a GENI request. Without --mmproj mctx stays null and image_url parts are refused by
    // oaicompat_chat_params_parse with llama.cpp's own message.
    mtmd_context *        mctx = nullptr;
    bool                  inkling_media = false; // Inkling's template with a vision encoder: inkling_media.hpp
    mtmd_helper_init_opt  init_opt{};
    int32_t               vision_width = 0;  // the projector's output width, checked against the model's embedding
    int32_t               image_pad_id = -1; // the token whose runs in the ids the engine replaces with picture rows
    bool                  p_mmproj_gpu = false;
    strata_frontend::PictureCache pictures; // encoded rows per picture (--picture-cache N; 64 pictures, 1 GiB)

    // the texts of the vocabulary's control tokens and marker-like added tokens: inside a message they are text
    // (literals.hpp, USTRAT-14)
    strata_frontend::Literals literals;

    server_chat_params           chat_params;
    std::map<std::string, bool>  chat_caps;
    std::vector<llama_logit_bias> logit_bias_eog; // empty: the engine applies logit bias itself

    std::string model_name;
    std::string model_path;

    server_queue    queue_tasks;
    server_response queue_results;

    Engine                   engine;
    std::string              engine_exe;
    std::vector<std::string> engine_args;
    bool                     engine_is_poly = false;
    long long                n_ctx = 0;
    std::atomic<bool>        engine_dead{false};

    // Concurrent batching state (--batch N): solo_slot (id=-1) runs solo GEN with full MTP when alone;
    // bslots[0..N-1] run concurrent continuous-batching slots (BGEN/BT/BDONE/BADM/BSTOP/BYIELD/YIELDED).
    Slot                           solo_slot;
    std::vector<Slot>              bslots;
    bool                           batch_enabled = false;
    bool                           allow_solo_demote = true;
    bool                           allow_byield = true;
    bool                           warned_strata_batch_penalties = false;
    // Control channel owner: -1 = free, -2 = solo_slot (GEN), 0..N-1 = bslots[ctl_owner] (BGEN until BADM)
    int                            ctl_owner = -1;
    std::deque<std::unique_ptr<server_task>> wait_queue;
    uint64_t                       lru_clock = 0;

    // Thread-safe snapshots for /health and /slots (written only on the task loop thread)
    std::atomic<int>               snap_active_slots{0};
    std::atomic<int>               snap_queued_tasks{0};
    std::mutex                     snap_mu;
    json                           snap_slots = json::array();

    int total_slots_count() const {
        return batch_enabled ? (int) bslots.size() : 1;
    }

    int count_active_slots() const {
        int n = solo_slot.active() ? 1 : 0;
        for (const auto & s : bslots) {
            if (s.active()) {
                ++n;
            }
        }
        return n;
    }

    bool any_active() const {
        if (solo_slot.active() || !wait_queue.empty()) {
            return true;
        }
        for (const auto & s : bslots) {
            if (s.active()) {
                return true;
            }
        }
        return false;
    }

    bool all_slots_idle() const {
        if (solo_slot.active()) {
            return false;
        }
        for (const auto & s : bslots) {
            if (!s.is_idle()) {
                return false;
            }
        }
        return true;
    }

    void sync_telemetry() {
        snap_active_slots.store(count_active_slots(), std::memory_order_relaxed);
        snap_queued_tasks.store((int) wait_queue.size(), std::memory_order_relaxed);

        json arr = json::array();
        auto push_slot = [&](const Slot & s, int idx) {
            json entry = {
                {"id", idx},
                {"n_ctx", n_ctx},
                {"is_processing", s.active()},
                {"state", slot_phase_name(s.phase)},
            };
            if (s.active()) {
                entry["id_task"]     = s.task->id;
                entry["n_prompt"]    = s.task->n_tokens();
                entry["n_cached"]    = s.stats.n_prompt_cached;
                entry["n_decoded"]   = s.stats.n_gen;
                entry["n_predict"]   = s.n_predict;
                if (s.stats.t_prompt_last > 0 && s.stats.n_gen > 0) {
                    const int64_t now = ggml_time_us();
                    const double dt = (double) std::max<int64_t>(1, now - s.stats.t_prompt_last) / 1e6;
                    entry["decode_tps"] = (double) s.stats.n_gen / dt;
                }
            }
            arr.push_back(std::move(entry));
        };
        if (batch_enabled) {
            for (size_t i = 0; i < bslots.size(); ++i) {
                if (i == 0 && solo_slot.active() && !bslots[0].active()) {
                    push_slot(solo_slot, 0);
                } else {
                    push_slot(bslots[i], (int) i);
                }
            }
        } else {
            push_slot(solo_slot, 0);
        }
        std::lock_guard<std::mutex> lk(snap_mu);
        snap_slots = std::move(arr);
    }

    // ---- queue callbacks -------------------------------------------------------------------------------------------

    void send_error(int id_task, const std::string & error, enum error_type type, int32_t n_prompt_tokens = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());
        auto res = std::make_unique<server_task_result_error>();
        res->id       = id_task;
        res->err_type = type;
        res->err_msg  = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = (int32_t) n_ctx;
        queue_results.send(std::move(res));
    }

    void send_error(const server_task & task, const std::string & error, enum error_type type) {
        send_error(task.id, error, type, task.n_tokens());
    }

    // mirrors process_single_task in server-context.cpp, for the task types this front end has
    bool process_new_task(server_task && task, bool is_yielding) {
        (void) is_yielding; // never yields: the engine is not driven from this process
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
                // Coalesce simultaneous HTTP arrivals in wait_queue before update_slots() calls schedule():
                // a solo arrival still takes the solo fast path with 0 extra latency, while a burst of >=2
                // enters BGEN directly without a wasted solo GEN -> STOP -> BGEN round-trip or stale-STOP race.
                wait_queue.push_back(std::make_unique<server_task>(std::move(task)));
                sync_telemetry();
                return true;

            case SERVER_TASK_TYPE_CANCEL:
                cancel_task(task.id_target);
                schedule();
                sync_telemetry();
                return true;

            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                return true;

            case SERVER_TASK_TYPE_METRICS: {
                auto res = std::make_unique<server_task_result_metrics>();
                res->id = task.id;
                res->n_processing_slots = count_active_slots();
                res->n_tasks_deferred   = (int) wait_queue.size() + (int) queue_tasks.queue_tasks_deferred_size();
                res->metrics            = metrics;
                queue_results.send(std::move(res));
                return true;
            }

            default:
                send_error(task, "this request type is not supported by this server", ERROR_TYPE_NOT_SUPPORTED);
                return true;
        }
    }

    // mirrors update_slots in server-context.cpp: called by the queue after each round of tasks
    void update_slots() {
        schedule();
        if (!any_active()) {
            sync_telemetry();
            return;
        }
        // keep the loop coming back while any request runs or waits
        {
            server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
            task.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(task));
        }

        // read what the engine has, for a bounded time, so a cancel posted meanwhile is seen within ENGINE_POLL_MS
        const int64_t until = Engine::now_ms() + ENGINE_POLL_MS;
        EngineLine line;
        while (any_active()) {
            const int left = (int) (until - Engine::now_ms());
            if (!engine.next_line(line, std::max(left, 0))) {
                break; // nothing more right now
            }
            handle_line(line);
            schedule();
            if (left <= 0) {
                break;
            }
        }
        print_all_timings();
        sync_telemetry();
    }

    void print_all_timings() {
        if (solo_slot.active()) {
            print_timing(solo_slot);
        }
        for (auto & s : bslots) {
            if (s.active()) {
                print_timing(s);
            }
        }
    }

    // Once a second while a request runs, the lines llama-server prints every 3 seconds (print_timings_pp() and
    // print_timings_tg() in server-context.cpp), in its words, so an engine log reads the same for either engine:
    // while the prompt is read, how many of its tokens (the cached ones not counted), how far through it, and how
    // fast; while the answer is written, its tokens so far, their speed (tg) and the speed over the last 3 seconds
    // (tg_3s).  A second's own speed jumps: the engine hands over the guesses it kept a few tokens at once.
    void print_timing(Slot & sl) {
        if (!sl.active() || sl.cancelled || sl.stats.t_start == 0) {
            return;
        }
        const int64_t now = ggml_time_us();
        if (now - std::max(sl.t_print_last, sl.stats.t_start) < 1000000) {
            return;
        }
        const int task_id = sl.task->id;
        const int sid = sl.display_id();
        // still reading the prompt until the engine writes its first token (a thinking cap of 0 writes its forced
        // tokens before that, so n_gen is not the test)
        if (sl.stats.t_prompt_last == 0) {
            const long long cached = (long long) sl.stats.n_prompt_cached;
            const long long total  = sl.pp_total > 0 ? sl.pp_total : (long long) sl.task->n_tokens();
            const long long at     = std::max(sl.pp_done, cached);
            const long long read   = std::max(0LL, at - cached);
            const double    t      = (now - sl.stats.t_start) / 1e6;
            sl.t_print_last = now;
            strata_frontend::PromptTiming p;
            p.pp_seen    = sl.pp_seen;
            p.read       = read;
            p.progress   = total > 0 ? (double) at / (double) total : 0.0;
            p.t          = t;
            p.engine_tps = sl.pp_tps;
            LOG_INF("%s\n", strata_frontend::prompt_timing_line(sid, task_id, p).c_str());
            return;
        }
        if (now - sl.stats.t_prompt_last < 1000000) {
            return; // the answer's first second: too few tokens for a speed
        }
        sl.t_print_last = now;
        const uint64_t n = sl.stats.n_gen;
        auto & marks = sl.gen_marks;
        // the oldest line at most 3.5 s back (lines come a second and a poll apart), else the answer's start
        while (!marks.empty() && now - marks.front().first > 3500000) {
            marks.pop_front();
        }
        const int64_t  t0 = marks.empty() ? sl.stats.t_prompt_last : marks.front().first;
        const uint64_t n0 = marks.empty() ? 0 : marks.front().second;
        marks.emplace_back(now, n);
        const double tg    = 1e6 * (double) n / (double) (now - sl.stats.t_prompt_last);
        const double tg_3s = now > t0 ? 1e6 * (double) (n - n0) / (double) (now - t0) : 0.0;
        LOG_INF("slot print_timing: id %2d | task %d | n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n",
                sid, task_id, (int) n, tg, tg_3s);
    }

    // ---- multi-slot continuous-batching scheduler ---------------------------------------------------------------

    int pick_idle_bslot(const std::vector<int32_t> & prompt_ids) const {
        std::vector<strata_frontend::SlotAffinityInfo> info;
        info.reserve(bslots.size());
        for (const auto & s : bslots) {
            info.push_back({s.is_idle(), &s.cached_prefix, s.last_used_seq});
        }
        return strata_frontend::pick_batch_slot(info, prompt_ids);
    }

    bool has_idle_bslot() const {
        for (const auto & s : bslots) {
            if (s.is_idle()) {
                return true;
            }
        }
        return false;
    }

    bool has_yielded_bslot() const {
        for (const auto & s : bslots) {
            if (s.phase == SlotPhase::YIELDED_WAIT) {
                return true;
            }
        }
        return false;
    }

    void schedule() {
        // 1. When control channel is busy: flush deferred cancel STOP, solo->batch promotion, and BYIELD preemption
        if (ctl_owner != -1) {
            if (Slot * ctl = ctl_slot()) {
                const bool acked = ctl->engine_acked || (Engine::now_ms() - ctl->t_launched_ms >= 150);
                if (ctl->cancelled && !ctl->stop_sent && acked) {
                    ctl->stop_sent = true;
                    ctl->stop_sent_before_ack = !ctl->engine_acked;
                    if (!engine.stop()) {
                        ctl->release();
                        ctl_owner = -1;
                    }
                    return;
                }
            }
            if (batch_enabled && ctl_owner == -2 && solo_slot.phase == SlotPhase::SOLO_RUN && !wait_queue.empty()) {
                // Guard against the stale-STOP race in strata / strata-poly (both clear any STOP received before
                // the GEN handler begins reading the request): wait until the engine acknowledges GEN (RESUME/PP/TOKEN)
                // or a 150 ms fallback for engines that do not emit RESUME; if the fallback fired before RESUME,
                // handle_line() retries STOP once on the first RESUME/PP/TOKEN.
                const bool acked = solo_slot.engine_acked || (Engine::now_ms() - solo_slot.t_launched_ms >= 150);
                if (acked && !solo_slot.cancelled && !solo_slot.stop_sent && !solo_slot.cap_cut && engine.can_stop()) {
                    solo_slot.phase = SlotPhase::PROMOTING;
                    solo_slot.promote_on_done = true;
                    solo_slot.stop_sent = true;
                    solo_slot.stop_sent_before_ack = !solo_slot.engine_acked;
                    SRV_INF("task %d: promoting solo request to batch slot (%zu waiting)\n",
                            solo_slot.task->id, wait_queue.size());
                    if (!engine.stop()) {
                        solo_slot.promote_on_done = false;
                        solo_slot.stop_sent = false;
                        solo_slot.stop_sent_before_ack = false;
                        solo_slot.phase = SlotPhase::SOLO_RUN;
                    }
                }
            } else if (batch_enabled && allow_byield && ctl_owner >= 0 &&
                       bslots[(size_t) ctl_owner].phase == SlotPhase::ADMITTING && !wait_queue.empty()) {
                Slot & adm = bslots[(size_t) ctl_owner];
                if (!adm.cancelled && adm.stats.t_prompt_last == 0 && adm.gens <= 1) {
                    const long long total = adm.pp_total > 0 ? adm.pp_total : (long long) adm.expect_prompt_n;
                    const long long done  = std::max(adm.pp_done, (long long) adm.stats.n_prompt_cached);
                    const long long rem   = std::max(0LL, total - done);
                    long long shortest = -1;
                    for (const auto & wt : wait_queue) {
                        const long long wn = wt->n_tokens();
                        if (wn > 0 && (shortest < 0 || wn < shortest)) {
                            shortest = wn;
                        }
                    }
                    if (strata_frontend::should_byield(rem, shortest, !adm.images_path.empty(),
                                                       adm.yield_sent, adm.yields_done, has_idle_bslot())) {
                        adm.yield_sent = true;
                        SRV_INF("task %d (slot %d): sending BYIELD (%lld tokens left) for waiting short prompt (%lld tokens)\n",
                                adm.task->id, adm.id, rem, shortest);
                        engine.byield(adm.id);
                    }
                }
            }
            return;
        }

        // Control channel is FREE (ctl_owner == -1).
        if (!batch_enabled) {
            if (!solo_slot.active() && !wait_queue.empty()) {
                auto t = std::move(wait_queue.front());
                wait_queue.pop_front();
                launch_new(solo_slot, std::move(*t), /* bgen_slot */ -1);
            }
            return;
        }

        // Priority 1: RE_ADMIT slots (promoted solo request or thinking-cap continuation)
        for (size_t i = 0; i < bslots.size(); ++i) {
            if (bslots[i].phase == SlotPhase::RE_ADMIT) {
                admit_existing(bslots[i], /* is_yield_resume */ false);
                return;
            }
        }

        // Priority 2: Admit a waiting task
        if (!wait_queue.empty()) {
            // Solo fast-path: if everything is idle and only 1 request is waiting, run solo GEN (full MTP!)
            if (all_slots_idle() && wait_queue.size() == 1) {
                auto t = std::move(wait_queue.front());
                wait_queue.pop_front();
                launch_new(solo_slot, std::move(*t), /* bgen_slot */ -1);
                return;
            }
            if (has_idle_bslot()) {
                // If another slot yielded for a short prompt, admit the shortest waiting task first; otherwise FIFO.
                size_t pick_idx = 0;
                if (has_yielded_bslot()) {
                    for (size_t i = 1; i < wait_queue.size(); ++i) {
                        if (wait_queue[i]->n_tokens() < wait_queue[pick_idx]->n_tokens()) {
                            pick_idx = i;
                        }
                    }
                }
                auto t = std::move(wait_queue[pick_idx]);
                wait_queue.erase(wait_queue.begin() + (std::ptrdiff_t) pick_idx);
                const std::vector<int32_t> prefix = t->tokens.has_mtmd ? std::vector<int32_t>{} : t->tokens.get_text_tokens();
                const int b = pick_idle_bslot(prefix);
                if (b >= 0) {
                    launch_new(bslots[(size_t) b], std::move(*t), b);
                    return;
                }
                // unreachable since has_idle_bslot() was true
                wait_queue.push_front(std::move(t));
            }
        }

        // Priority 3: Resume a YIELDED_WAIT slot once shorter waiting tasks have been admitted
        for (size_t i = 0; i < bslots.size(); ++i) {
            if (bslots[i].phase == SlotPhase::YIELDED_WAIT) {
                admit_existing(bslots[i], /* is_yield_resume */ true);
                return;
            }
        }

        // Priority 4: Batch -> Solo demotion if a single decoding slot is left alone with ample budget
        int decoding_idx = -1, decoding_cnt = 0, other_busy = 0;
        if (solo_slot.active()) {
            ++other_busy;
        }
        for (size_t i = 0; i < bslots.size(); ++i) {
            if (bslots[i].phase == SlotPhase::DECODING) {
                decoding_idx = (int) i;
                ++decoding_cnt;
            } else if (!bslots[i].is_idle()) {
                ++other_busy;
            }
        }
        if (decoding_cnt == 1 && decoding_idx >= 0) {
            Slot & lone = bslots[(size_t) decoding_idx];
            if (!lone.cancelled && !lone.stop_sent && !lone.cap_cut &&
                strata_frontend::should_demote_to_solo(allow_solo_demote, ctl_owner != -1, wait_queue.empty(),
                                                       decoding_cnt, other_busy, lone.remaining_budget(),
                                                       lone.demotes_done)) {
                lone.demote_on_bdone = true;
                lone.phase = SlotPhase::STOPPING;
                SRV_INF("task %d (slot %d): lone batch slot left, demoting to solo path for full MTP\n",
                        lone.task->id, lone.id);
                if (!engine.bstop(lone.id)) {
                    lone.demote_on_bdone = false;
                    lone.phase = SlotPhase::DECODING;
                }
            }
        }
    }

    // ---- one request --------------------------------------------------------------------------------------------

    // mirrors launch_slot_with_task. The instant checks first, whose failures keep their own status; then a streaming
    // request's begin result, before the pictures (request_start.hpp): encoding a picture on the CPU can take seconds,
    // and a client that hears nothing gives up. A step that fails after the begin result reaches the client inside the
    // stream.
    void launch_new(Slot & sl, server_task && task, int bgen_slot) {
        sl.release();
        sl.task = std::make_unique<server_task>(std::move(task));
        const server_task & t = *sl.task;

        bool force_first = false;
        strata_frontend::StartFailure failure;
        const bool started = strata_frontend::start_request(
            t.params.stream,
            [&](strata_frontend::StartFailure & f) { return start_checks(t, f); },
            [&] {
                // the HTTP side sends the 200 and the stream headers on this, before the pictures are encoded
                send_partial_response(sl, completion_token_output{}, /* is_progress */ false, /* is_begin */ true);
            },
            [&](strata_frontend::StartFailure & f) { return start_steps(sl, t, bgen_slot, force_first, f); },
            failure);
        if (!started) {
            send_error(t, failure.message, (error_type) failure.type);
            sl.release();
            return;
        }
        sl.phase = bgen_slot >= 0 ? SlotPhase::ADMITTING : SlotPhase::SOLO_RUN;
        sl.engine_acked = false;
        sl.stop_sent_before_ack = false;
        sl.t_launched_ms = Engine::now_ms();
        ctl_owner = bgen_slot >= 0 ? bgen_slot : -2;
        if (force_first) {
            for (const int32_t tok : std::vector<int32_t>(sl.cap->forced())) {
                on_token(sl, tok, /* forced */ true);
            }
            sl.cap->forced_written();
            SRV_INF("task %d: thinking cap 0: the reply starts with the forced tokens\n", t.id);
        }
    }

    // Re-admits an active request (promoted solo->batch, thinking-cap continuation, or YIELDED_WAIT resume) into
    // its batch slot via BGEN/BGENI.
    void admit_existing(Slot & sl, bool is_yield_resume) {
        const server_task & t = *sl.task;
        const long long left = sl.remaining_budget();
        if (!sl.has_next_token || left <= 0 || sl.cancelled) {
            if (!sl.cancelled) {
                if (sl.stop == STOP_TYPE_NONE) {
                    sl.stop = STOP_TYPE_LIMIT;
                }
                send_final_response(sl);
            }
            sl.remember_prefix(++lru_clock);
            sl.release();
            return;
        }
        std::vector<int32_t> ids = sl.prompt_ids;
        ids.insert(ids.end(), sl.written.begin(), sl.written.end());
        const std::string header = gen_header(t, (int32_t) left, sl.images_path, sl.image_keys, sl.id);
        if (!engine.send_bgen(header, ids)) {
            if (!sl.cancelled) {
                send_error(t, "the engine is not running", ERROR_TYPE_UNAVAILABLE);
            }
            sl.release();
            return;
        }
        sl.phase           = SlotPhase::ADMITTING;
        sl.engine_acked    = false;
        sl.stop_sent_before_ack = false;
        sl.t_launched_ms   = Engine::now_ms();
        sl.expect_prompt_n = (long long) ids.size();
        sl.stop_sent       = false;
        sl.yield_sent      = false;
        sl.yielded_flag    = false;
        sl.got_bgen_done   = false;
        sl.bgen_had_error  = false;
        if (!is_yield_resume && !sl.written.empty()) {
            ++sl.gens;
        }
        ctl_owner = sl.id;
        SRV_INF("task %d (slot %d): %s BGEN %lld prompt=%zu written=%zu\n",
                t.id, sl.id, is_yield_resume ? "resuming yielded" : "re-admitting",
                left, sl.prompt_ids.size(), sl.written.size());
    }

    // launch's checks before the begin result, none of which takes time: the engine running, a prompt, room in the
    // context. A failure here is the plain error response with its own status (503, 400), as before the begin result
    // moved: a client tells an engine that is gone from a request that does not fit by it.
    bool start_checks(const server_task & t, strata_frontend::StartFailure & f) {
        if (!engine.alive()) {
            f = {"the engine is not running", ERROR_TYPE_UNAVAILABLE};
            return false;
        }
        const int32_t n_prompt = t.n_tokens();
        if (n_prompt == 0) {
            f = {"the prompt is empty", ERROR_TYPE_INVALID_REQUEST};
            return false;
        }
        if (n_ctx - n_prompt - ENGINE_CONTEXT_RESERVE <= 0) {
            f = {string_format("the request exceeds the available context size: %d prompt tokens, context %lld (%d kept back)",
                               n_prompt, n_ctx, ENGINE_CONTEXT_RESERVE), ERROR_TYPE_EXCEED_CONTEXT_SIZE};
            return false;
        }
        return true;
    }

    // launch's steps after the begin result: the pictures, the thinking cap and the engine's request. false with `f`
    // filled when one fails; `force_first`: a thinking cap of 0, whose forced tokens the reply starts with
    bool start_steps(Slot & sl, const server_task & t, int bgen_slot, bool & force_first, strata_frontend::StartFailure & f) {
        const int32_t n_prompt = t.n_tokens();
        std::vector<int32_t> ids;
        if (t.tokens.has_mtmd) {
            std::string ierr;
            if (!encode_pictures(sl, t, ids, ierr)) {
                f = {ierr, ERROR_TYPE_SERVER};
                return false;
            }
        } else {
            ids = t.tokens.get_text_tokens();
        }
        const long long room = n_ctx - n_prompt - ENGINE_CONTEXT_RESERVE;   // > 0: start_checks
        // n_predict: -1 and anything past the context become what is left, as llama-server does
        sl.n_predict = t.params.n_predict;
        if (sl.n_predict < 0 || sl.n_predict > room) {
            if (sl.n_predict > room) {
                SRV_WRN("n_predict %d exceeds the room left in the context, lowered to %lld\n", sl.n_predict, room);
            }
            sl.n_predict = (int32_t) room;
        }
        if (!t.params.sampling.grammar.grammar.empty()) {
            // the engine samples inside its own process and exposes no logits: a grammar (tools, json_schema,
            // tool_choice=required) cannot constrain it. Same as upstream PolyStrata. The parser still runs on the output.
            SRV_WRN("task %d: a grammar was requested (%zu chars); this engine does not constrain sampling, parsing only\n",
                    t.id, t.params.sampling.grammar.grammar.size());
        }

        // the thinking cap (reasoning_cap.hpp): server-common.cpp passes the request's reasoning_budget_tokens with the
        // template's start and end tags only when the template has them; counted from the generation prompt, as
        // llama.cpp's sampler is (a template that opens the thinking starts the count at the reply's first token)
        const auto & sp = t.params.sampling;
        if (sp.reasoning_budget_tokens >= 0) {
            auto cap = std::make_unique<strata_frontend::ReasoningCap>(
                std::vector<std::vector<int32_t>>{sp.reasoning_budget_start},
                std::vector<std::vector<int32_t>>(sp.reasoning_budget_end.begin(), sp.reasoning_budget_end.end()),
                sp.reasoning_budget_forced, sp.reasoning_budget_tokens);
            if (cap->armed()) {
                for (llama_token tok : common_tokenize(vocab, sp.generation_prompt, false, true)) {
                    cap->accept(tok, true);
                }
                SRV_INF("task %d: thinking cap %d tokens (%zu forced tokens at the end), %s\n", t.id,
                        sp.reasoning_budget_tokens, sp.reasoning_budget_forced.size(),
                        cap->state() == strata_frontend::ReasoningCap::IDLE ? "counting from a start tag"
                                                                            : "counting from the reply's first token");
                sl.cap = std::move(cap);
            } else {
                SRV_WRN("task %d: reasoning_budget_tokens %d asked, but no thinking tags to count between: no cap\n",
                        t.id, sp.reasoning_budget_tokens);
            }
        }
        // a cap of 0 tokens: the forced tokens go first (the engine reads them with the prompt)
        force_first = sl.cap && sl.cap->due();
        if (force_first) {
            ids.insert(ids.end(), sl.cap->forced().begin(), sl.cap->forced().end());
        }

        const int32_t req_max = force_first ? std::max<int32_t>(1, sl.n_predict - (int32_t) sl.cap->forced().size())
                                            : sl.n_predict;
        const std::string header = gen_header(t, req_max, sl.images_path, sl.image_keys, bgen_slot);
        const bool ok = bgen_slot >= 0 ? engine.send_bgen(header, ids) : engine.send_request(header, ids);
        if (!ok) {
            f = {"the engine is not running", ERROR_TYPE_UNAVAILABLE};
            return false;
        }
        sl.started = true;
        sl.prompt_ids.assign(ids.begin(), ids.end() - (force_first ? (std::ptrdiff_t) sl.cap->forced().size() : 0));
        sl.expect_prompt_n = (long long) ids.size();
        sl.gens = 1;
        sl.stats.update_prompt_start();
        SRV_INF("task %d (slot %d): %s prompt=%d n_predict=%d\n", t.id, sl.display_id(), header.c_str(), n_prompt, sl.n_predict);
        return true;
    }

    // `GEN <max_new> key=value...` (bgen_slot < 0) or `BGEN <slot> <max_new> key=value...` (bgen_slot >= 0).
    // Absent sampling keys mean greedy to the engine (generate.cpp: "Absent = greedy"), so temperature <= 0 sends none.
    std::string gen_header(const server_task & t, int32_t max_new, const std::string & images_path = std::string(),
                           const std::vector<uint64_t> & image_keys = {}, int bgen_slot = -1) {
        const auto & s = t.params.sampling;
        std::string h;
        if (bgen_slot >= 0) {
            h = (images_path.empty() ? "BGEN " : "BGENI ") + std::to_string(bgen_slot) + " " + std::to_string(max_new);
        } else {
            h = (images_path.empty() ? "GEN " : "GENI ") + std::to_string(max_new);
        }
        char b[128];
        if (s.temp > 0.0f) {
            std::snprintf(b, sizeof b, " temperature=%g", (double) s.temp); h += b;
            if (s.top_p > 0.0f && s.top_p < 1.0f) { std::snprintf(b, sizeof b, " top_p=%g", (double) s.top_p); h += b; }
            // strata's sampled path takes top_k in 1..64; 0 means "whole vocabulary" to llama.cpp
            int32_t top_k = s.top_k <= 0 ? 64 : std::min<int32_t>(s.top_k, 64);
            std::snprintf(b, sizeof b, " top_k=%d", top_k); h += b;
            if (s.min_p > 0.0f) { std::snprintf(b, sizeof b, " min_p=%g", (double) s.min_p); h += b; }
            if (s.seed != LLAMA_DEFAULT_SEED) { std::snprintf(b, sizeof b, " seed=%u", s.seed); h += b; }
        }
        const bool penalties = s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f;
        if (penalties && s.penalty_last_n != 0) {
            if (bgen_slot >= 0 && !engine_is_poly && !warned_strata_batch_penalties) {
                warned_strata_batch_penalties = true;
                SRV_WRN("%s", "strata does not apply repeat/frequency/presence penalties inside concurrent batch windows\n");
            }
            std::snprintf(b, sizeof b, " penalty_last_n=%d penalty_repeat=%g penalty_freq=%g penalty_present=%g",
                          s.penalty_last_n < 0 ? (int) n_ctx : s.penalty_last_n,
                          (double) s.penalty_repeat, (double) s.penalty_freq, (double) s.penalty_present);
            h += b;
        }
        if (!s.logit_bias.empty() && !engine_is_poly) {
            std::string lb = " logit_bias=";
            for (size_t i = 0; i < s.logit_bias.size(); ++i) {
                if (i) lb += ',';
                std::snprintf(b, sizeof b, "%d:%g", s.logit_bias[i].token, (double) s.logit_bias[i].bias);
                lb += b;
            }
            h += lb;
        }
        if (!images_path.empty()) {
            // GENI/BGENI ... image_pad=<id> <file> <ids>: the engine reads strata-vision records from the
            // file and places them at the runs of image_pad (src/poly/main.cpp take_pictures, generate.cpp for strata)
            // img_keys= (#2228): the conversation cache matches a picture by its key and grid, not its rows
            const std::string keys = strata_frontend::PictureCache::hex_list(image_keys);
            if (!keys.empty()) {
                h += " img_keys=" + keys;
            }
            h += " image_pad=" + std::to_string(image_pad_id) + " " + images_path;
        }
        return h;
    }

    // ---- pictures (step 8) ------------------------------------------------------------------------------------------

    // The projector file and the vision encoder, on the CPU: the GPU is the engine's. Fails when the projector's
    // output width is not the model's embedding width (the wrong mmproj for this model) or the front end has no token
    // for a picture's rows in this vocabulary: <|image_pad|> (Qwen), else the architecture's entry in
    // picture_placeholder.hpp (gemma4: <|image|>), which must be one control token.
    bool init_vision(const common_params & p, std::string & err) {
        int32_t proj_width = 0;
        {
            gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
            gguf_context * gg = gguf_init_from_file(p.mmproj.path.c_str(), gp);
            if (gg == nullptr) {
                err = "cannot read the projector file " + p.mmproj.path;
                return false;
            }
            const int64_t k = gguf_find_key(gg, "clip.vision.projection_dim");
            if (k >= 0) {
                proj_width = (int32_t) gguf_get_val_u32(gg, k);
            }
            gguf_free(gg);
        }
        if (proj_width <= 0) {
            err = "the projector file has no clip.vision.projection_dim: " + p.mmproj.path;
            return false;
        }
        // the vocab-only model has no hparams; the embedding width comes from the GGUF's metadata
        char arch[64] = {0}, val[32] = {0};
        int32_t want = 0;
        if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch) > 0 &&
            llama_model_meta_val_str(model, (std::string(arch) + ".embedding_length").c_str(), val, sizeof val) > 0) {
            want = std::atoi(val);
        }
        if (want <= 0) {
            err = "cannot read the model's embedding width from " + p.model.path;
            return false;
        }
        if (proj_width != want) {
            err = string_format("the projector writes rows of %d values but the model's embedding width is %d: %s is not this model's mmproj",
                                proj_width, want, p.mmproj.path.c_str());
            return false;
        }
        const strata_frontend::PicturePlaceholder pad = strata_frontend::choose_picture_placeholder(
            arch,
            [this](const std::string & text) { return std::vector<int32_t>(common_tokenize(vocab, text, false, true)); },
            [this](int32_t id) { return (llama_vocab_get_attr(vocab, id) & LLAMA_TOKEN_ATTR_CONTROL) != 0; });
        if (!pad.ok) {
            err = pad.err;
            return false;
        }
        if (p.mmproj_use_gpu && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) == nullptr) {
            // ggml in this build has no GPU backend (the engines bring their own CUDA; llama.cpp's ggml is built
            // without it), so mtmd would silently run on the CPU
            err = "--mmproj-gpu: this build's ggml has no GPU backend; the encoder can only run on the CPU";
            return false;
        }
        // mtmd's default logger writes every level to stderr, its debug line add_text() among them: the whole
        // rendered prompt, once per request, into the journal (USTRAT-14). Through the common log instead, where
        // debug lines need the server's verbosity raised.
        mtmd_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_DEBUG && common_log_get_verbosity_thold() < LOG_DEFAULT_DEBUG) return;
            common_log_add(common_log_main(), level, "%s", text);
        }, nullptr);
        mtmd_context_params cp = mtmd_context_params_default();
        // the request parser (server-common) replaces each image_url part by a marker that is random per process
        // (get_media_marker); mtmd must look for that same marker, as server-context.cpp sets it
        cp.media_marker  = get_media_marker();
        cp.use_gpu       = p.mmproj_use_gpu; // CPU unless --mmproj-gpu (main.cpp): the card is the engine's
        cp.print_timings = false;
        cp.warmup        = p.mmproj_use_gpu; // on the card, allocate the work buffers now, not at the first picture
        cp.n_threads     = p.cpuparams.n_threads > 0 ? p.cpuparams.n_threads
                                                     : std::max(1u, std::thread::hardware_concurrency() / 2);
        // the picture's row budget: upstream's installer gave the CPU encoder 300 tokens and the GPU one 1024
        // (setup.py VISION); the encoder's attention is quadratic in it (a 1920x1080 screenshot uncapped is 2040
        // rows: 146 s on a Ryzen 7 1700). --image-max-tokens overrides.
        cp.image_max_tokens = p.image_max_tokens > 0 ? p.image_max_tokens : (p.mmproj_use_gpu ? 1024 : 300);
        if (p.image_min_tokens > 0) {
            cp.image_min_tokens = p.image_min_tokens;
        }
        mctx = mtmd_init_from_file(p.mmproj.path.c_str(), model, cp);
        if (mctx == nullptr || !mtmd_support_vision(mctx)) {
            if (mctx) { mtmd_free(mctx); mctx = nullptr; }
            err = "cannot load the vision encoder " + p.mmproj.path;
            return false;
        }
        vision_width = proj_width;
        image_pad_id = pad.id;
        p_mmproj_gpu = p.mmproj_use_gpu;
        LOG_INF("vision: %s, rows of %d, encoder on the %s (%d CPU threads), at most %d rows a picture, image_pad=%d\n",
                p.mmproj.path.c_str(), vision_width, cp.use_gpu ? "GPU" : "CPU", cp.n_threads, cp.image_max_tokens, image_pad_id);
        LOG_INF("vision: the rows of the last %zu pictures (%zu MiB at most) are kept for the turns that resend them\n",
                pictures.max_entries(), pictures.max_bytes() >> 20);
        return true;
    }

    // Encodes the request's pictures (the media chunks of its tokens) into one file of strata-vision records and
    // writes the ids the engine reads: the text tokens as they are, a run of image_pad per picture, one per row.
    bool encode_pictures(Slot & sl, const server_task & t, std::vector<int32_t> & ids, std::string & err) {
        if (mctx == nullptr) {
            err = "images need the server started with --mmproj";
            return false;
        }
        std::FILE * f = open_pictures_file(sl, err);
        if (f == nullptr) {
            return false;
        }
        const bool filled = fill_pictures(sl, t, f, ids, err);
        const bool closed = std::fclose(f) == 0;
        if (!filled) {
            return false;
        }
        if (!closed) {
            err = "cannot write the pictures file";
            return false;
        }
        if (!ids.empty() && ids.back() == image_pad_id) {
            err = "a prompt cannot end in a picture";
            return false;
        }
        return true;
    }

    // the request's pictures file (sl.images_path, unlinked when the slot is released)
    std::FILE * open_pictures_file(Slot & sl, std::string & err) {
#ifdef _WIN32
        // %TEMP%\unbiased-strata-pictures-<pid>-<random>, made exclusively. Its path goes on the GENI line as one
        // field, so a temporary folder with a space or '=' is given by its short (8.3) name, or refused
        std::string path;
        std::FILE * f = strata_frontend::win::temp_file(path, err);
        if (f == nullptr) {
            return nullptr;
        }
        if (!strata_frontend::protocol_path_ok(path)) {
            const std::string short_name = strata_frontend::win::short_path(path);
            if (short_name.empty() || !strata_frontend::protocol_path_ok(short_name)) {
                std::fclose(f);
                strata_frontend::remove_file(path);
                err = "cannot hand the engine a pictures file: the temporary folder's path has a space or '=' (" +
                      strata_frontend::dir_name(path) + "); set TMP to a folder without one";
                return nullptr;
            }
            path = short_name;
        }
        sl.images_path = path;
        return f;
#else
        char name[] = "/tmp/unbiased-strata-pictures-XXXXXX";
        const int fd = ::mkstemp(name);
        if (fd < 0) {
            err = "cannot create the pictures file";
            return nullptr;
        }
        sl.images_path = name;
        std::FILE * f = ::fdopen(fd, "wb");
        if (f == nullptr) {
            ::close(fd);
            err = "cannot open the pictures file";
        }
        return f;
#endif
    }

    // the ids with every picture's rows written to `f` and image_pad in their place; sl.image_keys for the GENI line
    bool fill_pictures(Slot & sl, const server_task & t, std::FILE * f, std::vector<int32_t> & ids, std::string & err) {
        const size_t n = t.tokens.size();
        ids.reserve(n);
        sl.image_keys.clear();
        for (size_t i = 0; i < n;) {
            if (t.tokens[i] != LLAMA_TOKEN_NULL) {
                ids.push_back(t.tokens[i]);
                ++i;
                continue;
            }
            const mtmd_input_chunk * ch = image_chunk(t, i);
            if (ch == nullptr) {
                err = "only pictures are supported, not audio or video";
                return false;
            }
            const auto rows = picture_rows(ch, t.id, (int) sl.image_keys.size() + 1, err);
            if (rows == nullptr) {
                return false;
            }
            if (!write_rows(f, *rows)) {
                err = "short write to the pictures file";
                return false;
            }
            ids.insert(ids.end(), (size_t) rows->n_tok, image_pad_id);
            sl.image_keys.push_back(strata_frontend::PictureCache::engine_key(chunk_id(ch)));
            i += (size_t) rows->n_tok;
        }
        return true;
    }

    // the image chunk at position i of the task's tokens, nullptr for anything else
    static const mtmd_input_chunk * image_chunk(const server_task & t, size_t i) {
        const mtmd_input_chunk * ch = nullptr;
        try {
            ch = t.tokens.find_chunk(i).get();
        } catch (const std::exception &) {
            return nullptr;
        }
        if (ch == nullptr || mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            return nullptr;
        }
        return ch;
    }

    // mtmd names a bitmap by the SHA-256 of its bytes; the chunk carries it (empty for a placeholder)
    static std::string chunk_id(const mtmd_input_chunk * ch) {
        const char * id = mtmd_input_chunk_get_id(ch);
        return id == nullptr ? std::string() : std::string(id);
    }

    // one picture's rows: the cache's copy when the picture was seen before, else encoded now and remembered
    strata_frontend::PictureCache::Rows picture_rows(const mtmd_input_chunk * ch, int task_id, int index, std::string & err) {
        const std::string key = chunk_id(ch);
        if (auto hit = pictures.find(key)) {
            SRV_INF("task %d: picture %d: %d rows (%dx%d) from the cache\n", task_id, index, hit->n_tok, hit->nx, hit->ny);
            return hit;
        }
        const auto t0 = std::chrono::steady_clock::now();
        strata_frontend::PictureRows rows;
        if (!encode_rows(ch, index, rows, err)) {
            return nullptr;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        SRV_INF("task %d: picture %d: %d rows (%dx%d) encoded in %.0f ms on the %s\n", task_id, index, rows.n_tok, rows.nx, rows.ny, ms,
                p_mmproj_gpu ? "GPU" : "CPU");
        return pictures.put(key, std::move(rows));
    }

    // the projector's output for one chunk
    bool encode_rows(const mtmd_input_chunk * ch, int index, strata_frontend::PictureRows & rows, std::string & err) {
        const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(ch);
        if (mtmd_encode_chunk(mctx, ch) != 0) {
            err = "the vision encoder failed";
            return false;
        }
        const float * embd = mtmd_get_output_embd(mctx);
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
        if (embd == nullptr || it == nullptr || n_tok < 1) {
            err = "the vision encoder returned nothing";
            return false;
        }
        if (!picture_grid(it, n_tok, rows.nx, rows.ny)) {
            err = string_format("picture %d: %d rows are not a grid (tiled encoders are not supported)", index, n_tok);
            return false;
        }
        rows.n_tok = n_tok;
        rows.width = vision_width;
        rows.embd.assign(embd, embd + (size_t) n_tok * (size_t) vision_width);
        return true;
    }

    // the grid from the decoder positions of the last row (strata-vision does the same). A model without M-RoPE
    // (Gemma 4: its rope is NEOX, so mtmd's MTMD_POS_TYPE_NORMAL) gives every row x = y = i, so the last row says
    // n_tok by n_tok: that is a line of n_tok rows, nx = n_tok and ny = 1, as mtmd itself counts it.
    static bool picture_grid(const mtmd_image_tokens * it, int32_t n_tok, int32_t & nx, int32_t & ny) {
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n_tok - 1);
        nx = (int32_t) last.x + 1;
        ny = (int32_t) last.y + 1;
        if (n_tok > 1 && nx == n_tok && ny == n_tok) {
            ny = 1;
        }
        return (int64_t) nx * ny == n_tok;
    }

    // one strata-vision record: the header, then the rows
    static bool write_rows(std::FILE * f, const strata_frontend::PictureRows & r) {
        const int32_t hdr[5] = {0x31455653, r.n_tok, r.nx, r.ny, r.width};
        if (std::fwrite(hdr, sizeof hdr, 1, f) != 1) {
            return false;
        }
        return std::fwrite(r.embd.data(), sizeof(float), r.embd.size(), f) == r.embd.size();
    }

    Slot * ctl_slot() {
        if (ctl_owner == -2) {
            return solo_slot.active() ? &solo_slot : nullptr;
        }
        if (ctl_owner >= 0 && (size_t) ctl_owner < bslots.size()) {
            return bslots[(size_t) ctl_owner].active() ? &bslots[(size_t) ctl_owner] : nullptr;
        }
        return nullptr;
    }

    Slot * bslot_of(int s) {
        if (s >= 0 && (size_t) s < bslots.size() && bslots[(size_t) s].active()) {
            return &bslots[(size_t) s];
        }
        return nullptr;
    }

    void cancel_task(int id_target) {
        // 1. Waiting in queue: drop immediately
        for (auto it = wait_queue.begin(); it != wait_queue.end(); ++it) {
            if ((*it)->id == id_target) {
                SRV_INF("task %d: cancelled while waiting in queue\n", id_target);
                wait_queue.erase(it);
                return;
            }
        }
        // 2. Solo slot
        if (solo_slot.active() && solo_slot.task->id == id_target) {
            if (solo_slot.cancelled) {
                return;
            }
            SRV_INF("task %d: cancelled by the client, stopping solo request\n", id_target);
            solo_slot.cancelled = true;
            solo_slot.promote_on_done = false;
            if (!solo_slot.stop_sent &&
                (solo_slot.engine_acked || Engine::now_ms() - solo_slot.t_launched_ms >= 150)) {
                solo_slot.stop_sent = true;
                solo_slot.stop_sent_before_ack = !solo_slot.engine_acked;
                if (!engine.stop()) {
                    solo_slot.release();
                    if (ctl_owner == -2) {
                        ctl_owner = -1;
                    }
                }
            }
            return;
        }
        // 3. Batch slots
        for (auto & sl : bslots) {
            if (!sl.active() || sl.task->id != id_target) {
                continue;
            }
            if (sl.cancelled) {
                return;
            }
            SRV_INF("task %d (slot %d): cancelled by the client (state=%s)\n",
                    id_target, sl.id, slot_phase_name(sl.phase));
            sl.cancelled       = true;
            sl.demote_on_bdone = false;
            sl.cap_on_bdone    = false;
            if (sl.phase == SlotPhase::RE_ADMIT || sl.phase == SlotPhase::YIELDED_WAIT) {
                sl.release();
                return;
            }
            if (sl.phase == SlotPhase::ADMITTING) {
                if (!sl.stop_sent &&
                    (sl.engine_acked || Engine::now_ms() - sl.t_launched_ms >= 150)) {
                    sl.stop_sent = true;
                    sl.stop_sent_before_ack = !sl.engine_acked;
                    if (!engine.stop()) {
                        sl.release();
                        if (ctl_owner == sl.id) {
                            ctl_owner = -1;
                        }
                    }
                }
                return;
            }
            if (sl.phase == SlotPhase::DECODING) {
                sl.phase = SlotPhase::STOPPING;
                if (!sl.stop_sent) {
                    sl.stop_sent = true;
                    if (!engine.bstop(sl.id)) {
                        sl.release();
                    }
                }
                return;
            }
            // STOPPING: already draining to BDONE; cancelled=true ensures no final response is sent
            return;
        }
    }

    void fail_all_tasks(const std::string & msg, enum error_type type) {
        if (solo_slot.active()) {
            if (!solo_slot.cancelled) {
                send_error(*solo_slot.task, msg, type);
            }
            solo_slot.release();
        }
        for (auto & sl : bslots) {
            if (sl.active()) {
                if (!sl.cancelled) {
                    send_error(*sl.task, msg, type);
                }
                sl.release();
            }
        }
        while (!wait_queue.empty()) {
            auto t = std::move(wait_queue.front());
            wait_queue.pop_front();
            send_error(*t, msg, type);
        }
        ctl_owner = -1;
    }

    void on_ctl_acked(Slot & sl) {
        sl.engine_acked = true;
        if (sl.stop_sent_before_ack) {
            sl.stop_sent_before_ack = false;
            if (sl.cancelled || sl.promote_on_done || sl.cap_cut || !sl.has_next_token) {
                engine.stop();
            }
        }
    }

    void handle_line(const EngineLine & line) {
        switch (line.kind) {
            case EngineLine::TOKEN:
                if (Slot * sl = ctl_slot()) {
                    on_ctl_acked(*sl);
                    if (!sl->cancelled && sl->has_next_token) {
                        on_token(*sl, line.token);
                    }
                }
                break;

            case EngineLine::BTOKEN:
                if (Slot * sl = bslot_of(line.slot)) {
                    if (!sl->cancelled && sl->has_next_token) {
                        on_token(*sl, line.token);
                    }
                }
                break;

            case EngineLine::RESUME:
                if (Slot * sl = ctl_slot()) {
                    on_ctl_acked(*sl);
                    if (sl->gens <= 1 && sl->yields_done == 0) {   // a continuation or yield resume is not the client's cached prompt
                        sl->stats.n_prompt_cached = (uint64_t) line.n;
                    }
                }
                break;

            case EngineLine::PP:
                if (Slot * sl = ctl_slot()) {
                    on_ctl_acked(*sl);
                    if (sl->gens > 1) {
                        break;              // the same: no prompt progress in the middle of a reply
                    }
                    sl->pp_done  = line.pp_done;
                    sl->pp_total = line.pp_total;
                    sl->pp_tps   = line.pp_tps;
                    sl->pp_seen  = true;
                    if (!sl->cancelled && sl->task->params.stream && sl->task->params.return_progress) {
                        send_partial_response(*sl, completion_token_output{}, /* is_progress */ true, false, line.pp_done);
                    }
                }
                break;

            case EngineLine::YIELDED:
                if (Slot * sl = bslot_of(line.slot)) {
                    sl->yielded_flag = true;
                    sl->yielded_at   = line.yielded_at;
                    SRV_INF("task %d (slot %d): yielded prompt read at %lld tokens\n",
                            sl->task->id, sl->id, line.yielded_at);
                }
                break;

            case EngineLine::DONE:
                on_done(line);
                break;

            case EngineLine::BADM:
                on_badm(line);
                break;

            case EngineLine::BDONE:
                on_bdone(line);
                break;

            case EngineLine::ERR:
                if (Slot * sl = ctl_slot()) {
                    SRV_ERR("task %d (slot %d): engine: %s\n", sl->task->id, sl->display_id(), line.message.c_str());
                    if (!sl->cancelled) {
                        send_error(*sl->task, "engine: " + line.message, ERROR_TYPE_SERVER);
                    }
                    ctl_owner = -1;
                    sl->release();
                } else {
                    // Asynchronous batch-step error (no control owner): engine cannot continue safely
                    SRV_ERR("engine batch error: %s\n", line.message.c_str());
                    fail_all_tasks("engine: " + line.message, ERROR_TYPE_SERVER);
                }
                break;

            case EngineLine::EOF_:
                SRV_ERR("%s", "the engine closed its output during a request\n");
                fail_all_tasks("the engine exited during the request", ERROR_TYPE_UNAVAILABLE);
                engine_dead = true;
                queue_tasks.terminate();
                break;

            case EngineLine::INFO:
                LOG_INF("engine: %s\n", line.raw.c_str());
                break;

            case EngineLine::REUSED:
            case EngineLine::OTHER:
            case EngineLine::NONE:
                break;
        }
    }

    bool accept_special_token(const Slot & sl, llama_token token) const {
        return params.special ||
            sl.task->params.sampling.preserved_tokens.find(token) != sl.task->params.sampling.preserved_tokens.end();
    }

    // mirrors post_decode + process_token in server-context.cpp. forced: a token of the thinking cap's forced sequence,
    // written here, not by the engine
    void on_token(Slot & sl, llama_token tok, bool forced = false) {
        // the prompt is read when the ENGINE writes its first token: the forced tokens a thinking cap of 0 writes at
        // the launch, before the engine has read anything, are not that moment (they made the reply's prompt time
        // ~0 ms, Ubuntu VM, 17 November 2026). The stats refuse a generation time before a prompt time, so those
        // tokens are counted without one.
        if (!forced && sl.stats.t_prompt_last == 0) {
            sl.stats.update_prompt_last();
        }
        sl.stats.n_gen++;
        if (sl.stats.t_prompt_last > 0) {
            sl.stats.update_gen_last();
        }
        sl.written.push_back(tok);

        completion_token_output result;
        result.tok          = tok;
        result.prob         = 1.0f;
        result.text_to_send = common_token_to_piece(vocab, tok, accept_special_token(sl, tok));

        const std::string token_str = result.text_to_send;
        sl.generated_text += token_str;
        if (sl.task->params.return_tokens) {
            sl.generated_tokens.push_back(tok);
        }
        sl.has_next_token = true;

        const bool incomplete = validate_utf8(sl.generated_text) < sl.generated_text.size();

        if (!incomplete) {
            size_t pos = std::min(sl.n_sent_text, sl.generated_text.size());
            const std::string str_test = sl.generated_text.substr(pos);
            bool send_text = true;

            size_t stop_pos = sl.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                sl.generated_text.erase(sl.generated_text.begin() + pos + stop_pos, sl.generated_text.end());
                pos = std::min(sl.n_sent_text, sl.generated_text.size());
            } else if (sl.has_next_token && !llama_vocab_is_eog(vocab, tok)) {
                stop_pos  = sl.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            if (send_text) {
                result.text_to_send = sl.generated_text.substr(pos, std::string::npos);
                sl.n_sent_text += result.text_to_send.size();
            } else {
                result.text_to_send = "";
            }
            if (sl.task->params.stream) {
                send_partial_response(sl, result, false, false);
            }
        }

        if (sl.stats.n_gen > 0 && sl.has_next_token && !sl.has_budget()) {
            sl.stop           = STOP_TYPE_LIMIT;
            sl.has_next_token = false;
        }
        if (result.text_to_send.find('\n') != std::string::npos) {
            sl.has_new_line = true;
        }
        if (llama_vocab_is_eog(vocab, tok)) {
            sl.stop           = STOP_TYPE_EOS;
            sl.has_next_token = false;
        }

        const bool is_solo = (sl.id < 0);
        const bool is_decoding_batch = (sl.id >= 0 && sl.phase == SlotPhase::DECODING);

        // the thinking cap: every token the engine writes is counted, the ones it writes after the stop too (they are
        // the reply's, and an end tag among them ends the thinking as the model wrote it). When the count runs out
        // the engine's request/slot is stopped; on_done/on_bdone continues it with the forced tokens.
        if (!forced && sl.cap) {
            const std::string piece = common_token_to_piece(vocab, tok, false);
            sl.cap->accept(tok, validate_utf8(piece) == piece.size());
            if (sl.cap->due() && !sl.cap_cut && sl.has_next_token) {
                sl.cap_cut = true;
                SRV_INF("task %d (slot %d): thinking cap of %d tokens reached after %d tokens of the reply: stopping "
                        "to go on after the budget message\n",
                        sl.task->id, sl.display_id(), sl.cap->budget(), (int) sl.stats.n_gen);
                if (is_solo) {
                    if (!sl.stop_sent) {
                        sl.stop_sent = true;
                        sl.stop_sent_before_ack = !sl.engine_acked;
                        if (!engine.stop()) {
                            sl.cap_cut = false;
                            sl.stop_sent = false;
                            sl.stop_sent_before_ack = false;
                        }
                    }
                } else if (is_decoding_batch) {
                    sl.cap_on_bdone = true;
                    sl.phase        = SlotPhase::STOPPING;
                    sl.stop_sent    = true;
                    if (!engine.bstop(sl.id)) {
                        sl.cap_cut = false;
                        sl.cap_on_bdone = false;
                    }
                }
                // Note: if sl.phase == ADMITTING (first token of BGEN), on_badm() handles cap_cut cleanly once BADM arrives.
            }
        }

        // a stop the engine may not know about (stop string, our limit, or vocab EOG): stop it and drain cleanly
        if (!sl.has_next_token && !sl.stop_sent) {
            if (is_solo && sl.stop != STOP_TYPE_EOS) {
                sl.stop_sent = true;
                engine.stop();
            } else if (is_decoding_batch) {
                // In batch decoding, also send BSTOP on vocab EOG in case a model-specific stop token (e.g. Gemma <turn|>)
                // differs from the engine's own EOS list (#1994); BSTOP on an already-ended slot is a safe no-op.
                sl.stop_sent = true;
                sl.phase     = SlotPhase::STOPPING;
                engine.bstop(sl.id);
            }
        }
    }

    void apply_done_accounting(Slot & sl, const EngineLine & d, bool & prompt_mismatch) {
        prompt_mismatch = false;
        const server_task & t = *sl.task;
        SRV_INF("task %d (slot %d): DONE produced=%lld prompt=%lld prompt_ms=%.1f decode_ms=%.1f finish=%s drafts=%lld/%lld reused=%lld\n",
                t.id, sl.display_id(), d.produced, d.prompt_n, d.prompt_ms, d.decode_ms, d.finish.c_str(),
                d.draft_accepted, d.draft_offered, d.reused);

        if (d.prompt_n != sl.expect_prompt_n) {
            SRV_ERR("task %d: engine prompt size mismatch: sent %lld, engine reports %lld; refusing the response\n",
                    t.id, sl.expect_prompt_n, d.prompt_n);
            prompt_mismatch = true;
            return;
        }

        // the request's own prompt figures come from its first GEN/BGEN line; a continuation after promotion or
        // thinking cap reads only the newest tokens and is not the client's prompt
        if (sl.gens <= 1 && sl.yields_done == 0) {
            const long long client_n = (long long) sl.prompt_ids.size();
            sl.stats.n_prompt_cached    = (uint64_t) std::min<long long>(client_n, std::max<long long>(d.reused, (long long) sl.stats.n_prompt_cached));
            sl.stats.n_prompt_processed = (uint64_t) std::max<long long>(0, client_n - (long long) sl.stats.n_prompt_cached);
        } else {
            SRV_INF("task %d (slot %d): continuation read %lld of its %lld tokens (%lld reused)\n",
                    t.id, sl.display_id(), d.prompt_n - d.reused, d.prompt_n, d.reused);
        }
        sl.drafts_offered  += d.draft_offered;
        sl.drafts_accepted += d.draft_accepted;
        sl.stats.n_draft_tokens     = (uint64_t) sl.drafts_offered;
        sl.stats.n_draft_accepted   = (uint64_t) sl.drafts_accepted;
        if (sl.stats.t_prompt_last == 0 && d.produced > 0) {
            sl.stats.update_prompt_last();
        }
        if (sl.stats.t_gen_last == 0 && sl.stats.n_gen > 0) {
            sl.stats.update_gen_last();
        }
    }

    void on_done(const EngineLine & d) {
        Slot * sl = ctl_slot();
        if (sl == nullptr) {
            return;
        }
        // BGEN admission: stash DONE and finish transition on the immediately following BADM <slot> <0|1>.
        if (ctl_owner >= 0) {
            bool mismatch = false;
            apply_done_accounting(*sl, d, mismatch);
            sl->got_bgen_done     = true;
            sl->pending_bgen_done = d;
            sl->bgen_had_error    = mismatch;
            return;
        }

        // Solo GEN finished: free the control channel first
        ctl_owner = -1;
        bool mismatch = false;
        apply_done_accounting(*sl, d, mismatch);
        if (mismatch) {
            if (!sl->cancelled) {
                send_error(*sl->task, "engine response prompt size mismatch", ERROR_TYPE_SERVER);
            }
            finish_slot(*sl);
            return;
        }
        if (sl->cancelled) {
            finish_slot(*sl);
            return;
        }
        if (d.finish == "nonfinite") {
            send_error(*sl->task, "the engine produced non-finite logits", ERROR_TYPE_SERVER);
            finish_slot(*sl);
            return;
        }
        // Solo -> Batch promotion: move active solo request into a free batch slot and re-admit via BGEN
        if (sl->promote_on_done && d.finish == "cancel" && sl->has_next_token && sl->stop == STOP_TYPE_NONE) {
            sl->promote_on_done = false;
            if (sl->cap && sl->cap->due()) {
                flush_cap_forced(*sl);
            }
            const long long left = sl->remaining_budget();
            if (sl->has_next_token && left > 0) {
                const int b = pick_idle_bslot(sl->prompt_ids);
                if (b >= 0) {
                    Slot & dst = bslots[(size_t) b];
                    sl->move_request_to(dst);
                    dst.phase = SlotPhase::RE_ADMIT;
                    SRV_INF("task %d: moved from solo to batch slot %d (%zu tokens written, %lld remaining)\n",
                            dst.task->id, b, dst.written.size(), left);
                    return;
                }
            }
        }
        if (sl->stats.t_prompt_last == 0) {
            sl->stats.update_prompt_last();
        }
        // Thinking cap on solo path
        if (sl->cap_cut && d.finish == "cancel" && sl->has_next_token && sl->stop == STOP_TYPE_NONE) {
            continue_after_cap_solo(*sl);
            return;
        }
        if (sl->stop == STOP_TYPE_NONE) {
            if (d.finish == "length") {
                sl->stop      = STOP_TYPE_LIMIT;
                sl->truncated = false;
            } else {
                sl->stop = STOP_TYPE_EOS;
            }
        }
        send_final_response(*sl);
        finish_slot(*sl);
    }

    void on_badm(const EngineLine & b) {
        const int sid = b.slot;
        if (ctl_owner == sid) {
            ctl_owner = -1;
        }
        Slot * sl = bslot_of(sid);
        if (sl == nullptr) {
            return;
        }
        const EngineLine d = sl->pending_bgen_done;
        const bool had_mismatch = sl->bgen_had_error;
        sl->got_bgen_done  = false;
        sl->bgen_had_error = false;

        if (b.badm_continues) {
            // Engine activated batch slot `sid`. If we already need to stop (error, cancel, stop-word, cap), BSTOP it now.
            if (had_mismatch || sl->cancelled || d.finish == "nonfinite" || !sl->has_next_token || sl->cap_cut) {
                if (had_mismatch && !sl->cancelled) {
                    send_error(*sl->task, "engine response prompt size mismatch", ERROR_TYPE_SERVER);
                    sl->cancelled = true;
                } else if (d.finish == "nonfinite" && !sl->cancelled) {
                    send_error(*sl->task, "the engine produced non-finite logits", ERROR_TYPE_SERVER);
                    sl->cancelled = true;
                } else if (sl->cap_cut && sl->has_next_token && sl->stop == STOP_TYPE_NONE) {
                    sl->cap_on_bdone = true;
                }
                sl->phase     = SlotPhase::STOPPING;
                sl->stop_sent = true;
                if (!engine.bstop(sl->id)) {
                    finish_slot(*sl);
                }
                return;
            }
            sl->phase = SlotPhase::DECODING;
            SRV_INF("task %d (slot %d): admitted into batch decoding\n", sl->task->id, sl->id);
            return;
        }

        // BADM <slot> 0: slot is NOT active in the engine.
        if (had_mismatch) {
            if (!sl->cancelled) {
                send_error(*sl->task, "engine response prompt size mismatch", ERROR_TYPE_SERVER);
            }
            finish_slot(*sl);
            return;
        }
        if (sl->yielded_flag) {
            sl->yielded_flag = false;
            sl->yield_sent   = false;
            if (sl->cancelled) {
                finish_slot(*sl);
                return;
            }
            ++sl->yields_done;
            sl->phase = SlotPhase::YIELDED_WAIT;
            return;
        }
        if (sl->stats.t_prompt_last == 0) {
            sl->stats.update_prompt_last();
        }
        if (sl->cancelled) {
            finish_slot(*sl);
            return;
        }
        if (d.finish == "nonfinite") {
            send_error(*sl->task, "the engine produced non-finite logits", ERROR_TYPE_SERVER);
            finish_slot(*sl);
            return;
        }
        if (sl->cap_cut && sl->has_next_token && sl->stop == STOP_TYPE_NONE) {
            continue_after_cap_batch(*sl);
            return;
        }
        if (sl->stop == STOP_TYPE_NONE) {
            if (d.finish == "length") {
                sl->stop      = STOP_TYPE_LIMIT;
                sl->truncated = false;
            } else {
                sl->stop = STOP_TYPE_EOS;
            }
        }
        send_final_response(*sl);
        finish_slot(*sl);
    }

    void on_bdone(const EngineLine & d) {
        Slot * sl = bslot_of(d.slot);
        if (sl == nullptr) {
            return;
        }
        const server_task & t = *sl->task;
        SRV_INF("task %d (slot %d): BDONE produced=%lld finish=%s decode_ms=%.1f\n",
                t.id, sl->id, d.produced, d.finish.c_str(), d.decode_ms);

        if (sl->stats.t_prompt_last == 0) {
            sl->stats.update_prompt_last();
        }
        if (sl->stats.t_gen_last == 0 && sl->stats.n_gen > 0) {
            sl->stats.update_gen_last();
        }
        if (sl->cancelled) {
            finish_slot(*sl);
            return;
        }
        if (d.finish == "nonfinite") {
            send_error(t, "the engine produced non-finite logits", ERROR_TYPE_SERVER);
            finish_slot(*sl);
            return;
        }
        // Batch -> Solo demotion when lone slot was stopped via BSTOP
        if (sl->demote_on_bdone && d.finish == "cancel" && sl->has_next_token && sl->stop == STOP_TYPE_NONE) {
            sl->demote_on_bdone = false;
            if (sl->cap && sl->cap->due()) {
                flush_cap_forced(*sl);
            }
            const long long left = sl->remaining_budget();
            if (sl->has_next_token && left > 0) {
                bool other_active = solo_slot.active() || !wait_queue.empty() || ctl_owner != -1;
                for (const auto & o : bslots) {
                    if (o.id != sl->id && !o.is_idle()) {
                        other_active = true;
                        break;
                    }
                }
                if (!other_active) {
                    sl->remember_prefix(++lru_clock);
                    sl->move_request_to(solo_slot);
                    ++solo_slot.demotes_done;
                    launch_solo_continuation(solo_slot);
                    return;
                }
                // Another task arrived while draining BDONE: stay in batch and re-admit
                sl->phase = SlotPhase::RE_ADMIT;
                return;
            }
        }
        // Thinking cap on a batch slot
        if (sl->cap_on_bdone && d.finish == "cancel" && sl->has_next_token && sl->stop == STOP_TYPE_NONE) {
            sl->cap_on_bdone = false;
            continue_after_cap_batch(*sl);
            return;
        }
        if (sl->stop == STOP_TYPE_NONE) {
            if (d.finish == "length") {
                sl->stop      = STOP_TYPE_LIMIT;
                sl->truncated = false;
            } else {
                sl->stop = STOP_TYPE_EOS;
            }
        }
        send_final_response(*sl);
        finish_slot(*sl);
    }

    void finish_slot(Slot & sl) {
        if (sl.id >= 0) {
            sl.remember_prefix(++lru_clock);
        }
        sl.release();
        queue_tasks.pop_deferred_task(-1);
    }

    void flush_cap_forced(Slot & sl) {
        sl.cap_cut = false;
        if (sl.cap && sl.cap->due()) {
            for (const int32_t tok : std::vector<int32_t>(sl.cap->forced())) {
                on_token(sl, tok, /* forced */ true);
                if (!sl.has_next_token) {
                    break;
                }
            }
            sl.cap->forced_written();
            SRV_INF("task %d (slot %d): thinking cap: wrote the %zu forced tokens\n",
                    sl.task->id, sl.display_id(), sl.cap->forced().size());
        } else {
            SRV_INF("task %d (slot %d): thinking cap: the model closed its thinking itself after the stop; nothing forced\n",
                    sl.task->id, sl.display_id());
        }
    }

    void launch_solo_continuation(Slot & sl) {
        const server_task & t = *sl.task;
        const long long left = sl.remaining_budget();
        if (!sl.has_next_token || left <= 0) {
            if (sl.stop == STOP_TYPE_NONE) {
                sl.stop = STOP_TYPE_LIMIT;
            }
            send_final_response(sl);
            finish_slot(sl);
            return;
        }
        std::vector<int32_t> ids = sl.prompt_ids;
        ids.insert(ids.end(), sl.written.begin(), sl.written.end());
        const std::string header = gen_header(t, (int32_t) left, sl.images_path, sl.image_keys, /* bgen_slot */ -1);
        if (!engine.send_request(header, ids)) {
            send_error(t, "the engine is not running", ERROR_TYPE_UNAVAILABLE);
            finish_slot(sl);
            return;
        }
        sl.phase           = SlotPhase::SOLO_RUN;
        sl.engine_acked    = false;
        sl.stop_sent_before_ack = false;
        sl.t_launched_ms   = Engine::now_ms();
        sl.expect_prompt_n = (long long) ids.size();
        sl.stop_sent       = false;
        ++sl.gens;
        ctl_owner = -2;
        SRV_INF("task %d: continued on solo path, GEN %lld prompt=%zu (%zu written)\n",
                t.id, left, ids.size(), sl.written.size());
    }

    // The thinking cap ran out on the solo path: write the forced tokens and continue on solo GEN.
    void continue_after_cap_solo(Slot & sl) {
        flush_cap_forced(sl);
        launch_solo_continuation(sl);
    }

    // The thinking cap ran out on a batch slot: write the forced tokens and queue RE_ADMIT on that slot.
    void continue_after_cap_batch(Slot & sl) {
        flush_cap_forced(sl);
        const long long left = sl.remaining_budget();
        if (!sl.has_next_token || left <= 0) {
            if (sl.stop == STOP_TYPE_NONE) {
                sl.stop = STOP_TYPE_LIMIT;
            }
            send_final_response(sl);
            finish_slot(sl);
            return;
        }
        sl.phase = SlotPhase::RE_ADMIT;
    }

    // mirrors send_partial_response in server-context.cpp
    void send_partial_response(Slot & sl, const completion_token_output & tkn, bool is_progress, bool is_begin, long long pp_done = 0) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();
        const server_task & t = *sl.task;

        res->id      = t.id;
        res->id_slot = sl.display_id();
        res->index   = t.index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = t.n_tokens();
            res->progress.cache     = (int32_t) sl.stats.n_prompt_cached;
            res->progress.processed = (int32_t) pp_done;
            res->progress.time_ms   = sl.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
        }

        res->n_decoded             = (int32_t) sl.stats.n_gen;
        res->n_prompt_tokens       = t.n_tokens();
        res->n_prompt_tokens_cache = (int32_t) sl.stats.n_prompt_cached;
        res->post_sampling_probs   = t.params.post_sampling_probs;

        res->verbose           = t.params.verbose;
        res->res_type          = t.params.res_type;
        res->oaicompat_model   = t.params.oaicompat_model;
        res->oaicompat_cmpl_id = t.params.oaicompat_cmpl_id;

        if (sl.stop != STOP_TYPE_NONE || t.params.timings_per_token) {
            res->stats = sl.stats;
        }
        queue_results.send(std::move(res));
    }

    // mirrors send_final_response in server-context.cpp
    void send_final_response(Slot & sl) {
        auto res = std::make_unique<server_task_result_cmpl_final>();
        server_task & t = *sl.task;

        res->id      = t.id;
        res->id_slot = sl.display_id();
        res->index   = t.index;

        if (t.params.stream) {
            res->content = "";
            res->tokens  = llama_tokens{};
        } else {
            res->content = std::move(sl.generated_text);
            res->tokens  = std::move(sl.generated_tokens);
        }
        res->stats           = sl.stats;
        res->prompt          = tokens_to_str(vocab, t.tokens.get_text_tokens());
        res->response_fields = std::move(t.params.response_fields);

        res->truncated             = sl.truncated;
        res->n_decoded             = (int32_t) sl.stats.n_gen;
        res->n_prompt_tokens       = t.n_tokens();
        res->n_prompt_tokens_cache = (int32_t) sl.stats.n_prompt_cached;
        res->n_tokens_cached       = t.n_tokens() + (int32_t) sl.stats.n_gen;
        res->has_new_line          = sl.has_new_line;
        res->stopping_word         = sl.stopping_word;
        res->stop                  = sl.stop;
        res->post_sampling_probs   = t.params.post_sampling_probs;

        res->verbose           = t.params.verbose;
        res->stream            = t.params.stream;
        // always report usage in the final streamed chunk: upstream PolyStrata's server does, and its clients
        // (tools/strata_bench.py reads prompt_tokens from it) do not send stream_options.include_usage
        res->include_usage     = true;
        res->res_type          = t.params.res_type;
        res->oaicompat_model   = t.params.oaicompat_model;
        res->oaicompat_cmpl_id = t.params.oaicompat_cmpl_id;

        res->generation_params = t.params;

        // cumulative server metrics
        metrics.add_prompt(sl.stats.n_prompt_processed, (uint64_t) std::max<double>(0, sl.stats.t_prompt_ms() * 1000));
        metrics.add_prompt_cached(sl.stats.n_prompt_cached);
        metrics.predict.add(sl.stats.n_gen, sl.stats.n_gen_steps(), (uint64_t) sl.stats.t_gen_us());
        metrics.n_draft_tokens   += sl.stats.n_draft_tokens;
        metrics.n_draft_accepted += sl.stats.n_draft_accepted;

        queue_results.send(std::move(res));
    }

    server_metrics metrics;

    // ---- routes ----------------------------------------------------------------------------------------------------

    std::unique_ptr<res_generator> create_response() {
        return std::make_unique<res_generator>(queue_tasks, queue_results);
    }

    json model_info_json() const {
        json modalities = json::array({"text"});
        if (chat_params.allow_image) {
            modalities.push_back("image");
        }
        return json {
            {"id",       model_name},
            {"object",   "model"},
            {"created",  std::time(0)},
            {"owned_by", "unbiasedstrata"},
            {"context_length",   n_ctx},
            {"input_modalities", modalities},
            {"meta", {
                {"vocab_type",  llama_vocab_type(vocab)},
                {"n_vocab",     llama_vocab_n_tokens(vocab)},
                {"n_ctx",       n_ctx},
                {"engine",      engine_is_poly ? "strata-poly" : "strata"},
            }},
        };
    }

    // ---- the literals of a request (literals.hpp) ----------------------------------------------------------------

    // the control tokens' texts and the marker-like added tokens' texts, from the vocabulary
    void init_literals() {
        std::vector<std::string> texts;
        const int32_t n = llama_vocab_n_tokens(vocab);
        for (int32_t id = 0; id < n; ++id) {
            const llama_token_attr attr = llama_vocab_get_attr(vocab, id);
            const char * text = llama_vocab_get_text(vocab, id);
            if (text == nullptr || *text == '\0') continue;
            if (attr & LLAMA_TOKEN_ATTR_CONTROL) {
                texts.emplace_back(text);
            } else if ((attr & LLAMA_TOKEN_ATTR_USER_DEFINED) && strata_frontend::Literals::marker_like(text)) {
                texts.emplace_back(text);
            }
        }
        literals = strata_frontend::Literals::from_texts(std::move(texts));
        LOG_INF("literals: %zu control-token texts are text inside a message%s\n", literals.tags.size(),
                literals.think_open.empty() ? "" : " (an assistant message keeps a leading <think> block)");
    }

    // the first UTF-8 character boundary at or after the middle of `s`; 0 when `s` is one character
    static size_t utf8_half(const std::string & s) {
        size_t cut = s.size() / 2;
        while (cut < s.size() && ((unsigned char) s[cut] & 0xC0) == 0x80) ++cut;
        return cut < s.size() ? cut : 0;
    }

    // Text inside a plain span, tokenized as text. parse_special=false keeps the control tokens as text; an added
    // token the tokenizer matches regardless (USER_DEFINED: <think>, <tool_call> in Qwen's vocabulary) is split in
    // two and each half tokenized again, until no piece is one. A one-character added token is that character.
    void tokenize_plain(const std::string & text, llama_tokens & out) const {
        for (llama_token t : common_tokenize(vocab, text, false, false)) {
            const llama_token_attr attr = llama_vocab_get_attr(vocab, t);
            if ((attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) == 0) {
                out.push_back(t);
                continue;
            }
            const std::string piece = common_token_to_piece(vocab, t, true);
            const size_t cut = utf8_half(piece);
            if (cut == 0) { // one character: that character
                out.push_back(t);
                continue;
            }
            tokenize_plain(piece.substr(0, cut), out);
            tokenize_plain(piece.substr(cut), out);
        }
    }

    // the rendered prompt tokenized: the plain spans (literals.hpp) as text, the rest with specials parsed and the
    // media markers resolved, as process_mtmd_prompt / tokenize_input_prompts do for a prompt without plain spans
    server_tokens tokenize_prompt(const std::string & prompt, const std::vector<std::pair<size_t, size_t>> & plain,
                                  const std::vector<raw_buffer> & files) const {
        server_tokens out(llama_tokens{}, mctx != nullptr);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        if (add_bos) {
            out.push_back(llama_vocab_bos(vocab));
        }
        const std::string marker = mctx != nullptr ? std::string(get_media_marker()) : std::string();
        size_t next_file = 0;
        auto special_segment = [&](const std::string & seg) {
            if (seg.empty()) return;
            size_t n_media = 0;
            if (!marker.empty()) {
                for (size_t p = seg.find(marker); p != std::string::npos; p = seg.find(marker, p + marker.size())) ++n_media;
            }
            if (n_media == 0) {
                for (llama_token t : common_tokenize(vocab, seg, false, true)) out.push_back(t);
                return;
            }
            if (next_file + n_media > files.size()) {
                throw std::invalid_argument("the prompt has more media markers than files");
            }
            const std::vector<raw_buffer> sub(files.begin() + (long) next_file, files.begin() + (long) (next_file + n_media));
            next_file += n_media;
            server_tokens part = process_mtmd_prompt(mctx, seg, sub, init_opt);
            // mtmd adds the BOS this prompt already has
            size_t i = (add_bos && part.size() > 0 && part[0] == llama_vocab_bos(vocab)) ? 1 : 0;
            while (i < part.size()) {
                if (part[i] == LLAMA_TOKEN_NULL) {
                    const mtmd_input_chunk * chunk = part.find_chunk(i).get();
                    out.push_back(chunk);
                    i += mtmd_input_chunk_get_n_tokens(chunk);
                } else {
                    out.push_back(part[i]);
                    ++i;
                }
            }
        };
        size_t pos = 0;
        llama_tokens plain_toks;
        for (const auto & span : plain) {
            special_segment(prompt.substr(pos, span.first - pos));
            plain_toks.clear();
            tokenize_plain(prompt.substr(span.first, span.second - span.first), plain_toks);
            for (llama_token t : plain_toks) out.push_back(t);
            pos = span.second;
        }
        special_segment(prompt.substr(pos));
        if (next_file != files.size()) {
            throw std::invalid_argument("the prompt has fewer media markers than files");
        }
        return out;
    }

    // mirrors handle_completions_impl in server-context.cpp without the parts the engine has no use for
    // (n_cmpl > 1, prompt logging, message spans for checkpoints). `plain`: the prompt's byte spans that are text
    // (a control token's text inside a message, literals.hpp)
    std::unique_ptr<res_generator> handle_completions(const server_http_req & req, const json & data,
                                                      const std::vector<raw_buffer> & files, task_response_type res_type,
                                                      const std::vector<std::pair<size_t, size_t>> & plain = {}) {
        auto res = create_response();
        auto completion_id = gen_chatcmplid();
        auto & rd = res->rd;

        res->set_req(&req);

        int32_t sse_ping_interval = params.sse_ping_interval;

        try {
            const auto & prompt = data.at("prompt");

            std::vector<server_tokens> inputs;
            if (!plain.empty() && prompt.is_string()) {
                inputs.push_back(tokenize_prompt(prompt.get<std::string>(), plain, files));
            } else if (res_type != TASK_RESPONSE_TYPE_NONE && mctx != nullptr) {
                inputs.push_back(process_mtmd_prompt(mctx, prompt.get<std::string>(), files, init_opt));
            } else {
                inputs = tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt);
            }
            if (inputs.size() != 1) {
                throw std::invalid_argument("this server takes one prompt per request");
            }

            server_task task = server_task(SERVER_TASK_TYPE_COMPLETION);
            task.id     = rd.get_new_id();
            task.tokens = std::move(inputs[0]);
            task.params = server_schema::eval_llama_cmpl_schema(vocab, params, logit_bias_eog, data);
            if (task.params.n_cmpl > 1) {
                throw std::invalid_argument("n > 1 is not supported by this server");
            }
            sse_ping_interval = task.params.sse_ping_interval;

            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = model_name;

            std::vector<server_task> tasks;
            tasks.push_back(std::move(task));
            rd.post_tasks(std::move(tasks));
        } catch (const std::exception & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        const bool stream = json_value(data, "stream", false);

        if (!stream) {
            auto all_results = rd.wait_for_all(req.should_stop);
            if (all_results.is_terminated) {
                return res; // connection closed
            } else if (all_results.error) {
                res->error(all_results.error->to_json());
                return res;
            } else {
                GGML_ASSERT(all_results.results.size() == 1);
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(all_results.results[0].get()) != nullptr);
                res->ok(all_results.results[0]->to_json());
            }
            return res;
        }

        // streaming: the first error is a plain (non-stream) error response, as OpenAI does
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // headers and status only
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status       = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({{"event", "error"}, {"data", res_json}});
                }
                return format_oai_sse(json {{ "error", res_json }});
            };
            auto effective_should_stop = [&res_this]() { return res_this->should_stop(); };

            try {
                if (effective_should_stop()) {
                    return false;
                }
                if (!res_this->data.empty()) {
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }
                server_response_reader & rd = res_this->rd;
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;
                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    return false;
                }
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true;
                    }
                    if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t) sse_ping_interval * 1000) {
                        timeout = true;
                        return true;
                    }
                    return false;
                });
                if (timeout) {
                    // a client with an idle timeout (pi: 5 minutes) stays attached; a client that is gone fails this write
                    output = ":\n\n";
                    return true;
                }
                if (result == nullptr) {
                    GGML_ASSERT(effective_should_stop());
                    return false;
                }
                if (result->is_error()) {
                    output = format_error(res_type, result->to_json());
                    return false;
                }
                GGML_ASSERT(
                    dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr ||
                    dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                );
                json res_json = result->to_json();
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    output = format_anthropic_sse(res_json);
                } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                    output = format_oai_resp_sse(res_json);
                } else {
                    output = format_oai_sse(res_json);
                }
                return true;
            } catch (const std::exception & e) {
                output = format_error(res_type, format_error_response(e.what(), ERROR_TYPE_SERVER));
                return false;
            }
        });
        return res;
    }
};

// ---- strata_context -------------------------------------------------------------------------------------------------

strata_context::strata_context() : impl(std::make_unique<strata_context_impl>()) {}
strata_context::~strata_context() = default;

bool strata_context::start_engine(const common_params & params, const std::string & engine_exe,
                                  const std::vector<std::string> & engine_args,
                                  const std::vector<std::pair<std::string, std::string>> & env, bool poly,
                                  std::string & err) {
    impl->params      = params;
    impl->engine_exe  = engine_exe;
    impl->engine_args = engine_args;
    impl->engine_is_poly = poly;   // engine_route.hpp decides, from the engine actually started

    std::vector<std::string> argv;
    argv.push_back(engine_exe);
    argv.push_back("--serve");
    for (const auto & a : engine_args) {
        argv.push_back(a);
    }
    return impl->engine.start(engine_exe, argv, err, env);
}

void strata_context::set_picture_cache(size_t entries, size_t bytes) {
    impl->pictures.configure(entries, bytes);
}

bool strata_context::load(common_params & params, std::string & err) {
    auto & I = *impl;
    I.params = params;

    // the vocabulary and the chat template, from the GGUF's metadata; no tensor is read
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    I.model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (I.model == nullptr) {
        // An architecture this llama.cpp does not know (GLM 5.3 Flash's file says "glm5-next", from neurall's fork)
        // still has an ordinary vocabulary and chat template; the engine, not llama.cpp, runs the tensors. A
        // vocabulary-only load reads nothing architecture-specific, so the name is overridden to one llama.cpp knows.
        LOG_WRN("vocabulary load failed; retrying with general.architecture overridden to \"llama\" (vocabulary only)\n");
        llama_model_kv_override ov[3] = {};
        snprintf(ov[0].key, sizeof(ov[0].key), "%s", "general.architecture");
        ov[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        snprintf(ov[0].val_str, sizeof(ov[0].val_str), "%s", "llama");
        ov[1].key[0] = 0;
        // A pre-tokenizer this llama.cpp knows under another name: Inkling 2's "inkling2" is, in llama.cpp's own
        // entry for it, GPT-4o's split with clean_spaces off, which is this llama.cpp's "gpt-4o" entry.  That
        // entry also clears the BOS id, which the file never uses (add_bos_token is false and its chat template
        // has no bos_token).
        std::string pre;
        {
            gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
            if (gguf_context * gg = gguf_init_from_file(params.model.path.c_str(), gp)) {
                const int64_t k = gguf_find_key(gg, "tokenizer.ggml.pre");
                if (k >= 0 && gguf_get_kv_type(gg, k) == GGUF_TYPE_STRING) {
                    pre = gguf_get_val_str(gg, k);
                }
                gguf_free(gg);
            }
        }
        if (pre == "inkling2") {
            LOG_WRN("pre-tokenizer \"inkling2\" read as \"gpt-4o\" (the same split; vocabulary only)\n");
            snprintf(ov[1].key, sizeof(ov[1].key), "%s", "tokenizer.ggml.pre");
            ov[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
            snprintf(ov[1].val_str, sizeof(ov[1].val_str), "%s", "gpt-4o");
            ov[2].key[0] = 0;
        }
        mparams.kv_overrides = ov;
        I.model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    }
    if (I.model == nullptr) {
        err = "could not read the vocabulary from " + params.model.path;
        return false;
    }
    I.vocab      = llama_model_get_vocab(I.model);
    I.init_literals();
    I.model_path = params.model.path;
    I.model_name = params.model_alias.empty() ? file_stem(params.model.path) : *params.model_alias.begin();

    if (!params.mmproj.path.empty()) {
        if (!I.init_vision(params, err)) {
            return false;
        }
    }

    // mirrors the chat template setup in server_context_impl::load_model
    {
        common_chat_templates_ptr chat_templates;
        bool enable_thinking = false;
        try {
            chat_templates = common_chat_templates_init(I.model, params.chat_template);
            LOG_INF("chat template, example_format: '%s'\n",
                    common_chat_format_example(chat_templates.get(), params.use_jinja, params.default_template_kwargs).c_str());
            const bool template_supports_thinking = params.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
            enable_thinking = params.enable_reasoning != 0 && template_supports_thinking;
            LOG_INF("chat template, thinking = %d\n", enable_thinking);
        } catch (const std::exception & e) {
            err = std::string("chat template parsing error: ") + e.what();
            return false;
        }
        I.chat_params = {
            /* use_jinja             */ params.use_jinja,
            /* prefill_assistant     */ params.prefill_assistant,
            /* reasoning_format      */ params.reasoning_format,
            /* chat_template_kwargs  */ params.default_template_kwargs,
            /* tmpls                 */ std::move(chat_templates),
            /* allow_image           */ I.mctx != nullptr,
            /* allow_audio           */ false,
            /* allow_video           */ false,
            /* enable_thinking       */ enable_thinking,
            /* reasoning_budget      */ -1, // no cap unless a request asks: launch() keeps one (reasoning_cap.hpp)
            /* reasoning_budget_msg  */ std::string(),
            /* media_path            */ params.media_path,
            /* force_pure_content    */ params.force_pure_content_parser
        };
        I.chat_caps = common_chat_templates_get_caps(I.chat_params.tmpls.get());
        I.inkling_media = I.mctx != nullptr && is_inkling_template(common_chat_templates_source(I.chat_params.tmpls.get()));
    }

    // the engine: READY carries the context it allocated
    LOG_INF("waiting for the engine (%s) to load\n", I.engine_exe.c_str());
    std::string eerr;
    if (!I.engine.wait_ready(eerr, /* timeout_s */ 3600)) {
        err = "engine: " + eerr;
        return false;
    }
    I.n_ctx = I.engine.max_context() > 0 ? I.engine.max_context() : params.n_ctx;
    if (I.n_ctx <= 0) {
        err = "the engine did not report its context size and -c was not given";
        return false;
    }
    if (!I.engine.can_stop()) {
        LOG_WRN("%s", "the engine does not honour STOP: a cancelled request runs to its end\n");
    }
    for (const auto & kv : I.engine.info()) {
        LOG_INF("engine info: %s=%s\n", kv.first.c_str(), kv.second.c_str());
    }
    const int n_batch = I.engine.batch_slots();
    I.solo_slot.id = -1;
    if (n_batch >= 2) {
        I.batch_enabled = true;
        I.bslots.resize((size_t) n_batch);
        for (int i = 0; i < n_batch; ++i) {
            I.bslots[(size_t) i].id = i;
        }
        if (const char * v = std::getenv("STRATA_PARALLEL_SOLO")) {
            I.allow_solo_demote = std::strcmp(v, "0") != 0;
        }
        if (const char * v = std::getenv("STRATA_PARALLEL_YIELD")) {
            I.allow_byield = std::strcmp(v, "0") != 0;
        }
        LOG_INF("engine ready: context %lld tokens, model %s, concurrent batch slots %d (solo demote=%s, byield=%s)\n",
                I.n_ctx, I.model_name.c_str(), n_batch,
                I.allow_solo_demote ? "on" : "off", I.allow_byield ? "on" : "off");
    } else {
        LOG_INF("engine ready: context %lld tokens, model %s\n", I.n_ctx, I.model_name.c_str());
    }
    I.sync_telemetry();

    I.queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
        return impl->process_new_task(std::move(task), is_yielding);
    });
    I.queue_tasks.on_update_slots([this]() {
        impl->update_slots();
    });
    I.metrics.init();
    return true;
}

void strata_context::start_loop() {
    impl->queue_tasks.start_loop();
}

void strata_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
    impl->engine.quit();
    if (impl->model) {
        llama_model_free(impl->model);
        impl->model = nullptr;
    }
}

bool strata_context::engine_exited(std::string & why) {
    if (impl->engine_dead) {
        why = "the engine closed its output";
        return true;
    }
    return impl->engine.reap_exit(why);
}

bool strata_context::engine_alive() const {
    return impl->engine.alive() && !impl->engine_dead;
}

long long strata_context::n_ctx() const {
    return impl->n_ctx;
}

void strata_context::init_routes(server_http_context & http) {
    strata_context_impl * I = impl.get();

    auto get_health = [I](const server_http_req &) {
        auto res = I->create_response();
        if (!I->engine.alive() || I->engine_dead) {
            res->error(format_error_response("the engine is not running", ERROR_TYPE_UNAVAILABLE));
            return res;
        }
        const int total  = I->total_slots_count();
        const int active = I->snap_active_slots.load(std::memory_order_relaxed);
        const int queued = I->snap_queued_tasks.load(std::memory_order_relaxed);
        const int idle   = std::max(0, total - active);
        // llama.cpp's shape ("status") plus the fields upstream PolyStrata clients (tools/strata_bench.py,
        // its is_strata / wait_ready) look for: "service" and "loaded". The engine only serves once loaded.
        res->ok({{"status", "ok"}, {"busy", active >= total},
                 {"slots_idle", idle}, {"slots_processing", active}, {"slots_total", total},
                 {"tasks_queued", queued},
                 {"service", "strata"}, {"loaded", true},
                 {"model", I->model_name}, {"max_context", I->n_ctx}});
        return res;
    };

    auto get_slots = [I](const server_http_req &) {
        auto res = I->create_response();
        json arr;
        {
            std::lock_guard<std::mutex> lk(I->snap_mu);
            arr = I->snap_slots;
        }
        res->ok(arr);
        return res;
    };

    auto get_models = [I](const server_http_req &) {
        auto res = I->create_response();
        res->ok(json {
            {"object", "list"},
            {"data", json::array({ I->model_info_json() })},
        });
        return res;
    };

    auto get_props = [I](const server_http_req &) {
        auto res = I->create_response();
        json caps = json::object();
        for (const auto & kv : I->chat_caps) {
            caps[kv.first] = kv.second;
        }
        res->ok(json {
            {"default_generation_settings", {{"n_ctx", I->n_ctx}}},
            {"total_slots", I->total_slots_count()},
            {"model_path", I->model_path},
            {"model_alias", I->model_name},
            {"modalities", {{"vision", I->chat_params.allow_image}, {"audio", false}}},
            {"chat_template", common_chat_templates_source(I->chat_params.tmpls.get())},
            {"chat_template_caps", caps},
            {"build_info", std::string(llama_build_info())},
            {"engine", I->engine_is_poly ? "strata-poly" : "strata"},
        });
        return res;
    };

    // a control token's text inside a message stays text (literals.hpp): marked before the template renders,
    // unmarked after, and the spans it covered are tokenized as text
    auto parse_chat = [I](json & body, std::vector<raw_buffer> & files, std::vector<std::pair<size_t, size_t>> & plain) {
        bool marked = false;
        if (body.contains("messages")) {
            json * tools = body.contains("tools") ? &body.at("tools") : nullptr;
            marked = I->literals.mark_request(body.at("messages"), tools);
        }
        json data = oaicompat_chat_params_parse(body, I->chat_params, files);
        if (I->inkling_media && !files.empty()) {
            // a picture gets a message block of its own (inkling_media.hpp), before the literals are unmarked
            std::string prompt = data.at("prompt").get<std::string>();
            strata_frontend::inkling_split_media(prompt, get_media_marker());
            data["prompt"] = std::move(prompt);
        }
        if (marked) {
            std::string prompt = data.at("prompt").get<std::string>();
            plain = I->literals.unmark(prompt);
            data["prompt"] = std::move(prompt);
            SRV_INF("%zu control-token texts inside the messages are sent as text\n", plain.size());
        }
        return data;
    };

    auto post_chat_completions = [I, parse_chat](const server_http_req & req) {
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        json body = json::parse(req.body);
        json body_parsed = parse_chat(body, files, plain);
        return I->handle_completions(req, body_parsed, files, TASK_RESPONSE_TYPE_OAI_CHAT, plain);
    };

    auto post_completions_oai = [I](const server_http_req & req) {
        std::vector<raw_buffer> files;
        const json body = json::parse(req.body);
        return I->handle_completions(req, body, files, TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    auto post_completions = [I](const server_http_req & req) {
        std::vector<raw_buffer> files;
        const json body = json::parse(req.body);
        return I->handle_completions(req, body, files, TASK_RESPONSE_TYPE_NONE);
    };

    auto post_apply_template = [I, parse_chat](const server_http_req & req) {
        auto res = I->create_response();
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        json body = json::parse(req.body);
        json data = parse_chat(body, files, plain);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    auto post_tokenize = [I](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special   = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces   = json_value(body, "with_pieces", false);
            llama_tokens tokens = tokenize_mixed(I->vocab, body.at("content"), add_special, parse_special);
            if (with_pieces) {
                for (const auto & token : tokens) {
                    std::string piece = common_token_to_piece(I->vocab, token);
                    json piece_json;
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }
                    tokens_response.push_back({{"id", token}, {"piece", piece_json}});
                }
            } else {
                tokens_response = tokens;
            }
        }
        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    auto post_detokenize = [I](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(I->vocab, tokens);
        }
        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    http.get ("/health",              ex_wrapper(get_health));
    http.get ("/v1/health",           ex_wrapper(get_health));
    http.get ("/slots",               ex_wrapper(get_slots));
    http.get ("/props",               ex_wrapper(get_props));
    http.get ("/models",              ex_wrapper(get_models));
    http.get ("/v1/models",           ex_wrapper(get_models));
    http.post("/completion",          ex_wrapper(post_completions));
    http.post("/completions",         ex_wrapper(post_completions));
    http.post("/v1/completions",      ex_wrapper(post_completions_oai));
    http.post("/chat/completions",    ex_wrapper(post_chat_completions));
    http.post("/v1/chat/completions", ex_wrapper(post_chat_completions));
    http.post("/tokenize",            ex_wrapper(post_tokenize));
    http.post("/detokenize",          ex_wrapper(post_detokenize));
    http.post("/apply-template",      ex_wrapper(post_apply_template));
}
