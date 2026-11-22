// Pro-Strata: the order of a request's first steps (strata_context.cpp, launch). First the checks that take no time
// (the engine running, a prompt, room in the context): a failure there is the plain error response with its own
// status, as before, so a client still tells "the engine is not running" (503) from "the request exceeds the context"
// (400) by it. Then a streaming request's begin result: the HTTP side sends the 200 and the stream headers on it. Only
// then come the steps that can take seconds: on the CPU one 300-row picture took 9.7 s to encode on Windows, and a
// client that hears nothing for a few seconds gives up and cancels. A step that fails after the begin result is
// reported as an error result, which the stream handler writes inside the stream (as server-context.cpp does for an
// error after its first result). A non-streaming request sends no begin result; its error is the plain error
// response, as before.
//
// No llama.cpp here, so frontend/tests/request_start_test.cpp runs it with fake_engine and no model.
#pragma once

#include <string>
#include <utility>

namespace strata_frontend {

// why a request could not start: the message and the error type (strata_context.cpp: llama.cpp's error_type)
struct StartFailure {
    std::string message;
    int         type = 0;
};

// checks(failure) first, before anything is sent; false with `failure` filled ends the request there. Then, for a
// stream, begin(). Then steps(failure), which encodes the pictures and hands the request to the engine, false with
// `failure` filled when one of those fails. Returns false when a check or a step failed.
template <class Checks, class Begin, class Steps>
bool start_request(bool stream, Checks && checks, Begin && begin, Steps && steps, StartFailure & failure) {
    if (!std::forward<Checks>(checks)(failure)) {
        return false;
    }
    if (stream) {
        std::forward<Begin>(begin)();
    }
    return std::forward<Steps>(steps)(failure);
}

} // namespace strata_frontend
