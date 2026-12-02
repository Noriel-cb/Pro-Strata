#pragma once
// The status of one GPU runtime step in a log line, as pure logic so a CPU test can pin it down.
//
// cudaGetErrorString(cudaSuccess) (and HIP's) is "no error", and a log reader that looks for the word "error" shows a
// successful step as a failure.  So a step that succeeded prints "ok", and one that failed prints "failed: " and the
// runtime's own text, which always carries the word "failed" even when that text (e.g. "out of memory") does not.

#include <string>

namespace strata::core {

/// "ok" when `ok`, else "failed: <text>".  `text`: the runtime's description of the error (cudaGetErrorString).
inline std::string step_status(bool ok, const char* text) {
    if (ok) return "ok";
    return std::string("failed: ") + (text != nullptr ? text : "unknown error");
}

}  // namespace strata::core
