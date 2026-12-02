// A GPU step's status in a log line (include/strata/core/step_status.hpp): success prints "ok", never the runtime's
// "no error"; a failure prints "failed: " and the runtime's text.  Header-only, CPU.
#include "strata/core/step_status.hpp"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using strata::core::step_status;
    // success: the runtime's text for cudaSuccess is "no error", which must not reach the log
    check(step_status(true, "no error") == "ok", "a successful step prints ok");
    check(step_status(true, nullptr) == "ok", "a successful step prints ok without a text");
    check(step_status(true, "no error").find("error") == std::string::npos, "a successful step never says error");
    // failure: the runtime's text, behind "failed: " (a text like "out of memory" has no failure word of its own)
    check(step_status(false, "out of memory") == "failed: out of memory", "a failed step prints failed: and its text");
    check(step_status(false, "invalid argument") == "failed: invalid argument", "another failure text");
    check(step_status(false, nullptr) == "failed: unknown error", "a failed step without a text");
    if (failures != 0) return 1;
    std::puts("step_status_test: passed");
    return 0;
}
