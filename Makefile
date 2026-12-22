# UnbiasedStrata 2 build.  Needs CMake 3.24+, a C++20 compiler, a C compiler and a CUDA 12.x toolkit with its driver.
# Nothing is downloaded: ggml, llama, common and mtmd come from the third_party/llama.cpp submodule.
#
#   git clone <repo> && cd <repo>
#   git submodule update --init
#   make build                      # build/bin/{strata,strata-poly,strata-dsv41,libstrata_kq.so,unbiased-strata,
#                                   #   strata-pack,strata-mtp}
#   make test                       # the front end's C++ tests; no GPU needed
#
BUILD_DIR  ?= build
# CUDA archs: GTX 10 (61), RTX 20 / GTX 16 (75), RTX 30 (86), RTX 40 (89).  Any arch below 75 turns on upstream's
# STRATA_EXPERIMENTAL_SM60, which needs a CUDA 12.x toolkit (13 dropped sm_61).  `make build CUDA_ARCHS=86` builds for
# one card and is several times faster.  An arch the installed nvcc cannot compile is dropped with a note.
CUDA_ARCHS ?= 61;75;86;89
# nvcc: on PATH, else the toolkit's usual place (RunPod images and distro packages differ).  NVCC=/path overrides.
NVCC ?= $(or $(shell command -v nvcc 2>/dev/null),$(wildcard /usr/local/cuda/bin/nvcc))
ifeq ($(NVCC),)
  ifneq ($(filter build configure,$(MAKECMDGOALS)),)
    $(error nvcc not found on PATH or in /usr/local/cuda/bin; install a CUDA 12.x toolkit or set NVCC=/path/to/nvcc)
  endif
endif
# Everything below that runs nvcc is skipped when there is none (a laptop running `make frontend` or `make test`).
ifneq ($(NVCC),)
NVCC_ARCHS := $(shell $(NVCC) --list-gpu-arch 2>/dev/null | sed 's/compute_//' | tr '\n' ' ')
ifneq ($(NVCC_ARCHS),)
  CUDA_ARCHS_DROPPED := $(strip $(foreach a,$(subst ;, ,$(CUDA_ARCHS)),$(if $(filter $(firstword $(subst -, ,$(a))),$(NVCC_ARCHS)),,$(a))))
  ifneq ($(CUDA_ARCHS_DROPPED),)
    $(info make: nvcc cannot compile CUDA arch(s) $(CUDA_ARCHS_DROPPED); building without them)
    CUDA_ARCHS := $(subst $(eval) ,;,$(strip $(foreach a,$(subst ;, ,$(CUDA_ARCHS)),$(if $(filter $(firstword $(subst -, ,$(a))),$(NVCC_ARCHS)),$(a),))))
  endif
endif
SM60 := $(shell echo "$(CUDA_ARCHS)" | tr ';' '\n' | sed 's/-.*//' | grep -E '^[0-9]+$$' | awk '$$1 < 75 { print "ON"; exit }')
SM60_FLAG := $(if $(SM60),-DSTRATA_EXPERIMENTAL_SM60=ON,)
# PORTABLE=1: an AVX2 baseline for the CPU expert kernels instead of -march=native (build on one box, run on another).
PORTABLE_FLAG := $(if $(PORTABLE),-DSTRATA_PORTABLE=ON,)
# One compiler for the C, C++ and CUDA host sides.  nvcc accepts GCC only up to a version (CUDA 12.4: 13); when the
# C++ files are compiled by a newer g++ and nvcc falls back to an older one, two libstdc++ generations meet at the link
# and it fails on __cxa_call_terminate (upstream #1645).  The probe tries the versioned compilers newest first and hands
# CMake absolute paths, so `g++` resolving to a version nvcc rejects cannot slip through.  HOSTCXX=/usr/bin/g++-13
# overrides it.
HOSTCXX ?= $(shell for c in g++-15 g++-14 g++-13 g++-12 g++-11 g++; do p=$$(command -v $$c 2>/dev/null) || continue; \
             t=$$(mktemp /tmp/strata-hc-XXXXXX.cu) && printf 'int main(){return 0;}\n' > $$t && \
             if $(NVCC) -ccbin $$p -c $$t -o /dev/null >/dev/null 2>&1; then rm -f $$t; echo $$p; break; fi; rm -f $$t; done)
HOSTCC   := $(subst g++,gcc,$(HOSTCXX))
endif
COMPILER_FLAGS := $(if $(HOSTCXX),-DCMAKE_C_COMPILER=$(HOSTCC) -DCMAKE_CXX_COMPILER=$(HOSTCXX) -DCMAKE_CUDA_HOST_COMPILER=$(HOSTCXX),)
# capped: inside a container nproc reports the host's CPUs, not the container's quota
JOBS       ?= $(shell n=$$(nproc 2>/dev/null || echo 4); [ $$n -gt 16 ] && n=16; echo $$n)
# what `make build` produces; upstream's `all` also builds about 70 parity and bench programs
# (strata-pack and strata-mtp: the front end makes a Qwen3.8 model's pack and MTP files with them, beside strata)
TARGETS    := strata strata-poly strata-dsv41 strata_kq unbiased-strata strata-pack strata-mtp

.PHONY: build configure clean test

configure:
	@test -f third_party/llama.cpp/ggml/CMakeLists.txt || \
	  { echo "third_party/llama.cpp is empty: run 'git submodule update --init' first"; exit 1; }
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON \
	      -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_BUILD_TESTS=OFF \
	      "-DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCHS)" $(SM60_FLAG) $(PORTABLE_FLAG) $(COMPILER_FLAGS) -DCMAKE_CUDA_COMPILER=$(NVCC) \
	      -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$(abspath $(BUILD_DIR))/bin \
	      -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$(abspath $(BUILD_DIR))/bin $(CMAKE_EXTRA)

build: configure
	cmake --build $(BUILD_DIR) -j $(JOBS) --target $(TARGETS)
	@echo "built:"; ls -1 $(BUILD_DIR)/bin/strata $(BUILD_DIR)/bin/strata-poly $(BUILD_DIR)/bin/strata-dsv41 $(BUILD_DIR)/bin/libstrata_kq.so $(BUILD_DIR)/bin/unbiased-strata $(BUILD_DIR)/bin/strata-pack $(BUILD_DIR)/bin/strata-mtp

# The front end alone, without CUDA: for a laptop or a CI box. Needs only a C++20 compiler and CMake.
.PHONY: frontend
frontend:
	cmake -S . -B $(BUILD_DIR)-frontend -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF \
	      -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=$(abspath $(BUILD_DIR))-frontend/bin $(CMAKE_EXTRA)
	cmake --build $(BUILD_DIR)-frontend -j $(JOBS) --target unbiased-strata

# The front end's own C++ tests: no GPU, no model, no Python.  Runs in the CUDA-free build directory, so it works on the
# build box and on a laptop.  engine_test runs the adapter against fake_engine (a C++ stand-in for upstream's Python
# fake engine) and plan_test runs `unbiased-strata --plan` with it; Pro-Strata does not run e2e.sh (the HTTP surface),
# which needed curl and is not shipped here.
test: frontend
	cmake --build $(BUILD_DIR)-frontend -j $(JOBS) --target literals_test picture_cache_test picture_placeholder_test \
	      route_test reasoning_cap_test os_rules_test fake_engine engine_test plan_test request_start_test \
	      parse_drop_log_test server_task_copy_test upstream_copy_test inkling_media_test chat_inkling_test \
	      chat_text_mode_test prompt_timing_test batch_policy_test
	$(BUILD_DIR)-frontend/bin/literals_test
	$(BUILD_DIR)-frontend/bin/picture_cache_test
	$(BUILD_DIR)-frontend/bin/picture_placeholder_test
	$(BUILD_DIR)-frontend/bin/inkling_media_test
	$(BUILD_DIR)-frontend/bin/chat_inkling_test
	$(BUILD_DIR)-frontend/bin/chat_text_mode_test
	$(BUILD_DIR)-frontend/bin/route_test $(BUILD_DIR)-frontend/route-test
	$(BUILD_DIR)-frontend/bin/reasoning_cap_test
	$(BUILD_DIR)-frontend/bin/os_rules_test
	$(BUILD_DIR)-frontend/bin/engine_test $(BUILD_DIR)-frontend/bin/fake_engine
	$(BUILD_DIR)-frontend/bin/plan_test $(BUILD_DIR)-frontend/bin/unbiased-strata $(BUILD_DIR)-frontend/bin/fake_engine \
	      "$(BUILD_DIR)-frontend/plan test"
	$(BUILD_DIR)-frontend/bin/request_start_test $(BUILD_DIR)-frontend/bin/fake_engine
	$(BUILD_DIR)-frontend/bin/parse_drop_log_test
	$(BUILD_DIR)-frontend/bin/prompt_timing_test
	$(BUILD_DIR)-frontend/bin/batch_policy_test
	$(BUILD_DIR)-frontend/bin/server_task_copy_test frontend/server-task.cpp third_party/llama.cpp/tools/server/server-task.cpp
	$(BUILD_DIR)-frontend/bin/upstream_copy_test frontend/chat.cpp third_party/llama.cpp/common/chat.cpp \
	      frontend/jinja-value.cpp third_party/llama.cpp/common/jinja/value.cpp \
	      frontend/qwen3-coder.cpp third_party/llama.cpp/common/parsers/qwen3-coder.cpp \
	      frontend/llama-vocab.cpp third_party/llama.cpp/src/llama-vocab.cpp \
	      frontend/mtmd/clip-impl.h third_party/llama.cpp/tools/mtmd/clip-impl.h \
	      frontend/mtmd/clip-model.h third_party/llama.cpp/tools/mtmd/clip-model.h \
	      frontend/mtmd/clip.cpp third_party/llama.cpp/tools/mtmd/clip.cpp \
	      frontend/mtmd/models/models.h third_party/llama.cpp/tools/mtmd/models/models.h \
	      frontend/mtmd/mtmd.cpp third_party/llama.cpp/tools/mtmd/mtmd.cpp \
	      frontend/mtmd/mtmd-image.h third_party/llama.cpp/tools/mtmd/mtmd-image.h \
	      frontend/mtmd/mtmd-image.cpp third_party/llama.cpp/tools/mtmd/mtmd-image.cpp

clean:
	rm -rf $(BUILD_DIR)
