# Steam Deck (`gfx1033`, Van Gogh APU) Setup Guide

Pro-Strata runs **natively on SteamOS** using AMD's ROCm 10.2 ("TheRock") HIP backend compiled directly for `gfx1033` (RDNA2 Van Gogh APU, 16 GB LPDDR5 shared memory).

**Quick answers before you start:**
- **Do you need a container or GPU passthrough to run it?** **No.** SteamOS already ships the kernel `amdgpu` and `/dev/kfd` drivers (tested on SteamOS `Linux 7.2.7-valve2-2-neptune-72`), so the engine runs directly on SteamOS.
- **Do you have to install ROCm 10.2 yourself?** **Yes**, because the prebuilt Steam Deck tarball does not bundle AMD's multi-gigabyte ROCm libraries—but you install them **completely in user space under `$HOME`** using AMD's TheRock Python wheels. No `sudo`, no `/opt/rocm`, and no unlocking SteamOS's read-only filesystem.
- **When is a container used?** Only if you **compile from source** on the Deck, since SteamOS's read-only rootfs does not ship `cmake`/`ninja`/C++ headers. Even then, the build container does not need GPU passthrough—the resulting binaries run natively on the host.

---

## 1. Install ROCm 10.2 ("TheRock") in `$HOME` (no root)

Open a terminal in SteamOS Desktop Mode (Konsole) or over SSH and install AMD's ROCm 10.2 userspace libraries into a Python virtual environment:

```bash
python3 -m venv ~/rocm102-venv
~/rocm102-venv/bin/pip install --upgrade pip

# For running the prebuilt Steam Deck release:
~/rocm102-venv/bin/pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
  "rocm[libraries,device-gfx1033]"

# (If you also plan to compile from source, install with `devel` instead:)
# ~/rocm102-venv/bin/pip install --index-url https://nightly.repo.amd.com/rocm/whl-next/ \
#   "rocm[libraries,devel,device-gfx1033]"

~/rocm102-venv/bin/python -m rocm_sdk init
```

Verify that the kernel GPU compute node is visible to your user:

```bash
ls -l /dev/kfd /dev/dri/renderD*
```

*(On stock SteamOS, the `deck` user already has access to `/dev/kfd` and `/dev/dri/renderD*`.)*

---

## 2. Required Steam Deck environment variables

Export these before running `unbiased-strata`, `strata`, or `strata-poly`:

```bash
SP=$(~/rocm102-venv/bin/python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
export LD_LIBRARY_PATH="$SP/_rocm_sdk_libraries/lib:$SP/_rocm_sdk_core/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -d "$SP/_rocm_sdk_libraries/lib/rocblas/library" ]; then
  export ROCBLAS_TENSILE_LIBPATH="$SP/_rocm_sdk_libraries/lib/rocblas/library"
fi

# Required on Steam Deck (gfx1033):
export AMD_OPT_FLUSH=0
export HSA_ENABLE_SDMA=0
unset HSA_OVERRIDE_GFX_VERSION
```

Why each variable matters:
- **`AMD_OPT_FLUSH=0`**: Without this, a kernel's output can be lost whenever the GPU sits idle for ~2 ms or more between system-scope fences (likely Van Gogh GPU power gating). Because `strata-poly` idles the GPU while the CPU evaluates off-GPU experts, leaving this unset produces corrupted/garbage output.
- **`HSA_ENABLE_SDMA=0`**: With SDMA enabled on Van Gogh, HIP workloads hang immediately before completing their first step.
- **`unset HSA_OVERRIDE_GFX_VERSION`**: Pro-Strata is compiled natively for `gfx1033`. An override left over from older ROCm guides (such as `10.3.0`) causes device kernel image mismatches at startup.

---

## 3. Running the prebuilt Steam Deck release

1. Download and extract `Pro-Strata-*-steamdeck-gfx1033-rocm10.tar.gz` from the GitHub Releases page (check the `README.txt` inside the archive for that release's exact library list and notes).
2. Point `unbiased-strata` at `strata-poly` and your GGUF model (for Qwen4-35B-A3B and Qwen3.8-Flash-Next 80B, the frontend automatically routes to `strata` in the same folder and handles packing/MTP extraction on first run):

```bash
cd /path/to/Pro-Strata-steamdeck

./unbiased-strata \
  --engine ./strata-poly \
  --model /path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --threads 4 \
  -- \
  --model /path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  --max-context 8192 --kv q8_0 --cache-bias 1 --threads 4 --vram-reserve-mib 1200
```

### Recommended Steam Deck settings & memory safety

The Steam Deck has **16 GB of shared LPDDR5 RAM** and an **8 GiB TTM/GTT GPU memory pool**. Pushing GTT close to `8,192 MiB` can freeze the SteamOS desktop compositor.

- **Leave GTT headroom:** Use `--vram-reserve-mib 1200` for `strata` models (Qwen4-35B, QFN 80B) and `--vram-reserve-mib 2048` for `strata-poly` models (Qwen3.6-35B, Gemma 4 26B, Inkling 2 Mini).
- **Use `--cache-bias 1` and `8K` context (`--max-context 8192`)** for the best speed/accuracy balance on the Deck (`--kv q8_0` or `q4_0`; use `--kv int8` for Gemma 4).
- **CPU threads:** `--threads 4` matches the Zen 2 APU's 4 physical cores.
- **Optional `systemd` RAM cap (recommended for long sessions):** Run the server inside a transient user unit so an oversized model or context is cleanly stopped instead of wedging SteamOS:

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=3G \
  ./unbiased-strata --engine ./strata-poly --model /path/to/model.gguf --port 8080 --threads 4 \
  -- --model /path/to/model.gguf --max-context 8192 --kv q8_0 --cache-bias 1 --threads 4 --vram-reserve-mib 2048
```

You can watch live GTT usage in MiB at any time with:

```bash
awk '{printf "%.0f MiB\n", $1/1048576}' /sys/class/drm/card0/device/mem_info_gtt_used
```

Keep it comfortably below ~7,400 MiB while running Desktop Mode.

---

## 4. Building from source on the Steam Deck (optional)

SteamOS's root filesystem is read-only and does not include `cmake`, `ninja`, or C++ development headers. To compile natively on the Deck without disabling read-only mode, install the ROCm wheels with `devel` (Step 1) and run the build inside a lightweight rootless Podman (or Distrobox) container that has `cmake`, `ninja-build`, `git`, and `libstdc++` headers—**no GPU passthrough is needed for building**.

1. Clone the repo with submodules on the host:

```bash
git clone --recurse-submodules https://github.com/Noriel-cb/Pro-Strata
```

2. Inside a build container (for example an Ubuntu/Fedora/Arch image with `cmake`, `ninja`, `git`, and `g++`/`libstdc++-dev` installed) with your repo mounted at `/work/Pro-Strata` and your venv's `site-packages` mounted read-only at `/rocm`:

```bash
R=/rocm/_rocm_sdk_devel
L=$R/lib/llvm/bin
export ROCM_PATH=$R HIP_PATH=$R HIP_PLATFORM=amd HIP_DEVICE_LIB_PATH=$R/lib/llvm/amdgcn/bitcode

cd /work/Pro-Strata
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1033 \
  -DCMAKE_HIP_COMPILER=$L/clang++ -DCMAKE_C_COMPILER=$L/clang -DCMAKE_CXX_COMPILER=$L/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R -DCMAKE_PREFIX_PATH=$R -Dhip_DIR=$R/lib/cmake/hip \
  -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_PREFILL_MMQ=ON \
  -DSTRATA_BUILD_DSV41=OFF -DSTRATA_BUILD_TESTS=OFF

# Use -j 3 on the 16 GB Deck to avoid exhausting RAM during parallel HIP compilation:
cmake --build build-hip -j 3 --target strata strata-poly unbiased-strata strata-pack strata-mtp
```

*(Example Podman invocation from the host: `podman run --rm --memory=11g -v "$PWD:/work/Pro-Strata" -v "$SP:/rocm:ro" <your-build-image> ...`)*

Once built, exit the container and run the binaries in `build-hip/bin/` directly on SteamOS using Steps 2 and 3.

---

## 5. Benchmarks & known notes

- **Steam Deck benchmarks (Qwen4-35B, QFN 80B, Qwen3.6-35B, Gemma 4 26B, Inkling 2 Mini):** [proofs-and-benchmarks/all-models-pc-and-deck.md](../proofs-and-benchmarks/all-models-pc-and-deck.md#2-steam-deck-gfx1033-hip-steamos--all-5-models) · [proofs-and-benchmarks/qwen4-35b-support.md](../proofs-and-benchmarks/qwen4-35b-support.md)
- **General AMD HIP architecture notes:** [docs/AMD_HIP.md](AMD_HIP.md#steam-deck-gfx1033-van-gogh-apu-pro-strata)
- **Known open item:** `iq_multi_parity` (`IQ2_XXS`) passes on a `gfx1030` build run with `HSA_OVERRIDE_GFX_VERSION=10.3.0`, and fails on the native `gfx1033` build (use `UD-IQ3_XXS` / `UD-IQ4_XS` on Qwen4-35B and QFN 80B rather than `IQ2_XXS`).
