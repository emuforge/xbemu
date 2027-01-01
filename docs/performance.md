# Performance

xbemu aims for full speed on modest hardware without game-specific hacks or loss of accuracy. Every
optimization below is part of the standard pure-Rust build and preserves guest-visible behavior.

## Summary of optimizations

| Subsystem | Optimization | Why output stays identical |
|---|---|---|
| `xb-cpu-x64` | Zero-base guest memory on Linux (`base = 0` when available) | Eliminates segment-base offset additions on guest memory operands while keeping identical 32-bit address wrapping and page protections |
| `xb-cpu-x64` | Branchless fault-based kick polling | Uses a guard page flipped on `Kicker::kick` rather than a per-block conditional branch; guest state is captured at the exact block boundary |
| `xb-cpu-x64` | Inline scaled hardware `RDTSC` | Reads host invariant TSC and scales inline without spilling XMM registers or exiting to Rust, matching `GuestClock` frequency |
| `xb-cpu-x64` | Deferred x87/SSE `FXSAVE` / `FXRSTOR` and skipped redundant `WRGSBASE` / `LDMXCSR` | Host FPU/SSE state stays live across exits that stay on the same guest thread; `FXSAVE`/`FXRSTOR` runs only on thread switch or savestate |
| `xb-cpu-x64` | Direct MMIO site caching (immediate and register operands) and shadow call stack | Repeated accesses from a known MMIO instruction bypass host signal faults; shadow stack validates the guest return address before returning |
| `xb-cpu-interp` | Hot-block AArch64 JIT (NEON MMX/SSE, common x87, direct block chaining, inline `JE`/`JNE`/`INC`/`DEC` flag paths) | Every compiled instruction matches the portable interpreter's semantics (including x87 NaN selection rules); direct block links unpatch automatically on SMC, page-table remaps, or trap-range updates |
| `xb-formats` | Bounded LRU cache for XDVDFS directory tables | Caches parsed directory tables from immutable disc images without altering lookups or retaining unbounded memory |
| `xb-kernel` | Guest-code fast paths for 20 hot exports (`src/fast.rs`) | Critical sections, IRQL changes, and interlocked ops run in guest x86 code for the uncontended case and jump to `TRAP_VA + ordinal` on contention or pending DPCs |
| `xb-kernel` | Inductive wait-loop prover (`src/spin.rs`) with proof caching and clock-cache induction | Proves symbolically/by bounded interpretation that a spin loop cannot alter visible state until an interrupt, another thread, or a clock deadline; materializes write-only clock stores on wakeup |
| `xb-kernel` | Adaptive clock ticks and `O(1)` export table lookup | `xb-clock` sleeps longer when the guest is idle or in a proven wait; export dispatch indexes directly by ordinal instead of searching |
| `xb-mem` | Lock-free PTE reads, `WriteTracker::any_dirty` range bitmap checks, coalesced sequential write faults, batched `set_dirty` | Rejects clean multi-page render-target ranges without per-page virtual calls and reduces mutex contention and page-fault syscalls, while still calling `first_write` before any clean page opens |
| `xb-gpu` | Command-ring pipeline lookahead, warm-cache probe gating, async disk cache writes, and uber-shader GPL prewarming | Inspects queued `HleCmd` draws ahead of execution to kick async pipeline compiles early, skips redundant `cache_only` GLSL generation on cold caches or pending builds, saves pipeline blobs off the render thread, and prewarms uber SPIR-V and GPL libraries at startup |
| `xb-gpu` | Mixed-primitive strip joining, sparse vertex gather, lazy fog carry, gradual texture reaping, direct index uploads, cached texture stages/vertex declarations, AVX2 YUV and specialized unswizzle | Merges compatible consecutive indexed strips with gated 16-word lookahead, gathers sparse vertex ranges, paces parked texture destruction via a token bucket, and removes redundant per-draw work without altering rendered pixels or memory layouts |
| `xb-gpu` | Zero-copy guest RAM import (`VK_EXT_external_memory_host`) on supported iGPUs, Unix opaque-FD / DMA-BUF sharing, Android `AHardwareBuffer` Vulkan-to-GLES sharing, and macOS `IOSurface` pictures | Eliminates host-to-GPU buffer copies and GPU-to-host display readbacks when hardware supports external memory; Android exports `R8G8B8A8_UNORM` optimal images with `SYNC_FD` fences straight to OpenGL ES |
| `xb-apu` | Motorola DSP56300 x86-64 and AArch64 JIT recompilers (GP only) with bit-branching, `LogicSr` chaining, and zero-copy DSP DMA | Compiles GP DSP blocks to native x86-64 or AArch64 (`forge-jit-memory`) operating directly on `DspCore`, matching the interpreter instruction-for-instruction; EP stays interpreted because titles rewrite EP P-RAM every frame |
| `xb-apu` | AVX2/FMA (x86-64) and NEON (AArch64) voice processor kernels, bulk PCM/ADPCM RAM reads, hoisted HRTF lock, inline Android VP fast path | Computes identical sample mixing, filtering, and resampling in SIMD registers without worker-thread wakeup churn on mobile |

## Key mechanisms in detail

### Inductive wait-loop proving (`xb-kernel/src/spin.rs`)

Xbox titles frequently wait for vblank, a worker thread, or a performance-counter deadline by
spinning in tight user-mode loops. Running those spins natively consumes a full host CPU core while
accomplishing nothing.

When a guest thread is preempted by the 1 ms clock tick, `prove_wait_loop` runs a bounded
side-effect-tracking interpreter from the stopped state:

- If execution returns to the same `eip`, registers, and flags without modifying memory visible
  outside the loop's scratch stack, nothing on a single-CPU console can break the loop except an
  interrupt, another thread, or a device.
- If the loop reads the clock (`KeQueryPerformanceCounter` or `RDTSC`) and computes a monotonic
  exit condition (including loops that write the latest clock sample to a scratch/cache variable),
  the prover computes the target wakeup deadline, sleeps on the host until then (or an earlier
  interrupt), and materializes any deferred write-only clock stores before resuming.
- Proofs are cached by `(eip, context)` and invalidated on any write or mismatch; expensive walk
  misses (such as loops touching more than 32 outside bytes) bail early with cost-proportional
  backoff so real CPU work pays near-zero prover overhead.
- Diagnostic toggles: `XBEMU_WAIT_LOOPS=off` disables host sleeping for all wait loops,
  `XBEMU_WAIT_CLOCK=off` disables sleeping for clock loops while still checking proofs, and
  `XBEMU_CENSUS=1` logs per-second proof hit/miss counts and checks that clock proofs never break.

### x86-64 translator fast paths (`xb-cpu-x64`)

- **Zero-base guest memory:** When Linux allows mapping the 4 GiB guest reservation starting at
  address `0` (or at a fixed 4 GiB-aligned base via `R8`/`GS`), translated instructions address
  guest memory directly without extra base-register arithmetic.
- **Fault-based kick polling:** Instead of emitting a memory load + branch to check `kicked` on
  every block edge, translated loops probe a dedicated host page; `Kicker::kick` marks that page
  inaccessible so the next poll traps into the signal handler and exits cleanly at a block
  boundary.
- **Deferred FPU/SSE context switching:** Because `xb-cpu-x64` runs on one host thread, x87/SSE
  registers stay live in hardware across kernel calls and MMIO exits for the same guest thread,
  saving `FXSAVE`/`FNINIT`/`FXRSTOR` overhead until a context switch or savestate actually needs
  them.

### Vulkan pipeline lookahead and GPL (`xb-gpu`)

Stutter from on-demand Vulkan pipeline compilation is attacked at three layers:

1. **Startup prewarming:** Uber-shader SPIR-V modules and `VK_EXT_graphics_pipeline_library`
   sub-libraries are prewarmed at boot, and previously recorded title pipeline recipes under
   `cache/hle_pipelines/` compile in parallel across scaled worker threads.
2. **Command-ring lookahead:** While `hle.render` processes earlier commands, it scans ahead in the
   SPSC ring and dispatches async compilations for upcoming pipeline keys before those draws reach
   the front of the queue.
3. **Hybrid uber-shader fallback:** If a specialized pipeline is still compiling when a draw arrives,
   `PipeMode::Hybrid` draws immediately with an uber-shader stand-in rather than stalling the render
   thread.

### Pure-Rust DSP56300 JIT and SIMD voice processor (`xb-apu`)

- The Global Processor (GP) runs a title's effects program every 32-sample audio frame (1,500 Hz).
  With the `dsp-recompiler` feature (on by default on x86-64 and AArch64), `src/dsp/rec.rs` and
  `src/dsp/rec_a64.rs` share a single decoder (`src/dsp/rec_decode.rs`) and differential self-test
  suite (`src/dsp/rec_test.rs`) to compile GP blocks to native x86-64 (`src/dsp/x64.rs`) or AArch64
  (`src/dsp/a64.rs` backed by `forge-jit-memory`), caching 56-bit accumulators `A` and `B` in
  registers (`r12`/`r13` on x86-64, `x20`/`x21` on AArch64), eliminating dead flags, chaining
  `LogicSr` mode switches, and executing hardware `DO`/`JSR`/`RTS` inline.
- The Encode Processor (EP) runs on the interpreter because titles frequently rewrite EP P-RAM
  every frame, making JIT compilation overhead counterproductive there.
- Voice mixing and 31-tap HRTF convolution use AVX2/FMA kernels on x86-64 and NEON kernels on
  AArch64, falling back transparently to portable Rust on other targets. On Android, the voice
  processor runs inline on the frame thread to avoid 1,500 Hz cross-thread wakeup overhead.
- On Android, the app reports the work of the guest's CPU, the GPU's two threads and the sound
  thread to the system's performance hints (`forge_app::android_perf::ThreadHints`), which chooses
  the cores and their speed. No thread is bound to a core. What this gains was not measured.

## How equivalence is verified

- **CPU backends:** `cargo test -p xb-cpu-x64`, `cargo test -p xb-cpu-interp`, and
  `cargo test -p xb-cpu-kvm` run identical instruction snippets across backends (including
  interpreted vs AArch64-JIT and translator vs KVM when `/dev/kvm` is available) and require
  bit-identical registers, flags, and memory.
- **DSP56300 JIT vs interpreter:** `cargo test -p xb-apu` runs the DSP recompiler differential
  self-test against the interpreter; `cargo test -p xb-apu --no-default-features` verifies the
  pure-interpreter build.
- **Wait-loop prover verification:** Running titles with `XBEMU_CENSUS=1` actively verifies that
  clock-loop proofs hold until their predicted wakeup and logs any broken proof as an error;
  `XBEMU_WAIT_LOOPS=off` provides an immediate A/B baseline.
- **GPU output verification:** `cargo test -p xb-gpu` checks swizzle/unswizzle, VSH CPU execution,
  GLSL/SPIR-V generation, write barriers, and headless Vulkan/FXAA/gamma pixel outputs.

## Measuring and profiling locally

xbemu does not yet have an automated CI speed-benchmark gate ([Status](status.md#commandments-not-kept-yet)).
Because the Xbox runs asynchronously across multiple threads (`guest-cpu`, `hle-pb`, `hle.render`,
`hle.timeline`, `apu.frame`), profiling uses `xbemu-lab profile`, `tools/profile.py`, and forge's
shared `../forge/tools/live_profile.py` rather than deterministic frame-stepping:

1. **Build `--release`:** `cargo build --release -p xbemu -p xbemu-lab`.
2. **Keep host power settings consistent:** leave `Performance profile` on, or set
   `host_performance = 0` in `settings.txt` to test under the host's default governor.
3. **Create a gameplay checkpoint once (skipping ~30 s intro videos):**
   ```sh
   target/release/xbemu-lab serve --out local/prof /path/to/game.cci
   target/release/xbemu-lab ask <session_dir> "wait 15000; press start; wait 3000; press a; save gameplay; quit"
   ```
   `serve` prints its `session` folder and `pid` as JSON and writes `<session>/pid`.
4. **Profile a checkpoint or standalone savestate slot:**
   ```sh
   # Cross-platform counters + Linux /proc per-thread CPU (no perf permissions needed):
   tools/profile.py run /path/to/game.cci --load gameplay --out local/prof --seconds 7
   tools/profile.py run /path/to/game.cci --state /path/to/slot0.state --seconds 7

   # Full perf sampling + per-thread hot symbols (guest-cpu, hle-pb, hle.render, hle.timeline, apu.frame):
   tools/profile.py run /path/to/game.cci --load gameplay --out local/prof --seconds 7 --perf --perf-out local/prof/run.perf.data
   tools/profile.py report local/prof/run.perf.data --annotate <symbol>
   ```
   Pass `--hold rt` (or any `+`-joined buttons) for scenes that need sustained input during the
   window.
5. **Run alternating A/B comparisons between two builds:** Keep a private manifest of checkpoints
   in git-ignored `local/profile-cases.json` (`[{"name": "...", "image": "...", "load": "gameplay", "hold": "rt"}]`),
   then run:
   ```sh
   tools/profile.py ab --old target/old/xbemu-lab --new target/release/xbemu-lab \
     --cases local/profile-cases.json --rounds 3 --out local/prof
   ```
   Rounds alternate `old`/`new` and `new`/`old` to cancel thermal or boost drift and print median
   deltas per thread and metric.
6. **Live interactive capture (`--control`):** Start `xbemu /path/to/game.cci --control --log debug`,
   drive to a slow scene, and attach directly without `pgrep`:
   ```sh
   tools/profile.py attach --control /run/user/$(id -u)/emuforge/xbemu.sock --seconds 7
   ```
7. **Isolate subsystems with diagnostic switches:** Toggle `XBEMU_WAIT_LOOPS=off`,
   `XBEMU_WAIT_CLOCK=off`, `XBEMU_CENSUS=1`, `XBASED_DSP_REC=0`, `XBEMU_GPU_RAM_COPY=1`, or
   `XBEMU_CPU=kvm` on the same commit and machine.

**What local measurements do not show:** Results on one CPU/GPU driver pair do not predict
performance on integrated vs discrete GPUs, Linux vs Windows/macOS (MoltenVK + AArch64 JIT), or
scenes not exercised by a short run. Keep all game paths, manifests, checkpoints, and `.perf.data`
captures inside git-ignored `local/` folders.
