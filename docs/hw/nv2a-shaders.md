# NV2A Kelvin 3D, shaders and textures

This page covers the pure-Rust NV2A command-stream frontend inside `crates/xb-gpu`: DMA push-buffer
decoding (`src/pb/`), Xbox texture formats and swizzling (`src/tex.rs`), NV2A vertex-shader CPU
emulation (`src/vsh_cpu.rs`), GLSL 4.50 code generation (`src/shader/{ff,vsh,psh,uber}.rs`), and
the zero-dependency GLSL-to-SPIR-V compiler (`src/shader/spv.rs`). The Vulkan execution backend
that consumes these outputs is in [NV2A Vulkan renderer and write barriers](nv2a-vulkan.md).

## DMA push-buffer and Kelvin 3D decoder (`src/pb/`)

The `hle-pb` thread continuously consumes channel 0 DMA commands from guest physical RAM between
`PFIFO_CACHE1_DMA_GET` and `DMA_PUT`:

| Module | Responsibility |
|---|---|
| `pusher.rs` | Low-level NV2A DMA push-buffer stream parser: increasing/non-increasing method headers, `JMP`, `CALL`/`RET` subroutines (`PFIFO_CACHE1_DMA_SUBROUTINE`), prefetch buffer reuse, and scout scanning for visibility-report gating |
| `kelvin.rs` | Complete Kelvin (`NV097`) register shadow state: transform/lighting matrices, 16 vertex attribute streams, 4 texture stages, viewport/scissor/clip planes, blend/depth/stencil/alpha test, 57-word pixel shader / combiner block, and `KvSavedState` for savestates |
| `kvfmt.rs` | Maps Kelvin surface, depth, vertex-attribute, and primitive topology enums into normalized format descriptors |
| `vimm.rs` | Decodes immediate-mode inline vertices (`INLINE_ARRAY` and `VERTEX_DATA4F`/`4UB`/`2S`/etc.) into compact staged vertex buffers |
| `pbres.rs` | Stages textures, vertex buffers, index buffers (including direct index upload), and render targets; checks `GpuHost::mem_test_and_clear` and `UmaTable` to detect dirty ranges and GPU-rendered textures |
| `pbdraw.rs` | Builds normalized draw descriptors (`BuiltDrawState`), 2D blits (`PbBlitDesc`), and memory copies (`PbCopyDesc`), caching vertex declaration attributes (`decl_attrs`), resolved texture stages, and `tex_sig` hashes |
| `pbmode.rs` | Drives the `hle-pb` thread lifecycle, software traps (`PGRAPH_INTR`), flip/overlay/display notifications, and emits `HleCmd` records into the SPSC command ring |
| `pbstate.rs` | Serializes and restores the `PBD ` savestate section (version 2) |

### Hardware quirks handled during decode

- **2D vs 3D pixel centers:** 2D screen-space draws snap/round to NV2A texel centers and can read
  back scaled framebuffers at guest resolution (`1x`) when performing multi-tap post-process
  filters or alpha emboss passes.
- **Shadow and depth reinterpretation:** Textures aliasing a depth buffer's physical memory keep
  the target's pitch and trigger `ZRead` conversion passes when sampled as color.
- **Byte-exact alpha test and fog carry:** Alpha-test comparisons quantize to 8-bit values as the
  NV2A hardware does; vertex programs that omit fog output inherit the previous fog value.
- **CPU-visible render targets:** When a title reads vertices or textures from memory recently
  drawn as a render target, `pbres.rs` resolves the GPU surface or triggers a writeback before the
  draw executes.

## Xbox textures and Morton swizzling (`src/tex.rs`)

Xbox Direct3D and the NV2A share three resource header words (`Common`, `Format`, `Size`) covering
vertex buffers, index buffers, push buffers, surfaces, 2D/3D/cubemap textures, and palettes.
`tex.rs` handles:

- **Mipmap and cubemap layout:** Computes exact subresource byte offsets, mip dimensions, texture
  border adjustments, and cubemap face alignment.
- **2D and 3D Morton swizzling/unswizzling:** Fast specialized Morton-order interleave/deinterleave
  paths converting swizzled Xbox textures into linear staging layouts (and swizzling back on GPU
  readback landings).
- **Format conversions:** Expands Xbox-specific formats that Vulkan lacks natively, including
  `R6G5B5` (`L6V5U5`), signed-channel bump formats, palette lookups, `YUY2`/`UYVY` (with AVX2
  acceleration on x86-64), and DXT1/DXT3/DXT5 edge cases.

## NV2A vertex-program CPU evaluator (`src/vsh_cpu.rs`)

Each NV2A vertex program slot is 128 bits (four `u32` words) encoding paired **MAC** (vector
multiply-accumulate) and **ILU** (scalar inverse/log/exp/lit) operations. `vsh_cpu.rs` both
disassembles microcode for the GLSL generator (`parse_step`) and executes vertex programs / vertex
state shaders directly on the CPU when needed.

Preserved NV2A hardware quirks:

- Finite-times-finite overflow in multiply/dot products clamps to the largest finite `f32` of the
  same sign rather than producing infinity.
- `SLT` and `SGE` treat `-0.0` as less than `+0.0`.
- `ARL` adds a `+0.001` bias before `floor` so floating-point bone indices do not round down by 1.
- Paired MAC and ILU ops read all inputs before either writes back, then MAC writes before ILU; a
  paired ILU temporary write always targets `r1`.
- Reading temporary register `r12` aliases output register `o0` (`oPos`).

## GLSL 4.50 code generators (`src/shader/`)

Four pure, `#![forbid(unsafe_code)]`-clean generators cover every NV2A shading path:

| Module | Input | Generated GLSL 4.50 |
|---|---|---|
| `ff.rs` | D3D8 FVF/lighting/texgen/stage cascades and NV2A Kelvin hardware fixed-function state (`FfhwKey`) | Specialized fixed-function vertex and pixel shaders (with vertex-program epilogue wrapping for hardware FF) |
| `vsh.rs` | 128-bit NV2A transform microcode (`xvs`, `NV_vertex_program1_1`) | Programmable vertex shader with constant/input usage analysis, fog-table modes, clip-space / W-buffer adjustment, and optional subpixel/viewport snapping |
| `psh.rs` | 57-word NV2A pixel-shader / register-combiner state block | All 4 texture shader stages (2D/3D/cube, bump-env, dot-product, reflection, dependent AR/GB, shadow PCF, clip-plane, alpha-kill, color-key, framebuffer fetch), up to 8 general combiner stages, final combiner, fog, byte-quantized alpha test, signed blending, and W-buffer / D24 depth output |
| `uber.rs` | Generic `UberCfg` uniform buffer containing decoded instructions and combiner state | Universal vertex-program, hardware fixed-function vertex, and pixel-combiner interpreter shaders used immediately while specialized Vulkan pipelines compile asynchronously |

## Pure-Rust GLSL-to-SPIR-V compiler (`src/shader/spv.rs`)

Instead of linking `shaderc` or `glslang`, `xb-gpu` compiles every generated vertex, fragment, and
compute shader (including `GammaPass`, `ZReadPass`, and `share.rs` FXAA) directly to SPIR-V 1.3
(Vulkan 1.1) or SPIR-V 1.6 words in pure Rust:

- **Preprocessor:** `#version`, `#extension`, object and function-like `#define`, `#undef`,
  `#if`/`#elif`/`#else`/`#endif`, `#ifdef`/`#ifndef`.
- **Language coverage:** `std140`/`std430` uniform and storage blocks, push constants, bindless
  descriptor arrays with `nonuniformEXT` (plus fixed-slot fallback for Vulkan 1.1 devices),
  subpass input attachments, structured control flow, and the full GLSL 4.50 built-in math/texture
  subset used by the renderer.
- **Caching:** Compiled SPIR-V words are persisted per title in append-only `HSPK` packs under
  `cache/hle_spirv/` (or `cache/hle_spirv-vk11/` for SPIR-V 1.3), so subsequent boots skip GLSL
  compilation entirely.
