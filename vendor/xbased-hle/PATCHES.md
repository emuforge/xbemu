# Changes to the vendored files

The base is xbased 1.2.12 with one later fix (`README.md`), and the fixes
of later releases listed at the end, under "Fixes of later releases".
`crates/xb-gpu/build.rs` defines `XBEMU_HOST=1`. Changes 1 to 13 and 17
to 24 are each inside `#if defined(XBEMU_HOST)` (or widen an existing `#if`
with it); without the define those compile as xbased's do. Changes 14 to 16 are not
yet held to that: not all of their lines are inside the `#if`. Two C files
were added, both xbemu's own, under `shim/` (change 7).

## 1. The window's surface comes from the host, not SDL

xbased's Linux build gets its Vulkan surface from an SDL window. xbemu's
front end must not need SDL: it creates the `VkSurfaceKHR` however it likes
(`xb_gpu::SurfaceProvider`).

- `hw/xbox/hle/vk/native_window.h`: declares the two host functions that
  replace the SDL calls,
  `const char *const *hle_host_surface_extensions(uint32_t *count)` and
  `bool hle_host_surface_create(void *inst, void *surf)`. They are declared
  here rather than in `host.h` so `host.h` stays identical to upstream.
  Enabled on every desktop host (`XBEMU_HOST && NC_DESKTOP`), including
  Windows.
- `hw/xbox/hle/vk/vkdev.c`:
  - includes `native_window.h` instead of `<SDL3/SDL_vulkan.h>` on every
    desktop host (including Windows);
  - `hle_vk_init` asks `hle_host_surface_extensions` for the instance
    extensions instead of `SDL_Vulkan_GetInstanceExtensions`. The two loops
    over them use `uint32_t` instead of SDL's `Uint32` (the same type).
- `hw/xbox/hle/vk/swapchain.c`:
  - does not include `<SDL3/SDL_vulkan.h>`;
  - `hle_present_begin` calls `hle_host_surface_create(g_hvk.inst,
    &g_ps.surf)` on every desktop host (including Windows) instead of
    `SDL_Vulkan_CreateSurface(win->sdl_window, ...)`.
    The `sdl_window` field of `struct ANativeWindow` is left in place and
    unused.

Both functions are implemented in `crates/xb-gpu/src/ffi.rs`. Without a
surface provider the first returns no extensions and the renderer runs
without a swapchain, as xbased's windowless `xboxrun` does.

## 2. Log lines go to the host's log

- `hw/xbox/hle/hle.c`: `hle_log` hands the formatted line to
  `void hle_host_log(const char *tag, const char *line)` (declared in the
  same file) instead of writing it to `stderr`.

Why: xbemu logs through the `log` crate under per-crate targets so a front
end controls where the session's log goes. `hle_log` is variadic and Rust
cannot define a variadic C function, so the formatting stays in C and only
the finished line crosses.

## 3. The carried attributes wait for a method that reads them

- `hw/xbox/hle/pb/pbdraw.c`: `vertex_data` returns false for a method
  outside the vertex-data ranges (`pb/vimm.c`'s: `0x1500..0x16D0` and
  `0x1880..0x1B00`, word-aligned) before it applies the carry.

Why: every method that has an action goes through `vertex_data`. Applying
the attributes a draw left (`g_carry`) advances the constants' generation,
and a draw reuses the previous draw's constants block (`emit`) only while
that generation stands. With the range check first, a method that is not a
vertex-data one (a title's `SET_BEGIN_END` between two draws) leaves the
generation alone, and the next draw shares the block instead of copying it
and binding a descriptor set. Only the vertex-data methods, a draw without
the array and a savestate read the carried values. Fuzion Frenzy issues its
draws as short strips with nothing changing between them. Covered by
`crates/xb-core/tests/title_draws.rs`.

## 4. A texture found unchanged is not checked again in the same pass

- `hw/xbox/hle/pb/pbdraw.c`: `PbTex` has a `seen` stamp; `tex_written`
  returns false at once while `check_stamp()` equals it, and sets it when it
  finds the memory unchanged; `tex_edges_set` clears it; `hle_pbd_front_serve`
  (the start of a decoder pass) advances `g_pass`, half of the stamp.
- `hw/xbox/hle/mem/barrier.c`, `barrier.h`: `hle_mem_host_marks()`, a count
  of `hle_mem_mark_written` and `hle_mem_mark_landed` calls, the other half.

Why: the check of a texture for writes reads its pages' counts and dirty
bits, and for a first or last page left dirty (it is the neighbour's too,
so nothing takes the bit) hashes up to 4 KB. With the stamp that is done
once per texture per decoder pass rather than at every draw that uses it.

Why it is the same picture: a decoder pass reads PUT once, so every draw in
it was pushed before the pass began. A store the title makes and then
draws with is followed by a push, and that draw is decoded in a later pass,
where the stamp differs (Crimson Skies' labels, the case the check at every
use is there for). A pass also ends where the decoder waits for the title (a
trap, a flip stall). A store that lands in the middle of a pass comes after
the push of every draw in it, where the console promises no order either.
The renderer's own writes of guest memory change the stamp.

Not covered by a test: nothing in the tree drives a push buffer without a
title.

## 5. Copied vertices start a whole number of vertices into the arena

- `hw/xbox/hle/pb/pbdraw.c`, `draw_arrays`: a binding's copy is allocated
  one stride longer and begins at the next multiple of the stride (strides
  that are multiples of 4).

Why: the back end reduces a binding's offset by whole vertices into the
draw's first vertex (`vk/draw.c` `first_vertex`), so draws walking one
buffer keep their binding and strips with nothing recorded between them are
joined (`vk/batch.c`). Copies 256 bytes apart reduce to the same offset only
when the stride divides 256. Without guest RAM imported every draw's
vertices are copied, and Fuzion Frenzy's stride does not divide 256; with
the copy aligned to the stride its draws keep their binding and are joined.

## 6. The render scale changes while a title runs

- `hw/xbox/hle/pb/pbmode.c`, `pbmode.h`: `bool hle_pb_rescale(uint64_t
  timeout_ns)` asks the decode thread, which between two passes calls
  `hle_pbd_rescale` and answers.
- `hw/xbox/hle/pb/pbdraw.c`, `pbdraw.h`: `hle_pbd_rescale`.

Why: the back end sizes every image when it gets a device command and
destroys them all for a new scale (`vk/back.c` `cmd_device`); in push-buffer
mode the decoder sends that command once, at boot. `hle_pbd_rescale` does in
place what a savestate saved and loaded would:
`hle_pbd_park` (what the GPU drew goes back to guest memory),
`hle_pbd_state_get`, `hle_pbd_start` (the decoder forgets its targets and
textures), `hle_pbd_state_set`, and all memory marked written. The next
target bound makes the device at the new scale and everything is defined
again from memory. The guest's CPU must be paused: the core pauses it.
Depth buffers are not kept. `crates/xb-core/tests/title_draws.rs` changes the
scale twice on a running title.

## 7. The decoder's savestate section, as the reference writes it

Files of xbased added as they are (xbased 1.2.12), not changed:
`native/state/def.h`, `state.h`, `lock.h`, `sections.h` and `pbd.def`: the
description of the three records of `pbstate.h` field by field, each field
with the section versions it is stored in, and the header that turns it
into tables and stops the build when a record no longer matches it.
`hw/xbox/hle/pb/pbstate.c` is compiled.

Changed:

- `hw/xbox/hle/pb/pbstate.c`: `nc_pbd_state_load` calls
  `hle_pbd_state_replace` instead of `hle_pbd_state_set`, and includes
  `pbdraw.h` for it.
- `hw/xbox/hle/pb/pbdraw.c`, `pbdraw.h`: `hle_pbd_state_replace`, the part
  of change 6 that puts a decoder state in place of the one held (the
  decoder forgets its targets and textures first); the rescale uses it too.
- `hw/xbox/hle/pb/pbmode.c`, `pbmode.h`: `hle_pb_state_bytes` and
  `hle_pb_state_put`: what `nc_pbd_state_save` writes, after a magic and
  the section's version (`NC_STATE_V_PBD`), and `nc_pbd_state_load` with
  that version.

Added, xbemu's own:

- `shim/include/native/core/nc.h`: what `native/state/state.h` includes of
  xbased's core (the log).
- `shim/state_rec.c`: the buffer, reader and record functions `state.h`
  declares, taken from xbased `native/state/state.c` without its file
  container (xbemu's is `xb_types::state`).

Why: xbased loads a state into a decoder that has just booted; xbemu also
loads into one that has been running, which must forget what it holds
first. And the section is kept the reference's so that a later build reads
an earlier build's: a field added to a record gets the next version in
`pbd.def` and older states load with its default. Both functions are called
with the decoder parked (`hle_pb_park`, unchanged).

## 8. Guest RAM imported by its host address on an integrated GPU

- `hw/xbox/hle/vk/vkdev.c`, `vkdev.h`: the capability `host_ptr`
  (`VK_EXT_external_memory_host` on a device of type integrated, without an
  AHB import), the extension enabled with it, and
  `vkGetMemoryHostPointerPropertiesEXT` kept.
- `hw/xbox/hle/vk/guest_ram.c`: `import_host`, the AHB import's twin, and
  `hle_vk_guest_ram_init` using it off Android.

Why: the renderer reads vertices, indices and texels in place when guest
RAM is a Vulkan buffer (`g_hram.zero_copy`), which xbased has on Android
only; otherwise every draw's vertices are copied into the arena. With the
import an integrated GPU on a desktop reads them in place too. Tiger Woods
PGA Tour 2004 draws many vertices in many draws each frame. A discrete GPU
keeps the copy (its memory is not the system's). `XBEMU_GPU_RAM_COPY=1`
forces the copy.

## 9. An overlay that has not changed does not force a present

Not a change: xbased's own `ov_new` in `hw/xbox/hle/vk/swapchain.c` does
this (an overlay that is up counts as a change only when it is new since the
last picture, shows the scene, or has textures to write), and the file
carries nothing of xbemu's for it. xbemu relies on it: its overlay is a
still image set again when it changes (the menu, the frame-rate line), and
with "Show FPS" on an unchanged overlay must not cause a present at every
call. The number is kept so the others keep theirs.

## 10. A constant or program word sent again unchanged changes nothing

- `hw/xbox/hle/pb/pbdraw.c`, `hle_pbd_method`: a
  `SET_TRANSFORM_CONSTANT`, viewport offset or viewport scale word is
  stored and bumps the constants' generation (`cgen`) only when it differs
  from the word held; a `SET_TRANSFORM_PROGRAM` word likewise for the
  program's (`pgen`). The fixed-function matrices a few lines on compare
  the same way.

Why: a draw shares the previous draw's constants block only while `cgen`
stands (change 3), and a changed `pgen` costs a compare of the whole
program. A title that sends the same values again before each draw keeps
both.

## 11. The draw record is not cleared before it is stored

- `hw/xbox/hle/pb/pbdraw.c`, `emit`: takes the ring's space with
  `hle_fe_begin_raw`, as `hle_fe_state` does, instead of `begin`
  (`hle_fe_begin`).

Why: `begin` clears the record's 320 bytes and `*c = *d` then stores all of
them.

## 12. A pipeline drawn by the interpreters is in the title's record

- `hw/xbox/hle/vk/draw.c`, `pipeline_new`: the key of a pipeline the
  interpreters stand in for while the look-ahead builds it is recorded
  (`hle_pipe_record`) when the stand-in is taken, as it is for a pipeline
  built on the render thread or by an asynchronous worker.

Why: in the default mode nearly every pipeline is first drawn through a
stand-in. With those keys in the title's record the next boot's prebuild
builds them before the title runs, and no pipeline is built on the render
thread or beside the title. A key whose build fails later is tried again by
the next prebuild and counted in its "failed".

## 13. A colour surface's words become the depth buffer's only when needed

- `hw/xbox/hle/vk/back.c` (`zwrite_settle`, `dispatch`), `vk/draw.c`
  (`hle_draw_depth_unused`): an `HLE_OP_ZWRITE` command waits instead of
  being carried out when it arrives.

The decoder sends `HLE_OP_ZWRITE` each time a depth buffer is bound whose
memory a colour target also has. Carried out, it converts the colour image
when that is the newer: a pass over the whole scaled depth image writing
depth and stencil per pixel.

Commands that neither read nor write that depth buffer leave the command
waiting (target binds, state, uploads, another target's clear, the swap, a
draw with depth test and stencil off that does not sample it, the same
conversion asked again); a clear of all of its depth and stencil drops it;
any other command has it done first, so a draw that does test against the
converted words (Mercenaries' sky dome, the reason the conversion exists)
finds them.

Why: Halo's scope blur keeps its scratch target in the depth buffer's
memory, binds the depth buffer again for the frame's last draws, which test
neither depth nor stencil, and clears it at the next frame's start
(`flags=0xf3`, no rectangles). The conversion's result is never read there,
and waiting skips it.

## 14. A draw that follows a draw with nothing between is sent as eight bytes

- `hw/xbox/hle/front/cmd.h`, `fe.c`, `fe.h`: `HLE_OP_DRAW_MORE`
  (`HleCmdDrawMore`: the vertices' offset from the run's first draw, and
  their number); `hle_fe_begin_raw` remembers the last record's kind;
  `hle_fe_publish` (a record published without a wake).
- `hw/xbox/hle/pb/pbdraw.c`, `pbdraw.h`, `pbmode.c`: `g_run`. A
  `SET_BEGIN_END` / `DRAW_ARRAYS` / `SET_BEGIN_END` of the same strip, fan
  or line-strip topology that follows a draw with no other method, no new
  submission value, no other ring record, no 2D method, boundary, trap or
  end of pass between is not decoded as a draw: the run is extended.
  `hle_pbd_run_break()` ends a run and is called at every such place.
  Draws whose vertices are copied to the arena join too, for one binding
  with a stride that is a multiple of 4.
- `hw/xbox/hle/vk/back.c`, `back_int.h`, `draw.c`: the render thread
  records a `DRAW_MORE` on the state of the draw before it, straight into
  `vk/batch.c`; when a submission or pass ended between the two, the draw
  is drawn whole from a kept copy of the run's first record.

Why: Fuzion Frenzy issues its draws as short strips with nothing changing
between them. Such draws are joined in `vk/batch.c`, but only after the
decoder's whole path and the whole of `hle_draw_cmd_draw` have run for each
to find it the same as the one before. A run is recognised in the decoder
and neither path runs for the draws that extend it.
`XBASED_HLE_PB_RUNS_JOIN=0` decodes every draw in full;
`XBASED_HLE_RUNLOG=1` logs the runs.

Any new ring record must go through `hle_fe_begin_raw`, and any new way
into the decoder that changes what a draw draws must call
`hle_pbd_run_break()` first. If a run's first draw is dropped (its pipeline
still compiling) the run is dropped with it. Not covered by a test beyond
`crates/xb-core/tests/title_draws.rs`.

## 15. The render thread sleeps for draws and is woken for the rest

- `hw/xbox/hle/vk/back.c`, `back.h`: the thread's short wait before it
  sleeps is 20 us (200 upstream), on x86 and on AArch64 (where it waits
  with `WFE`, which the scheduler counts as running); after a pass that had work it sleeps with
  a 1 ms timeout, and `hle_back_kick_lazy` wakes it from that sleep only
  once the ring holds 32 KiB.
- `hw/xbox/hle/front/fe.c`: a commit of a draw or of a `DRAW_MORE` wakes
  lazily; every other record at once.
- `hw/xbox/hle/pb/pbdraw.c` (a run's end, lazily), `pb/pbmode.c` (before
  the decoder sleeps) and `vk/timeline.c` (`hle_tl_wait`): a wake at once,
  so nothing committed lazily is waited for unseen.

Why: the render thread spends less of its time in the short wait, and draws
reach it in batches. The timeout bounds the sleep should one of the front
end's waits on the render thread not wake it.
`XBEMU_T4_LAZY_BYTES=0 XBEMU_T4_BRIEF_US=200` gives the upstream wait.

## 16. Wake counters

- `hw/xbox/hle/util/thread.c`, `thread.h`, and counts in `pbmode.c`,
  `back.c`: an `hle-t4` log line every five seconds from the decoder (its
  sleeps and kicks, the render thread's short waits, sleeps, timeouts and
  wakes).

## 17. macOS

Each inside `#if defined(XBEMU_HOST) && defined(__APPLE__)`:

- `hw/xbox/hle/util/thread.c`, `thread.h`:
  - no `pthread_condattr_setclock` (macOS has none); the file's
    `pthread_cond_timedwait` calls, each with a deadline on
    `CLOCK_MONOTONIC`, go through `abs_wait`, which waits the time left to
    the deadline with `pthread_cond_timedwait_relative_np`;
  - `HleSem` is a dispatch semaphore: macOS's `sem_init` fails (no unnamed
    POSIX semaphores) and it has no `sem_timedwait`. It is made at 0 and
    posted up to its initial count, as libdispatch faults when one is freed
    below the count it was made with;
  - a thread names itself (`named_start`, and the timer thread):
    macOS's `pthread_setname_np` names only the calling thread.
- `hw/xbox/hle/hitch.c`: no per-thread CPU clock (`pthread_getcpuclockid`
  does not exist): the hitch reports leave the threads' CPU time out.
- `hw/xbox/hle/mem/barrier.c`: `CTR_EL0` is not read (macOS traps the read
  from user space); the cache-line step stays at its 64-byte default, no
  wider than Apple's cores' lines (`hw.cachelinesize` 128), so every line
  of a range is reached.
- `hw/xbox/hle/vk/pipeasync.c`: `hle_pipe_lower_priority` gives the
  pipeline workers the utility class of service, macOS's way of lowering a
  thread, where Linux raises its nice value.

Why: these are what the renderer needs of the host that macOS does not
have, or has under another name. The arm64 paths themselves (the counter
registers, the cache-line cleaning, the NEON swizzle) are hakuX's, kept as
they are; hakuX reads `CTR_EL0` on Android, where the kernel allows it.

## 18. Portability drivers

- `hw/xbox/hle/vk/vkdev.c`, inside `#if defined(XBEMU_HOST)`: the instance
  enables `VK_KHR_portability_enumeration` and sets
  `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` where the loader has
  it. Inside `#if defined(XBEMU_HOST) && defined(VK_KHR_portability_subset)`:
  a device that offers `VK_KHR_portability_subset` gets it enabled, with
  the subset's features as the device reports them, and the features are
  logged.

Why: the Vulkan loader lists a portability driver (MoltenVK on macOS) only
to an instance that asks for one, and the specification requires the
subset extension to be enabled on a device that offers it.
`VK_KHR_portability_subset` is a beta extension of the headers:
`crates/xb-gpu/build.rs` defines `VK_ENABLE_BETA_EXTENSIONS` on Apple
targets, for volk and the renderer alike (it changes the layout of volk's
function tables).

## 19. Triangle fans as triangle lists on Apple hosts

- `hw/xbox/hle/pb/pbres.c`: under `XBEMU_HOST` and `__APPLE__`
  (`FANS_AS_LISTS`), `hle_draw_prim_topology` gives triangle fans and
  polygons a triangle list, `hle_draw_prim_count` counts `(n - 2) * 3`
  indices for them and `hle_draw_prim_indices` writes each fan triangle
  `0, i, i + 1`. A new `hle_draw_prim_converted` (declared in `pbres.h`,
  inside the define) names the primitives drawn from converted indices.
- `hw/xbox/hle/pb/pbdraw.c`: the array draw's two tests of which primitives
  are converted call `hle_draw_prim_converted` instead of listing them.

Why: Metal has no triangle fans, and MoltenVK's emulation of them draws
only a fan's first triangle: Halo's intro movie, one full-screen fan, is cut
along the diagonal that way and whole as a triangle list. Other hosts keep
the fan topology.

## 20. MoltenVK as the reference's macOS build runs it

- `hw/xbox/hle/vk/vkdev.c`, inside `XBEMU_HOST`: bindless is off when the
  driver is MoltenVK (`VK_DRIVER_ID_MOLTENVK`), as in the reference's macOS
  port. Inside `XBEMU_HOST` and `__APPLE__`: the instance enables
  `VK_EXT_layer_settings` and passes MoltenVK
  `MVK_CONFIG_FAST_MATH_ENABLED = 0`, unless that variable is set in the
  environment (a layer setting would override it).

Why: the reference's macOS port turns both off. Fast math lets Metal's
compiler reorder and approximate float operations, which changes what a
title's shaders compute. The setting goes through the instance rather than
the environment because the renderer starts after other threads are
running.

## 21. The decoder's buffers are freed when a title stops

- `hw/xbox/hle/pb/pbdraw.c`, `hle_pbd_stop`: frees what `hle_pbd_start`
  allocates (`idx`, `idx16`, `tex`, `imm` and `inl`).

Why: xbased starts a new process for each XBE that a title restarts into.
xbemu starts the next one in the same process, and each `hle_pbd_start`
leaked the last one's buffers.

## 22. D3D's vertex fog is not a fog table

- `hw/xbox/hle/shader/vsh.c`, `vsh.h`: `hle_vsh_fog_table`, which says
  whether a fog mode with its start and end is a table mode.
- `hw/xbox/hle/vk/draw.c`: the vertex program's key takes `fog_table` from it.

Why: a vertex program that writes no fog coordinate is not fogged, which is
factor 1 for vertex fog and distance 0 for a table mode (`tail` in `vsh.c`,
from Halo's movies). D3D's vertex fog reaches the renderer as the linear mode
whose factor is the coordinate, so distance 0 was all fog. In FIFA Soccer
2005's menus everything but the text was black.

## 23. The device can export buffers and semaphores as file descriptors

- `hw/xbox/hle/vk/vkdev.c`, `vkdev.h`, inside `#if defined(XBEMU_HOST)`:
  - the capability `fd_share`: the device offers `VK_KHR_external_memory_fd`
    and `VK_KHR_external_semaphore_fd` (never on Windows); both are enabled
    with it, last in the device's list. A `vkCreateDevice` that fails with
    them is tried again without them (logged), and `fd_share` is off: the
    title runs, and its pictures go through the host's memory;
  - the device's and its driver's UUIDs (`VkPhysicalDeviceIDProperties`),
    kept in the capabilities;
  - `hle_vk_ids`, which gives the UUIDs and says whether `fd_share` is on,
    and `hle_vk_handles`, which gives the instance, the physical device, the
    device, the queue and its family once the device is ready.

Why: `crates/xb-gpu/src/share.rs` (Rust, with ash) writes each picture into
buffers that the front end's OpenGL imports, and records and submits that
pass on the renderer's queue under `hle_vk_queue_lock`. OpenGL imports only
from a device of the same UUIDs.

## 24. The host hears of a new front frame

- `hw/xbox/hle/vk/display.h`: declares `void hle_host_frame_front(void)`,
  which `crates/xb-gpu/src/ffi.rs` implements. It is declared here rather
  than in `host.h` so `host.h` stays identical to upstream.
- `hw/xbox/hle/vk/display.c`: calls it, with no lock held, when a slot
  becomes the front one (`hle_disp_present_at`, and `hle_disp_begin_write`
  when the frame was presented before it was written), when the front
  slot's work completes (`hle_disp_on_complete`, which keeps the last value
  it was given for that), and when the gamma ramp changes
  (`hle_disp_set_gamma`).

Why: a front end that draws the picture itself is woken when there may be a
new one, rather than waiting on the display's condition or polling. The
frame that is front before its work is submitted is taken after the work
completes, so that wake is needed too.

## Fixes of later releases

Each of these is the part of an xbased release after 1.2.12 that makes one
compatibility fix, taken alone onto the files above, with xbemu's changes
1 to 24 kept. They are xbased's code, not inside `XBEMU_HOST` unless said;
where one meets an xbemu change, what was fitted is said. Not taken: 1.2.13's
cleanup (it removes the AArch64 and Android paths xbemu builds), 1.2.14's
joined draws and per-program constant uploads (change 14 does that work
its own way), the releases' speed work and frame limits, the shader presets
and video-signal looks, integer scaling and the presenter's other features.

### 1.2.15: a title at most a frame ahead of the GPU

- `hw/xbox/hle/pb/pbdraw.c`: `frame_behind`, called when a frame is shown
  (`swap`, `present_now`), waits for the previous frame's submission when
  the GPU has not finished it yet. `present_now` keeps the swap's id before
  the commit instead of reading the record after it.

Why: Chronicles of Riddick froze a few seconds into a new game on slower
graphics cards: the decoder ran as many frames ahead of the GPU as the
upload arena held, and the title had more visibility tests waiting than its
table holds. On the console the CPU is never more than a few frames ahead
of what the GPU drew. The decoder waits only when the GPU has not finished
the frame before by the time the next is shown: a GPU that keeps up is not
waited for.

### 1.2.15: the fog a program's vertices find left (Blade II's shadows)

- `hw/xbox/hle/pb/pbdraw.c`: `g_fogc`. From the first draw of a program
  that writes no `oFog` with fog on, the decoder keeps the fog the last six
  program vertices left (the last six vertices of each program draw that
  writes it, run on the CPU through nv2a_vsh_cpu), and gives a draw that
  writes none what its vertices find (`fogc_emit`, `fogc_after`).
- `hw/xbox/hle/front/cmd.h`: `HleCmdDraw.fog_carry_on`, `fog_carry`.
- `hw/xbox/hle/vk/draw.c`: the six values go in the push block's `mvp`,
  which a program's shaders do not read; `hw/xbox/hle/shader/vsh.c` and
  `uber.c`: such a program's vertex reads its value by `gl_VertexIndex`
  mod 6. Where nothing was left, the value is change 22's (factor 1 for
  vertex fog, distance 0 for a table mode).

Why: when a vertex program writes no fog, the NV2A uses the fog the vertex
six before it left. Blade II draws its characters' shadows through such a
program with fog on, and given no fog its city haze turned them pale pink
streaks on the street.

Fitted:

- Change 14: while the fog left is kept, a program draw heads no run
  (`fogc_counted`): each of its vertices takes a place and it reads the
  places from its first, which a run's draws would not. Fixed-function
  draws, and every title before its first such draw, run as before.
- Under `XBEMU_HOST`, `hle_pbd_stop` forgets the fog left and frees the
  programs parsed for it (`fogc_forget`), as change 21 does the rest.
- Not taken: xbased restarts the places at the first after the guest has
  seen the GPU idle (a read of `NV_PGRAPH_STATUS` with the FIFO consumed
  calls `hle_pbd_idle_seen`). In xbemu that register's page is read by the
  guest without an exit, as titles read it constantly, so the read is not
  seen: `hle_pbd_idle_seen` is here but nothing calls it, and the places
  keep turning across an idle. A draw then finds the same six values in
  another order than on the console.

### 1.2.17: cubes made of targets (Voodoo Vince, Juiced, Sega GT 2002)

- `hw/xbox/hle/pb/pbdraw.c`, `cube_of_targets`: when a cube is made of the
  targets a title drew its faces into, what each face's target held goes
  into the cube's face before the target's own image is let go.
- `pbdraw.c`: `PbObj.used`, `owner_slot`, `owners_release` (at each swap),
  `evict_slot`'s range kept: a cube's or mipmaps' own object takes an
  evicted slot when none is free, and with fewer than 16 slots left one
  neither sampled nor drawn into for 60 swaps goes, its faces' targets
  images of their own again.

Why: Voodoo Vince draws its glass's reflection cubes once as a scene
starts, and the cube made later sampled faces never drawn: the crystal
ball and the bottles and windows came out white (Juiced's building glass
and headlights the same). Sega GT 2002 makes new cubes for each race and
menu, and after a few races none were left room: the cars came out white.

### 1.2.18: vertices read from memory a target was drawn into (Splashdown)

- `hw/xbox/hle/pb/pbdraw.c`: `vb_drawn_mark` (the 64 KiB blocks a kept
  target or a depth buffer was drawn into), `vb_land` (called by
  `draw_arrays` for each binding's span: a colour target's newer image
  there lands first, a D24S8 depth buffer's words through `vb_land_depth`,
  and the decoder waits for them).

Why: Splashdown builds its water on the GPU each frame, into targets and a
depth buffer, and draws it with those bytes as vertex attributes. Read
from memory that never got the images, there was no water.

Fitted:

- Change 14: a run's draw (`run_more`) reads its vertices without
  `draw_arrays`, so it lands them the same way (`run_vb_land`), and ends
  the run if that put a landing in the ring. Where no target was ever drawn
  into the span's blocks, which is one bit test, runs go on as before.
- `vb_land_depth` arms its landing with `hle_barrier_arm_landing`, as
  1.2.12's other landings into guest RAM do (1.2.13 removed it; it cleans
  the CPU's cache lines where the GPU writes guest RAM in place).
- Under `XBEMU_HOST`, `hle_pbd_stop` clears the blocks and the depth
  landings (`vb_forget`).

### 1.2.18: the alpha test compares bytes (Bloody Roar Extreme)

- `hw/xbox/hle/shader/psh.c`, `ff_gen.c`, `uber.c`: the alpha test
  compares the alpha and the reference as bytes (rounded to 0..255).

Why: Bloody Roar Extreme keeps only the hair's pixels whose alpha is
exactly 255, and as floats a constant alpha of 1 came out of interpolation
a hair under it at scattered pixels: the hair broke up into dots.

### 1.2.19: the frame buffer drawn after the bound target is shown (Area 51)

- `hw/xbox/hle/pb/pbdraw.c`: `fb_layout`, `frame_after`; `swap` shows a
  frame buffer the display starts at, drawn since the last swap and after
  the bound target's last draw, when the bound target is no frame buffer.

Why: Area 51 copies its scene into the frame buffer, draws its HUD and
menus over it there, then binds its scene target again before the
Present, and the scene went on screen without the HUD or the pause menu.

### 1.2.19: the video overlay's colour key (SeaBlade)

- `hw/xbox/hle/front/cmd.h`: `HleCmdOverlay.ckey`, `key`, `tol`.
- `hw/xbox/hle/pb/pbdraw.c`: `overlay_key` reads `NV_PVIDEO_FORMAT`'s
  display bit and `NV_PVIDEO_COLOR_KEY` (through `hle_host_gpu_reg`) into
  the overlay command, as a value in the frame's own format.
- `hw/xbox/hle/vk/gamma.c`, `back_int.h`: `hle_overlay_key_pass`, a pass
  that draws the overlay over the display image only where the frame's
  pixel is the key; `make_pipe`, the gamma pass's pipeline code shared with
  it. `hw/xbox/hle/vk/back.c`: the overlay image gets a sampled view, and
  `overlay_blit` takes that pass when the key is on.

Why: SeaBlade plays its menus' background as an overlay movie keyed on
black, under the menu, and drawn over the whole frame it hid the menus'
text.

### 1.2.19 and 1.2.21: 2D pictures read at the console's pixels above 1x (Area 51's letters)

- `hw/xbox/hle/shader/ff.h`: the vertex stages pass the texel-edge move
  they make (`HLE_TEXEL_EDGE_GLSL`) to the pixel stage (`vSnap`, location
  22, flat); `HLE_UNSNAP_GLSL`: `unsnap` reads the texture coordinates
  where the vertices were before the move, and `snap2d` reads a plain 2D
  stage over a 2D quad at the centre of the console pixel the image pixel
  lies in, for a texture at the console's resolution that its pixels cross
  a texel or more of each.
- `shader/ff_gen.c`, `psh.c`, `psh.h`, `uber.c`, `vsh.c`: the stages
  declare and clear `vSnap` and read their coordinates through `unsnap`
  and `snap2d`.
- `hw/xbox/hle/vk/draw.c`: push-block flag bit 4 + s, a stage that samples
  a target at the resolution scale (never read at the console pixel's
  centre), from `stage_slot`. 1.2.15's feedback-loop branch of
  `stage_slot`, which sets it too, is not here (that release's speed work
  was not taken).
- 1.2.21: both functions take their derivatives only where they act, so
  3D draws, whose vertices never move, cost what they did.

Why: at internal resolutions above 1x letters and other 2D pictures had a
thin second line beside them (Area 51's HUD and menus): each texel's image
ran past where the NV2A's samples stop, and a font's quad sampled its
neighbour's first column. Taken at every pixel of every draw (1.2.19), the
derivatives cost Midnight Club 3 much GPU time, which 1.2.21 fixed.

### 1.2.20: a mode set with half the frame's pitch shows its top half (Kung Fu Chaos)

- `hw/xbox/hle/pb/pbdraw.c`: `g_disp_half`, set by `mode_size` when an SD
  mode's pitch is half the frame's row; `shown_part` then shows the top
  half of the frame, stretched over the display.

Why: Kung Fu Chaos draws its fights at 640 x 240 in the top of its
640 x 480 back buffers and sets that pitch, and the console shows each of
those lines twice; shown whole, the fights were squeezed into the top half
of the screen.

### 1.2.22: cars' reflection cubes (Need for Speed Underground, Project Gotham Racing, Burnout, Forza)

- `hw/xbox/hle/pb/pbdraw.c`: `cube_face_join`: a target made over a cube
  face's memory after the cube, in another layout, is one more view of
  that face.
- `hw/xbox/hle/vk/surf.c`, `back_int.h`: `hle_surf_rescaled` (and
  `surf_new`, `hle_surf_define`'s second half); `hw/xbox/hle/vk/back.c`,
  `open_pass`: a depth buffer drawn with a view of a texture made at the
  render scale is made again at that scale.

Why: Need for Speed Underground and Project Gotham Racing make their
reflection cube in the menus and draw its faces another way in a race,
which the renderer kept apart from the cube; and the faces were drawn
with a depth buffer at the console's resolution while the faces were at
the internal one, so only a corner of each face was drawn again (Burnout
Revenge's cars reflected the car select garage on every road).

### 1.2.22 and 1.2.28: room between two passes over the same depth (Prince of Persia's shadows)

- `hw/xbox/hle/vk/draw.c`, `hle_draw_cmd_draw`: a pass that tests
  LESSEQUAL or GREATEREQUAL without writing depth is moved 16 steps of a
  24-bit or float depth buffer toward the eye (one step of a 16-bit
  buffer), where 1.2.12 moved it one step. 1.2.22 made it four; 1.2.28
  sixteen.

Why: Prince of Persia: The Sands of Time draws the level a second time for
its shadows and keeps only the pixels at the depth of the first pass. Far
off, the two passes came out a few steps apart, and the shadows on distant
buildings and under the ledges flickered in bands as the camera moved.

### 1.2.22: only 2D draws read where the console reads, and all their letters alike (Prince of Persia's menus, Midnight Club 3)

- `hw/xbox/hle/pb/pbdraw.c`: `flat2d`, decided once a draw (`emit`): a
  draw on a target of the display's size whose positions have the same w
  at every vertex (a fixed-function draw's composite matrix, a program's
  through `hle_vsh_uses`); `HleCmdDraw.flat2d` (`front/cmd.h`).
- `hw/xbox/hle/vk/draw.c`: `two_d`, such a draw (or a fixed-function one
  pre-transformed or without perspective) at a resolution scale, with no
  depth test that decides anything and a texture of the console's
  resolution; it goes in the pixel keys (`HleFfPsKey.two_d`,
  `HlePshKey.two_d`) and the push block (`HLE_FLAT2D_FLAG`, for the uber
  shader).
- `hw/xbox/hle/shader/ff.h`, `ff_gen.c`, `psh.c`: only a 2D draw's shaders
  have the code of change "1.2.19 and 1.2.21" above, and it reads every
  quad at the console's pixels, not only quads on the console's pixel
  grid.
- `hw/xbox/hle/shader/vsh.c`, `vsh.h`: `HleVshUse` and `hle_vsh_uses`
  (xbased 1.2.14, which uses them to upload only the constants a program
  reads, not taken here), with 1.2.22's `wpos` and `wdep`: what a program's
  `oPos.w` is made of. `pbdraw.c`: `program_use`, `g_vuse`, `g_pd.vuse`
  (1.2.14's), set by `program()`; here only `flat2d` reads them.

Why: in Prince of Persia: The Sands of Time's menus the letters of one
word, set off the console's pixel grid, came out some sharp, some soft;
and the 2D reading in every draw's shaders still cost Midnight Club 3 GPU
time.

Fitted: a run of draws (change 14) is sent with its first draw's
`flat2d`, which its later strips share; a 2D reading also needs no depth
test that decides anything, which a 3D mesh's strips have.

### 1.2.23: a texture over a depth buffer's memory keeps its rows' pitch (Max Payne 2)

- `hw/xbox/hle/pb/pbdraw.c`, `zread`: takes the texture's pitch, and makes,
  finds and uploads the texture with it (0 or less than a row: the row's
  bytes, as before).

Why: Max Payne 2 in its 480p widescreen mode decodes its logos, legal
screen and movies on the CPU into its depth buffer's memory, rows 6144
bytes apart, and draws them from there: read 5760 bytes apart, they were
slanted lines.

### 1.2.23: a 2D draw's positions near a texel's centre round to it (Fable's title screen)

- `hw/xbox/hle/shader/ff.h`, `HLE_TEXEL_EDGE_GLSL`: in a 2D draw
  (`HLE_FLAT2D_FLAG`) a position within [-1/32, 1/32) of a texel's centre
  is taken as on it, as the NV2A's 1/16 truncation puts it there; 3D draws
  move exact centres alone, as before.

Why: Fable: The Lost Chapters' title screen is made of tiles whose edges
meet a tiny fraction of a pixel apart; one edge moved and the next did
not, and above 1x a thin black line ran across the screen.

### 1.2.24: a filter's taps read the frame at the console's resolution (Splinter Cell Pandora Tomorrow's night vision)

- `hw/xbox/hle/pb/pbdraw.c`, `emit`, and `front/cmd.h`: `HleCmdDraw.taps`,
  the stages of a filter's quad that read one colour target.
- `hw/xbox/hle/vk/draw.c`: `g_gc`, the guest-resolution copies: such a
  stage, reading a target kept at the resolution scale while drawing into
  one at the console's resolution, reads a copy at the console's
  resolution, each texel the mean of the scaled pixels for it, made again
  when the target was written since (`hle_draw_tex_prep`, which now takes
  the frame's slot; `stage_slot`); `sample_swz`, `swz_components`, shared
  with the snapshots.
- `hw/xbox/hle/vk/zread.c`, `back_int.h`: `hle_box_pass`, which makes the
  copy; `pipe_for` keyed by the fragment shader too; 32 conversions a
  recording (16).

Why: above 1x Splinter Cell Pandora Tomorrow's night vision came out
streaky, with copies of the scene beside every edge: its blur reads the
picture at the console's resolution, and each tap caught one pixel of the
upscaled picture instead of the average the console gets.

### 1.2.25: a target read back in another format (Group S Challenge's shadows)

- `hw/xbox/hle/pb/pbdraw.c`: `byte_twin`, `frame_shaped`,
  `native_key_add`: a linear colour target that is another's bytes in
  another format (same memory, rows and row length) is kept at guest
  resolution with its twin (`object`, `sync_rt`), and takes the twin's
  bytes on the GPU when the twin was written since (`rt_first_write`,
  `HLE_COPY_BYTES`); `tex_order`: an 8-bit target read as A8 or AL8 gives
  its byte as their channels (`HLE_DRAW_ORD_A8`, `HLE_DRAW_ORD_AL8`).
- `hw/xbox/hle/vk/back.c`: `copy_bytes`, the byte copy through a buffer,
  from `cmd_copy`; `hw/xbox/hle/vk/surf.c`, `hle_surf_order_view`: the
  8-bit target's views. `front/cmd.h`, `vk/back_int.h`: their constants
  and comments.
- Not taken from the same release: its render-target dump of depth
  buffers (`rtd_*` in `vk/back.c`), a debugging aid.

Why: Group S Challenge draws its shadow maps in one format and reads the
same memory back in another: the road's shadows were blocky patches that
slid around, the clears never reached the copy the road reads, and the
car's own shadow read the tree map in the wrong channel, so the car looked
flat and dark.

### 1.2.25: a mesh sent in two parts, and a picture read past its target's end (Evil Dead: A Fistful of Boomstick)

- `hw/xbox/hle/pb/pbdraw.c`, `hle_pbd_method`: a `SET_BEGIN_END` that
  begins while a draw is begun and holds vertices draws that one first, as
  its end would. xbased calls its join code there (1.2.14's joined draws,
  not taken); here it is `draw()`, what an end calls.
- `pbdraw.c`, `target_part`: a texture over a target's memory that runs
  past the target's last rows takes the rows within it from the target
  (most of it must be within), the rest from memory.

Why: Evil Dead's precompiled push buffers send a mesh of more than 2047
index words as a begin, 2047 words, another begin and the rest: given only
the rest, the car at the start of the first level was see-through. And
the game reads each item's picture a few rows past the end of the target
it draws it into, which was refused: the pickup box and the inventory
showed no picture of the item.

### 1.2.25: a blur's taps two texels apart read between pixel pairs (Splinter Cell Pandora Tomorrow's glow)

- `hw/xbox/hle/pb/pbdraw.c`: `comb_taps`, from `emit` for a program draw
  with a filter's taps: an inline quad over a target of its source's size
  whose taps meet the pixels' centres at texel centres two texels apart
  along one axis has their coordinates moved half a texel along it, in the
  draw's copy of the vertices (`g_inl`, set by `draw_inline`); `vtx_run`
  runs the program for a vertex on the CPU (with `fogc_prog` and
  `fogc_inputs` of the Blade II change above).
- Fitted: xbased has the program's hash at hand there (1.2.14's `emit`);
  here `program()` is called for it, and again where the draw takes it,
  from its cache.

Why: one of Splinter Cell Pandora Tomorrow's blur passes reads every other
texel, and the glow around Sam's goggles and other small lights came out
in separate stripes. Reading between texel pairs, the glow comes out soft
(xbased compared it with the Xbox Series X's).

### 1.2.26: a new target over the bound one's memory takes the CPU's writes there first (Tony Hawk's American Wasteland)

- `hw/xbox/hle/pb/pbdraw.c`: `rt_mem_taken`, called by `object` for a
  new linear target: the bound colour target over some of its memory takes
  the CPU's writes there into its image (`rt_cpu_upload`) before the new
  target takes the pages' dirty bits.

Why: Tony Hawk's American Wasteland draws each graffiti tag into a small
target in its own heap, frees it and draws the next tag over the same
memory. The first tag's picture was written back over the new block's
header and the game crashed on the first loading screen.

### 1.2.27: the bound small target goes back to memory at a semaphore release (TOCA Race Driver's car numbers)

- `hw/xbox/hle/pb/pbdraw.c`, `pbdraw.h`: `hle_pbd_fence_target`: at the
  back end's semaphore release, the bound target, small enough to be
  written back at its unbind and drawn since its last writeback, with its
  pages to itself, is written back now, and the guest's reads of it wait
  for the landing too (a guard), not only its stores
  (`writeback_reads`, `PbObj.wb_written`). `hw/xbox/hle/pb/pbmode.c`
  calls it before `hle_pbd_fence`.
- Fitted: `writeback_reads` arms the landing with 1.2.12's
  `hle_barrier_arm_landing`, as `writeback` did here.

Why: TOCA Race Driver 3 draws each car's number into a small target and
builds it into the car's paint job as soon as the drawing is done, reading
it before the picture was in memory: a black hole in the bodywork where
the number goes (TOCA Race Driver 2 and Pro Race Driver build theirs the
same way).

### 1.2.27: a read of a frame no longer on screen gets the frame first (Splinter Cell Double Agent)

- `hw/xbox/hle/mem/barrier.c`, `hle_mem_stale_access_rw`: a guest read of
  a protected frame buffer that is no longer the one shown has the frame's
  image written into the memory first, as the shown one's does; a store
  into it still only gives its access back.
- xbased's host half tells a read from a store where its fault handler
  did not know (`native/hle/dirty.c`); xbemu's fault path passes whether
  the access was a store (`xb_mem::WriteTracker::on_fault`,
  `xb_gpu::MemEvents::stale_access`), so nothing changes on its side.

Why: Splinter Cell Double Agent copies its last frame into a texture to
show while a mission's start saves, and the copy read memory the frame had
never reached: the SAVING GAME screen showed garbage or the old difficulty
menu.

### 1.2.28: a DXT1 volume whose bytes are DXT3 blocks (Fable's fog)

- `hw/xbox/hle/pb/pbres.c`: `dxt1_holds_dxt3`; `tex_define` reads a
  one-level DXT1 volume whose every 16 bytes are an opaque alpha block and
  a colour block as DXT3 at half the depth.

Why: Fable: The Lost Chapters describes its fog volume as DXT1 while its
bytes are DXT3 blocks at half the depth; read as DXT1 every other layer
was empty, and the fog in Snowspire and the Northern Wastes came out in
flat horizontal bands.

### 1.2.28: a title that never flips is shown at each vblank (Delta Force: Black Hawk Down)

- `hw/xbox/hle/pb/pbdraw.c`: `hle_pbd_blit_images`: a whole-frame copy
  into the frame on screen, by a title that has not flipped for half a
  second and has no flip waiting, is shown from the vblank it lands in
  (`present_at`, `hle_disp_present_at`). `hle_pbd_scan_due`: a title that
  has not flipped for half a second has its screen looked at each vblank
  (8 ms) instead of after 100 ms with nothing presented, counted from the
  decoder's start when nothing was presented yet (`g_pd.swap_ns`,
  `start_ns`). `on_screen`: with nothing presented, the target at the
  display's start (`NV_PCRTC_START`) is taken as the frame on screen.
- Not taken from the same release: the debug property's poll once an
  epoch (`drawlog`) and a quieter log line (`writeback_range`).

Why: Delta Force: Black Hawk Down never flips in its intro movies, menus
and briefings: it copies each frame into the one on screen, or draws
straight into it, and those frames reached the screen only when nothing
else had for a tenth of a second, so all of it ran at 9 fps (Conker's
loading bar moves that way too). And a savestate loaded into such a
title showed nothing new until it flipped again.

### 1.2.28: an emboss of the frame's own alpha reads it at the console's resolution (Delta Force's menus)

- `hw/xbox/hle/vk/draw.c`, `tap_source`: a filter's taps reading the
  target being drawn, by a pass that writes only its alpha, read the
  target's guest-resolution copy too (`stage_slot`,
  `hle_draw_snap_needed`, `hle_draw_tex_needs_prep`), the change "1.2.24"
  above; a source that is a view (`d.parent`) or has no image is left out.
- Not taken: the draw dump's first vertices (`dc_detail`), a debugging
  aid.

Why: Delta Force: Black Hawk Down embosses its menus' paper in the frame's
alpha, two readings of the frame a texel apart; above 2x those readings
fell on the edges of each console pixel's block, and a grid of white
dashes lay over the lit paper.

### 1.2.29: only the rows the GPU drew go back to memory (Top Spin)

- `hw/xbox/hle/pb/pbdraw.c`: `PbObj.frees_head`, `rows_anew`: a target
  named again after the start of its memory was freed counts its rows
  drawn anew from its next draw, clear or copy (`obj_owns`,
  `obj_gpu_rows`), and its older image does not land till then
  (`coh_land`); a linear target's landing lands only the rows the GPU drew
  (`land_rows`), as its writebacks do.
- Fitted: `hle_barrier_arm_keep` has 1.2.12's fourth argument (`gpu`),
  which 1.2.13 removed.

Why: Top Spin draws into a target as wide as the screen but 240 rows tall,
with its heap right after it, and each time that target went back to
memory a whole screen of 480 rows went with it, over the heap: the game
fell to its "disc cannot be read" screen or froze a few games into a set.

### 1.2.29: a frame the CPU writes between the GPU's passes gets each pass's picture (Advent Rising)

- `hw/xbox/hle/pb/pbdraw.c`: `PbObj.gpu_drawn`, `cpu_mid`,
  `cpu_between`, `g_pd.show_wseq`: a target whose rows drawn in the frame
  the CPU writes over (`rt_cpu_upload`), and that the GPU draws into again
  in the same frame (`emit`), is marked; while the CPU keeps writing it, at
  the end of each decoder pass (`hle_pbd_idle`) its image goes back to
  memory with the guest's reads waiting for it (`writeback_reads`, the
  1.2.27 change above). `cpu_used_expire` and a target named again over a
  freed block (`obj_owns`) clear the mark; `coh_shown` notes the frame.

Why: Advent Rising's cutscene pause menu draws the movie, its bar and each
option's icon, and writes each option's name into the frame with the CPU
between those passes, into memory that held none of what the GPU drew:
the menu showed the names over the movie, without the bar or the icons,
and the cutscenes' subtitles sat on a dark strip of an older frame.

### 1.2.29: a program's draws at one depth take it as their depth range (Shenmue II's sky)

- `hw/xbox/hle/shader/vsh.c`, `vsh.h`: `HleVshUse.zvp` (`zk_*`): the
  program's `oPos.z` is a product with `c[58].z` plus `c[59].z`, the XDK's
  viewport transform (`hle_vsh_uses`, from the 1.2.22 change above).
- `hw/xbox/hle/pb/pbdraw.c`, `emit`: with `c[58].z` 0 (a viewport of
  MinZ = MaxZ) every vertex's depth is `c[59].z`: `HleCmdDraw.zconst`
  (`front/cmd.h`).
- `hw/xbox/hle/vk/draw.c`: such a depth-tested draw, without W-buffering or
  a depth offset, has that value as its viewport's depth range, and its z
  clips nothing (`zfree`).

Why: Shenmue II draws its sky in three layers all at the far plane's
depth, the first writing it and the next two drawn where theirs is no
farther. Through the clip space that depth came back a last bit apart from
triangle to triangle, and the sky showed bare panels, vertical streaks and
a mesh pattern from the opening credits on.

### Of the same releases, elsewhere or not taken

- 1.2.23's raster line count for 720p and 1080i (Soulcalibur II) is in
  xbemu's register front end, `crates/xb-gpu/src/nv2a.rs`.
- 1.2.30's record of the pipelines built in the background while the
  stand-ins drew (#537) is change 12 here, made earlier; its look in the
  caches first in the hybrid mode is speed work, not taken.
- 1.2.15's restart of the fog places after the guest saw the GPU idle: see
  the Blade II entry above.
- 1.2.17's memory past the console's RAM (`hle_ram_reserve`,
  `hle_barrier_bound`): it serves the reference's kernel placing blocks
  there, which xbemu's does not.
- 1.2.13's cleanup, 1.2.14's joined draws, per-program constant uploads
  and frame limits, 1.2.15's draws that read their own target without a
  copy, 1.2.30's anisotropy changed while a title runs, and the shader
  presets, video-signal looks, integer scaling, screenshots and the Xbox
  Series build's code (`XBASED_DOZEN`, `XBASED_UWP`) of the releases in
  between: speed work and features, not fixes.

## Not patches, but worth knowing

- On macOS `hle_host_vk_loader` (`crates/xb-gpu/src/ffi.rs`, `src/os.rs`)
  opens the Vulkan loader itself, also from Homebrew's `/opt/homebrew/lib`
  and `/usr/local/lib`, where volk's search by name does not look.

- `__system_property_get` (declared by the vendored
  `native/compat/linux/include/sys/system_properties.h`, implemented by
  xbased's `native/compat/linux/linux.c`) is implemented in
  `crates/xb-gpu/src/ffi.rs`, and the header is on the include path of every
  host but Android, whose own it is: a property is the environment variable of the
  same name in capitals with `_` for `.`. xbased's `props.ini` file and
  run-time property setting are not implemented.
- `g_hle.posture` is set to `HLE_POSTURE_REPLACE` from Rust after `hle_init`
  instead of through the `XBASED_HLE_MODE` environment variable, so
  `hle_init` logs `init posture=off`. The renderer is on.
