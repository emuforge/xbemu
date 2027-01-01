# Savestates

xbemu supports full-machine savestates while a title runs, exposed through `Core::save_state`,
`Core::save_state_into`, and `Core::load_state` (`crates/xb-core/src/state.rs`). The standalone
app provides ten slots per title (`F2` save, `F4` load, `F6`/`F7` select slot) with thumbnail
pictures and `--state N|FILE` boot support.

## File format and sections

Every raw core savestate begins with the 8-byte magic `XBEMUST\x01` (`xb_types::state::MAGIC`),
followed by an LZ4-compressed block (`lz4_flex::block::compress_prepend_size`) containing
sequential versioned sections encoded with forge's shared `forge-state` crate. When written to
slot files by `forge-app`, raw core savestate bytes are wrapped in the shared `EMUFORG\x01`
envelope (`forge_state::pack`) and automatically unpacked on load so states move cleanly between
standalone builds, the `emuforge` frontend, and `emuserver`.

Sections are written and read in a fixed order:

| Order | Tag | Current version | Owning crate | Contents |
|---|---|---|---|---|
| 1 | `HEAD` | 3 | `xb-core` | `title_id`, title name, `ram_size`, `guest_ns`, `layout` (v2+), active `xbe` path and `kernel_layout` (v3+) |
| 2 | `DISK` | 1 | `xb-kernel` | Cache partition (`Partition3..5`) manifest and file hashes (or embedded contents for standalone bytes), plus saved-game checksums for drift warning |
| 3 | `RAM ` | 1 | `xb-mem` | Complete guest physical RAM (64 MiB or 128 MiB) |
| 4 | `VM  ` | 1 | `xb-kernel` | Guest virtual page table (`AddressSpace`) and physical allocator state |
| 5 | `KERN` | 2 | `xb-kernel` | Kernel global state, guest clock, objects, handles (including LIFO free list in v2+), named objects, pool metadata |
| 6 | `THRD` | 2 | `xb-kernel` | All guest thread `Context` frames (registers + 512-byte `FxState`), ready/wait queues, wait IRQL and boost accounting (v2+), SEH stacks, APCs |
| 7 | `TIMR` | 1 | `xb-kernel` | Kernel timers and queued DPCs |
| 8 | `MM  ` | 3 | `xb-kernel` | Virtual memory regions, next-fit cursor (v3+), contiguous/system allocations, persisted allocations, pool chunk map |
| 9 | `FILE` | 1 | `xb-kernel` | Open file/directory handles and offsets |
| 10 | `DEVS` | 2 | `xb-devices` / `xb-core` | USB OHCI controller state, AC'97 state, NIC state, and catch-all MMIO register pages |
| 11 | `NV2A` | 1 | `xb-gpu` | NV2A register file, interrupt masks, vblank/PTIMER state, gamma LUT |
| 12 | `PBD ` | 2 | `xb-gpu` | Push-buffer decoder and Kelvin 3D shadow state (`PBD_STATE_TAG`) |
| 13 | `APU ` | 2 | `xb-apu` | MCPX APU registers, voice processor state, GP and EP DSP56300 cores and DMA state |

Not stored in a savestate: which host gamepads are currently plugged in, host window/audio state,
and Vulkan GPU objects (the renderer rebuilds surfaces and textures from restored RAM and `PBD `
state after load).

## Save and load protocol

Both operations execute on `guest-cpu` at a pause boundary requested by the front end:

### Saving

1. Reject immediately if the title modified processor-owned page tables or IDT (`tables_edited`).
2. Park the GPU decoder (`Gpu::park`): any GPU-only render targets are written back to guest RAM
   and in-flight GPU work finishes.
3. Quiesce the kernel (`Kernel::state_quiesce`) so in-flight I/O workers complete, then snapshot
   the title's cache partitions (`disk_state_save`).
4. Serialize all 13 sections into `StateIo`, unpark the GPU, compress with LZ4, and prepend
   `XBEMUST\x01`.

### Loading

1. Decompress and validate `HEAD` and section framing (`forge_state::check`) **before mutating any
   live state**. States for a different title, different RAM size, truncated bytes, newer section
   versions, or incompatible `STATE_LAYOUT` are rejected cleanly without disturbing the running
   title.
2. If the savestate belongs to a different executable on the same disc (after an `XLaunchNewImage`
   chain), `xb-core` automatically restarts into that XBE first (`Next::State`) before applying
   sections.
3. Park the GPU, restore the cache partitions (`DISK`) before reopening file handles, replace RAM,
   kernel, devices, GPU, and APU state, re-synchronize CPU backend mappings (`Mapper`), unpark the
   GPU so it rebuilds targets/textures from restored RAM, and resume.

## Cache partitions and saved-game safety

Xbox titles treat hard-disk cache partitions (`Partition3` to `Partition5`) as scratch space whose
contents must match pointers and metadata held in RAM.

- **Cache partitions are restored with the savestate.** When saving into slots
  (`Core::save_state_into`), cache files are stored once by content hash under
  `states/<game id>/files/` and referenced by `slotN.needs`. Unused hash files are pruned on the
  next save. When saving standalone bytes (`Core::save_state`), cache file contents are embedded
  inside the `DISK` section.
- **Saved games are never overwritten.** `Partition1` (`UDATA`/`TDATA`) is never rolled back when
  loading a state. Instead, `load_state` compares checksums against what existed at save time and
  returns a list of changed save paths so the front end can report drift.

## Versioning and compatibility rules

- **Section versions:** Adding a field appends it at the end of a section under a new version
  number while keeping deserialization support for older versions. Unit tests named
  `the_saved_layout_of_...` across crates pin every section's exact serialized layout and fail CI
  if a layout changes without bumping the version.
- **`STATE_LAYOUT`:** `xb_kernel::STATE_LAYOUT` (currently `2`; also accepts `1` via
  `STATE_LAYOUTS_LOADED`) hashes the kernel's guest-memory layout invariants. If a future build
  reorganizes kernel addresses in guest RAM, bumping `STATE_LAYOUT` ensures older incompatible
  states are rejected with a clear message instead of corrupting memory.

## Limitations

- **CPU backend compatibility:** KVM savestates (`xb-cpu-kvm`) do not load on the translator or
  interpreter, and vice versa.
- **Title-owned processor tables:** Titles that modify their own page directory or IDT cannot save
  or load states yet because those hardware tables are not serialized.
