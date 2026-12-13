# Memory and write tracking (`xb-mem`)

The original Xbox uses a unified memory architecture (UMA): the Pentium III CPU, NV2A GPU, MCPX
APU, and USB/PCI DMA engines all share a single 64 MiB physical RAM pool (128 MiB on debug kits).
`crates/xb-mem` owns physical RAM, the guest's 4 GiB software page table, physical page
allocation, and per-page CPU/GPU write tracking. It owns mechanism only; allocation policies,
virtual regions, and contiguous memory rules belong to `xb-kernel`.

Source map (`crates/xb-mem/src/`): `ram.rs` and `host/{linux,macos,windows}.rs` (shared memory
backing), `space.rs` (4 GiB page table, reverse map, compaction/relocation), `phys.rs`
(`PhysAllocator`), and `track.rs` (`WriteTracker`).

## Physical RAM (`Ram`)

`Ram` wraps a single host shared-memory object sized to 64 MiB (`RAM_RETAIL`) or 128 MiB
(`RAM_DEBUG`), mapped read-write into the host process:

| Host OS | Shared memory backing (`src/host/`) |
|---|---|
| Linux / Android | `memfd_create` + `mmap` |
| macOS | Unlinked `shm_open` + `mmap` |
| Windows | `CreateFileMappingW` + `MapViewOfFile` |

The host mapping is **never write-protected** and never faults. CPU backends (`xb-cpu-x64`,
`xb-cpu-kvm`) map additional guest-facing views of the same descriptor with per-page protections,
while `xb-gpu` (via `GuestMem` and optional `VK_EXT_external_memory_host` import) and `xb-apu`
(via `GuestRam`) access physical RAM directly. Every copy in `xb-mem` uses raw bounds-checked
copies without creating Rust references over concurrently mutated DMA memory.

## Software page table (`AddressSpace`) and `PhysAllocator`

- **4 GiB page table (`space.rs`):** One `u32` entry per 4 KiB guest virtual page (1,048,576
  entries) encoding physical frame, present/MMIO state, and guest permissions (`ReadWrite`, `Read`,
  `None`).
- **Mirroring to CPU backends:** Every mutation in `AddressSpace` is mirrored through
  `xb_types::mem::Mapper` to the active CPU backend, and `xb-core` (`MachineCpu`) keeps a
  thread-safe read copy (`PageTable`) so `xb-gpu` threads can call `GpuHost::va_read` from any
  thread without locking `Kernel` or taking host faults.
- **Reverse map and relocation:** `AddressSpace` tracks the active virtual mapping of each
  relocatable physical page (`va_of(pa)`). Window aliases (`0x8000_0000 + pa` contiguous RAM,
  `0xF000_0000 + pa` NV2A RAM view) are excluded from the reverse map so pages reached only
  through windows never move. When `MmAllocateContiguousMemory` needs a large contiguous run of
  physical pages, `xb-kernel` uses `AddressSpace` to relocate movable virtual pages and relocatable
  kernel pool chunks (`0xE800_0000..`) out of the way and notifies `RelocateHooks`.
- **`PhysAllocator` (`phys.rs`):** Tracks which physical pages are free, in use, or pinned
  (contiguous/DMA/kernel pages that cannot be relocated).

## Synchronous write tracking (`WriteTracker`)

Because the NV2A GPU caches textures, vertex buffers, and render targets on the host GPU while the
Xbox CPU shares the same physical RAM, `xb-gpu` must know:

1. **Before the guest overwrites a page the GPU is still reading** (`first_write` barrier).
2. **Before the guest reads or writes a page whose newest pixels live only in a host Vulkan render
   target** (`stale_access` readback barrier).
3. **Whether any page in a texture/vertex range changed** since the GPU last uploaded it
   (`test_and_clear`).

`WriteTracker` tracks three state bits per 4 KiB physical page and drives the active CPU backend's
`PageProtector::protect(pa, access)` synchronously under one lock:

| State bits | Guest access enforced | Meaning |
|---|---|---|
| `no_access = true` | `Access::None` | GPU render target holds newer data than RAM; any guest read or write faults into `stale_neighbour` / `stale_access` |
| `clean = true` (`no_access = false`) | `Access::Read` | GPU cached this page; reads run at full speed, first guest write faults into `first_write` |
| `clean = false`, `no_access = false` | `Access::ReadWrite` | Dirty and untracked; guest reads and writes run without faults until re-protected |
| `sticky = true` | (orthogonal flag) | Page was written before `rearm` or by a GPU image landing; still reports dirty on the next `test_and_clear` |

### Fault and host-write flows

- **Guest write to a clean page (`on_fault`):** Calls `TrackerEvents::first_write(pa, len)` outside
  the tracker lock (allowing the GPU to finish any in-flight read), marks the page dirty, restores
  `Access::ReadWrite` via `PageProtector`, and returns `Retry`. Sequential writes across adjacent
  clean pages coalesce fault handling to reduce `mprotect` / syscall churn.
- **Guest access to a `no_access` page (`on_fault`):** Calls `stale_neighbour(lo, hi)` first if
  the access span is known (allowing host-emulated accesses when guest data shares a 4 KiB page
  with a render target, or reopening hot shared pages), otherwise calls `stale_access(pa, write)`
  which waits for the GPU readback to land and reopens the page.
- **Host/device writes (`host_store`, `set_dirty`, `landed`):** Kernel writes on the guest's
  behalf (`gm`), APU DMA writes (`ApuHost::ram_written`), and overlapped I/O completions notify
  `WriteTracker` so `host_wrote` and `unguard_range` fire before protection changes and batched
  dirty marks avoid per-page lock overhead.
- **Freed pages and overlapped I/O fences:** Kernel page frees invoke `TrackerEvents::freed`;
  async I/O workers bracket deferred RAM writes with `write_fence` / `wait_fence`.

## Invariants and `unsafe` boundary

- `WriteTracker` never invokes a `TrackerEvents` callback while holding its internal mutex.
- A `PageProtector` implementation must never wait for `guest-cpu` to return from `Bus::page_fault`
  (the CPU thread inside the handler is already outside guest code).
- `unsafe` in `xb-mem` is restricted to OS shared-memory setup (`src/host/*.rs`) and raw
  bounds-checked byte copies (`src/ram.rs`). Every other module in the crate is safe Rust.
