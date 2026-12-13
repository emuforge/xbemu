# The hardware

How the original Xbox's hardware and file formats work, and how xbemu emulates them in pure Rust.
Each page documents what the code implements, its register or memory layout, its sources, and any
known gaps or approximations.

## Hardware map

```text
  +----------------------------------------------------------------------+
  |  Pentium III x86-32 CPU (733 MHz)        HLE Xbox Kernel (host)      |
  |  [cpu.md -> x64 / interp / kvm]          [kernel.md, kernel-exports] |
  +--------------------+-----------------------------+-------------------+
                       |                             |
             +---------+---------+                   |
             |   Unified RAM     |                   |
             | 64 / 128 MiB +    |<------------------+
             | WriteTracker      |                   |
             |   [memory.md]     |                   |
             +----+----+----+----+                   |
                  |    |    |                        |
       +----------+    |    +-----------+            |
       |               |                |            |
  +----+-----+   +-----+------+   +-----+------+  +--+------------------+
  | NV2A GPU |   |  MCPX APU  |   | USB OHCI & |  | Storage & formats   |
  | 0xFD00.. |   |  0xFE80..  |   | XID pads   |  | [io-namespace.md]   |
  | [front]  |   | [mcpx-apu] |   | [usb-xid]  |  | [xbe / xdvdfs / cci]|
  | [shaders]|   +------------+   +------------+  +---------------------+
  | [vulkan] |
  +----------+                    +-------------------------------------+
                                  | Legacy ports (0x8008/0x80C0),       |
                                  | AC'97 (0xFEC0..), NIC (0xFEF0..)    |
                                  | [legacy-ports.md]                   |
                                  +-------------------------------------+
```

## Subsystems

### CPU and memory

- [CPU overview and backends](cpu.md): Pentium III execution model, `xb-cpu` contract, trap range,
  backend selection, and cross-backend verification.
  - [x86-64 translator](cpu-x64.md): default Linux x86-64 binary translator (`xb-cpu-x64`).
  - [Interpreter and AArch64 JIT](cpu-interp.md): portable Rust interpreter and AArch64 code
    generator (`xb-cpu-interp`).
  - [KVM backend](cpu-kvm.md): Linux hardware virtualization oracle (`xb-cpu-kvm`).
- [Memory and write tracking](memory.md): physical RAM (`xb-mem`), 4 GiB software page table,
  relocation allocator, and synchronous CPU/GPU `WriteTracker`.

### HLE kernel (`xboxkrnl.exe`)

- [Kernel runtime (HLE)](kernel.md): scheduler, dispatcher objects, IRQL/DPC/APC/ISR callouts,
  SEH, title-owned page tables, XBE loading and warm restarts, guest clock, wait-loop prover,
  EEPROM/crypto, and library fixups.
- [Kernel exports](kernel-exports.md): guest-memory kernel layout, trap sentinels, and full
  ordinal-by-ordinal export status table.

### Graphics and audio

- [NV2A front end, timing and display](nv2a-front.md): 16 MiB register window (`0xFD00_0000`),
  PFIFO kick, vblank/PTIMER threads, gamma ramp, and `GpuHost` interface.
- [NV2A Kelvin 3D, shaders and textures](nv2a-shaders.md): DMA push-buffer decoder, Kelvin method
  state, fixed-function/VSH/PSH GLSL 4.50 generators, pure-Rust SPIR-V compiler, uber-shaders, CPU
  VSH evaluator, and Morton texture swizzling.
- [NV2A Vulkan renderer and write barriers](nv2a-vulkan.md): `ash` Vulkan 1.1+ backend, SPSC
  command ring, 64 MiB upload arena, UMA/write-tracking barriers, ZRead/ZWrite, GPL async pipeline
  caching, display sharing, and MoltenVK quirks.
- [MCPX APU and DSP56300](mcpx-apu.md): `0xFE80_0000` register window, 256-voice VP, Motorola
  DSP56300 GP/EP cores, x86-64 GP JIT recompiler, scatter-gather DMA, sink pacing, and DirectSound
  mailbox waits.

### Peripherals, storage, and formats

- [Storage and I/O namespace](io-namespace.md): `\Device\CdRom0`, hard disk partitions, cache
  partitions, and path/case rules (`xb-fs`).
- [USB and XID controllers](usb-xid.md): OpenHCI 1.0 controller, 4-port root hub, and XID gamepad
  with analog buttons and dual rumble.
- [Legacy ports, AC'97 and NIC](legacy-ports.md): ACPI timer (`0x8008`), MCPX GPIO (`0x80C0`),
  AC'97 codec interface (`0xFEC0_0000`), and nvnet link-down stub (`0xFEF0_0000`).
- [XBE executables](xbe.md): header layout, section loading, and retail/debug XOR keys.
- [XDVDFS](xdvdfs.md): Xbox disc filesystem structure and partition offsets.
- [CCI images](cci.md): sector-level LZ4 compressed Xbox disc format.
