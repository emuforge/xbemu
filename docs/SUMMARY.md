# Summary

[xbemu](README.md)

# Using and building

- [Using xbemu](using.md)
- [Status](status.md)
- [Features](features.md)
- [Development](development.md)
- [Releasing](releasing.md)
- [Releases](releases.md)

# Design

- [Architecture](architecture.md)
- [Performance](performance.md)
- [Savestates](savestates.md)
- [How it was made](how-it-was-made.md)

# Hardware and formats

- [The hardware](hw/README.md)
  - [CPU overview and backends](hw/cpu.md)
    - [x86-64 translator](hw/cpu-x64.md)
    - [Interpreter and AArch64 JIT](hw/cpu-interp.md)
    - [KVM backend](hw/cpu-kvm.md)
  - [Memory and write tracking](hw/memory.md)
  - [Kernel runtime (HLE)](hw/kernel.md)
  - [Kernel exports](hw/kernel-exports.md)
  - [NV2A front end, timing and display](hw/nv2a-front.md)
  - [NV2A Kelvin 3D, shaders and textures](hw/nv2a-shaders.md)
  - [NV2A Vulkan renderer and write barriers](hw/nv2a-vulkan.md)
  - [MCPX APU and DSP56300](hw/mcpx-apu.md)
  - [Storage and I/O namespace](hw/io-namespace.md)
  - [USB and XID controllers](hw/usb-xid.md)
  - [Legacy ports, AC'97 and NIC](hw/legacy-ports.md)
  - [XBE executables](hw/xbe.md)
  - [XDVDFS](hw/xdvdfs.md)
  - [CCI images](hw/cci.md)
