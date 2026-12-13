# xb-apu

The MCPX audio processing unit: the device a title's DirectSound drives, in
pure Rust.

## What it owns

- The MCPX APU device registers, interrupt line, guest-clock sample counter,
  and frame thread (`src/device.rs`, `src/regs.rs`, `src/shared.rs`).
- The voice processor (`src/vp/`): 256 voices, ADPCM-XQ decoding, 8-point
  Lagrange resampling, envelopes, LFOs, DLS2 SVF low-pass, ParaEQ, I3DL2
  filters, 3D HRTF filtering, and optional helper threads.
- The Global Processor (GP) and Encode Processor (EP) wrappers (`src/gp_ep.rs`)
  and Motorola DSP56300 emulation (`src/dsp/`): interpreter, scatter-gather
  DMA, and x86-64 JIT recompiler (`src/dsp/rec.rs`, `src/dsp/x64.rs`).
- Audio output (`src/sink.rs`): the `AudioSink` trait, `ring_sink` (a ring
  buffer for a real device's callback), and `NullSink` (plays to nobody, by
  the clock).
- Machine interface: `GuestRam`, `ApuHost` (guest clock and dirty-RAM reports),
  and the interrupt line on `xb_types::irq::IrqHub`.

The device itself is described in `docs/hw/mcpx-apu.md`.

## Invariants

- **One `Apu` per process at a time.** `Apu::new` returns
  `ApuError::AlreadyExists` while another is alive. Drop one to make the next.
- **Threads.** Register accesses, `mailbox_wait` and `guest_time_held` come
  from the guest-CPU thread. The frame thread (`apu.frame`) mixes, runs the
  DSPs, reads and writes guest RAM, drives the interrupt line and calls the
  sink. Control methods may come from any thread.
- **The sink paces the APU.** The frame thread runs as fast as the sink
  drains; `AudioSink::queued_frames` must be truthful. See the module docs of
  `src/sink.rs`.
- **When `pause` or `stop` returns `true` the frame thread is parked**: no
  frame is made, no guest RAM written and the interrupt line not touched by
  it until `resume`/`start`.

## `unsafe`

Allowed for guest RAM raw-pointer DMA accesses (`src/shared.rs`,
`src/device.rs`) and executable code-buffer allocation and invocation in the
x86-64 DSP56300 JIT (`src/dsp/rec.rs`). Every block has a `// SAFETY:` comment.

## Build requirements

Pure Rust, no C/C++ compiler or external libraries required.

The `dsp-recompiler` feature (on by default) compiles the global processor's
program to native x86-64 host code; without it, or on other architectures, the
DSP56300 interpreter runs it.

## Tests

```
cargo test -p xb-apu
cargo test -p xb-apu --no-default-features
```

`tests/apu.rs` drives the device through its registers (bring-up, frame rate,
interrupts, a playing voice, pause/resume, reset, teardown, and the DSP
recompiler's differential self-test). Unit tests cover the DSP56300 core, DMA,
x86-64 encoder, voice processor filters/resampler/ADPCM, and audio sinks. No
game image is needed.
