# MCPX APU and DSP56300 (`xb-apu`)

The Xbox's audio processing unit (APU) sits inside the MCPX southbridge and is driven directly by
DirectSound (statically linked into every title; there is no kernel audio API). `crates/xb-apu`
emulates the entire device in pure Rust: register interface, 256-voice Voice Processor (VP),
Global Processor (GP) and Encode Processor (EP) Motorola DSP56300 cores, scatter-gather DSP DMA,
and x86-64 and AArch64 JIT recompilers for the GP.

Source map (`crates/xb-apu/src/`): `device.rs` (MMIO routing, IRQ evaluation, `apu.frame` thread,
pacing, savestate section `APU `), `regs.rs` (register/voice/notifier bitfields), `shared.rs`
(cross-thread shared state and RAM pointer wrapper), `vp/` (`mod.rs`, `adpcm.rs`, `resample.rs`,
`svf.rs`, `hrtf.rs`), `gp_ep.rs` (GP/EP wrappers and stereo/5.1 folding), `dsp/` (`cpu.rs`,
`emu.rs`, `dma.rs`, `regs.rs`, `rec.rs`, `rec_decode.rs`, `rec_a64.rs`, `x64.rs`, `a64.rs`), and
`sink.rs` (`AudioSink`, `ring_sink`, `NullSink`).

## Bus interface and register windows

| Property | Value |
|---|---|
| MMIO window | Guest physical `0xFE80_0000`, `0x8_0000` bytes (`MMIO_BASE`, `MMIO_LEN`); 1, 2, or 4 byte accesses |
| Interrupt | Line 5 (`Irq::Apu`), level-triggered while `IEN` bit 0 is set and an enabled `ISTS` cause is pending |
| Guest RAM access | Physical addresses via `GuestRam`; every write is bounds-checked and reported via `ApuHost::ram_written` to `WriteTracker::set_dirty` |

| Offset | Window | Handled by |
|---|---|---|
| `0x00000` | Device registers (`NV_PAPU_*`) | `device.rs` |
| `0x20000` | Voice processor PIO methods (`NV1BA0_PIO_*`) | `vp/` |
| `0x30000` | Global processor (GP): X/Y/P memories, mix buffer, reset (`GPRST`) | `gp_ep.rs` / `dsp/` |
| `0x50000` | Encode processor (EP): X/Y/P memories, reset (`EPRST`) | `gp_ep.rs` / `dsp/` |

### Key registers

| Register | Offset | Role |
|---|---|---|
| `ISTS` | `0x1000` | Interrupt status (write 1 to clear): bit 0 general, bit 4 front-end trap, bit 5 notify, bit 6 voice |
| `IEN` | `0x1004` | Interrupt enable (same bits) |
| `FECTL` | `0x1100` | Front-end mode (bits 7:5: `0x00` free-running, `0x80` halted, `0xE0` trapped) and trap reason (bits 11:8) |
| `FEDECMETH`, `FEDECPARAM` | `0x1300`, `0x1304` | Trapped method and parameter for the guest ISR |
| `FENADDR` | `0x115C` | Physical base of notifier array in RAM (16 bytes each: 2 globals + 4 per voice; byte 15 is status) |
| `FETFORCE1` | `0x1504` | Bit 15: raise a front-end trap when an idle voice is found on a list |
| `SECTL` | `0x2000` | Bits 4:3 `XCNTMODE` (`0` stops frame generation) |
| `XGSCNT` | `0x200C` | 48 kHz sample counter derived from `ApuHost::guest_time_ns` (adjusted by `guest_time_held`) |
| `VPVADDR`, `VPSGEADDR`, `VPSSLADDR` | `0x202C`, `0x2030`, `0x2034` | 256-entry voice table (`0x80` bytes/voice), buffer SGE page table, stream segment page table |
| `GPSADDR`, `GPFADDR`, `EPSADDR`, `EPFADDR` | `0x2040`.. | Scatter-gather page tables for GP and EP scratch memory and circular FIFOs |
| `TVL2D`, `TVL3D`, `TVLMP` | `0x2054`, `0x2060`, `0x206C` | Heads of the 2D, 3D, and multipass voice linked lists (`0xFFFF` = empty) |

After reset all registers are zero and frame processing is stopped. Bring-up initializes the table
pointers, empties the voice lists, enables `IEN`, sets `FECTL` free-running, enables `XCNTMODE`,
loads the GP program, and releases `GPRST`.

## The three processing stages

One **APU frame** is 32 samples at 48 kHz (1,500 frames/second). Every 8 frames form one 256-sample
block (5.33 ms) pushed to the `AudioSink`.

1. **Voice Processor (`src/vp/`):** Walks the 2D, 3D, and multipass voice lists across up to 256
   voices (optionally assisted by `apu.voice` worker threads). For each active voice:
   - Steps amplitude/pitch envelopes and LFOs.
   - Fetches 8/16/24/32-bit PCM or Xbox ADPCM (`adpcm.rs`) from looping buffers or stream segment
     lists in guest RAM.
   - Resamples to 48 kHz via 8-point Lagrange interpolation (`resample.rs`).
   - Applies DLS2 state-variable low-pass, ParaEQ, and I3DL2 filters (`svf.rs`), or 3D HRTF
     filtering (`hrtf.rs`, toggleable live via the `3D audio (HRTF)` setting). Uses AVX2/FMA
     kernels on x86-64 and NEON kernels on AArch64, with single-page bulk ADPCM/PCM reads and
     inline Android voice processing to avoid per-frame worker futex overhead.
   - Mixes into up to 8 of 32 mixbins, writes updated voice state back to guest RAM, posts buffer
     or segment completion notifiers/interrupts, and traps idle voices to the front end.
2. **Global Processor (`gp_ep.rs`, `dsp/`):** A Motorola DSP56300 core running DirectSound's or the
   title's effects program (reverb, I3DL2, mixdown) over the 32 mixbins, writing 6 speaker channels
   (32 samples each) at X-memory `0x1400`.
3. **Encode Processor (`gp_ep.rs`, `dsp/`):** A second DSP56300 core that runs every 8th frame to
   encode the 6 speaker channels for digital output.

### Active monitor point and channel folding

- **Standard mode (default):** Plays the VP's direct mix until a GP program is running, then plays
  the GP's 6 speaker outputs (folded to stereo using the console's analog downmix: center and
  surrounds at -3 dB into front L/R, LFE dropped; or passed through as 6-channel `FL FR C LFE BL BR`
  when `Channels::Surround51` is configured). Unmonitored DSPs receive a 1,000-cycle slice per
  frame unless boosted.
- **Full DSP mode (`Audio DSP = Full DSP`):** Runs both GP and EP to completion every frame and
  plays the EP's first output FIFO.

## Motorola DSP56300 core, DMA, and JIT recompilers (`src/dsp/`)

- **Interpreter (`cpu.rs`, `emu.rs`, `regs.rs`):** Full 56-bit fixed-point Data ALU arithmetic
  with saturation (`SR.SM`), parallel moves, linear/modulo/bit-reverse addressing, hardware
  `DO`/`REP` loops, and interrupt pipeline.
- **Scatter-gather DMA (`dma.rs`):** Transfers between DSP X/Y/P memories and guest RAM circular
  scratch buffers and output FIFOs using the page tables configured in `GPSADDR`/`GPFADDR` and
  `EPSADDR`/`EPFADDR`, with zero-copy fast paths when contiguous.
- **x86-64 and AArch64 JIT recompilers (`rec.rs`, `rec_decode.rs`, `rec_a64.rs`, `x64.rs`, `a64.rs`):**
  Enabled by default on x86-64 and AArch64 (`macos`, `linux`, `android`) via the `dsp-recompiler`
  Cargo feature (`XBASED_DSP_REC=0` forces the interpreter). Emits native machine code from
  self-contained pure-Rust assemblers (`x64.rs` and `a64.rs`, backed by `forge-jit-memory` on
  AArch64) directly against `DspCore`, caching 56-bit accumulators in callee-saved registers,
  eliminating dead CCR flags, chaining blocks and `LogicSr` mode switches, compiling bit-branch
  instructions (`Aa`/`Qq`/`Ea`), and running `DO`/`JSR`/`RTS` inline. **Used for GP only:** EP
  stays on the interpreter because titles commonly modify EP P-RAM every frame.
  `cargo test -p xb-apu` verifies JIT output differentially against the interpreter across manual
  instruction tests and 300-program randomized fuzzing.

## Frame thread pacing and DirectSound mailbox waits

`apu.frame` (`device.rs`) is paced by the host audio device through `AudioSink` (`sink.rs`, backed
by `ring_sink` for real output or `NullSink` for headless runs):

- At each 256-sample block boundary, it checks `AudioSink::queued_frames()` against low (2 device
  periods) and high (4 device periods) watermarks:
  - `queued >= high`: sleeps until the sink drains (or 5.33 ms timeout).
  - `low < queued < high`: sleeps to the next 5.33 ms block deadline (spacing the 8 internal
    32-sample frames 667 us apart and gently nudging toward the midpoint).
  - `queued <= low`: runs immediately without sleeping to refill.
- **DirectSound mailbox fixup:** DirectSound writes commands to a mailbox word in RAM and spins
  waiting for the GP DSP to clear it. `xb-kernel/src/fixups.rs` patches that spin loop to trap
  into `Apu::mailbox_wait(word_pa)`, which boosts the GP to full-frame execution for up to 3 ms
  while polling the word so the audio thread clears it within one or two frames without starving
  the CPU.

## Guest RAM writes, savestates, and gaps

- **RAM writes:** Voice descriptors, notifier status bytes, stream segment entries, DSP scratch
  memory, output FIFOs, and `FEMEMADDR`/`FEMEMDATA` magic writes are bounds-checked and reported to
  `ApuHost::ram_written`.
- **Savestates:** Fully implemented in `device.rs` as section `APU ` (version 2), serializing APU
  registers, VP state, and both GP and EP DSP56300 cores and DMA engines.
- **Not emulated:** Method FIFO backpressure (`NV1BA0_PIO_FREE` always reads empty), method timing,
  and the physical AC'97 link (APU output goes directly to `AudioSink`). A device reset leaves DSP
  memories intact, matching the reference.
