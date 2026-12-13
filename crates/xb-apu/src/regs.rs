//! MCPX APU register offsets, voice descriptor layouts, bitfield helpers, and
//! sample format conversions.
//!
//! These definitions mirror the MCPX APU register map, front-end PIO methods,
//! 128-byte voice descriptor (`NV_PAVS_*`), notifier layout, and 24-bit DSP
//! sample conversions as the reference does.

#![expect(dead_code, reason = "complete MCPX APU hardware register and format map")]

/// PCI interrupt line for the MCPX APU (device 5 INTA).
pub const MCPX_APU_IRQ: u32 = 5;

/// Interrupt status register offset.
pub const NV_PAPU_ISTS: u32 = 0x0000_1000;
/// Global interrupt status bit in [`NV_PAPU_ISTS`].
pub const NV_PAPU_ISTS_GINTSTS: u32 = 1 << 0;
/// Front-end trap interrupt status bit in [`NV_PAPU_ISTS`].
pub const NV_PAPU_ISTS_FETINTSTS: u32 = 1 << 4;
/// Front-end notifier interrupt status bit in [`NV_PAPU_ISTS`].
pub const NV_PAPU_ISTS_FENINTSTS: u32 = 1 << 5;
/// Front-end voice interrupt status bit in [`NV_PAPU_ISTS`].
pub const NV_PAPU_ISTS_FEVINTSTS: u32 = 1 << 6;

/// Interrupt enable register offset.
pub const NV_PAPU_IEN: u32 = 0x0000_1004;

/// Front-end control register offset.
pub const NV_PAPU_FECTL: u32 = 0x0000_1100;
/// Front-end method mode mask in [`NV_PAPU_FECTL`].
pub const NV_PAPU_FECTL_FEMETHMODE: u32 = 0x0000_00E0;
/// Front-end method mode value: free running.
pub const NV_PAPU_FECTL_FEMETHMODE_FREE_RUNNING: u32 = 0x0000_0000;
/// Front-end method mode value: halted.
pub const NV_PAPU_FECTL_FEMETHMODE_HALTED: u32 = 0x0000_0080;
/// Front-end method mode value: trapped.
pub const NV_PAPU_FECTL_FEMETHMODE_TRAPPED: u32 = 0x0000_00E0;
/// Front-end trap reason mask in [`NV_PAPU_FECTL`].
pub const NV_PAPU_FECTL_FETRAPREASON: u32 = 0x0000_0F00;
/// Front-end trap reason value: requested trap.
pub const NV_PAPU_FECTL_FETRAPREASON_REQUESTED: u32 = 0x0000_0F00;

/// Front-end current voice register offset.
pub const NV_PAPU_FECV: u32 = 0x0000_1110;
/// Front-end antecedent voice register offset.
pub const NV_PAPU_FEAV: u32 = 0x0000_1118;
/// Antecedent voice handle mask in [`NV_PAPU_FEAV`].
pub const NV_PAPU_FEAV_VALUE: u32 = 0x0000_FFFF;
/// Antecedent voice list mask in [`NV_PAPU_FEAV`].
pub const NV_PAPU_FEAV_LST: u32 = 0x0003_0000;

/// Front-end notifier base address register offset.
pub const NV_PAPU_FENADDR: u32 = 0x0000_115C;

/// Front-end decoded method register offset.
pub const NV_PAPU_FEDECMETH: u32 = 0x0000_1300;
/// Front-end decoded parameter register offset.
pub const NV_PAPU_FEDECPARAM: u32 = 0x0000_1304;
/// Front-end memory address register offset.
pub const NV_PAPU_FEMEMADDR: u32 = 0x0000_1324;
/// Front-end memory data register offset.
pub const NV_PAPU_FEMEMDATA: u32 = 0x0000_1334;
/// Front-end trap force register 0 offset.
pub const NV_PAPU_FETFORCE0: u32 = 0x0000_1500;
/// Front-end trap force register 1 offset.
pub const NV_PAPU_FETFORCE1: u32 = 0x0000_1504;
/// Setup engine to front-end idle-voice trap bit in [`NV_PAPU_FETFORCE1`].
pub const NV_PAPU_FETFORCE1_SE2FE_IDLE_VOICE: u32 = 1 << 15;

/// Setup engine control register offset.
pub const NV_PAPU_SECTL: u32 = 0x0000_2000;
/// Global sample counter mode mask in [`NV_PAPU_SECTL`].
pub const NV_PAPU_SECTL_XCNTMODE: u32 = 0x0000_0018;
/// Global sample counter mode value: off.
pub const NV_PAPU_SECTL_XCNTMODE_OFF: u32 = 0;

/// Global 48 kHz sample counter register offset.
pub const NV_PAPU_XGSCNT: u32 = 0x0000_200C;
/// Voice processor voice descriptor table base address register offset.
pub const NV_PAPU_VPVADDR: u32 = 0x0000_202C;
/// Voice processor scatter-gather entry table base address register offset.
pub const NV_PAPU_VPSGEADDR: u32 = 0x0000_2030;
/// Voice processor SSL table base address register offset.
pub const NV_PAPU_VPSSLADDR: u32 = 0x0000_2034;
/// Global processor scratch SGE base address register offset.
pub const NV_PAPU_GPSADDR: u32 = 0x0000_2040;
/// Global processor FIFO SGE base address register offset.
pub const NV_PAPU_GPFADDR: u32 = 0x0000_2044;
/// Encode processor scratch SGE base address register offset.
pub const NV_PAPU_EPSADDR: u32 = 0x0000_2048;
/// Encode processor FIFO SGE base address register offset.
pub const NV_PAPU_EPFADDR: u32 = 0x0000_204C;
/// Top of 2D voice list register offset.
pub const NV_PAPU_TVL2D: u32 = 0x0000_2054;
/// Current 2D voice list register offset.
pub const NV_PAPU_CVL2D: u32 = 0x0000_2058;
/// Next 2D voice list register offset.
pub const NV_PAPU_NVL2D: u32 = 0x0000_205C;
/// Top of 3D voice list register offset.
pub const NV_PAPU_TVL3D: u32 = 0x0000_2060;
/// Current 3D voice list register offset.
pub const NV_PAPU_CVL3D: u32 = 0x0000_2064;
/// Next 3D voice list register offset.
pub const NV_PAPU_NVL3D: u32 = 0x0000_2068;
/// Top of multipass voice list register offset.
pub const NV_PAPU_TVLMP: u32 = 0x0000_206C;
/// Current multipass voice list register offset.
pub const NV_PAPU_CVLMP: u32 = 0x0000_2070;
/// Next multipass voice list register offset.
pub const NV_PAPU_NVLMP: u32 = 0x0000_2074;
/// Global processor maximum scratch SGE count register offset.
pub const NV_PAPU_GPSMAXSGE: u32 = 0x0000_20D4;
/// Global processor maximum FIFO SGE count register offset.
pub const NV_PAPU_GPFMAXSGE: u32 = 0x0000_20D8;
/// Encode processor maximum scratch SGE count register offset.
pub const NV_PAPU_EPSMAXSGE: u32 = 0x0000_20DC;
/// Encode processor maximum FIFO SGE count register offset.
pub const NV_PAPU_EPFMAXSGE: u32 = 0x0000_20E0;

// GP output FIFOs (4 channels, 0x10-byte stride, shared field mask).

/// GP output FIFO 0 base address register offset.
pub const NV_PAPU_GPOFBASE0: u32 = 0x0000_3024;
/// GP output FIFO base value mask.
pub const NV_PAPU_GPOFBASE0_VALUE: u32 = 0x00FF_FFFF;
/// GP output FIFO 0 end address register offset.
pub const NV_PAPU_GPOFEND0: u32 = 0x0000_3028;
/// GP output FIFO end value mask.
pub const NV_PAPU_GPOFEND0_VALUE: u32 = 0x00FF_FFFF;
/// GP output FIFO 0 current pointer register offset.
pub const NV_PAPU_GPOFCUR0: u32 = 0x0000_302C;
/// GP output FIFO current pointer value mask.
pub const NV_PAPU_GPOFCUR0_VALUE: u32 = 0x00FF_FFFF;
/// GP output FIFO 1 base address register offset.
pub const NV_PAPU_GPOFBASE1: u32 = 0x0000_3034;
/// GP output FIFO 1 end address register offset.
pub const NV_PAPU_GPOFEND1: u32 = 0x0000_3038;
/// GP output FIFO 1 current pointer register offset.
pub const NV_PAPU_GPOFCUR1: u32 = 0x0000_303C;
/// GP output FIFO 2 base address register offset.
pub const NV_PAPU_GPOFBASE2: u32 = 0x0000_3044;
/// GP output FIFO 2 end address register offset.
pub const NV_PAPU_GPOFEND2: u32 = 0x0000_3048;
/// GP output FIFO 2 current pointer register offset.
pub const NV_PAPU_GPOFCUR2: u32 = 0x0000_304C;
/// GP output FIFO 3 base address register offset.
pub const NV_PAPU_GPOFBASE3: u32 = 0x0000_3054;
/// GP output FIFO 3 end address register offset.
pub const NV_PAPU_GPOFEND3: u32 = 0x0000_3058;
/// GP output FIFO 3 current pointer register offset.
pub const NV_PAPU_GPOFCUR3: u32 = 0x0000_305C;

// GP input FIFOs (2 channels, same field layout as GP output FIFOs).

/// GP input FIFO 0 base address register offset.
pub const NV_PAPU_GPIFBASE0: u32 = 0x0000_3064;
/// GP input FIFO 0 end address register offset.
pub const NV_PAPU_GPIFEND0: u32 = 0x0000_3068;
/// GP input FIFO 0 current pointer register offset.
pub const NV_PAPU_GPIFCUR0: u32 = 0x0000_306C;
/// GP input FIFO 1 base address register offset.
pub const NV_PAPU_GPIFBASE1: u32 = 0x0000_3074;
/// GP input FIFO 1 end address register offset.
pub const NV_PAPU_GPIFEND1: u32 = 0x0000_3078;
/// GP input FIFO 1 current pointer register offset.
pub const NV_PAPU_GPIFCUR1: u32 = 0x0000_307C;

// EP output and input FIFOs (same field layout, stride, and count as GP FIFOs).

/// EP output FIFO 0 base address register offset.
pub const NV_PAPU_EPOFBASE0: u32 = 0x0000_4024;
/// EP output FIFO 0 end address register offset.
pub const NV_PAPU_EPOFEND0: u32 = 0x0000_4028;
/// EP output FIFO 0 current pointer register offset.
pub const NV_PAPU_EPOFCUR0: u32 = 0x0000_402C;
/// EP input FIFO 0 base address register offset.
pub const NV_PAPU_EPIFBASE0: u32 = 0x0000_4064;
/// EP input FIFO 0 end address register offset.
pub const NV_PAPU_EPIFEND0: u32 = 0x0000_4068;
/// EP input FIFO 0 current pointer register offset.
pub const NV_PAPU_EPIFCUR0: u32 = 0x0000_406C;

// GP and EP DSP memory windows and reset registers.

/// GP DSP X-memory offset within the GP window.
pub const NV_PAPU_GPXMEM: u32 = 0x0000_0000;
/// GP DSP mix buffer offset within the GP window.
pub const NV_PAPU_GPMIXBUF: u32 = 0x0000_5000;
/// GP DSP Y-memory offset within the GP window.
pub const NV_PAPU_GPYMEM: u32 = 0x0000_6000;
/// GP DSP P-memory (program) offset within the GP window.
pub const NV_PAPU_GPPMEM: u32 = 0x0000_A000;
/// GP DSP reset register offset within the GP window.
pub const NV_PAPU_GPRST: u32 = 0x0000_FFFC;
/// GP subsystem reset bit in [`NV_PAPU_GPRST`].
pub const NV_PAPU_GPRST_GPRST: u32 = 1 << 0;
/// GP DSP core reset bit in [`NV_PAPU_GPRST`].
pub const NV_PAPU_GPRST_GPDSPRST: u32 = 1 << 1;
/// GP DSP non-maskable interrupt bit in [`NV_PAPU_GPRST`].
pub const NV_PAPU_GPRST_GPNMI: u32 = 1 << 2;
/// GP DSP abort bit in [`NV_PAPU_GPRST`].
pub const NV_PAPU_GPRST_GPABORT: u32 = 1 << 3;

/// EP DSP X-memory offset within the EP window.
pub const NV_PAPU_EPXMEM: u32 = 0x0000_0000;
/// EP DSP Y-memory offset within the EP window.
pub const NV_PAPU_EPYMEM: u32 = 0x0000_6000;
/// EP DSP P-memory (program) offset within the EP window.
pub const NV_PAPU_EPPMEM: u32 = 0x0000_A000;
/// EP DSP reset register offset within the EP window.
pub const NV_PAPU_EPRST: u32 = 0x0000_FFFC;

// Audio processor object / front-end PIO method offsets.

/// PIO FIFO free-slot count register offset.
pub const NV1BA0_PIO_FREE: u32 = 0x0000_0010;
/// PIO method: set antecedent voice handle and list.
pub const NV1BA0_PIO_SET_ANTECEDENT_VOICE: u32 = 0x0000_0120;
/// Voice handle mask in [`NV1BA0_PIO_SET_ANTECEDENT_VOICE`].
pub const NV1BA0_PIO_SET_ANTECEDENT_VOICE_HANDLE: u32 = 0x0000_FFFF;
/// Voice list mask in [`NV1BA0_PIO_SET_ANTECEDENT_VOICE`].
pub const NV1BA0_PIO_SET_ANTECEDENT_VOICE_LIST: u32 = 0x0003_0000;
/// Antecedent voice list value: inherit from antecedent voice.
pub const NV1BA0_PIO_SET_ANTECEDENT_VOICE_LIST_INHERIT: u32 = 0;
/// Antecedent voice list value: top of 2D voice list.
pub const NV1BA0_PIO_SET_ANTECEDENT_VOICE_LIST_2D_TOP: u32 = 1;
/// Antecedent voice list value: top of 3D voice list.
pub const NV1BA0_PIO_SET_ANTECEDENT_VOICE_LIST_3D_TOP: u32 = 2;
/// Antecedent voice list value: top of multipass voice list.
pub const NV1BA0_PIO_SET_ANTECEDENT_VOICE_LIST_MP_TOP: u32 = 3;

/// PIO method: activate a voice.
pub const NV1BA0_PIO_VOICE_ON: u32 = 0x0000_0124;
/// Voice handle mask in [`NV1BA0_PIO_VOICE_ON`].
pub const NV1BA0_PIO_VOICE_ON_HANDLE: u32 = 0x0000_FFFF;
/// Initial filter/pitch envelope state mask in [`NV1BA0_PIO_VOICE_ON`].
pub const NV1BA0_PIO_VOICE_ON_ENVF: u32 = 0x0F00_0000;
/// Initial amplitude envelope state mask in [`NV1BA0_PIO_VOICE_ON`].
pub const NV1BA0_PIO_VOICE_ON_ENVA: u32 = 0xF000_0000;

/// PIO method: stop a voice.
pub const NV1BA0_PIO_VOICE_OFF: u32 = 0x0000_0128;
/// Voice handle mask in [`NV1BA0_PIO_VOICE_OFF`].
pub const NV1BA0_PIO_VOICE_OFF_HANDLE: u32 = 0x0000_FFFF;

/// PIO method: trigger voice envelope release.
pub const NV1BA0_PIO_VOICE_RELEASE: u32 = 0x0000_012C;
/// Voice handle mask in [`NV1BA0_PIO_VOICE_RELEASE`].
pub const NV1BA0_PIO_VOICE_RELEASE_HANDLE: u32 = 0x0000_FFFF;

/// PIO method: query current voice playback position.
pub const NV1BA0_PIO_GET_VOICE_POSITION: u32 = 0x0000_0130;

/// PIO method: pause or resume a voice.
pub const NV1BA0_PIO_VOICE_PAUSE: u32 = 0x0000_0140;
/// Voice handle mask in [`NV1BA0_PIO_VOICE_PAUSE`].
pub const NV1BA0_PIO_VOICE_PAUSE_HANDLE: u32 = 0x0000_FFFF;
/// Pause action bit (1 = pause, 0 = resume) in [`NV1BA0_PIO_VOICE_PAUSE`].
pub const NV1BA0_PIO_VOICE_PAUSE_ACTION: u32 = 1 << 18;

/// PIO method: select current HRTF table entry for HRIR writes.
pub const NV1BA0_PIO_SET_CURRENT_HRTF_ENTRY: u32 = 0x0000_0160;
/// Entry index mask in [`NV1BA0_PIO_SET_CURRENT_HRTF_ENTRY`].
pub const NV1BA0_PIO_SET_CURRENT_HRTF_ENTRY_HANDLE: u32 = 0x0000_FFFF;

/// PIO method: set DMA context for notifiers.
pub const NV1BA0_PIO_SET_CONTEXT_DMA_NOTIFY: u32 = 0x0000_0180;
/// PIO method: set DMA context for current SSL.
pub const NV1BA0_PIO_SET_CURRENT_SSL_CONTEXT_DMA: u32 = 0x0000_018C;
/// PIO method: set current SSL base page.
pub const NV1BA0_PIO_SET_CURRENT_SSL: u32 = 0x0000_0190;
/// Base page mask in [`NV1BA0_PIO_SET_CURRENT_SSL`].
pub const NV1BA0_PIO_SET_CURRENT_SSL_BASE_PAGE: u32 = 0x003F_FFC0;

/// PIO method: set submix bin headroom (array of 32 entries, 4-byte stride).
pub const NV1BA0_PIO_SET_SUBMIX_HEADROOM: u32 = 0x0000_0200;
/// Headroom shift mask in [`NV1BA0_PIO_SET_SUBMIX_HEADROOM`].
pub const NV1BA0_PIO_SET_SUBMIX_HEADROOM_AMOUNT: u32 = 0x7;

/// PIO method: set HRTF headroom.
pub const NV1BA0_PIO_SET_HRTF_HEADROOM: u32 = 0x0000_0280;
/// Headroom shift mask in [`NV1BA0_PIO_SET_HRTF_HEADROOM`].
pub const NV1BA0_PIO_SET_HRTF_HEADROOM_AMOUNT: u32 = 0x7;

/// PIO method: set HRTF submix bin routing.
pub const NV1BA0_PIO_SET_HRTF_SUBMIXES: u32 = 0x0000_02C0;

/// PIO method: select current voice handle for subsequent voice methods.
pub const NV1BA0_PIO_SET_CURRENT_VOICE: u32 = 0x0000_02F8;
/// PIO method: lock or unlock the current voice.
pub const NV1BA0_PIO_VOICE_LOCK: u32 = 0x0000_02FC;
/// PIO method: configure voice mixbin routing (`CFG_VBIN`).
pub const NV1BA0_PIO_SET_VOICE_CFG_VBIN: u32 = 0x0000_0300;
/// PIO method: configure voice sample format (`CFG_FMT`).
pub const NV1BA0_PIO_SET_VOICE_CFG_FMT: u32 = 0x0000_0304;
/// PIO method: configure voice envelope 0 (`CFG_ENV0`).
pub const NV1BA0_PIO_SET_VOICE_CFG_ENV0: u32 = 0x0000_0308;
/// PIO method: configure voice amplitude envelope (`CFG_ENVA`).
pub const NV1BA0_PIO_SET_VOICE_CFG_ENVA: u32 = 0x0000_030C;
/// PIO method: configure voice envelope 1 (`CFG_ENV1`).
pub const NV1BA0_PIO_SET_VOICE_CFG_ENV1: u32 = 0x0000_0310;
/// PIO method: configure voice filter envelope (`CFG_ENVF`).
pub const NV1BA0_PIO_SET_VOICE_CFG_ENVF: u32 = 0x0000_0314;
/// PIO method: configure voice miscellaneous settings (`CFG_MISC`).
pub const NV1BA0_PIO_SET_VOICE_CFG_MISC: u32 = 0x0000_0318;
/// PIO method: set target HRTF entry handle for current voice.
pub const NV1BA0_PIO_SET_VOICE_TAR_HRTF: u32 = 0x0000_031C;
/// Target HRTF entry handle mask in [`NV1BA0_PIO_SET_VOICE_TAR_HRTF`].
pub const NV1BA0_PIO_SET_VOICE_TAR_HRTF_HANDLE: u32 = 0x0000_FFFF;
/// PIO method: configure voice SSL A segment list.
pub const NV1BA0_PIO_SET_VOICE_SSL_A: u32 = 0x0000_0320;
/// Segment count mask in [`NV1BA0_PIO_SET_VOICE_SSL_A`].
pub const NV1BA0_PIO_SET_VOICE_SSL_A_COUNT: u32 = 0x0000_00FF;
/// Segment base index mask in [`NV1BA0_PIO_SET_VOICE_SSL_A`].
pub const NV1BA0_PIO_SET_VOICE_SSL_A_BASE: u32 = 0xFFFF_FF00;
/// PIO method: set voice LFO delay counters.
pub const NV1BA0_PIO_SET_VOICE_LFO_DELAY: u32 = 0x0000_0350;
/// PIO method: configure voice SSL B segment list.
pub const NV1BA0_PIO_SET_VOICE_SSL_B: u32 = 0x0000_035C;
/// PIO method: set voice target volume register A.
pub const NV1BA0_PIO_SET_VOICE_TAR_VOLA: u32 = 0x0000_0360;
/// PIO method: set voice target volume register B.
pub const NV1BA0_PIO_SET_VOICE_TAR_VOLB: u32 = 0x0000_0364;
/// PIO method: set voice target volume register C.
pub const NV1BA0_PIO_SET_VOICE_TAR_VOLC: u32 = 0x0000_0368;
/// PIO method: set voice LFO / envelope release parameters.
pub const NV1BA0_PIO_SET_VOICE_LFO_ENV: u32 = 0x0000_036C;
/// PIO method: set voice LFO modulation depths.
pub const NV1BA0_PIO_SET_VOICE_LFO_MOD: u32 = 0x0000_0370;
/// PIO method: set voice target filter coefficient A.
pub const NV1BA0_PIO_SET_VOICE_TAR_FCA: u32 = 0x0000_0374;
/// PIO method: set voice target filter coefficient B.
pub const NV1BA0_PIO_SET_VOICE_TAR_FCB: u32 = 0x0000_0378;
/// PIO method: set voice target pitch.
pub const NV1BA0_PIO_SET_VOICE_TAR_PITCH: u32 = 0x0000_037C;
/// Pitch step field mask in [`NV1BA0_PIO_SET_VOICE_TAR_PITCH`].
pub const NV1BA0_PIO_SET_VOICE_TAR_PITCH_STEP: u32 = 0xFFFF_0000;
/// PIO method: set voice buffer base offset (`BA`).
pub const NV1BA0_PIO_SET_VOICE_CFG_BUF_BASE: u32 = 0x0000_03A0;
/// Buffer base offset mask in [`NV1BA0_PIO_SET_VOICE_CFG_BUF_BASE`].
pub const NV1BA0_PIO_SET_VOICE_CFG_BUF_BASE_OFFSET: u32 = 0x00FF_FFFF;
/// PIO method: set voice loop begin offset (`LBO`).
pub const NV1BA0_PIO_SET_VOICE_CFG_BUF_LBO: u32 = 0x0000_03A4;
/// Loop begin offset mask in [`NV1BA0_PIO_SET_VOICE_CFG_BUF_LBO`].
pub const NV1BA0_PIO_SET_VOICE_CFG_BUF_LBO_OFFSET: u32 = 0x00FF_FFFF;
/// PIO method: set voice current buffer offset (`CBO`).
pub const NV1BA0_PIO_SET_VOICE_BUF_CBO: u32 = 0x0000_03D8;
/// Current buffer offset mask in [`NV1BA0_PIO_SET_VOICE_BUF_CBO`].
pub const NV1BA0_PIO_SET_VOICE_BUF_CBO_OFFSET: u32 = 0x00FF_FFFF;
/// PIO method: set voice end buffer offset (`EBO`).
pub const NV1BA0_PIO_SET_VOICE_CFG_BUF_EBO: u32 = 0x0000_03DC;
/// End buffer offset mask in [`NV1BA0_PIO_SET_VOICE_CFG_BUF_EBO`].
pub const NV1BA0_PIO_SET_VOICE_CFG_BUF_EBO_OFFSET: u32 = 0x00FF_FFFF;

/// PIO method: write packed HRIR taps 0..29 (15 32-bit words, 2 stereo tap pairs each).
pub const NV1BA0_PIO_SET_HRIR: u32 = 0x0000_0400;
/// First left-ear tap byte mask in [`NV1BA0_PIO_SET_HRIR`].
pub const NV1BA0_PIO_SET_HRIR_LEFT0: u32 = 0x0000_00FF;
/// First right-ear tap byte mask in [`NV1BA0_PIO_SET_HRIR`].
pub const NV1BA0_PIO_SET_HRIR_RIGHT0: u32 = 0x0000_FF00;
/// Second left-ear tap byte mask in [`NV1BA0_PIO_SET_HRIR`].
pub const NV1BA0_PIO_SET_HRIR_LEFT1: u32 = 0x00FF_0000;
/// Second right-ear tap byte mask in [`NV1BA0_PIO_SET_HRIR`].
pub const NV1BA0_PIO_SET_HRIR_RIGHT1: u32 = 0xFF00_0000;

/// PIO method: write final HRIR tap pair (tap 30) and ITD value.
pub const NV1BA0_PIO_SET_HRIR_X: u32 = 0x0000_043C;
/// Tap 30 left-ear byte mask in [`NV1BA0_PIO_SET_HRIR_X`].
pub const NV1BA0_PIO_SET_HRIR_X_LEFT30: u32 = 0x0000_00FF;
/// Tap 30 right-ear byte mask in [`NV1BA0_PIO_SET_HRIR_X`].
pub const NV1BA0_PIO_SET_HRIR_X_RIGHT30: u32 = 0x0000_FF00;
/// Signed 6.9 fixed-point ITD mask in [`NV1BA0_PIO_SET_HRIR_X`].
pub const NV1BA0_PIO_SET_HRIR_X_ITD: u32 = 0xFFFF_0000;

/// PIO method: set SSL segment base offset (array, 8-byte stride).
pub const NV1BA0_PIO_SET_SSL_SEGMENT_OFFSET: u32 = 0x0000_0600;
/// PIO method: set SSL segment length (array, 8-byte stride).
pub const NV1BA0_PIO_SET_SSL_SEGMENT_LENGTH: u32 = 0x0000_0604;

/// PIO method: select current input buffer SGE index.
pub const NV1BA0_PIO_SET_CURRENT_INBUF_SGE: u32 = 0x0000_0804;
/// Input buffer SGE index mask in [`NV1BA0_PIO_SET_CURRENT_INBUF_SGE`].
pub const NV1BA0_PIO_SET_CURRENT_INBUF_SGE_HANDLE: u32 = 0xFFFF_FFFF;
/// PIO method: set current input buffer SGE physical page offset.
pub const NV1BA0_PIO_SET_CURRENT_INBUF_SGE_OFFSET: u32 = 0x0000_0808;
/// Page-aligned physical address mask in [`NV1BA0_PIO_SET_CURRENT_INBUF_SGE_OFFSET`].
pub const NV1BA0_PIO_SET_CURRENT_INBUF_SGE_OFFSET_PARAMETER: u32 = 0xFFFF_F000;

/// PIO method: set output buffer base address (8-byte pitch, 4 entries).
pub const NV1BA0_PIO_SET_OUTBUF_BA: u32 = 0x0000_1000;
/// Output buffer base address mask in [`NV1BA0_PIO_SET_OUTBUF_BA`].
pub const NV1BA0_PIO_SET_OUTBUF_BA_ADDRESS: u32 = 0x007F_FF00;
/// PIO method: set output buffer length (8-byte pitch, 4 entries).
pub const NV1BA0_PIO_SET_OUTBUF_LEN: u32 = 0x0000_1004;
/// Output buffer length mask in [`NV1BA0_PIO_SET_OUTBUF_LEN`].
pub const NV1BA0_PIO_SET_OUTBUF_LEN_VALUE: u32 = 0x007F_FF00;

/// PIO method: select current output buffer SGE index.
pub const NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE: u32 = 0x0000_1800;
/// Output buffer SGE index mask in [`NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE`].
pub const NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE_HANDLE: u32 = 0xFFFF_FFFF;
/// PIO method: set current output buffer SGE physical page offset.
pub const NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE_OFFSET: u32 = 0x0000_1808;
/// Page-aligned physical address mask in [`NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE_OFFSET`].
pub const NV1BA0_PIO_SET_CURRENT_OUTBUF_SGE_OFFSET_PARAMETER: u32 = 0xFFFF_F000;

/// Setup engine to front-end idle-voice method code.
pub const SE2FE_IDLE_VOICE: u32 = 0x0000_8000;

// Voice descriptor structure (`NV_PAVS_*`), 128 bytes per voice in guest RAM.

/// Size in bytes of a single voice descriptor in the voice table.
pub const NV_PAVS_SIZE: u32 = 0x0000_0080;

/// Voice descriptor offset: mixbin assignments for sends 0..5.
pub const NV_PAVS_VOICE_CFG_VBIN: u32 = 0x0000_0000;
/// Mixbin 0 index mask in [`NV_PAVS_VOICE_CFG_VBIN`].
pub const NV_PAVS_VOICE_CFG_VBIN_V0BIN: u32 = 0x1F;
/// Mixbin 1 index mask in [`NV_PAVS_VOICE_CFG_VBIN`].
pub const NV_PAVS_VOICE_CFG_VBIN_V1BIN: u32 = 0x1F << 5;
/// Mixbin 2 index mask in [`NV_PAVS_VOICE_CFG_VBIN`].
pub const NV_PAVS_VOICE_CFG_VBIN_V2BIN: u32 = 0x1F << 10;
/// Mixbin 3 index mask in [`NV_PAVS_VOICE_CFG_VBIN`].
pub const NV_PAVS_VOICE_CFG_VBIN_V3BIN: u32 = 0x1F << 16;
/// Mixbin 4 index mask in [`NV_PAVS_VOICE_CFG_VBIN`].
pub const NV_PAVS_VOICE_CFG_VBIN_V4BIN: u32 = 0x1F << 21;
/// Mixbin 5 index mask in [`NV_PAVS_VOICE_CFG_VBIN`].
pub const NV_PAVS_VOICE_CFG_VBIN_V5BIN: u32 = 0x1F << 26;

/// Voice descriptor offset: sample format, flags, and sends 6..7.
pub const NV_PAVS_VOICE_CFG_FMT: u32 = 0x0000_0004;
/// Mixbin 6 index mask in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_V6BIN: u32 = 0x1F;
/// Mixbin 7 index mask in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_V7BIN: u32 = 0x1F << 5;
/// Headroom shift mask in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_HEADROOM: u32 = 0x7 << 13;
/// Samples-per-block field mask in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_SAMPLES_PER_BLOCK: u32 = 0x1F << 16;
/// Source mixbin index mask for multipass voices in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_MULTIPASS_BIN: u32 = 0x1F << 16;
/// Multipass voice flag in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_MULTIPASS: u32 = 1 << 21;
/// Linked voice flag in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_LINKED: u32 = 1 << 22;
/// Persistent voice flag in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_PERSIST: u32 = 1 << 23;
/// Data type flag (0 = buffer, 1 = stream) in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_DATA_TYPE: u32 = 1 << 24;
/// Loop enable flag in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_LOOP: u32 = 1 << 25;
/// Clear mixbin flag in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_CLEAR_MIX: u32 = 1 << 26;
/// Stereo sample flag in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_STEREO: u32 = 1 << 27;
/// Sample width field mask in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE: u32 = 0x3 << 28;
/// Sample width value: unsigned 8-bit PCM.
pub const NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_U8: u32 = 0;
/// Sample width value: signed 16-bit PCM.
pub const NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S16: u32 = 1;
/// Sample width value: signed 24-bit PCM.
pub const NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S24: u32 = 2;
/// Sample width value: signed 32-bit PCM.
pub const NV_PAVS_VOICE_CFG_FMT_SAMPLE_SIZE_S32: u32 = 3;
/// Container format field mask in [`NV_PAVS_VOICE_CFG_FMT`].
pub const NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE: u32 = 0x3 << 30;
/// Container format value: 8-bit.
pub const NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_B8: u32 = 0;
/// Container format value: 16-bit.
pub const NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_B16: u32 = 1;
/// Container format value: Xbox IMA ADPCM.
pub const NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_ADPCM: u32 = 2;
/// Container format value: 32-bit.
pub const NV_PAVS_VOICE_CFG_FMT_CONTAINER_SIZE_B32: u32 = 3;

/// Voice descriptor offset: envelope 0 configuration.
pub const NV_PAVS_VOICE_CFG_ENV0: u32 = 0x0000_0008;
/// Amplitude envelope attack rate mask in [`NV_PAVS_VOICE_CFG_ENV0`].
pub const NV_PAVS_VOICE_CFG_ENV0_EA_ATTACKRATE: u32 = 0xFFF;
/// Amplitude envelope delay time mask in [`NV_PAVS_VOICE_CFG_ENV0`].
pub const NV_PAVS_VOICE_CFG_ENV0_EA_DELAYTIME: u32 = 0xFFF << 12;
/// Filter/pitch envelope pitch scale mask in [`NV_PAVS_VOICE_CFG_ENV0`].
pub const NV_PAVS_VOICE_CFG_ENV0_EF_PITCHSCALE: u32 = 0xFF << 24;

/// Voice descriptor offset: amplitude envelope configuration.
pub const NV_PAVS_VOICE_CFG_ENVA: u32 = 0x0000_000C;
/// Amplitude envelope decay rate mask in [`NV_PAVS_VOICE_CFG_ENVA`].
pub const NV_PAVS_VOICE_CFG_ENVA_EA_DECAYRATE: u32 = 0xFFF;
/// Amplitude envelope hold time mask in [`NV_PAVS_VOICE_CFG_ENVA`].
pub const NV_PAVS_VOICE_CFG_ENVA_EA_HOLDTIME: u32 = 0xFFF << 12;
/// Amplitude envelope sustain level mask in [`NV_PAVS_VOICE_CFG_ENVA`].
pub const NV_PAVS_VOICE_CFG_ENVA_EA_SUSTAINLEVEL: u32 = 0xFF << 24;

/// Voice descriptor offset: envelope 1 configuration.
pub const NV_PAVS_VOICE_CFG_ENV1: u32 = 0x0000_0010;
/// Filter/pitch envelope cutoff scale mask in [`NV_PAVS_VOICE_CFG_ENV1`].
pub const NV_PAVS_VOICE_CFG_ENV1_EF_FCSCALE: u32 = 0xFF << 24;

/// Voice descriptor offset: filter envelope configuration.
pub const NV_PAVS_VOICE_CFG_ENVF: u32 = 0x0000_0014;

/// Voice descriptor offset: miscellaneous filter and LFO configuration.
pub const NV_PAVS_VOICE_CFG_MISC: u32 = 0x0000_0018;
/// Filter envelope release rate mask in [`NV_PAVS_VOICE_CFG_MISC`].
pub const NV_PAVS_VOICE_CFG_MISC_EF_RELEASERATE: u32 = 0xFFF;
/// Amplitude LFO delay enable bit in [`NV_PAVS_VOICE_CFG_MISC`].
pub const NV_PAVS_VOICE_CFG_MISC_LFOA_DELAY_ENABLE: u32 = 1 << 14;
/// Filter/pitch LFO delay enable bit in [`NV_PAVS_VOICE_CFG_MISC`].
pub const NV_PAVS_VOICE_CFG_MISC_LFOF_DELAY_ENABLE: u32 = 1 << 15;
/// Filter mode field mask in [`NV_PAVS_VOICE_CFG_MISC`].
pub const NV_PAVS_VOICE_CFG_MISC_FMODE: u32 = 3 << 16;
/// Parametric EQ Q-factor field mask in [`NV_PAVS_VOICE_CFG_MISC`].
pub const NV_PAVS_VOICE_CFG_MISC_PARAEQ_Q: u32 = 7 << 18;

/// Voice descriptor offset: target HRTF table entry handle.
pub const NV_PAVS_VOICE_CFG_HRTF_TARGET: u32 = 0x0000_001C;
/// HRTF entry handle mask in [`NV_PAVS_VOICE_CFG_HRTF_TARGET`].
pub const NV_PAVS_VOICE_CFG_HRTF_TARGET_HANDLE: u32 = 0x0000_FFFF;

/// Voice descriptor offset: buffer base offset (`BA`).
pub const NV_PAVS_VOICE_CUR_PSL_START: u32 = 0x0000_0020;
/// Buffer base offset mask in [`NV_PAVS_VOICE_CUR_PSL_START`].
pub const NV_PAVS_VOICE_CUR_PSL_START_BA: u32 = 0x00FF_FFFF;

/// Voice descriptor offset: loop begin offset (`LBO`).
pub const NV_PAVS_VOICE_CUR_PSH_SAMPLE: u32 = 0x0000_0024;
/// Loop begin offset mask in [`NV_PAVS_VOICE_CUR_PSH_SAMPLE`].
pub const NV_PAVS_VOICE_CUR_PSH_SAMPLE_LBO: u32 = 0x00FF_FFFF;

/// Voice descriptor offset: current envelope counters (`ECNT`).
pub const NV_PAVS_VOICE_CUR_ECNT: u32 = 0x0000_0034;
/// Amplitude envelope counter mask in [`NV_PAVS_VOICE_CUR_ECNT`].
pub const NV_PAVS_VOICE_CUR_ECNT_EACOUNT: u32 = 0x0000_FFFF;
/// Filter envelope counter mask in [`NV_PAVS_VOICE_CUR_ECNT`].
pub const NV_PAVS_VOICE_CUR_ECNT_EFCOUNT: u32 = 0xFFFF_0000;

/// Voice descriptor offset: LFO delay counters.
pub const NV_PAVS_VOICE_PAR_LFO_DELAY: u32 = 0x0000_0050;
/// Amplitude LFO delay counter mask in [`NV_PAVS_VOICE_PAR_LFO_DELAY`].
pub const NV_PAVS_VOICE_PAR_LFO_DELAY_LFOA: u32 = 0x0000_7FFF;
/// Filter LFO delay counter mask in [`NV_PAVS_VOICE_PAR_LFO_DELAY`].
pub const NV_PAVS_VOICE_PAR_LFO_DELAY_LFOF: u32 = 0x7FFF_0000;

/// Voice descriptor offset: active, paused, and envelope segment state.
pub const NV_PAVS_VOICE_PAR_STATE: u32 = 0x0000_0054;
/// Voice paused bit in [`NV_PAVS_VOICE_PAR_STATE`].
pub const NV_PAVS_VOICE_PAR_STATE_PAUSED: u32 = 1 << 18;
/// Newly started voice bit in [`NV_PAVS_VOICE_PAR_STATE`].
pub const NV_PAVS_VOICE_PAR_STATE_NEW_VOICE: u32 = 1 << 20;
/// Active voice bit in [`NV_PAVS_VOICE_PAR_STATE`].
pub const NV_PAVS_VOICE_PAR_STATE_ACTIVE_VOICE: u32 = 1 << 21;
/// Filter envelope segment mask in [`NV_PAVS_VOICE_PAR_STATE`].
pub const NV_PAVS_VOICE_PAR_STATE_EFCUR: u32 = 0xF << 24;
/// Envelope segment value: off.
pub const NV_PAVS_VOICE_PAR_STATE_EFCUR_OFF: u32 = 0;
/// Envelope segment value: delay.
pub const NV_PAVS_VOICE_PAR_STATE_EFCUR_DELAY: u32 = 1;
/// Envelope segment value: attack.
pub const NV_PAVS_VOICE_PAR_STATE_EFCUR_ATTACK: u32 = 2;
/// Envelope segment value: hold.
pub const NV_PAVS_VOICE_PAR_STATE_EFCUR_HOLD: u32 = 3;
/// Envelope segment value: decay.
pub const NV_PAVS_VOICE_PAR_STATE_EFCUR_DECAY: u32 = 4;
/// Envelope segment value: sustain.
pub const NV_PAVS_VOICE_PAR_STATE_EFCUR_SUSTAIN: u32 = 5;
/// Envelope segment value: release.
pub const NV_PAVS_VOICE_PAR_STATE_EFCUR_RELEASE: u32 = 6;
/// Envelope segment value: forced fast release.
pub const NV_PAVS_VOICE_PAR_STATE_EFCUR_FORCE_RELEASE: u32 = 7;
/// Amplitude envelope segment mask in [`NV_PAVS_VOICE_PAR_STATE`].
pub const NV_PAVS_VOICE_PAR_STATE_EACUR: u32 = 0xF << 28;

/// Voice descriptor offset: current buffer offset (`CBO`) and amplitude envelope level.
pub const NV_PAVS_VOICE_PAR_OFFSET: u32 = 0x0000_0058;
/// Current buffer offset mask in [`NV_PAVS_VOICE_PAR_OFFSET`].
pub const NV_PAVS_VOICE_PAR_OFFSET_CBO: u32 = 0x00FF_FFFF;
/// Current amplitude envelope level mask in [`NV_PAVS_VOICE_PAR_OFFSET`].
pub const NV_PAVS_VOICE_PAR_OFFSET_EALVL: u32 = 0xFF00_0000;

/// Voice descriptor offset: end buffer offset (`EBO`) and filter envelope level.
pub const NV_PAVS_VOICE_PAR_NEXT: u32 = 0x0000_005C;
/// End buffer offset mask in [`NV_PAVS_VOICE_PAR_NEXT`].
pub const NV_PAVS_VOICE_PAR_NEXT_EBO: u32 = 0x00FF_FFFF;
/// Current filter envelope level mask in [`NV_PAVS_VOICE_PAR_NEXT`].
pub const NV_PAVS_VOICE_PAR_NEXT_EFLVL: u32 = 0xFF00_0000;

/// Voice descriptor offset: target volume register A (volumes 0, 1, and low nibbles of 6, 7).
pub const NV_PAVS_VOICE_TAR_VOLA: u32 = 0x0000_0060;
/// Bits 3..0 of volume 6 in [`NV_PAVS_VOICE_TAR_VOLA`].
pub const NV_PAVS_VOICE_TAR_VOLA_VOLUME6_B3_0: u32 = 0x0000_000F;
/// Volume 0 mask in [`NV_PAVS_VOICE_TAR_VOLA`].
pub const NV_PAVS_VOICE_TAR_VOLA_VOLUME0: u32 = 0x0000_FFF0;
/// Bits 3..0 of volume 7 in [`NV_PAVS_VOICE_TAR_VOLA`].
pub const NV_PAVS_VOICE_TAR_VOLA_VOLUME7_B3_0: u32 = 0x000F_0000;
/// Volume 1 mask in [`NV_PAVS_VOICE_TAR_VOLA`].
pub const NV_PAVS_VOICE_TAR_VOLA_VOLUME1: u32 = 0xFFF0_0000;

/// Voice descriptor offset: target volume register B (volumes 2, 3, and middle nibbles of 6, 7).
pub const NV_PAVS_VOICE_TAR_VOLB: u32 = 0x0000_0064;
/// Bits 7..4 of volume 6 in [`NV_PAVS_VOICE_TAR_VOLB`].
pub const NV_PAVS_VOICE_TAR_VOLB_VOLUME6_B7_4: u32 = 0x0000_000F;
/// Volume 2 mask in [`NV_PAVS_VOICE_TAR_VOLB`].
pub const NV_PAVS_VOICE_TAR_VOLB_VOLUME2: u32 = 0x0000_FFF0;
/// Bits 7..4 of volume 7 in [`NV_PAVS_VOICE_TAR_VOLB`].
pub const NV_PAVS_VOICE_TAR_VOLB_VOLUME7_B7_4: u32 = 0x000F_0000;
/// Volume 3 mask in [`NV_PAVS_VOICE_TAR_VOLB`].
pub const NV_PAVS_VOICE_TAR_VOLB_VOLUME3: u32 = 0xFFF0_0000;

/// Voice descriptor offset: target volume register C (volumes 4, 5, and high nibbles of 6, 7).
pub const NV_PAVS_VOICE_TAR_VOLC: u32 = 0x0000_0068;
/// Bits 11..8 of volume 6 in [`NV_PAVS_VOICE_TAR_VOLC`].
pub const NV_PAVS_VOICE_TAR_VOLC_VOLUME6_B11_8: u32 = 0x0000_000F;
/// Volume 4 mask in [`NV_PAVS_VOICE_TAR_VOLC`].
pub const NV_PAVS_VOICE_TAR_VOLC_VOLUME4: u32 = 0x0000_FFF0;
/// Bits 11..8 of volume 7 in [`NV_PAVS_VOICE_TAR_VOLC`].
pub const NV_PAVS_VOICE_TAR_VOLC_VOLUME7_B11_8: u32 = 0x000F_0000;
/// Volume 5 mask in [`NV_PAVS_VOICE_TAR_VOLC`].
pub const NV_PAVS_VOICE_TAR_VOLC_VOLUME5: u32 = 0xFFF0_0000;

/// Voice descriptor offset: amplitude release rate and LFO frequency deltas.
pub const NV_PAVS_VOICE_TAR_LFO_ENV: u32 = 0x0000_006C;
/// Amplitude envelope release rate mask in [`NV_PAVS_VOICE_TAR_LFO_ENV`].
pub const NV_PAVS_VOICE_TAR_LFO_ENV_EA_RELEASERATE: u32 = 0xFFF;
/// Amplitude LFO phase increment mask in [`NV_PAVS_VOICE_TAR_LFO_ENV`].
pub const NV_PAVS_VOICE_TAR_LFO_ENV_LFOA_DELTA: u32 = 0x3FF << 12;
/// Filter/pitch LFO phase increment mask in [`NV_PAVS_VOICE_TAR_LFO_ENV`].
pub const NV_PAVS_VOICE_TAR_LFO_ENV_LFOF_DELTA: u32 = 0x3FF << 22;

/// Voice descriptor offset: LFO modulation depths.
pub const NV_PAVS_VOICE_TAR_LFO_MOD: u32 = 0x0000_0070;
/// Amplitude LFO to amplitude depth mask in [`NV_PAVS_VOICE_TAR_LFO_MOD`].
pub const NV_PAVS_VOICE_TAR_LFO_MOD_LFOA_AMPLITUDE: u32 = 0xFF;
/// Amplitude LFO to pitch depth mask in [`NV_PAVS_VOICE_TAR_LFO_MOD`].
pub const NV_PAVS_VOICE_TAR_LFO_MOD_LFOA_PITCH: u32 = 0xFF << 8;
/// Amplitude LFO to filter cutoff depth mask in [`NV_PAVS_VOICE_TAR_LFO_MOD`].
pub const NV_PAVS_VOICE_TAR_LFO_MOD_LFOA_CUTOFF: u32 = 0xFF << 16;
/// Filter LFO to pitch depth mask in [`NV_PAVS_VOICE_TAR_LFO_MOD`].
pub const NV_PAVS_VOICE_TAR_LFO_MOD_LFOF_PITCH: u32 = 0xFF << 24;

/// Voice descriptor offset: target filter coefficients FC0 and FC1.
pub const NV_PAVS_VOICE_TAR_FCA: u32 = 0x0000_0074;
/// Filter coefficient 0 mask in [`NV_PAVS_VOICE_TAR_FCA`].
pub const NV_PAVS_VOICE_TAR_FCA_FC0: u32 = 0x0000_FFFF;
/// Filter coefficient 1 mask in [`NV_PAVS_VOICE_TAR_FCA`].
pub const NV_PAVS_VOICE_TAR_FCA_FC1: u32 = 0xFFFF_0000;

/// Voice descriptor offset: target filter coefficients FC2 and FC3.
pub const NV_PAVS_VOICE_TAR_FCB: u32 = 0x0000_0078;

/// Voice descriptor offset: next voice link and target pitch.
pub const NV_PAVS_VOICE_TAR_PITCH_LINK: u32 = 0x0000_007C;
/// Next voice handle in the linked list in [`NV_PAVS_VOICE_TAR_PITCH_LINK`].
pub const NV_PAVS_VOICE_TAR_PITCH_LINK_NEXT_VOICE_HANDLE: u32 = 0x0000_FFFF;
/// Target pitch field (signed 4.12 octaves) in [`NV_PAVS_VOICE_TAR_PITCH_LINK`].
pub const NV_PAVS_VOICE_TAR_PITCH_LINK_PITCH: u32 = 0xFFFF_0000;

// Hardware limits and geometry constants.

/// GP DSP word address of the mix buffer in X-memory.
pub const GP_DSP_MIXBUF_BASE: u32 = 0x0000_1400;

/// Number of GP output DMA FIFOs.
pub const GP_OUTPUT_FIFO_COUNT: usize = 4;
/// Number of GP input DMA FIFOs.
pub const GP_INPUT_FIFO_COUNT: usize = 2;
/// Number of EP output DMA FIFOs.
pub const EP_OUTPUT_FIFO_COUNT: usize = 4;
/// Number of EP input DMA FIFOs.
pub const EP_INPUT_FIFO_COUNT: usize = 2;

/// Maximum number of hardware voices.
pub const MCPX_HW_MAX_VOICES: usize = 256;
/// Maximum number of hardware 3D voices.
pub const MCPX_HW_MAX_3D_VOICES: usize = 64;
/// Maximum number of FX/mixbin sends per voice.
pub const MCPX_HW_MAX_FX_SEND: usize = 8;

/// Number of audio samples produced per voice processor / GP frame (32 samples at 48 kHz).
pub const NUM_SAMPLES_PER_FRAME: usize = 32;
/// Number of mixbins shared between the voice processor and global processor.
pub const NUM_MIXBINS: usize = 32;

/// Nominal PCM samples per Xbox IMA ADPCM block used for buffer offset accounting.
pub const ADPCM_SAMPLES_PER_BLOCK: usize = 64;

/// Maximum PRD entries per SSL list.
pub const MCPX_HW_MAX_PRD_ENTRIES_PER_SSL: usize = 16;
/// Number of SSL lists per voice (SSL A and SSL B).
pub const MCPX_HW_SSLS_PER_VOICE: usize = 2;
/// Maximum total PRD entries per voice across both SSL lists.
pub const MCPX_HW_MAX_PRD_ENTRIES_PER_VOICE: usize =
    MCPX_HW_MAX_PRD_ENTRIES_PER_SSL * MCPX_HW_SSLS_PER_VOICE;
/// Maximum total SSL PRD entries across all hardware voices.
pub const MCPX_HW_MAX_SSL_PRDS: usize = MCPX_HW_MAX_VOICES * MCPX_HW_MAX_PRD_ENTRIES_PER_VOICE;

/// Size in bytes of a scatter-gather entry (`NV_PSGE`).
pub const NV_PSGE_SIZE: u32 = 0x0000_0008;

// Notifier layout and status values.

/// Base slot offset before per-voice notifiers in the notifier table.
pub const MCPX_HW_NOTIFIER_BASE_OFFSET: u32 = 2;
/// Notifier index for SSL A completion.
pub const MCPX_HW_NOTIFIER_SSLA_DONE: u32 = 0;
/// Notifier index for SSL B completion.
pub const MCPX_HW_NOTIFIER_SSLB_DONE: u32 = 1;
/// Number of notifier slots allocated per voice.
pub const MCPX_HW_NOTIFIER_COUNT: u32 = 4;

/// Notifier status byte: operation completed successfully.
pub const NV1BA0_NOTIFICATION_STATUS_DONE_SUCCESS: u8 = 0x01;
/// Notifier status byte: operation in progress.
pub const NV1BA0_NOTIFICATION_STATUS_IN_PROGRESS: u8 = 0x80;

/// Sentinel handle indicating no HRTF entry is bound to a voice.
pub const HRTF_NULL_HANDLE: u16 = 0xFFFF;
/// Number of entries in the voice processor's HRTF table.
pub const HRTF_ENTRY_COUNT: usize = 128;

/// Default mixbin index used for multipass submix input.
pub const MULTIPASS_BIN: usize = 31;
/// Bitmask for [`MULTIPASS_BIN`].
pub const MULTIPASS_BIN_MASK: u32 = 1 << MULTIPASS_BIN;

/// Duration of one encode-processor frame (256 samples at 48 kHz) in microseconds.
pub const EP_FRAME_US: u64 = 5333;

/// Maximum number of voice processor worker threads.
pub const MAX_VOICE_WORKERS: usize = 16;

/// Audio tap point selected for host output monitoring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum MonitorPoint {
    /// Tap after the AC97 codec output.
    Ac97 = 0,
    /// Tap directly from the voice processor's stereo mix.
    Vp = 1,
    /// Tap from the global processor's speaker outputs.
    Gp = 2,
    /// Tap from the encode processor's output.
    Ep = 3,
    /// Tap from the global processor when active, or the encode processor otherwise.
    #[default]
    GpOrEp = 4,
}

/// Extracts the bitfield selected by `mask` from `v`, shifted down to bit 0.
#[inline]
#[must_use]
pub const fn get_mask(v: u32, mask: u32) -> u32 {
    if mask == 0 {
        return 0;
    }
    (v & mask) >> mask.trailing_zeros()
}

/// Inserts `val` into the bitfield selected by `mask` inside `v`.
#[inline]
pub const fn set_mask(v: &mut u32, mask: u32, val: u32) {
    if mask == 0 {
        return;
    }
    *v &= !mask;
    *v |= val.wrapping_shl(mask.trailing_zeros()) & mask;
}

// Fixed-point / float / 24-bit DSP sample conversions, matching the reference bit-for-bit.

/// Converts a signed 8-bit sample to normalized float (`x / 128.0`).
#[inline]
#[must_use]
pub const fn int8_to_float(x: i8) -> f32 {
    (x as f32) / 128.0
}

/// Alias for [`int8_to_float`].
#[inline]
#[must_use]
pub const fn i8_to_float(x: i8) -> f32 {
    int8_to_float(x)
}

/// Converts an unsigned 8-bit PCM sample (centered at `0x80`) to normalized float.
#[inline]
#[must_use]
pub const fn uint8_to_float(value: u8) -> f32 {
    ((value as i32) - 0x80) as f32 * (1.0 / 128.0)
}

/// Alias for [`uint8_to_float`].
#[inline]
#[must_use]
pub const fn u8_to_float(value: u8) -> f32 {
    uint8_to_float(value)
}

/// Converts a signed 16-bit PCM sample to normalized float (`value / 32768.0`).
#[inline]
#[must_use]
pub const fn int16_to_float(value: i16) -> f32 {
    (value as f32) * (1.0 / 32_768.0)
}

/// Alias for [`int16_to_float`].
#[inline]
#[must_use]
pub const fn i16_to_float(value: i16) -> f32 {
    int16_to_float(value)
}

/// Converts a signed 6.9 fixed-point value (used for HRTF ITD) to float (`value / 512.0`).
#[inline]
#[must_use]
pub const fn s6p9_to_float(value: i16) -> f32 {
    (value as f32) / 512.0
}

/// Converts a signed 32-bit PCM sample to normalized float (`value / 2^31`).
#[inline]
#[must_use]
pub const fn int32_to_float(value: i32) -> f32 {
    (value as f32) * (1.0 / 2_147_483_648.0)
}

/// Alias for [`int32_to_float`].
#[inline]
#[must_use]
pub const fn i32_to_float(value: i32) -> f32 {
    int32_to_float(value)
}

/// Converts a signed 24-bit DSP sample (in the low 24 bits of `value`) to normalized float.
#[inline]
#[must_use]
pub const fn int24_to_float(value: i32) -> f32 {
    int32_to_float(((value as u32) << 8) as i32)
}

/// Converts a 24-bit DSP word (stored in the low 24 bits of `value`) to normalized float.
#[inline]
#[must_use]
pub const fn dsp_to_float(value: u32) -> f32 {
    int24_to_float(value as i32)
}

/// Converts a normalized float sample to a 24-bit two's-complement DSP word (`0..=0xFF_FFFF`).
///
/// Uses round-half-up (`floor(scaled + 0.5)`) in double precision and saturates to
/// `[-0x80_0000, 0x7F_FFFF]`, matching Xbox VP mix-to-24-bit hardware rounding as the reference does.
#[inline]
#[must_use]
pub fn float_to_24b(value: f32) -> u32 {
    let scaled_value = f64::from(value) * 8_388_608.0;
    let int24 = if scaled_value >= 8_388_607.0 {
        0x007F_FFFF_i32
    } else if scaled_value <= -8_388_608.0 {
        -0x0080_0000_i32
    } else {
        (scaled_value + 0.5).floor() as i32
    };
    (int24 as u32) & 0x00FF_FFFF
}

/// Alias for [`float_to_24b`], converting a float sample to a 24-bit DSP word.
#[inline]
#[must_use]
pub fn float_to_dsp(value: f32) -> u32 {
    float_to_24b(value)
}

/// Converts a normalized float sample to signed 16-bit PCM, clamping to `[-1.0, 1.0]`
/// and scaling by `32767.0` with truncation toward zero, as the reference does.
#[inline]
#[must_use]
pub fn float_to_i16(value: f32) -> i16 {
    let clamped = value.clamp(-1.0, 1.0);
    (clamped * 32_767.0) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_and_set_mask_round_trip_arbitrary_bitfields() {
        let mut word = 0u32;
        set_mask(&mut word, NV_PAVS_VOICE_CFG_VBIN_V2BIN, 0x15);
        set_mask(&mut word, NV_PAVS_VOICE_CFG_VBIN_V5BIN, 0x1F);
        assert_eq!(get_mask(word, NV_PAVS_VOICE_CFG_VBIN_V2BIN), 0x15);
        assert_eq!(get_mask(word, NV_PAVS_VOICE_CFG_VBIN_V5BIN), 0x1F);
        assert_eq!(get_mask(word, NV_PAVS_VOICE_CFG_VBIN_V0BIN), 0);

        // Overwriting a field clears previous bits without disturbing neighbors.
        set_mask(&mut word, NV_PAVS_VOICE_CFG_VBIN_V2BIN, 0x02);
        assert_eq!(get_mask(word, NV_PAVS_VOICE_CFG_VBIN_V2BIN), 0x02);
        assert_eq!(get_mask(word, NV_PAVS_VOICE_CFG_VBIN_V5BIN), 0x1F);

        // Zero mask is a safe no-op.
        assert_eq!(get_mask(word, 0), 0);
        let before = word;
        set_mask(&mut word, 0, 0xFFFF);
        assert_eq!(word, before);
    }

    #[test]
    fn float_to_24b_rounds_halves_up_and_clamps() {
        assert_eq!(float_to_24b(0.0), 0);
        assert_eq!(float_to_24b(1.0), 0x7F_FFFF);
        assert_eq!(float_to_24b(2.0), 0x7F_FFFF);
        assert_eq!(float_to_24b(-1.0), 0x80_0000);
        assert_eq!(float_to_24b(-2.0), 0x80_0000);

        // Halfway negative value: -3297702.5 rounds up (toward +inf) to -3297702.
        let half_neg = (-3_297_702.5_f64 / 8_388_608.0_f64) as f32;
        let expected = (-3_297_702_i32 as u32) & 0x00FF_FFFF;
        assert_eq!(float_to_24b(half_neg), expected);

        // Round-trip via dsp_to_float.
        let sample = 0.25_f32;
        assert_eq!(dsp_to_float(float_to_dsp(sample)), sample);
        assert_eq!(dsp_to_float(0x80_0000), -1.0);
    }

    #[test]
    fn pcm_float_conversions_preserve_scale() {
        assert_eq!(int8_to_float(-128), -1.0);
        assert_eq!(int8_to_float(64), 0.5);
        assert_eq!(uint8_to_float(0x80), 0.0);
        assert_eq!(uint8_to_float(0x00), -1.0);
        assert_eq!(int16_to_float(-32_768), -1.0);
        assert_eq!(int16_to_float(16_384), 0.5);
        assert_eq!(s6p9_to_float(512), 1.0);
        assert_eq!(s6p9_to_float(-256), -0.5);
        assert_eq!(int32_to_float(i32::MIN), -1.0);
        assert_eq!(float_to_i16(1.5), 32_767);
        assert_eq!(float_to_i16(-1.5), -32_767);
    }
}
