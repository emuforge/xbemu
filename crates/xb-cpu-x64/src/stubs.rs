//! The fixed pieces of host code around translations: the way in, the way
//! out, and the dispatcher.
//!
//! There is one exit path and it always saves the whole state (FXSAVE
//! included), because every exit returns to `X64Cpu::run` rather than
//! calling the host from inside the stub; the translated code runs on its
//! own stack; and the dispatcher's table has two entries per slot.
//!
//! Register use in translated code:
//!
//! | Host | Holds |
//! |---|---|
//! | `RAX RCX RDX RBX RBP RSI RDI` | the guest's registers of the same name |
//! | `R12` | guest `ESP` |
//! | `R15` | the frame |
//! | `R14` | guest FS base |
//! | `R8` | host address of guest address 0 (also `GS`'s base) |
//! | `R9 R10 R11 R13` | scratch (`R13D`: the guest `eip` given to the dispatcher) |
//! | `RSP` | the shadow stack of return predictions |
//! | flags | the guest's arithmetic flags and DF |

use iced_x86::BlockEncoderOptions;
use iced_x86::code_asm::*;

use crate::frame::{Frame, reason};

/// Bits of the dispatcher's table index (taken from the low bits of `eip`).
pub(crate) const L1_BITS: u32 = 16;
/// Bytes per table slot: two `(u32 -eip, u32 pad, u64 code)` entries.
pub(crate) const L1_SLOT: usize = 32;

/// Addresses of the stubs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stubs {
    /// `extern "sysv64" fn(frame: *mut Frame)`: runs translated code from
    /// `frame.next_code` until it leaves.
    pub(crate) enter: u64,
    /// Common way out; `frame.reason` and `frame.eip` are already set.
    pub(crate) exit: u64,
    /// Where the fault handler sends a faulting thread.
    pub(crate) fault: u64,
    /// Finds the translation of the guest address in `R13D`.
    pub(crate) dispatch: u64,
    /// Leaves with [`reason::LOOKUP`] for the address in `R13D`; also what
    /// empty table entries point at.
    pub(crate) lookup: u64,
    /// Where a return lands when it pops the bottom of the shadow stack.
    pub(crate) ret_reset: u64,
    /// Pops a matched shadow return entry (`ret 8`) when re-entering after a
    /// kernel call that returned directly to the guest call's next address.
    pub(crate) ret8: u64,
    /// Inline helper called by translated `RDTSC`: reads `bus.tsc()` without
    /// leaving translated code or splitting the basic block.
    pub(crate) rdtsc: u64,
    /// `extern "sysv64" fn(base: u64)`: writes `GS`'s base with `WRGSBASE`
    /// (only assembled and called when `wrgsbase` is true).
    pub(crate) set_gs: u64,
}

/// Offsets in the `FXSAVE` image: MXCSR and `XMM0`.
const FX_MXCSR: i64 = 24;
const FX_XMM: i64 = 160;
/// The guest's vector registers (it has eight).
const XMM: [AsmRegisterXmm; 8] = [xmm0, xmm1, xmm2, xmm3, xmm4, xmm5, xmm6, xmm7];

fn ierr(e: IcedError) -> String {
    format!("assembling the stubs: {e}")
}

/// Assembles the stubs for address `at`. `l1` is the dispatcher's table;
/// `wrgsbase` says whether the enter stub sets `GS`'s base itself.
pub(crate) fn build(at: u64, l1: u64, wrgsbase: bool) -> Result<(Vec<u8>, Stubs), String> {
    let mut a = CodeAssembler::new(64).map_err(ierr)?;
    let guest = [rax, rcx, rdx, rbx, r12, rbp, rsi, rdi];
    let callee = [rbx, rbp, r12, r13, r14, r15];
    let f = |off: i64| r15 + off;

    let mut enter = a.create_label();
    let mut exit = a.create_label();
    let mut fault = a.create_label();
    let mut dispatch = a.create_label();
    let mut lookup = a.create_label();
    let mut ret_reset = a.create_label();
    let mut ret8 = a.create_label();
    let mut rdtsc = a.create_label();
    let mut set_gs = a.create_label();
    let mut hit0 = a.create_label();
    let mut hit1 = a.create_label();
    let mut warm = a.create_label();
    let mut fx_done = a.create_label();
    let mut exit_mx_done = a.create_label();
    let mut rdtsc_slow = a.create_label();
    let mut rdtsc_mx_in = a.create_label();
    let mut rdtsc_mx_out = a.create_label();

    (|| -> Result<(), IcedError> {
        // enter(frame)
        a.set_label(&mut enter)?;
        for r in callee {
            a.push(r)?;
        }
        a.mov(r15, rdi)?;
        a.mov(qword_ptr(f(Frame::HOST_RSP)), rsp)?;
        a.stmxcsr(dword_ptr(f(Frame::HOST_MXCSR)))?;
        a.mov(rsp, qword_ptr(f(Frame::SHADOW_RSP)))?;
        a.mov(r8, qword_ptr(f(Frame::MEM_BASE)))?;
        a.mov(rax, qword_ptr(f(Frame::FX_PTR)))?;
        // The x87 and MMX registers stay the guest's across exits (host code
        // on this thread does not use them); the whole state is loaded only
        // when `run` says the processor's is not this context's.
        a.cmp(dword_ptr(f(Frame::FX_LOAD)), 0)?;
        a.je(warm)?;
        a.fxrstor(ptr(rax))?;
        a.mov(dword_ptr(f(Frame::FX_LOAD)), 0)?;
        a.jmp(fx_done)?;
        a.set_label(&mut warm)?;
        for (i, x) in XMM.into_iter().enumerate() {
            a.movdqa(x, xmmword_ptr(rax + FX_XMM + 16 * i as i64))?;
        }
        a.mov(ecx, dword_ptr(rax + FX_MXCSR))?;
        a.cmp(ecx, dword_ptr(f(Frame::HOST_MXCSR)))?;
        a.je(fx_done)?;
        a.ldmxcsr(dword_ptr(rax + FX_MXCSR))?;
        a.set_label(&mut fx_done)?;
        a.mov(r14, qword_ptr(f(Frame::FS_BASE)))?;
        for (i, r) in guest.into_iter().enumerate() {
            a.mov(r, qword_ptr(f(Frame::GREGS + 8 * i as i64)))?;
        }
        a.push(qword_ptr(f(Frame::EFLAGS)))?;
        a.popfq()?;
        a.jmp(qword_ptr(f(Frame::NEXT_CODE)))?;

        // ret_reset: a return popped the bottom of the shadow stack (it
        // matches only a return to address 0): empty it, dispatch.
        a.set_label(&mut ret_reset)?;
        a.mov(rsp, qword_ptr(f(Frame::SHADOW_TOP)))?;
        a.jmp(dispatch)?;

        // ret8: pop one matched return prediction from the shadow stack and
        // hardware RSB (kernel call returned directly to the guest CALL's
        // next address).
        a.set_label(&mut ret8)?;
        a.ret_1(8i32)?;

        // fault: the handler redirected a faulting instruction here with
        // every register as it was.
        a.set_label(&mut fault)?;
        a.mov(dword_ptr(f(Frame::REASON)), reason::FAULT)?;
        a.jmp(exit)?;

        // dispatch: guest eip in r13d, flags live. Two probes of the table
        // without touching the flags: an entry holds -eip, and
        // lea ecx, [rcx + r13] is zero on a hit (JRCXZ).
        a.set_label(&mut dispatch)?;
        a.movzx(r11d, r13w)?;
        a.mov(r9, l1)?;
        a.lea(r11, ptr(r11 * 8))?;
        a.lea(r11, ptr(r11 * 4))?;
        a.mov(r10, rcx)?;
        a.mov(ecx, dword_ptr(r9 + r11))?;
        a.lea(ecx, ptr(rcx + r13))?;
        a.jrcxz(hit0)?;
        a.mov(ecx, dword_ptr(r9 + r11 + 16))?;
        a.lea(ecx, ptr(rcx + r13))?;
        a.jrcxz(hit1)?;
        a.mov(rcx, r10)?;
        // lookup: no translation known for r13d.
        a.set_label(&mut lookup)?;
        a.mov(dword_ptr(f(Frame::EIP)), r13d)?;
        a.mov(dword_ptr(f(Frame::REASON)), reason::LOOKUP)?;
        a.jmp(exit)?;
        a.set_label(&mut hit0)?;
        a.mov(rcx, r10)?;
        a.jmp(qword_ptr(r9 + r11 + 8))?;
        a.set_label(&mut hit1)?;
        a.mov(rcx, r10)?;
        a.jmp(qword_ptr(r9 + r11 + 24))?;

        // rdtsc: called from translated code with shadow stack in rsp.
        // Fast path (when `set_tsc` calibrated `tsc_ratio`): scale the host's
        // invariant hardware TSC inline with zero XMM spills and zero host
        // calls. Fallback (`tsc_ratio == 0`): call `frame.tsc_fn(frame.tsc_arg)`.
        a.set_label(&mut rdtsc)?;
        a.pushfq()?;
        a.mov(r11, qword_ptr(f(Frame::TSC_RATIO)))?;
        a.test(r11, r11)?;
        a.jz(rdtsc_slow)?;
        a.rdtsc()?;
        a.shl(rdx, 32u32)?;
        a.or(rax, rdx)?;
        a.sub(rax, qword_ptr(f(Frame::TSC_HOST_ORIGIN)))?;
        a.mul(r11)?;
        a.shrd(rax, rdx, 32u32)?;
        a.add(rax, qword_ptr(f(Frame::TSC_GUEST_ORIGIN)))?;
        a.mov(rdx, rax)?;
        a.shr(rdx, 32u32)?;
        a.mov(eax, eax)?;
        a.popfq()?;
        a.ret()?;

        a.set_label(&mut rdtsc_slow)?;
        a.popfq()?;
        a.mov(r13, rsp)?;
        a.mov(rsp, qword_ptr(f(Frame::HOST_RSP)))?;
        a.pushfq()?;
        a.push(rcx)?;
        a.push(rsi)?;
        a.push(rdi)?;
        a.sub(rsp, 8i32)?;
        a.mov(rax, qword_ptr(f(Frame::FX_PTR)))?;
        for (i, x) in XMM.into_iter().enumerate() {
            a.movdqa(xmmword_ptr(rax + FX_XMM + 16 * i as i64), x)?;
        }
        a.stmxcsr(dword_ptr(rax + FX_MXCSR))?;
        a.mov(ecx, dword_ptr(rax + FX_MXCSR))?;
        a.cmp(ecx, dword_ptr(f(Frame::HOST_MXCSR)))?;
        a.je(rdtsc_mx_in)?;
        a.ldmxcsr(dword_ptr(f(Frame::HOST_MXCSR)))?;
        a.set_label(&mut rdtsc_mx_in)?;
        a.cld()?;
        a.mov(rdi, qword_ptr(f(Frame::TSC_ARG)))?;
        a.call(qword_ptr(f(Frame::TSC_FN)))?;
        a.mov(rdx, rax)?;
        a.shr(rdx, 32u32)?;
        a.mov(eax, eax)?;
        a.mov(r11, qword_ptr(f(Frame::FX_PTR)))?;
        for (i, x) in XMM.into_iter().enumerate() {
            a.movdqa(x, xmmword_ptr(r11 + FX_XMM + 16 * i as i64))?;
        }
        a.mov(ecx, dword_ptr(r11 + FX_MXCSR))?;
        a.cmp(ecx, dword_ptr(f(Frame::HOST_MXCSR)))?;
        a.je(rdtsc_mx_out)?;
        a.ldmxcsr(dword_ptr(r11 + FX_MXCSR))?;
        a.set_label(&mut rdtsc_mx_out)?;
        a.mov(r8, qword_ptr(f(Frame::MEM_BASE)))?;
        a.add(rsp, 8i32)?;
        a.pop(rdi)?;
        a.pop(rsi)?;
        a.pop(rcx)?;
        a.popfq()?;
        a.mov(rsp, r13)?;
        a.ret()?;

        // set_gs(base): writes GS's base once per `X64Cpu::run` when WRGSBASE
        // is available, avoiding a serializing WRGSBASE on every inner re-entry.
        a.set_label(&mut set_gs)?;
        if wrgsbase {
            a.wrgsbase(rdi)?;
        }
        a.ret()?;

        // exit: the guest's registers, flags and x87/SSE state into the
        // frame and the context; the host's environment back (MXCSR, an
        // empty x87 with the default control word, DF clear); return to
        // enter's caller.
        a.set_label(&mut exit)?;
        for (i, r) in guest.into_iter().enumerate() {
            a.mov(qword_ptr(f(Frame::GREGS + 8 * i as i64)), r)?;
        }
        a.pushfq()?;
        a.pop(qword_ptr(f(Frame::EFLAGS)))?;
        // What host code may change: XMM0-XMM7 and MXCSR. The x87 and MMX
        // registers are saved by `run` when it returns.
        a.mov(rax, qword_ptr(f(Frame::FX_PTR)))?;
        for (i, x) in XMM.into_iter().enumerate() {
            a.movdqa(xmmword_ptr(rax + FX_XMM + 16 * i as i64), x)?;
        }
        a.stmxcsr(dword_ptr(rax + FX_MXCSR))?;
        a.mov(ecx, dword_ptr(rax + FX_MXCSR))?;
        a.cmp(ecx, dword_ptr(f(Frame::HOST_MXCSR)))?;
        a.je(exit_mx_done)?;
        a.ldmxcsr(dword_ptr(f(Frame::HOST_MXCSR)))?;
        a.set_label(&mut exit_mx_done)?;
        a.cld()?;
        a.mov(qword_ptr(f(Frame::SHADOW_RSP)), rsp)?;
        a.mov(rsp, qword_ptr(f(Frame::HOST_RSP)))?;
        for r in callee.into_iter().rev() {
            a.pop(r)?;
        }
        a.ret()?;
        Ok(())
    })()
    .map_err(ierr)?;

    let r = a
        .assemble_options(at, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)
        .map_err(ierr)?;
    let ip = |l: &CodeLabel| r.label_ip(l).map_err(ierr);
    let stubs = Stubs {
        enter: ip(&enter)?,
        exit: ip(&exit)?,
        fault: ip(&fault)?,
        dispatch: ip(&dispatch)?,
        lookup: ip(&lookup)?,
        ret_reset: ip(&ret_reset)?,
        ret8: ip(&ret8)?,
        rdtsc: ip(&rdtsc)?,
        set_gs: ip(&set_gs)?,
    };
    Ok((r.inner.code_buffer, stubs))
}
