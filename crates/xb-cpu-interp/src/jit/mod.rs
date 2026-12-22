//! Host code for hot blocks.
//!
//! A block that has run a few times is compiled to host code, which then
//! runs in place of the interpreter's loop over its instructions. What the
//! code is, and how it stays equal to the interpreter, is in `native`; this
//! module chooses whether a host has it at all.
//!
//! Code generation exists for AArch64 on macOS, Linux and Android, where
//! forge's `forge-jit-memory` gives memory that code can be written to and
//! run from. Every other host gets a [`State`] that compiles nothing, and the
//! interpreter runs alone: another AArch64 host needs only that crate to
//! know it.

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
mod a64;
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
mod native;

/// Entry points of a compiled block.
#[derive(Clone, Copy)]
pub(crate) struct Compiled {
    /// Rust entry (runs the prologue, then jumps to `body`).
    pub(crate) entry: usize,
    /// Direct-chain entry (checks kick and write-tracking generation, sets
    /// `cur` and `ops`, then falls through into `body`).
    pub(crate) chain: usize,
    /// Dispatcher entry (runs the block body directly after the dispatcher
    /// has already checked kick/generation and set `cur`/`ops`).
    pub(crate) body: usize,
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
pub(crate) use native::{State, run};

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
mod none {
    //! The stand-in for hosts without code generation.

    use std::ops::ControlFlow;

    use xb_cpu::Bus;

    use super::Compiled;
    use crate::cpu::{InterpCpu, Step};
    use crate::fast::Uop;

    /// Compiles nothing.
    pub(crate) struct State;

    impl State {
        pub(crate) fn new(_tables: [usize; 4], _pages: u32, _chain: [usize; 3]) -> Self {
            Self
        }

        pub(crate) fn set_trap(&mut self, _trap: (u32, u64)) {}

        /// Never called: no block runs as host code.
        pub(crate) fn current(&self) -> u32 {
            0
        }

        /// Never compiles: `Continue(None)`.
        pub(crate) fn compile<F: Fn(u32) -> Option<(u32, usize)>>(
            &mut self,
            _block: u32,
            _start: u32,
            _ops: &[Uop],
            _resolve: F,
        ) -> ControlFlow<(), Option<Compiled>> {
            ControlFlow::Continue(None)
        }

        pub(crate) fn take_pending_link(&mut self) -> Option<u32> {
            None
        }

        pub(crate) fn link_exit(
            &mut self,
            _exit_id: u32,
            _target_block: u32,
            _target_eip: u32,
            _target_chain: usize,
        ) {
        }

        pub(crate) fn unlink_target(&mut self, _target_block: u32) {}

        pub(crate) fn linked_targets(&self) -> Vec<u32> {
            Vec::new()
        }

        pub(crate) fn reset(&mut self) {}

        pub(crate) fn take_step(&mut self) -> Option<Step> {
            None
        }

        /// `None`: this CPU generates no code.
        #[cfg(test)]
        pub(crate) fn native_runs(&self) -> Option<u64> {
            None
        }
    }

    /// Never called: no block has an entry.
    pub(crate) fn run(
        _entry: usize,
        _cpu: &mut InterpCpu,
        _ops: &[Uop],
        _block: u32,
        _bus: &mut dyn Bus,
    ) -> u64 {
        0
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
pub(crate) use none::{State, run};

/// The status generated code returns in its high half when instruction
/// `status as u32` stopped with a result the run loop must act on
/// ([`State::take_step`]).
pub(crate) const STOPPED: u64 = 1;
