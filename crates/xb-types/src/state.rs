//! Savestates: one function per type saves and loads it, in sections that have versions.
//!
//! The encoding is forge's (`forge-state`), which every emuforge emulator shares. The file
//! around it is xbemu's own, and starts with [`MAGIC`]. The tests named
//! `the_saved_layout_of_...` in the crates that save something record what they save.
pub use forge_state::{StateIo, Stateful, check};

/// The first bytes of a savestate.
pub const MAGIC: [u8; 8] = *b"XBEMUST\x01";
