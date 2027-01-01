//! Objects and handles.
//!
//! Objects live in guest memory as on the Xbox: an OBJECT_HEADER
//! (PointerCount, HandleCount, Type, Flags) followed by the body; handles
//! (multiples of 4) map to the body. Type is the VA of the kernel's type
//! object (PsThreadObjectType, ExEventObjectType, ...).

use std::collections::{HashMap, HashSet};

use crate::gm::KResult;
use crate::kernel::{
    Args, K_OB_NAMES, KERNEL_VA, Kernel, OB_TYPES, ObType, STATUS_INSUFFICIENT_RESOURCES,
    STATUS_INVALID_HANDLE, STATUS_OBJECT_TYPE_MISMATCH, STATUS_SUCCESS,
};
use crate::platform::Platform;

const OB_HEADER: u32 = 0x10;
/// Initial handle table capacity (grows dynamically in 4096-slot chunks up to
/// [`MAX_HANDLES_CAP`], matching the console's growing handle table).
const INITIAL_HANDLES: usize = 16384;
const HANDLE_GROW_STEP: usize = 4096;
const MAX_HANDLES_CAP: usize = 1_048_576;

const OB_NAMES: u32 = KERNEL_VA + K_OB_NAMES;
const OBJ_OPENIF: u32 = 0x80;
const STATUS_OBJECT_NAME_EXISTS: u32 = 0x4000_0000;
const STATUS_OBJECT_NAME_NOT_FOUND: u32 = 0xC000_0034;
const STATUS_OBJECT_NAME_COLLISION: u32 = 0xC000_0035;

/// The handle table and what freeing objects needs.
pub(crate) struct State {
    /// Per handle index: the object body's VA (0: free) and its type.
    handles: Vec<(u32, ObType)>,
    /// Lowest slot index never handed out yet (starts at 1).
    next: usize,
    /// Closed handle slots reused LIFO, as the console's handle table free
    /// list works (Worms 3D opens, closes, and reopens a music bank and reads
    /// using the first handle).
    pub(crate) free_list: Vec<u32>,
    /// Body size of each freeable type's objects (`u32::MAX`: sizes mixed,
    /// never freed).
    size: [u32; OB_TYPES],
    /// Events, semaphores, mutants and threads this run made, by body VA:
    /// each one's body size, for freeing it (threads' differ by their
    /// extension). One made before a savestate's load is not here and stays.
    counted: HashMap<u32, u32>,
    /// Mutants that have had an owner: a thread one names stays.
    owned: HashSet<u32>,
    /// Closed ones a wait kept, freed once nothing waits on them.
    waited: Vec<u32>,
    open_told: u32,
}

impl Default for State {
    fn default() -> Self {
        Self {
            handles: vec![(0, ObType::Thread); INITIAL_HANDLES],
            next: 1,
            free_list: Vec::new(),
            size: [0; OB_TYPES],
            counted: HashMap::new(),
            owned: HashSet::new(),
            waited: Vec::new(),
            open_told: 0,
        }
    }
}

impl State {
    /// A savestate loaded: none of its objects are ones this run made.
    pub(crate) fn forget(&mut self) {
        self.counted.clear();
        self.owned.clear();
        self.waited.clear();
    }

    /// Reconstructs the LIFO free list when loading an older savestate that did
    /// not store it: free slots below the highest live slot are pushed in
    /// descending order so the lowest free slot is popped first.
    pub(crate) fn rebuild_free_list(&mut self) {
        self.free_list.clear();
        let mut top = self.handles.len();
        while top > 1 && self.handles[top - 1].0 == 0 {
            top -= 1;
        }
        self.next = top.max(1);
        for i in (1..self.next).rev() {
            if self.handles[i].0 == 0 {
                self.free_list.push(i as u32);
            }
        }
    }
}

/// File, symbolic-link, timer, and I/O completion port objects, all one size,
/// whose host state goes with them.
fn freeable(ty: ObType) -> bool {
    matches!(ty, ObType::File | ObType::Symlink | ObType::Timer | ObType::IoCompletion)
}

/// Events, semaphores, mutants and threads go as the console's do: with
/// their last handle and reference, unless a thread waits on one; a thread
/// once it has ended and is off its stack, and not while a mutant names it
/// its owner. Kept for good, the ones a title made and closed filled the
/// pool: RalliSport Challenge 2 makes and closes events, mutants and threads
/// as it loads each race, the pool grew a chunk at a time where contiguous
/// blocks go, and the 25.3 MiB its main menu asks for found no room with 48
/// MiB free.
fn counted(ty: ObType) -> bool {
    matches!(ty, ObType::Event | ObType::Semaphore | ObType::Mutant | ObType::Thread)
}

impl Kernel {
    fn ob_type_of(&self, object: u32) -> Option<ObType> {
        let tva = self.gm.r32(object.wrapping_sub(OB_HEADER) + 8).ok()?;
        ObType::ALL.into_iter().find(|t| self.type_va[*t as usize] == tva)
    }

    /// Frees an object no handle or reference holds any more (PointerCount 1
    /// is the one it was created with).
    fn ob_release(&mut self, object: u32, ty: Option<ObType>) {
        if let Some(ty) = ty.filter(|t| counted(*t)) {
            self.ob_release_counted(object, ty);
            return;
        }
        let hdr = object.wrapping_sub(OB_HEADER);
        let Some(ty) = ty.filter(|t| freeable(*t)) else { return };
        let size = self.ob.size[ty as usize];
        if size == 0
            || size == u32::MAX
            || self.gm.r32(hdr + 4).unwrap_or(1) != 0
            || self.gm.r32(hdr).unwrap_or(2) > 1
        {
            return;
        }
        if ty == ObType::Timer {
            // A timer goes as the console's does with its last handle (its
            // delete routine cancels it): out of the timer queue first, and
            // kept while a thread still waits on it. Kept for good, the
            // timers of a title that makes one per wait filled RAM (The
            // Nightmare Before Christmas: Oogie's Revenge's 171,000 by its
            // title movie).
            if self.object_waited(object) {
                return;
            }
            self.timer_forget(object);
        } else if ty == ObType::IoCompletion {
            // A completion port goes with its last handle and the last file
            // associated with it (The Thing makes one per file opened).
            if self.object_waited(object) {
                return;
            }
            self.port_gone(object);
        }
        self.gm.kw32(hdr + 8, 0); // a stale lookup of it fails the type check
        self.pool.ob = self.pool.ob.saturating_sub(OB_HEADER + size);
        self.pool_free(hdr, OB_HEADER + size);
    }

    /// An event, semaphore, mutant or thread this run made, with no handle
    /// and no reference left, goes; true if it went.
    fn ob_release_counted(&mut self, object: u32, ty: ObType) -> bool {
        let hdr = object.wrapping_sub(OB_HEADER);
        let Some(&size) = self.ob.counted.get(&object) else { return false };
        if self.gm.r32(hdr + 4).unwrap_or(1) != 0
            || self.gm.r32(hdr).unwrap_or(2) > 1
            || self.gm.r32(hdr + 8).ok() != Some(self.type_va[ty as usize])
        {
            return false;
        }
        if ty == ObType::Thread
            && (self.thread_of(object).is_some() || self.ob_mutant_owner_is(object))
        {
            return false; // running or not yet off its stack (`ob_thread_gone`), or a mutant's owner
        }
        if self.object_waited(object) {
            if !self.ob.waited.contains(&object) {
                self.ob.waited.push(object);
            }
            return false;
        }
        if let Some(i) = self.ob.waited.iter().position(|&o| o == object) {
            self.ob.waited.swap_remove(i);
        }
        self.ob.counted.remove(&object);
        self.ob.owned.remove(&object);
        self.gm.kw32(hdr + 8, 0); // a stale lookup of it fails the type check
        self.pool.ob = self.pool.ob.saturating_sub(OB_HEADER + size);
        self.pool_free(hdr, OB_HEADER + size);
        true
    }

    /// Whether a mutant (the title's own too) names the thread its owner:
    /// it never released it, and a thread made where this one was would own
    /// it.
    fn ob_mutant_owner_is(&self, ethread: u32) -> bool {
        self.ob
            .owned
            .iter()
            .any(|&m| self.gm.r32(m + crate::ke::MUTANT_OWNER).ok() == Some(ethread))
    }

    /// A mutant got an owner.
    pub(crate) fn ob_mutant_owned(&mut self, mutant: u32) {
        self.ob.owned.insert(mutant);
    }

    /// The closed objects waits kept, again: those nothing waits on now go.
    fn ob_retry(&mut self) {
        let mut i = self.ob.waited.len();
        while i > 0 {
            i -= 1;
            let Some(&object) = self.ob.waited.get(i) else { continue };
            match self.ob_type_of(object).filter(|t| counted(*t)) {
                Some(ty) if self.ob.counted.contains_key(&object) => {
                    if !self.object_waited(object) && !self.ob_release_counted(object, ty) {
                        // a handle or a reference again: it goes with that one
                        self.ob.waited.retain(|&o| o != object);
                    }
                }
                _ => self.ob.waited.retain(|&o| o != object), // not one any more
            }
        }
    }

    /// A thread's slot freed: its ETHREAD goes if nothing holds it.
    pub(crate) fn ob_thread_gone(&mut self, ethread: u32) {
        self.ob_release_counted(ethread, ObType::Thread);
    }

    /// ObfReferenceObject: the object stays until the reference is dropped.
    pub(crate) fn ob_reference(&mut self, object: u32) {
        let hdr = object.wrapping_sub(OB_HEADER);
        if let Ok(count) = self.gm.r32(hdr) {
            let _ = self.gm.w32(hdr, count.wrapping_add(1));
        }
    }

    /// ObfDereferenceObject: an object no one holds any more is freed.
    pub(crate) fn ob_dereference(&mut self, object: u32) {
        let hdr = object.wrapping_sub(OB_HEADER);
        let Ok(count) = self.gm.r32(hdr) else { return };
        if count != 0 {
            let _ = self.gm.w32(hdr, count - 1);
        }
        self.ob_release(object, self.ob_type_of(object));
    }

    /// Allocates an object (OBJECT_HEADER + zeroed body) and returns the
    /// body's VA, or 0.
    pub(crate) fn ob_create(&mut self, ty: ObType, body_size: u32) -> u32 {
        if !self.ob.waited.is_empty() {
            self.ob_retry();
        }
        let s = &mut self.ob.size[ty as usize];
        if freeable(ty) && *s != u32::MAX {
            if *s != 0 && *s != body_size {
                log::warn!(target: "kernel", "ob: type {ty:?} objects of {} and {body_size} bytes: not freed", *s);
                *s = u32::MAX; // for good: the sizes are mixed
            } else {
                *s = body_size;
            }
        }
        let h = self.pool_alloc(OB_HEADER + body_size);
        if h == 0 {
            return 0;
        }
        self.pool.ob += OB_HEADER + body_size;
        if counted(ty) && body_size != 0 {
            self.ob.counted.insert(h + OB_HEADER, body_size);
        }
        self.gm.kw32(h, 1); // PointerCount
        self.gm.kw32(h + 8, self.type_va[ty as usize]); // Type
        h + OB_HEADER
    }

    /// A new handle to `object`, or 0. Closed handles are reused LIFO as on
    /// the console (Worms 3D), and when none are free the table grows in
    /// 4096-slot chunks up to [`MAX_HANDLES_CAP`].
    pub(crate) fn ob_handle(&mut self, object: u32, ty: ObType) -> u32 {
        let i = if let Some(slot) = self.ob.free_list.pop() {
            slot as usize
        } else {
            let mut i = self.ob.next.max(1);
            while i < self.ob.handles.len() && self.ob.handles[i].0 != 0 {
                i += 1;
            }
            if i >= self.ob.handles.len() {
                if self.ob.handles.len() >= MAX_HANDLES_CAP {
                    log::error!(target: "kernel", "ob: out of handles");
                    return 0;
                }
                let new_len = (self.ob.handles.len() + HANDLE_GROW_STEP).min(MAX_HANDLES_CAP);
                self.ob.handles.resize(new_len, (0, ObType::Thread));
                log::debug!(target: "kernel", "ob: the handle table grows to {new_len} slots");
            }
            self.ob.next = i + 1;
            i
        };
        self.ob.handles[i] = (object, ty);
        let hdr = object - OB_HEADER;
        let n = self.gm.r32(hdr + 4).unwrap_or(0);
        let _ = self.gm.w32(hdr + 4, n + 1); // HandleCount
        i as u32 * 4
    }

    /// The object a handle names, and its type. The low 2 bits are ignored as
    /// on the console.
    pub(crate) fn ob_lookup(&self, handle: u32) -> Option<(u32, ObType)> {
        let i = (handle / 4) as usize;
        if i == 0 || i >= self.ob.handles.len() || self.ob.handles[i].0 == 0 {
            return None;
        }
        Some(self.ob.handles[i])
    }

    /// Closes a handle; a file's host state goes with its last handle.
    pub(crate) fn ob_close(&mut self, handle: u32) -> bool {
        let Some((object, ty)) = self.ob_lookup(handle) else { return false };
        let hdr = object - OB_HEADER;
        let count = self.gm.r32(hdr + 4).unwrap_or(1).wrapping_sub(1);
        let _ = self.gm.w32(hdr + 4, count);
        let slot = (handle / 4) as usize;
        self.ob.handles[slot].0 = 0;
        self.ob.free_list.push(slot as u32);
        if count == 0 {
            self.ob_unname(object); // a named object goes from the namespace with its last handle
            if matches!(ty, ObType::File | ObType::Symlink) {
                self.io_close(object);
            }
            self.ob_release(object, Some(ty));
        }
        true
    }

    // ------------------------------------------------------- named objects
    //
    // Events, semaphores and mutants created with a name (the named objects
    // XAPI's CreateEvent makes and OpenEvent opens by ObOpenObjectByName),
    // in a list in the kernel's memory: the first node at OB_NAMES, a node
    // {next, object, type, the name's length, the name}.

    /// An OBJECT_ATTRIBUTES' name ("" none).
    pub(crate) fn ob_attr_name(&self, attrs: u32) -> KResult<Vec<u8>> {
        if attrs == 0 {
            return Ok(Vec::new());
        }
        let s = self.gm.r32(attrs + 4)?;
        if s == 0 {
            return Ok(Vec::new());
        }
        let mut name = self.gm.ansi_string(s)?;
        name.truncate(255);
        if let Some(n) = name.iter().position(|&c| c == 0) {
            name.truncate(n);
        }
        Ok(name)
    }

    fn ob_named(&self, name: &[u8]) -> Option<(u32, ObType)> {
        let mut node = self.gm.kr32(OB_NAMES);
        for _ in 0..4096 {
            if node == 0 {
                break;
            }
            let len = self.gm.kr32(node + 12) as usize;
            if len == name.len() {
                let have = self.gm.read_vec(node + 16, len as u32).unwrap_or_default();
                if have.eq_ignore_ascii_case(name) {
                    // the list is guest memory: a type that is none (the
                    // title's stray write) is no object
                    let t = self.gm.kr32(node + 8) as usize;
                    return ObType::ALL.get(t).map(|ty| (self.gm.kr32(node + 4), *ty));
                }
            }
            node = self.gm.kr32(node);
        }
        None
    }

    /// A new object's name kept.
    pub(crate) fn ob_name(&mut self, object: u32, ty: ObType, name: &[u8]) {
        let node = self.pool_alloc(16 + name.len() as u32 + 1);
        if node == 0 {
            return;
        }
        self.gm.kw32(node, self.gm.kr32(OB_NAMES));
        self.gm.kw32(node + 4, object);
        self.gm.kw32(node + 8, ty as u32);
        self.gm.kw32(node + 12, name.len() as u32);
        self.gm.kwrite(node + 16, name);
        self.gm.kw32(OB_NAMES, node);
    }

    /// The object's name, if it has one, out of the list: as on the Xbox, a
    /// named object that isn't permanent leaves the namespace when its last
    /// handle closes, and opening the name fails from then on (Chicago
    /// Enforcer's loading screen opens its events until they're gone).
    pub(crate) fn ob_unname(&mut self, object: u32) {
        let mut prev = OB_NAMES;
        let mut node = self.gm.kr32(OB_NAMES);
        for _ in 0..4096 {
            if node == 0 {
                break;
            }
            let next = self.gm.kr32(node);
            if self.gm.kr32(node + 4) == object {
                self.gm.kw32(prev, next);
                let len = self.gm.kr32(node + 12);
                self.pool_free(node, 16 + len + 1);
            } else {
                prev = node;
            }
            node = next;
        }
    }

    /// A create of a name that exists: the status (OBJ_OPENIF: a handle to
    /// it, STATUS_OBJECT_NAME_EXISTS); `None` when the name is free.
    pub(crate) fn ob_create_named(
        &mut self,
        attrs: u32,
        name: &[u8],
        ty: ObType,
        handle_out: u32,
    ) -> KResult<Option<u32>> {
        let Some((obj, have)) = self.ob_named(name) else { return Ok(None) };
        if have != ty {
            return Ok(Some(STATUS_OBJECT_TYPE_MISMATCH));
        }
        if self.gm.r32(attrs + 8)? & OBJ_OPENIF == 0 {
            return Ok(Some(STATUS_OBJECT_NAME_COLLISION));
        }
        let h = self.ob_handle(obj, ty);
        self.gm.w32(handle_out, h)?;
        Ok(Some(if h != 0 { STATUS_OBJECT_NAME_EXISTS } else { STATUS_INSUFFICIENT_RESOURCES }))
    }
}

/// NtClose(Handle): a file or symbolic link goes with its last handle and
/// reference.
fn nt_close(k: &mut Kernel, _p: &mut dyn Platform, a: &Args) -> KResult<u64> {
    Ok(u64::from(if k.ob_close(a[0]) { STATUS_SUCCESS } else { STATUS_INVALID_HANDLE }))
}

/// NtDuplicateObject(SourceHandle, TargetHandle, Options): DUPLICATE_CLOSE_SOURCE is 1.
/// NtCurrentThread (-2) duplicates to a real handle of the running thread. With
/// DUPLICATE_CLOSE_SOURCE, the console closes the source first and LIFO reuses
/// its slot, so the target receives the source's own handle number.
fn nt_duplicate_object(k: &mut Kernel, _p: &mut dyn Platform, a: &Args) -> KResult<u64> {
    let is_self = a[0] == 0xFFFF_FFFE && k.current.is_some();
    let found = if is_self {
        k.current.map(|t| (k.threads[t].ethread, ObType::Thread))
    } else {
        k.ob_lookup(a[0])
    };
    let h = match found {
        None => 0,
        Some(_) if (a[2] & 1) != 0 && !is_self => a[0] & !3,
        Some((obj, ty)) => k.ob_handle(obj, ty),
    };
    if a[1] != 0 {
        k.gm.w32(a[1], h)?;
    }
    Ok(u64::from(if h != 0 {
        STATUS_SUCCESS
    } else if found.is_some() {
        STATUS_INSUFFICIENT_RESOURCES
    } else {
        STATUS_INVALID_HANDLE
    }))
}

/// ObOpenObjectByName(ObjectAttributes, ObjectType, ParseContext, Handle):
/// a named event, semaphore or mutant (OpenEvent, OpenSemaphore, OpenMutex;
/// Chicago Enforcer's loading screen opens its events by name). Zeros
/// `*Handle` on failure.
fn ob_open_object_by_name(k: &mut Kernel, _p: &mut dyn Platform, a: &Args) -> KResult<u64> {
    let name = k.ob_attr_name(a[0])?;
    let found = if name.is_empty() { None } else { k.ob_named(&name) };
    let Some((obj, ty)) = found else {
        if k.ob.open_told < 50 {
            k.ob.open_told += 1;
            log::debug!(target: "kernel", "ob: open {}: no such object",
                if name.is_empty() { "(no name)".into() } else { String::from_utf8_lossy(&name) });
        }
        k.gm.w32(a[3], 0)?;
        return Ok(u64::from(STATUS_OBJECT_NAME_NOT_FOUND));
    };
    let type_ok = a[1] == 0 || k.type_va[ty as usize] == a[1];
    let h = if type_ok { k.ob_handle(obj, ty) } else { 0 };
    k.gm.w32(a[3], h)?;
    Ok(u64::from(if h != 0 {
        STATUS_SUCCESS
    } else if type_ok {
        STATUS_INSUFFICIENT_RESOURCES
    } else {
        STATUS_OBJECT_TYPE_MISMATCH
    }))
}

pub(crate) fn register(k: &mut Kernel) {
    k.imp("NtClose", nt_close);
    k.imp("NtDuplicateObject", nt_duplicate_object);
    k.imp("ObOpenObjectByName", ob_open_object_by_name);
}

xb_types::state_fields!(State { handles, next, size });
