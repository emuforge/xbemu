//! What the host's scheduler is told about the threads that pace the guest
//! (`xb_types::thread`). On macOS such a thread asks for the
//! user-interactive class of service, the one the scheduler keeps on the
//! performance cores; a new thread starts at the default class whatever its
//! creator's. On Linux and Android its timers fire on time: the kernel
//! otherwise lets a sleep end up to 50 us late, to group wakeups, and a wait
//! loop the guest-CPU thread is held in ends at its time
//! (`xb-kernel`'s `spin.rs`). Other hosts install nothing.

/// Installs this host's pacing hook. Called before the machine's threads
/// start.
pub(crate) fn install() {
    #[cfg(target_os = "macos")]
    xb_types::thread::set_pacing_hook(macos::user_interactive);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    xb_types::thread::set_pacing_hook(linux::timers_on_time);
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod linux {
    /// Sets the calling thread's timer slack to the least, 1 ns.
    pub(super) fn timers_on_time() {
        // SAFETY: PR_SET_TIMERSLACK affects only the calling thread and
        // takes any value.
        let r = unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong) };
        if r != 0 {
            log::debug!(target: "core", "timer slack not set: {}", std::io::Error::last_os_error());
        }
    }
}

#[cfg(target_os = "macos")]
mod macos {
    /// `QOS_CLASS_USER_INTERACTIVE` (`<sys/qos.h>`).
    const QOS_CLASS_USER_INTERACTIVE: libc::c_uint = 0x21;

    // libSystem's pthread QoS call (`<pthread/qos.h>`).
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(class: libc::c_uint, priority: libc::c_int)
        -> libc::c_int;
    }

    /// Raises the calling thread to the user-interactive class.
    pub(super) fn user_interactive() {
        // SAFETY: affects only the calling thread; any class value is
        // accepted (an invalid one fails with EINVAL, which is harmless).
        let r = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
        if r != 0 {
            log::debug!(target: "core", "thread class of service not raised: error {r}");
        }
    }
}
