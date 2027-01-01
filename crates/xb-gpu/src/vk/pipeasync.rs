//! Asynchronous pipeline compilation worker pool and title prebuilder.
//!
//! Compiles Vulkan graphics pipelines on background worker threads while the
//! render thread continues drawing (skipping draws in [`PipeMode::Async`] or
//! drawing with uber-shader stand-ins in [`PipeMode::Hybrid`]), and prebuilds
//! recorded [`PipelineRecipe`]s in parallel at title startup with live
//! `(done, total)` progress reporting.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use ash::vk;

use crate::vk::gpl::PipeBuildResult;
use crate::vk::pcache::PipelineRecipe;

/// Default number of background asynchronous pipeline compiler threads.
pub const PIPE_WORKERS: usize = 2;

/// Maximum queued background pipeline jobs before new requests are dropped.
pub const PIPE_QUEUE_MAX: usize = 1024;

/// Maximum threads used during startup pipeline prebuilding.
pub const PIPE_PREBUILD_THREADS: usize = 6;

/// High-level pipeline compilation mode selected by user settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PipeMode {
    /// Compile pipelines synchronously on the render thread when first needed.
    Sync,
    /// Compile pipelines asynchronously on worker threads; skip draws until
    /// ready.
    Async,
    /// Compile pipelines asynchronously while rendering immediately with
    /// uber-shader stand-ins.
    #[default]
    Hybrid,
}

/// Effective pipeline compilation options passed into [`PipeAsync`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipeOptions {
    /// Enable asynchronous worker compilation.
    pub async_compile: bool,
    /// Prebuild recorded title recipes before starting emulation.
    pub prebuild: bool,
    /// Use uber-shader stand-ins while specialized pipelines compile.
    pub hybrid: bool,
}

impl Default for PipeOptions {
    fn default() -> Self {
        Self::from_mode(PipeMode::Hybrid, true)
    }
}

impl PipeOptions {
    /// Builds [`PipeOptions`] from a [`PipeMode`] and `prebuild` toggle.
    #[must_use]
    pub const fn from_mode(mode: PipeMode, prebuild: bool) -> Self {
        match mode {
            PipeMode::Sync => Self { async_compile: false, prebuild, hybrid: false },
            PipeMode::Async => Self { async_compile: true, prebuild, hybrid: false },
            PipeMode::Hybrid => Self { async_compile: false, prebuild, hybrid: true },
        }
    }
}

/// Pipeline build job submitted to [`PipeAsync::queue`].
#[derive(Clone, Debug)]
pub struct PipeJob {
    /// 64-bit pipeline key hash.
    pub hash: u64,
    /// Serialized pipeline key bytes passed to the builder closure.
    pub key_bytes: Vec<u8>,
    /// Vertex shader program hash (`0` for fixed-function draws).
    pub vsh_hash: u64,
    /// Optional 4-dword NV2A vertex shader microcode tokens.
    pub vsh_tokens: Vec<u32>,
}

/// Completed pipeline build returned by [`PipeAsync::take_done`].
#[derive(Clone, Debug)]
pub struct PipeDone {
    /// 64-bit pipeline key hash.
    pub hash: u64,
    /// Built `VkPipeline` handle (`vk::Pipeline::null()` on failure).
    pub pipeline: vk::Pipeline,
    /// Build outcome.
    pub result: PipeBuildResult,
    /// Recipe to record when `result == PipeBuildResult::Ok`.
    pub recipe: Option<PipelineRecipe>,
}

/// Thread-safe builder callback invoked on worker and prebuild threads.
///
/// Arguments are `(key_bytes, vsh_tokens, cache_only)`.
pub type PipeBuildFn =
    Arc<dyn Fn(&[u8], &[u32], bool) -> (PipeBuildResult, vk::Pipeline) + Send + Sync>;

/// Optional yield predicate checked by worker threads before starting a new
/// job (returns `true` while the render thread is actively compiling).
pub type PipeYieldFn = Arc<dyn Fn() -> bool + Send + Sync>;

/// Optional cleanup callback invoked to destroy an orphaned `VkPipeline`
/// built for a run that ended or was abandoned before the build finished.
pub type PipeDestroyFn = Arc<dyn Fn(vk::Pipeline) + Send + Sync>;

struct QueuedJob {
    job: PipeJob,
    run: u32,
    rank: u32,
}

struct QueueState {
    pending: VecDeque<QueuedJob>,
    done: VecDeque<PipeDone>,
    run: u32,
    stop: bool,
    yield_fn: Option<PipeYieldFn>,
    destroy_fn: Option<PipeDestroyFn>,
}

struct Shared {
    mu: Mutex<QueueState>,
    cv: Condvar,
    inflight: AtomicU32,
    ready: AtomicU32,
    pb_done: AtomicU32,
    pb_total: AtomicU32,
}

/// Background pipeline compiler pool and startup prebuilder.
pub struct PipeAsync {
    async_on: bool,
    prebuild_on: bool,
    hybrid_on: bool,
    nocache: bool,
    shared: Arc<Shared>,
    builder: PipeBuildFn,
    workers: Vec<JoinHandle<()>>,
    stopped: AtomicBool,
}

impl PipeAsync {
    /// Creates a new [`PipeAsync`] coordinator with the given options,
    /// `interpreters_available` flag, and thread-safe pipeline `builder`.
    ///
    /// Respects `XBASED_HLE_ASYNCPIPE`, `XBASED_HLE_PREBUILD`, and
    /// `XBASED_HLE_NOCACHE` environment overrides. When `options.hybrid` is
    /// requested but `interpreters_available` is `false`, automatically falls
    /// back to asynchronous compilation.
    #[must_use]
    pub fn new(options: PipeOptions, interpreters_available: bool, builder: PipeBuildFn) -> Self {
        let env_flag = |name: &str| -> Option<bool> {
            std::env::var(name).ok().filter(|v| !v.is_empty()).map(|v| v.trim() != "0")
        };

        let hybrid_on = options.hybrid && interpreters_available;
        let async_default = options.async_compile || (options.hybrid && !hybrid_on);
        let async_on = env_flag("XBASED_HLE_ASYNCPIPE").unwrap_or(async_default);
        let prebuild_on = env_flag("XBASED_HLE_PREBUILD").unwrap_or(options.prebuild);
        let nocache = env_flag("XBASED_HLE_NOCACHE").unwrap_or(false);

        Self {
            async_on,
            prebuild_on,
            hybrid_on,
            nocache,
            shared: Arc::new(Shared {
                mu: Mutex::new(QueueState {
                    pending: VecDeque::new(),
                    done: VecDeque::new(),
                    run: 0,
                    stop: false,
                    yield_fn: None,
                    destroy_fn: None,
                }),
                cv: Condvar::new(),
                inflight: AtomicU32::new(0),
                ready: AtomicU32::new(0),
                pb_done: AtomicU32::new(0),
                pb_total: AtomicU32::new(0),
            }),
            builder,
            workers: Vec::new(),
            stopped: AtomicBool::new(false),
        }
    }

    /// Returns the effective [`PipeMode`].
    #[must_use]
    pub const fn mode(&self) -> PipeMode {
        if self.hybrid_on {
            PipeMode::Hybrid
        } else if self.async_on {
            PipeMode::Async
        } else {
            PipeMode::Sync
        }
    }

    /// Returns `true` when asynchronous worker compilation is active.
    #[inline]
    #[must_use]
    pub const fn is_async(&self) -> bool {
        self.async_on
    }

    /// Returns `true` when hybrid uber-shader stand-ins are active.
    #[inline]
    #[must_use]
    pub const fn is_hybrid(&self) -> bool {
        self.hybrid_on
    }

    /// Returns `true` when startup prebuilding is enabled.
    #[inline]
    #[must_use]
    pub const fn is_prebuild(&self) -> bool {
        self.prebuild_on
    }

    /// Returns `true` when disk caches are disabled by `XBASED_HLE_NOCACHE=1`.
    #[inline]
    #[must_use]
    pub const fn is_nocache(&self) -> bool {
        self.nocache
    }

    /// Installs or clears the worker yield predicate.
    pub fn set_yield(&self, pred: Option<PipeYieldFn>) {
        if let Ok(mut st) = self.shared.mu.lock() {
            st.yield_fn = pred;
        }
    }

    /// Installs or clears the pipeline cleanup callback used when an abandoned
    /// build finishes or queued completed pipelines are discarded at teardown.
    pub fn set_destroy_pipe(&self, destroy_fn: Option<PipeDestroyFn>) {
        if let Ok(mut st) = self.shared.mu.lock() {
            st.destroy_fn = destroy_fn;
        }
    }

    /// Drops all queued jobs that have not yet started compiling.
    pub fn drop_queued(&self) {
        let mut st = match self.shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let dropped = st.pending.len() as u32;
        st.pending.clear();
        if dropped > 0 {
            self.shared.inflight.fetch_sub(dropped, Ordering::AcqRel);
        }
    }

    /// Abandons any currently executing worker builds for the active run by
    /// bumping the run generation. Orphaned workers destroy their output
    /// pipelines via the configured destroy callback instead of delivering them
    /// to the new run.
    pub fn abandon(&self) {
        let mut st = match self.shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let ndone = st.done.len() as u32;
        let inflight = self.shared.inflight.load(Ordering::Acquire);
        let going = inflight.saturating_sub(ndone);
        if going > 0 {
            st.run = st.run.wrapping_add(1);
            self.shared.inflight.store(ndone, Ordering::Release);
            log::debug!(
                target: "gpu",
                "pipeasync: abandoned {going} in-flight pipeline build(s) at run end"
            );
        }
    }

    /// Drains all completed builds currently waiting in the ready queue.
    #[must_use]
    pub fn drain_done(&self) -> Vec<PipeDone> {
        let mut st = match self.shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let n = st.done.len() as u32;
        if n == 0 {
            return Vec::new();
        }
        let items: Vec<PipeDone> = st.done.drain(..).collect();
        self.shared.ready.store(0, Ordering::Release);
        let cur = self.shared.inflight.load(Ordering::Acquire);
        self.shared.inflight.store(cur.saturating_sub(n), Ordering::Release);
        items
    }

    /// Returns the number of queued + running background pipeline builds.
    #[inline]
    #[must_use]
    pub fn inflight(&self) -> u32 {
        self.shared.inflight.load(Ordering::Acquire)
    }

    /// Queues a pipeline build on the background worker pool at default rank.
    ///
    /// Lazily spawns [`PIPE_WORKERS`] joinable worker threads on the first
    /// call. Returns `false` if the queue is full or the pool is shutting down.
    pub fn queue(&mut self, job: PipeJob) -> bool {
        self.queue_ranked(job, 0)
    }

    /// Queues a pipeline build on the background worker pool ordered behind
    /// pending jobs with `<= rank` (lowest rank builds first).
    ///
    /// Lazily spawns [`PIPE_WORKERS`] joinable worker threads on the first
    /// call. Returns `false` if the queue is full or the pool is shutting down.
    pub fn queue_ranked(&mut self, job: PipeJob, rank: u32) -> bool {
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        if self.workers.is_empty() {
            self.spawn_workers();
        }
        let mut st = match self.shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if st.stop || st.pending.len() >= PIPE_QUEUE_MAX {
            return false;
        }
        let run = st.run;
        let qj = QueuedJob { job, run, rank };
        let mut at = st.pending.len();
        while at > 0 && st.pending[at - 1].rank > rank {
            at -= 1;
        }
        st.pending.insert(at, qj);
        self.shared.inflight.fetch_add(1, Ordering::AcqRel);
        self.shared.cv.notify_one();
        true
    }

    /// Promotes the queued build for `hash` (if still waiting in the pending
    /// queue) to rank `0` at the head of the queue so the next idle worker
    /// takes it immediately.
    pub fn hurry(&self, hash: u64) {
        let mut st = match self.shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(pos) = st.pending.iter().position(|q| q.job.hash == hash)
            && let Some(mut item) = st.pending.remove(pos)
        {
            item.rank = 0;
            st.pending.push_front(item);
        }
    }

    /// Pops one completed background pipeline build if ready.
    #[must_use]
    pub fn take_done(&self) -> Option<PipeDone> {
        if self.shared.ready.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut st = match self.shared.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let done = st.done.pop_front()?;
        self.shared.ready.fetch_sub(1, Ordering::AcqRel);
        self.shared.inflight.fetch_sub(1, Ordering::AcqRel);
        Some(done)
    }

    /// Prebuilds up to `max` recorded title recipes in parallel across up to
    /// [`PIPE_PREBUILD_THREADS`] threads, returning every successfully built
    /// `(key_hash, vk::Pipeline)` pair.
    pub fn prebuild(&self, recipes: &[PipelineRecipe], max: usize) -> Vec<(u64, vk::Pipeline)> {
        if !self.prebuild_on || self.nocache || recipes.is_empty() || max == 0 {
            return Vec::new();
        }
        let count = recipes.len().min(max);
        let slice = &recipes[..count];
        let next = AtomicU32::new(0);
        self.shared.pb_done.store(0, Ordering::Release);
        self.shared.pb_total.store(count as u32, Ordering::Release);

        let nthreads = PIPE_PREBUILD_THREADS.min(count).max(1);
        let results: Mutex<Vec<(u64, vk::Pipeline)>> = Mutex::new(Vec::with_capacity(count));

        thread::scope(|scope| {
            for _ in 0..nthreads {
                scope.spawn(|| {
                    loop {
                        let idx = next.fetch_add(1, Ordering::AcqRel) as usize;
                        if idx >= count {
                            break;
                        }
                        let rec = &slice[idx];
                        let (mut res, mut pipe) =
                            (self.builder)(&rec.key_bytes, &rec.vsh_tokens, true);
                        if res == PipeBuildResult::CompileRequired {
                            let (r2, p2) = (self.builder)(&rec.key_bytes, &rec.vsh_tokens, false);
                            res = r2;
                            pipe = p2;
                        }
                        if res == PipeBuildResult::Ok
                            && pipe != vk::Pipeline::null()
                            && let Ok(mut out) = results.lock()
                        {
                            out.push((rec.key_hash, pipe));
                        }
                        self.shared.pb_done.fetch_add(1, Ordering::AcqRel);
                    }
                });
            }
        });

        self.shared.pb_total.store(0, Ordering::Release);
        self.shared.pb_done.store(0, Ordering::Release);
        results.into_inner().unwrap_or_default()
    }

    /// Returns `(done, total)` for an active startup prebuild (`(0, 0)` when
    /// idle).
    #[must_use]
    pub fn progress(&self) -> (u32, u32) {
        let total = self.shared.pb_total.load(Ordering::Acquire);
        let done = if total > 0 { self.shared.pb_done.load(Ordering::Acquire) } else { 0 };
        (done, total)
    }

    /// Signals all worker threads to stop, joins them cleanly, and destroys
    /// any unclaimed completed pipelines when a destroy callback is installed.
    pub fn shutdown(&mut self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let mut st = match self.shared.mu.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let dropped = st.pending.len() as u32;
            st.stop = true;
            st.pending.clear();
            if dropped > 0 {
                let cur = self.shared.inflight.load(Ordering::Acquire);
                self.shared.inflight.store(cur.saturating_sub(dropped), Ordering::Release);
            }
            self.shared.cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        let (destroy_fn, leftover) = {
            let mut st = match self.shared.mu.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let destroy = st.destroy_fn.clone();
            let items: Vec<PipeDone> =
                if destroy.is_some() { st.done.drain(..).collect() } else { Vec::new() };
            if !items.is_empty() {
                self.shared.ready.store(0, Ordering::Release);
                self.shared.inflight.store(0, Ordering::Release);
            }
            (destroy, items)
        };
        if let Some(destroy) = destroy_fn {
            for done in leftover {
                if done.pipeline != vk::Pipeline::null() {
                    destroy(done.pipeline);
                }
            }
        }
    }

    fn spawn_workers(&mut self) {
        let count = thread::available_parallelism()
            .map_or(PIPE_WORKERS, |n| n.get().saturating_sub(2).clamp(PIPE_WORKERS, 4));
        for idx in 0..count {
            let shared = Arc::clone(&self.shared);
            let builder = Arc::clone(&self.builder);
            let name = format!("hle.pipe.{idx}");
            if let Ok(handle) = thread::Builder::new().name(name).spawn(move || {
                worker_loop(&shared, &builder);
            }) {
                self.workers.push(handle);
            }
        }
    }
}

impl Drop for PipeAsync {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(shared: &Shared, builder: &PipeBuildFn) {
    loop {
        let job = {
            let mut st = match shared.mu.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                if st.stop {
                    return;
                }
                let yielding = st.yield_fn.as_ref().is_some_and(|f| f());
                if !st.pending.is_empty() && !yielding {
                    break st.pending.pop_front();
                }
                if yielding {
                    let (g, _) = match shared.cv.wait_timeout(st, Duration::from_millis(2)) {
                        Ok(r) => r,
                        Err(p) => p.into_inner(),
                    };
                    st = g;
                } else {
                    st = match shared.cv.wait(st) {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                }
            }
        };

        let Some(QueuedJob { job, run, .. }) = job else {
            continue;
        };
        let (result, pipeline) = builder(&job.key_bytes, &job.vsh_tokens, false);
        let recipe = (result == PipeBuildResult::Ok).then_some(PipelineRecipe {
            key_hash: job.hash,
            key_bytes: job.key_bytes,
            vsh_hash: job.vsh_hash,
            vsh_tokens: job.vsh_tokens,
        });

        let orphan_destroy = {
            let mut st = match shared.mu.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if run != st.run {
                st.destroy_fn.clone()
            } else {
                st.done.push_back(PipeDone { hash: job.hash, pipeline, result, recipe });
                shared.ready.fetch_add(1, Ordering::AcqRel);
                None
            }
        };
        if let Some(destroy) = orphan_destroy
            && pipeline != vk::Pipeline::null()
        {
            destroy(pipeline);
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::Handle;

    use super::*;

    #[test]
    fn async_workers_and_prebuild_complete_and_join_cleanly() {
        let builder: PipeBuildFn = Arc::new(|key, _tok, cache_only| {
            if cache_only && key.first() == Some(&1) {
                return (PipeBuildResult::CompileRequired, vk::Pipeline::null());
            }
            let raw = u64::from(key.first().copied().unwrap_or(1)).max(1);
            (PipeBuildResult::Ok, vk::Pipeline::from_raw(raw))
        });

        let mut pa = PipeAsync::new(PipeOptions::from_mode(PipeMode::Async, true), true, builder);
        assert!(pa.is_async());
        assert!(!pa.is_hybrid());

        let recipes = vec![
            PipelineRecipe {
                key_hash: 10,
                key_bytes: vec![1, 2],
                vsh_hash: 0,
                vsh_tokens: Vec::new(),
            },
            PipelineRecipe {
                key_hash: 20,
                key_bytes: vec![2, 3],
                vsh_hash: 0,
                vsh_tokens: Vec::new(),
            },
        ];
        let built = pa.prebuild(&recipes, 16);
        assert_eq!(built.len(), 2);
        assert_eq!(pa.progress(), (0, 0));

        assert!(pa.queue(PipeJob {
            hash: 99,
            key_bytes: vec![7],
            vsh_hash: 0,
            vsh_tokens: Vec::new(),
        }));
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let done = loop {
            if let Some(d) = pa.take_done() {
                break d;
            }
            assert!(std::time::Instant::now() < deadline, "worker timed out");
            thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(done.hash, 99);
        assert_eq!(done.result, PipeBuildResult::Ok);
        assert_eq!(done.pipeline.as_raw(), 7);
        assert!(done.recipe.is_some());
        assert_eq!(pa.inflight(), 0);

        pa.shutdown();
    }

    #[test]
    fn hybrid_without_interpreters_falls_back_to_async() {
        let builder: PipeBuildFn =
            Arc::new(|_, _, _| (PipeBuildResult::Failed, vk::Pipeline::null()));
        let pa = PipeAsync::new(PipeOptions::from_mode(PipeMode::Hybrid, false), false, builder);
        assert_eq!(pa.mode(), PipeMode::Async);
        assert!(pa.is_async());
        assert!(!pa.is_hybrid());
    }

    #[test]
    fn abandon_destroys_orphaned_and_drained_pipelines() {
        use std::sync::Barrier;

        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let s_cb = Arc::clone(&started);
        let r_cb = Arc::clone(&release);

        let builder: PipeBuildFn = Arc::new(move |key, _tok, _cache_only| {
            if key == [42] {
                s_cb.wait();
                r_cb.wait();
            }
            (PipeBuildResult::Ok, vk::Pipeline::from_raw(u64::from(key[0])))
        });

        let destroyed = Arc::new(Mutex::new(Vec::<u64>::new()));
        let d_cb = Arc::clone(&destroyed);

        let mut pa = PipeAsync::new(PipeOptions::from_mode(PipeMode::Async, false), true, builder);
        pa.set_destroy_pipe(Some(Arc::new(move |p| {
            d_cb.lock().unwrap().push(p.as_raw());
        })));

        assert!(pa.queue(PipeJob {
            hash: 1,
            key_bytes: vec![42],
            vsh_hash: 0,
            vsh_tokens: Vec::new(),
        }));
        started.wait();
        // Abandon while job 42 is mid-build: its finished pipeline must be
        // routed to `destroy_pipe` instead of `done`.
        pa.abandon();
        release.wait();

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while destroyed.lock().unwrap().is_empty() {
            assert!(std::time::Instant::now() < deadline, "orphan destroy timed out");
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(*destroyed.lock().unwrap(), vec![42]);
        assert!(pa.drain_done().is_empty());

        pa.shutdown();
    }

    #[test]
    fn queue_ranked_orders_lowest_rank_first_and_hurry_promotes_to_front() {
        let hold = Arc::new(AtomicBool::new(true));
        let h_cb = Arc::clone(&hold);
        let order = Arc::new(Mutex::new(Vec::<u64>::new()));
        let o_cb = Arc::clone(&order);

        let builder: PipeBuildFn = Arc::new(move |key, _tok, _cache_only| {
            let id = u64::from(key[0]);
            o_cb.lock().unwrap().push(id);
            (PipeBuildResult::Ok, vk::Pipeline::from_raw(id))
        });

        let mut pa = PipeAsync::new(PipeOptions::from_mode(PipeMode::Async, false), true, builder);
        pa.set_yield(Some(Arc::new(move || h_cb.load(Ordering::Acquire))));

        // Queue jobs out of rank order while workers yield.
        assert!(pa.queue_ranked(
            PipeJob { hash: 100, key_bytes: vec![1], vsh_hash: 0, vsh_tokens: Vec::new() },
            500,
        ));
        assert!(pa.queue_ranked(
            PipeJob { hash: 200, key_bytes: vec![2], vsh_hash: 0, vsh_tokens: Vec::new() },
            10,
        ));
        assert!(pa.queue_ranked(
            PipeJob { hash: 300, key_bytes: vec![3], vsh_hash: 0, vsh_tokens: Vec::new() },
            10,
        ));
        assert!(pa.queue_ranked(
            PipeJob { hash: 400, key_bytes: vec![4], vsh_hash: 0, vsh_tokens: Vec::new() },
            900,
        ));

        // Promote hash 400 (rank 900) to the very front.
        pa.hurry(400);

        {
            let st = pa.shared.mu.lock().unwrap();
            let hashes: Vec<u64> = st.pending.iter().map(|q| q.job.hash).collect();
            assert_eq!(hashes, vec![400, 200, 300, 100]);
            assert_eq!(st.pending[0].rank, 0);
        }

        // Release workers and confirm all 4 complete cleanly.
        hold.store(false, Ordering::Release);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut taken = 0usize;
        while taken < 4 {
            if pa.take_done().is_some() {
                taken += 1;
            } else {
                assert!(std::time::Instant::now() < deadline, "ranked workers timed out");
                thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(order.lock().unwrap().len(), 4);
        pa.shutdown();
    }
}
