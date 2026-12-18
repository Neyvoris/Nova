//! A small persistent thread pool for latency-sensitive data-parallel loops.
//!
//! `run` hands out task indices to the calling thread and to the workers and
//! returns only after every task is done and every worker that joined the job
//! has left it, so the job may borrow from the caller's stack. A worker that
//! has not joined yet (asleep, or preempted by another program) is not waited
//! for: once the tasks are done the job is closed and a late worker skips it.
//! Idle workers spin briefly, then sleep.

use std::{
    cell::UnsafeCell,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Condvar, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

type Job = dyn Fn(usize, usize) + Sync;

/// How long an idle worker spins before it sleeps on the condition variable.
const SPIN_TIME: Duration = Duration::from_millis(2);

struct Shared {
    job: UnsafeCell<Option<&'static Job>>,
    tasks: AtomicUsize,
    next: AtomicUsize,
    epoch: AtomicUsize,
    /// Epoch a worker may still join, 0 once the job is closed.
    open: AtomicUsize,
    /// Tasks finished in the current job.
    done: AtomicUsize,
    /// Workers inside the current job.
    inside: AtomicUsize,
    sleepers: AtomicUsize,
    panicked: AtomicBool,
    stop: AtomicBool,
    lock: Mutex<()>,
    wake: Condvar,
    workers: usize,
}

// The job slot is written only by the thread inside `run` before the epoch
// is published, and read by workers only after they observe that epoch.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl Pool {
    /// `threads` counts the calling thread, so `Pool::new(1)` runs inline.
    pub fn new(threads: usize) -> Self {
        let workers = threads.max(1) - 1;
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(None),
            tasks: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            epoch: AtomicUsize::new(0),
            open: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            inside: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            lock: Mutex::new(()),
            wake: Condvar::new(),
            workers,
        });
        let handles = (1..=workers)
            .map(|id| {
                let shared = Arc::clone(&shared);
                thread::Builder::new()
                    .name(format!("nova-worker-{id}"))
                    .spawn(move || worker(&shared, id))
                    .expect("spawn Nova worker thread")
            })
            .collect();
        Self { shared, handles }
    }

    /// Default size: the physical cores that memory-bound loops can use.
    pub fn default_threads() -> usize {
        if let Some(n) = std::env::var("NOVA_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            return n.clamp(1, 64);
        }
        let logical = thread::available_parallelism().map_or(4, |n| n.get());
        // 2026-12-08: 10 threads (i7-12700KF, 20 logical) decode 21.25 tok/s vs
        // 20.6-20.9 with 8 and 21.19 with 12; prefill unchanged.
        (logical / 2).clamp(1, 12)
    }

    /// Total threads that execute tasks, including the caller.
    pub fn threads(&self) -> usize {
        self.shared.workers + 1
    }

    /// Run `job(task, thread)` for every task in `0..tasks`. `thread` is in
    /// `0..self.threads()` and is 0 for the caller.
    pub fn run<'a>(&self, tasks: usize, job: &'a (dyn Fn(usize, usize) + Sync + 'a)) {
        if tasks == 0 {
            return;
        }
        let shared = &*self.shared;
        if shared.workers == 0 || tasks == 1 {
            for task in 0..tasks {
                job(task, 0);
            }
            return;
        }
        // SAFETY: the reference is cleared below, after every worker has
        // reported that it finished this epoch and dropped its copy.
        unsafe {
            *shared.job.get() = Some(std::mem::transmute::<
                &'a (dyn Fn(usize, usize) + Sync + 'a),
                &'static Job,
            >(job));
        }
        shared.tasks.store(tasks, Ordering::Relaxed);
        shared.next.store(0, Ordering::Relaxed);
        shared.done.store(0, Ordering::Relaxed);
        let epoch = shared.epoch.load(Ordering::Relaxed).wrapping_add(1).max(1);
        shared.open.store(epoch, Ordering::SeqCst);
        shared.epoch.store(epoch, Ordering::SeqCst);
        if shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            shared.wake.notify_all();
        }
        let mut own = Ok(());
        loop {
            let task = shared.next.fetch_add(1, Ordering::Relaxed);
            if task >= tasks {
                break;
            }
            let result = catch_unwind(AssertUnwindSafe(|| job(task, 0)));
            shared.done.fetch_add(1, Ordering::Release);
            if let Err(payload) = result {
                // Workers finish the remaining tasks.
                own = Err(payload);
                break;
            }
        }
        while shared.done.load(Ordering::Acquire) < tasks {
            std::hint::spin_loop();
        }
        // Close the job, then wait for the workers that joined it to leave.
        shared.open.store(0, Ordering::SeqCst);
        while shared.inside.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
        unsafe {
            *shared.job.get() = None;
        }
        let worker_panicked = shared.panicked.swap(false, Ordering::Relaxed);
        if let Err(payload) = own {
            resume_unwind(payload);
        }
        if worker_panicked {
            panic!("a Nova worker task panicked");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            let _guard = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker(shared: &Shared, id: usize) {
    let mut seen = 0;
    loop {
        let mut idle_since = Instant::now();
        let mut spins = 0_u32;
        loop {
            let epoch = shared.epoch.load(Ordering::Acquire);
            if epoch != seen {
                seen = epoch;
                break;
            }
            if shared.stop.load(Ordering::Relaxed) {
                return;
            }
            spins = spins.wrapping_add(1);
            if spins % 256 != 0 || idle_since.elapsed() < SPIN_TIME {
                std::hint::spin_loop();
                continue;
            }
            let guard = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            shared.sleepers.fetch_add(1, Ordering::SeqCst);
            if shared.epoch.load(Ordering::SeqCst) == seen && !shared.stop.load(Ordering::SeqCst)
            {
                let _ = shared
                    .wake
                    .wait_timeout(guard, Duration::from_millis(50))
                    .unwrap_or_else(|e| e.into_inner());
            }
            shared.sleepers.fetch_sub(1, Ordering::SeqCst);
            idle_since = Instant::now();
        }
        // Join only while the job is still open; `run` waits for every worker
        // counted in `inside` before it clears the job.
        shared.inside.fetch_add(1, Ordering::SeqCst);
        if shared.open.load(Ordering::SeqCst) != seen {
            shared.inside.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        // SAFETY: published before the epoch this worker just observed, and
        // kept until this worker leaves `inside`.
        let job = unsafe { *shared.job.get() }.expect("published job");
        let tasks = shared.tasks.load(Ordering::Relaxed);
        loop {
            let task = shared.next.fetch_add(1, Ordering::Relaxed);
            if task >= tasks {
                break;
            }
            if catch_unwind(AssertUnwindSafe(|| job(task, id))).is_err() {
                shared.panicked.store(true, Ordering::Relaxed);
            }
            shared.done.fetch_add(1, Ordering::Release);
        }
        shared.inside.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A raw pointer that tasks may share when each task writes disjoint indices.
#[derive(Clone, Copy)]
pub(crate) struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// Use this method inside closures so they capture the whole wrapper.
    #[inline(always)]
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once_and_borrows_are_released() {
        let pool = Pool::new(4);
        for round in 0..200 {
            let hits: Vec<AtomicUsize> = (0..97).map(|_| AtomicUsize::new(0)).collect();
            pool.run(hits.len(), &|task, thread| {
                assert!(thread < 4);
                hits[task].fetch_add(round + 1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == round + 1));
        }
    }

    #[test]
    fn a_slow_worker_only_delays_its_own_task_and_late_workers_skip_closed_jobs() {
        let pool = Pool::new(4);
        let total = AtomicUsize::new(0);
        for round in 0..300 {
            let hits: Vec<AtomicUsize> = (0..(round % 13)).map(|_| AtomicUsize::new(0)).collect();
            pool.run(hits.len(), &|task, thread| {
                if thread == 2 && round % 50 == 0 {
                    std::thread::sleep(Duration::from_millis(5));
                }
                hits[task].fetch_add(1, Ordering::Relaxed);
                total.fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}");
        }
        assert_eq!(total.load(Ordering::Relaxed), (0..300).map(|r| r % 13).sum::<usize>());
    }

    #[test]
    fn worker_panic_is_reported_to_the_caller() {
        let pool = Pool::new(3);
        let result = catch_unwind(AssertUnwindSafe(|| {
            pool.run(64, &|task, _| assert!(task != 40));
        }));
        assert!(result.is_err());
        let count = AtomicUsize::new(0);
        pool.run(10, &|_, _| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 10);
    }
}
