//! RAM tier for routed experts and their multithreaded CPU evaluation.
//!
//! Every routed matrix of the checked profile has the same size (272 pages),
//! so the store is a slab of fixed slots, one slot per (block, expert).
//! Misses are read with unbuffered positional reads straight into the slot,
//! in parallel, one file handle per pool thread. Unbuffered reads keep the
//! Windows file cache from holding a second copy of the same bytes.
//! Replacement is GCLOCK: hits raise a small counter, the clock hand lowers it.

use super::exp;
use crate::{
    gguf::{ModelFile, Tensor},
    pool::{Pool, SyncPtr},
    q8,
};
use std::{
    alloc::{self, Layout},
    collections::VecDeque,
    fs::File,
    io,
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc, Condvar, Mutex,
    },
    thread,
};

const PAGE: usize = 4096;
const WIDTH: usize = exp::EMBEDDING_WIDTH as usize;
const MIDDLE: usize = exp::EXPERT_WIDTH as usize;
const EXPERTS: usize = exp::EXPERT_COUNT as usize;
const BLOCKS: usize = exp::BLOCK_COUNT as usize;
/// Bytes of one routed gate, up or down matrix.
pub(super) const MATRIX_BYTES: usize = MIDDLE * WIDTH / q8::BLOCK_ELEMS * q8::BLOCK_BYTES;
const WINDOW: usize = MATRIX_BYTES + PAGE;
const SLOT_BYTES: usize = 3 * WINDOW;
const NONE: u32 = u32::MAX;
/// At most this many slots wait for a VRAM upload at once.
const VICTIM_QUEUE: usize = 64;
/// Clock score ceiling (NOVA_EXPERT_SCORE_MAX). Replaying recorded routing
/// traces: a ceiling of 15 misses 16-20% more than LRU (experts of the last
/// topic survive many hand turns); 2 is within 1% of LRU.
fn max_score() -> u8 {
    static MAX: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("NOVA_EXPERT_SCORE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 15)
    })
}
const MIB: usize = 1024 * 1024;
/// Default parallel reads per matrix on a miss (NOVA_READ_PIECES overrides).
const READ_PIECES: usize = 1;

/// Pointers to the gate, up and down matrices of one expert.
#[derive(Clone, Copy)]
pub(super) struct Matrices(pub [*const u8; 3]);
// Read-only pointers into the slab, valid while the store is not mutated.
unsafe impl Send for Matrices {}
unsafe impl Sync for Matrices {}

#[derive(Default, Clone, Copy, Debug)]
pub struct ExpertStoreStats {
    pub capacity_experts: usize,
    pub resident_experts: usize,
    pub hits: u64,
    pub misses: u64,
    pub read_bytes: u64,
    /// Experts queued by `prefetch`, and those later used by `acquire`.
    pub prefetched: u64,
    pub prefetch_used: u64,
    /// Slots parked because free RAM was low (not usable right now).
    pub parked_slots: usize,
    /// Demand reads that found their expert queued as a prefetch and moved
    /// those jobs to the front of the I/O queue.
    pub promoted_prefetches: u64,
    /// Demand misses / pending prefetches the CPU had to block on.
    pub blocking_waits: u64,
    /// Deepest background I/O queue seen (jobs).
    pub max_queue_jobs: usize,
    /// Round 9: VRAM-resident experts kept in RAM as score-0 shadows.
    pub shadows: u64,
}

struct Slot {
    key: u32,
    score: u8,
    pinned: u64,
    prefetched: bool,
    /// Bumped whenever the slot is given to another expert.
    generation: u32,
    /// Handed back to the OS because RAM ran low (see `balance`); never used.
    parked: bool,
    /// Its pages hold RAM (it was filled since the last discard). Used by
    /// `balance` to count only never-filled empty slots as future RAM use.
    committed: bool,
    /// Hits since this expert was loaded (VRAM victim admission).
    hits: u16,
    /// Queued to move to VRAM instead of being evicted (see `take_victims`).
    victim: bool,
}

/// One page-aligned read into the slab, run by a background I/O thread.
struct IoJob {
    slot: u32,
    /// A speculative read (prefetch / hot preload), not a demand miss.
    prefetch: bool,
    file_offset: u64,
    slab_offset: usize,
    len: usize,
    need: usize,
}

struct IoShared {
    queue: Mutex<(VecDeque<IoJob>, bool)>,
    wake: Condvar,
    /// Outstanding jobs per slot; a slot is readable when this is zero.
    pending: Vec<AtomicU32>,
    failed: Vec<AtomicBool>,
    /// Round 8: prefetch reads running now, and the cap (0 = no cap).
    /// Demand reads are never capped, so a miss waits behind at most
    /// `prefetch_cap` speculative reads instead of a full SSD queue.
    prefetch_running: AtomicU32,
    prefetch_cap: u32,
}

pub(super) struct ExpertStore {
    base: NonNull<u8>,
    layout: Layout,
    slots: Vec<Slot>,
    map: Vec<u32>,
    /// Decayed use counts of every (block, expert), GPU-resident ones included;
    /// the hottest are saved to disk and read back at the next start.
    usage: Vec<u32>,
    free: Vec<u32>,
    hand: usize,
    /// Prompt sweeps replace only slots in `stream`, in FIFO order, so the
    /// rest of the slab survives from one prompt to the next.
    sweep: bool,
    stream: std::ops::Range<usize>,
    stream_hand: usize,
    /// Slots below this index are page-locked (DMA without blocking).
    pinned_slots: usize,
    files: Vec<File>,
    /// File offsets of the gate, up and down tensors of every block.
    tensors: Vec<[u64; 3]>,
    call: u64,
    pieces: usize,
    io: Arc<IoShared>,
    io_threads: Vec<thread::JoinHandle<()>>,
    stats: ExpertStoreStats,
    /// The slab is sized from the free RAM at start. When other programs need
    /// that RAM later, slots are parked (their pages discarded) instead of
    /// letting Windows page the engine out; they come back when RAM frees up.
    parked: Vec<u32>,
    shed: bool,
    /// Last free-RAM check (see `balance`).
    checked: std::time::Instant,
    /// NOVA_VRAM_VICTIM: experts with at least this many hits go to VRAM
    /// instead of being evicted (0 = off).
    victim_admit: u16,
    victims: Vec<(u32, u32)>,
}

// The slab is owned exclusively; pointers handed out are only read while
// the store is not mutated. I/O threads write only slots with pending jobs.
unsafe impl Send for ExpertStore {}

impl Drop for ExpertStore {
    fn drop(&mut self) {
        {
            let mut queue = self.io.queue.lock().unwrap_or_else(|e| e.into_inner());
            queue.0.clear();
            queue.1 = true;
        }
        self.io.wake.notify_all();
        for handle in self.io_threads.drain(..) {
            let _ = handle.join();
        }
        unsafe { alloc::dealloc(self.base.as_ptr(), self.layout) };
    }
}

fn io_worker(io: &IoShared, file: &File, base: SyncPtr<u8>) {
    loop {
        let job = {
            let mut queue = io.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if queue.1 {
                    return;
                }
                // Demand jobs sit at the front; a prefetch is taken only
                // while fewer than `prefetch_cap` prefetches are running.
                let take = match queue.0.front() {
                    Some(job) if !job.prefetch => true,
                    Some(_) => {
                        io.prefetch_cap == 0
                            || io.prefetch_running.load(Ordering::Relaxed) < io.prefetch_cap
                    }
                    None => false,
                };
                if take {
                    let job = queue.0.pop_front().expect("front checked");
                    if job.prefetch {
                        io.prefetch_running.fetch_add(1, Ordering::Relaxed);
                    }
                    break job;
                }
                queue = io.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        };
        // SAFETY: the job owns this page range of a slot until `pending` drops.
        let window = unsafe { std::slice::from_raw_parts_mut(base.get().add(job.slab_offset), job.len) };
        if read_window(file, job.file_offset, window, job.need).is_err() {
            io.failed[job.slot as usize].store(true, Ordering::Relaxed);
        }
        io.pending[job.slot as usize].fetch_sub(1, Ordering::Release);
        if job.prefetch {
            // Decrement under the lock so a worker cannot miss this wakeup.
            let _queue = io.queue.lock().unwrap_or_else(|e| e.into_inner());
            io.prefetch_running.fetch_sub(1, Ordering::Relaxed);
            io.wake.notify_one();
        }
    }
}

impl ExpertStore {
    pub(super) fn new(model: &ModelFile, pool: &Pool, budget_bytes: usize) -> io::Result<Self> {
        let mut tensors = Vec::with_capacity(BLOCKS);
        for block in 0..BLOCKS {
            let offset = |name: &str| -> io::Result<u64> {
                let tensor = model
                    .tensors
                    .get(&format!("blk.{block}.{name}"))
                    .ok_or_else(|| invalid("missing routed expert tensor"))?;
                check_tensor(tensor)?;
                Ok(tensor.offset)
            };
            tensors.push([
                offset("ffn_gate_exps.weight")?,
                offset("ffn_up_exps.weight")?,
                offset("ffn_down_exps.weight")?,
            ]);
        }
        let count = (budget_bytes / SLOT_BYTES).clamp(EXPERTS / 8, BLOCKS * EXPERTS);
        let layout = Layout::from_size_align(count * SLOT_BYTES, PAGE).map_err(io::Error::other)?;
        // SAFETY: non-zero size. Pages are committed lazily by the OS.
        let base = NonNull::new(unsafe { alloc::alloc(layout) })
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "expert RAM tier"))?;
        let files = (0..pool.threads())
            .map(|_| open_unbuffered(model))
            .collect::<io::Result<Vec<_>>>();
        let files = match files {
            Ok(files) => files,
            Err(error) => {
                unsafe { alloc::dealloc(base.as_ptr(), layout) };
                return Err(error);
            }
        };
        let io = Arc::new(IoShared {
            queue: Mutex::new((VecDeque::new(), false)),
            wake: Condvar::new(),
            pending: (0..count).map(|_| AtomicU32::new(0)).collect(),
            failed: (0..count).map(|_| AtomicBool::new(false)).collect(),
            prefetch_running: AtomicU32::new(0),
            prefetch_cap: std::env::var("NOVA_PREFETCH_INFLIGHT")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(3),
        });
        let io_count = std::env::var("NOVA_IO_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, 32);
        let mut io_threads = Vec::with_capacity(io_count);
        for index in 0..io_count {
            let file = match open_unbuffered(model) {
                Ok(file) => file,
                Err(error) => {
                    let mut store_io = io.queue.lock().unwrap_or_else(|e| e.into_inner());
                    store_io.1 = true;
                    drop(store_io);
                    io.wake.notify_all();
                    for handle in io_threads {
                        let _ = thread::JoinHandle::join(handle);
                    }
                    unsafe { alloc::dealloc(base.as_ptr(), layout) };
                    return Err(error);
                }
            };
            let shared = Arc::clone(&io);
            let slab = SyncPtr(base.as_ptr());
            io_threads.push(
                thread::Builder::new()
                    .name(format!("nova-io-{index}"))
                    .spawn(move || io_worker(&shared, &file, slab))
                    .map_err(io::Error::other)?,
            );
        }
        let stream = {
            let ring = std::env::var("NOVA_SWEEP_SLOTS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(3 * EXPERTS);
            // At the slab end by default; NOVA_SWEEP_FRONT=1 puts it at the
            // page-locked start (async DMA, but measured slower overall).
            if ring > 0 && count > ring + EXPERTS {
                if std::env::var_os("NOVA_SWEEP_FRONT").is_none() {
                    count - ring..count
                } else {
                    0..ring
                }
            } else {
                0..0
            }
        };
        Ok(Self {
            base,
            layout,
            slots: (0..count)
                .map(|_| Slot {
                    key: NONE,
                    score: 0,
                    pinned: 0,
                    prefetched: false,
                    generation: 0,
                    parked: false,
                    committed: false,
                    hits: 0,
                    victim: false,
                })
                .collect(),
            map: vec![NONE; BLOCKS * EXPERTS],
            usage: vec![0; BLOCKS * EXPERTS],
            free: {
                // Hand out the sweep ring last, so the first prompt fills the
                // static part (early layers, which nothing prefetches) first.
                let mut free: Vec<u32> = (0..count as u32)
                    .filter(|slot| !stream.contains(&(*slot as usize)))
                    .rev()
                    .collect();
                free.splice(0..0, stream.clone().rev().map(|slot| slot as u32));
                free
            },
            hand: 0,
            sweep: false,
            stream,
            stream_hand: 0,
            pinned_slots: 0,
            files,
            tensors,
            call: 0,
            pieces: std::env::var("NOVA_READ_PIECES")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(READ_PIECES)
                .clamp(1, 16),
            io,
            io_threads,
            stats: ExpertStoreStats {
                capacity_experts: count,
                ..Default::default()
            },
            parked: Vec::new(),
            shed: std::env::var("NOVA_RAM_SHED").map_or(true, |value| value != "0"),
            checked: std::time::Instant::now(),
            victim_admit: std::env::var("NOVA_VRAM_VICTIM")
                .ok()
                .and_then(|v| v.parse::<u16>().ok())
                .unwrap_or(0),
            victims: Vec::new(),
        })
    }

    /// Keep free RAM between `SHED_BELOW` and `RESTORE_ABOVE`: park slab slots
    /// when other programs need memory, give them back when it frees up.
    /// Checked at most every 20 ms from acquire and prefetch (GlobalMemoryStatusEx takes microseconds).
    fn balance(&mut self) {
        // Time-based: a grouped prefill makes only ~40 acquires per prompt
        // (a count-based check almost never ran there), decode makes thousands.
        if !self.shed || self.checked.elapsed() < BALANCE_EVERY {
            return;
        }
        self.checked = std::time::Instant::now();
        let Some(free) = available_memory() else {
            return;
        };
        // Empty pageable slots will take RAM as soon as they are filled (a
        // prefetch claims ~500 at once and fills them in the background), so
        // judge growth by the free RAM left once they are all in use.
        let pinned_slots = self.pinned_slots;
        let slots = &self.slots;
        let future = self
            .free
            .iter()
            .filter(|&&slot| slot as usize >= pinned_slots && !slots[slot as usize].committed)
            .count()
            * SLOT_BYTES;
        let projected = free.saturating_sub(future);
        if projected < grow_stop() && free >= SHED_BELOW && future > 0 {
            // Stop growing before RAM gets tight: park still-empty slots (no
            // data to lose, nothing to re-read). Letting the slab fill to ~1 GB
            // free made Windows trim the engine and forced a big shed of cached
            // experts, which cost a whole slow prompt (~135 vs ~350 tok/s).
            let parked = self.park_empty((grow_stop() - projected).div_ceil(SLOT_BYTES));
            if parked >= 32 {
                eprintln!(
                    "expert RAM: growth stopped, parked {parked} empty slots ({} MiB), free RAM {} MiB, {} parked",
                    parked * SLOT_BYTES / MIB,
                    free / MIB,
                    self.parked.len()
                );
            }
        } else if free < SHED_BELOW {
            let want = (SHED_TARGET - free).div_ceil(SLOT_BYTES);
            let parked = self.park(want);
            if parked > 0 {
                eprintln!(
                    "expert RAM: parked {parked} slots ({} MiB), free RAM was {} MiB, {} parked",
                    parked * SLOT_BYTES / MIB,
                    free / MIB,
                    self.parked.len()
                );
            }
        } else if projected > RESTORE_ABOVE && !self.parked.is_empty() {
            // Same projection as above, so a restore never triggers a re-park.
            let count = ((projected - RESTORE_KEEP) / SLOT_BYTES).min(self.parked.len());
            for _ in 0..count {
                if let Some(slot) = self.parked.pop() {
                    self.slots[slot as usize].parked = false;
                    self.free.push(slot);
                }
            }
            eprintln!(
                "expert RAM: restored {count} slots, free RAM {} MiB, {} parked",
                free / MIB,
                self.parked.len()
            );
        }
    }

    /// Park up to `want` empty movable slots (no cached expert is dropped).
    fn park_empty(&mut self, want: usize) -> usize {
        let pinned_slots = self.pinned_slots;
        let stream = self.stream.clone();
        let mut chosen: Vec<u32> = Vec::new();
        let mut index = 0;
        while index < self.free.len() && chosen.len() < want {
            let slot = self.free[index] as usize;
            if slot >= pinned_slots && !stream.contains(&slot) {
                chosen.push(self.free.swap_remove(index));
            } else {
                index += 1;
            }
        }
        for &slot in &chosen {
            self.slots[slot as usize].parked = true;
            self.slots[slot as usize].committed = false;
            // SAFETY: an empty slot of the slab; nothing reads it while parked.
            unsafe { discard(self.base.as_ptr().add(slot as usize * SLOT_BYTES), SLOT_BYTES) };
        }
        let count = chosen.len();
        self.parked.extend(chosen);
        count
    }

    /// Park up to `want` unlocked slots: empty ones first, then the coldest.
    /// Locked (DMA) slots, the sweep ring and slots in use are never parked,
    /// and at least a quarter of the slab stays usable.
    fn park(&mut self, want: usize) -> usize {
        let keep = (self.slots.len() / 4).max(EXPERTS / 8);
        let room = self.slots.len().saturating_sub(keep + self.parked.len());
        let want = want.min(room);
        let mut chosen: Vec<u32> = Vec::with_capacity(want);
        let pinned_slots = self.pinned_slots;
        let stream = self.stream.clone();
        let movable = |slot: usize| slot >= pinned_slots && !stream.contains(&slot);
        // Empty slots first: parking them only drops the pages already touched.
        let mut index = 0;
        while index < self.free.len() && chosen.len() < want {
            let slot = self.free[index] as usize;
            if movable(slot) {
                chosen.push(self.free.swap_remove(index));
            } else {
                index += 1;
            }
        }
        for pass in 0..2 {
            for slot in (pinned_slots..self.slots.len()).rev() {
                if chosen.len() >= want {
                    break;
                }
                let entry = &self.slots[slot];
                if entry.parked
                    || entry.key == NONE
                    || !movable(slot)
                    || entry.pinned == self.call
                    || (pass == 0 && entry.score > 0)
                    || self.io.pending[slot].load(Ordering::Acquire) != 0
                {
                    continue;
                }
                self.map[entry.key as usize] = NONE;
                let entry = &mut self.slots[slot];
                entry.key = NONE;
                entry.score = 0;
                entry.prefetched = false;
                entry.generation = entry.generation.wrapping_add(1);
                chosen.push(slot as u32);
            }
        }
        for &slot in &chosen {
            self.slots[slot as usize].parked = true;
            self.slots[slot as usize].committed = false;
            // SAFETY: a whole slot of the slab; nothing reads it while parked,
            // and every reuse overwrites what it reads.
            unsafe { discard(self.base.as_ptr().add(slot as usize * SLOT_BYTES), SLOT_BYTES) };
        }
        let count = chosen.len();
        self.parked.extend(chosen);
        count
    }

    /// Default budget: available physical memory minus a reserve for the OS
    /// and the rest of the process, overridable with NOVA_EXPERT_CACHE_MIB.
    pub(super) fn default_budget() -> usize {
        if let Some(mib) = std::env::var("NOVA_EXPERT_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            return mib * MIB;
        }
        available_memory()
            .map_or(4096 * MIB, |free| free.saturating_sub(RAM_RESERVE_BYTES))
            .max(256 * MIB)
    }

    pub(super) fn stats(&self) -> ExpertStoreStats {
        ExpertStoreStats {
            resident_experts: self.slots.len() - self.free.len() - self.parked.len(),
            parked_slots: self.parked.len(),
            ..self.stats
        }
    }

    /// Move queued (not yet started) read jobs of `slot` to the front of the
    /// I/O queue: a prefetch that is needed now becomes a demand read.
    fn promote_queued(&mut self, slot: u32) {
        if !promote_prefetch() {
            return;
        }
        let mut queue = self.io.queue.lock().unwrap_or_else(|e| e.into_inner());
        if queue.0.is_empty() {
            return;
        }
        let mut mine = Vec::new();
        let mut index = 0;
        while index < queue.0.len() {
            if queue.0[index].slot == slot {
                // `remove` keeps the order of the other jobs.
                if let Some(job) = queue.0.remove(index) {
                    mine.push(job);
                }
            } else {
                index += 1;
            }
        }
        if mine.is_empty() {
            return;
        }
        for mut job in mine.into_iter().rev() {
            // Needed now: a demand read, not subject to the prefetch cap.
            job.prefetch = false;
            queue.0.push_front(job);
        }
        drop(queue);
        self.stats.promoted_prefetches += 1;
    }

    /// True once `slot` (from `acquire_overlapped`'s `loading`) is readable.
    /// A failed background read is retried here synchronously, once.
    pub(super) fn poll_loaded(&mut self, block: u32, expert: usize, slot: u32) -> io::Result<bool> {
        if self.io.pending[slot as usize].load(Ordering::Acquire) != 0 {
            return Ok(false);
        }
        if self.io.failed[slot as usize].swap(false, Ordering::Relaxed) {
            self.read_slot_sync(block, expert, slot)?;
        }
        Ok(true)
    }

    fn read_slot_sync(&mut self, block: u32, expert: usize, slot: u32) -> io::Result<()> {
        for matrix in 0..3 {
            let offset = self.tensors[block as usize][matrix] + (expert * MATRIX_BYTES) as u64;
            let aligned = offset & !(PAGE as u64 - 1);
            let need = (offset - aligned) as usize + MATRIX_BYTES;
            // SAFETY: the slot is owned by this call (pinned to it, no pending jobs).
            let window = unsafe {
                std::slice::from_raw_parts_mut(
                    self.base.as_ptr().add(slot as usize * SLOT_BYTES + matrix * WINDOW),
                    need.div_ceil(PAGE) * PAGE,
                )
            };
            read_window(&self.files[0], aligned, window, need)?;
        }
        Ok(())
    }

    /// After a failed load: wait until no background job writes any of the
    /// `loading` slots any more, then forget their experts and free them.
    /// (Freeing a slot with a job still running would let the next miss reuse
    /// memory that an I/O thread is still writing.)
    pub(super) fn abandon_loading(&mut self, loading: &[(usize, u32)]) {
        for &(_, slot) in loading {
            let pending = &self.io.pending[slot as usize];
            while pending.load(Ordering::Acquire) != 0 {
                thread::yield_now();
            }
        }
        for &(_, slot) in loading {
            self.io.failed[slot as usize].store(false, Ordering::Relaxed);
            let entry = &mut self.slots[slot as usize];
            if entry.key == NONE {
                continue;
            }
            self.map[entry.key as usize] = NONE;
            entry.key = NONE;
            entry.score = 0;
            entry.prefetched = false;
            entry.generation = entry.generation.wrapping_add(1);
            self.free.push(slot);
        }
    }

    /// The slab cut into slot-aligned pieces of about `bytes`, for
    /// page-locking it for GPU DMA (an expert never spans two pieces).
    pub(super) fn slab_pieces(&self, bytes: usize) -> Vec<(*mut u8, usize)> {
        let per = (bytes / SLOT_BYTES).max(1);
        (0..self.slots.len())
            .step_by(per)
            .map(|first| {
                let count = per.min(self.slots.len() - first);
                // SAFETY: within the slab allocation.
                let at = unsafe { self.base.as_ptr().add(first * SLOT_BYTES) };
                (at, count * SLOT_BYTES)
            })
            .collect()
    }

    /// The first `pieces` of `slab_pieces(piece_bytes)` are page-locked.
    pub(super) fn set_pinned_pieces(&mut self, pieces: usize, piece_bytes: usize) {
        let per = (piece_bytes / SLOT_BYTES).max(1);
        self.pinned_slots = (pieces * per).min(self.slots.len());
    }

    pub(super) fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Prompt-sweep replacement on or off (see `stream`).
    pub(super) fn set_sweep(&mut self, on: bool) {
        self.sweep = on && !self.stream.is_empty();
    }

    /// Make the experts of `block` resident and return their matrices in order.
    /// The pointers stay valid until the next call that mutates the store.
    pub(super) fn acquire(
        &mut self,
        pool: &Pool,
        block: u32,
        experts: &[usize],
        out: &mut Vec<Matrices>,
    ) -> io::Result<()> {
        self.call += 1;
        self.balance();
        let block = block as usize;
        let mut loads: Vec<(u32, usize)> = Vec::new();
        out.clear();
        for &expert in experts {
            let key = block * EXPERTS + expert;
            let slot = match self.map[key] {
                NONE => {
                    let slot = self.victim();
                    let entry = &mut self.slots[slot as usize];
                    if entry.key != NONE {
                        self.map[entry.key as usize] = NONE;
                    }
                    entry.key = key as u32;
                    entry.hits = 0;
                    entry.score = 1;
                    entry.generation = entry.generation.wrapping_add(1);
                    entry.prefetched = false;
                    entry.committed = true;
                    self.map[key] = slot;
                    loads.push((slot, expert));
                    self.stats.misses += 1;
                    slot
                }
                slot => {
                    let entry = &mut self.slots[slot as usize];
                    entry.score = (entry.score + 1).min(max_score());
                    entry.hits = entry.hits.saturating_add(1);
                    if std::mem::take(&mut entry.prefetched) {
                        self.stats.prefetch_used += 1;
                    }
                    self.stats.hits += 1;
                    // A background read may still be filling this slot.
                    if self.io.pending[slot as usize].load(Ordering::Acquire) != 0 {
                        self.promote_queued(slot);
                        self.stats.blocking_waits += 1;
                    }
                    let pending = &self.io.pending[slot as usize];
                    while pending.load(Ordering::Acquire) != 0 {
                        std::hint::spin_loop();
                        thread::yield_now();
                    }
                    if self.io.failed[slot as usize].swap(false, Ordering::Relaxed) {
                        loads.push((slot, expert));
                    }
                    slot
                }
            };
            self.slots[slot as usize].pinned = self.call;
            out.push(self.matrices(block, slot));
        }
        if loads.is_empty() {
            return Ok(());
        }

        let failure = Mutex::new(None);
        let base = SyncPtr(self.base.as_ptr());
        let files = &self.files;
        let tensors = &self.tensors[block];
        // Split each matrix into page-aligned pieces so the SSD sees a deep queue.
        let pieces = self.pieces;
        pool.run(loads.len() * 3 * pieces, &|task, thread| {
            let piece = task % pieces;
            let (slot, expert) = loads[task / pieces / 3];
            let matrix = task / pieces % 3;
            let offset = tensors[matrix] + (expert * MATRIX_BYTES) as u64;
            let aligned = offset & !(PAGE as u64 - 1);
            let need = (offset - aligned) as usize + MATRIX_BYTES;
            let pages = need.div_ceil(PAGE);
            let first = pages * piece / pieces;
            let last = pages * (piece + 1) / pieces;
            if first == last {
                return;
            }
            let start = first * PAGE;
            let end = (last * PAGE).min(need);
            // SAFETY: each task owns a disjoint page range of one slot window.
            let window = unsafe {
                std::slice::from_raw_parts_mut(
                    base.get()
                        .add(slot as usize * SLOT_BYTES + matrix * WINDOW + start),
                    (last - first) * PAGE,
                )
            };
            if let Err(error) = read_window(&files[thread], aligned + start as u64, window, end - start) {
                *failure.lock().unwrap_or_else(|e| e.into_inner()) = Some(error);
            }
        });
        if let Some(error) = failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
            for &(slot, _) in &loads {
                let entry = &mut self.slots[slot as usize];
                self.map[entry.key as usize] = NONE;
                entry.key = NONE;
                entry.score = 0;
                entry.generation = entry.generation.wrapping_add(1);
                self.free.push(slot);
            }
            return Err(error);
        }
        self.stats.read_bytes += (loads.len() * 3 * MATRIX_BYTES) as u64;
        Ok(())
    }

    /// Like `acquire`, but missing experts are read by the background I/O
    /// threads, ahead of any prefetch, so the caller can compute the experts
    /// already in RAM meanwhile. `loading` gets (index in `out`, slot) of the
    /// experts still being read; call `wait_loaded` before touching those.
    pub(super) fn acquire_overlapped(
        &mut self,
        block: u32,
        experts: &[usize],
        out: &mut Vec<Matrices>,
        loading: &mut Vec<(usize, u32)>,
    ) {
        self.call += 1;
        self.balance();
        let block = block as usize;
        out.clear();
        loading.clear();
        let mut jobs = Vec::new();
        for (index, &expert) in experts.iter().enumerate() {
            let key = block * EXPERTS + expert;
            let slot = match self.map[key] {
                NONE => {
                    let slot = self.victim();
                    let entry = &mut self.slots[slot as usize];
                    if entry.key != NONE {
                        self.map[entry.key as usize] = NONE;
                    }
                    entry.key = key as u32;
                    entry.hits = 0;
                    entry.score = 1;
                    entry.generation = entry.generation.wrapping_add(1);
                    entry.prefetched = false;
                    entry.committed = true;
                    self.map[key] = slot;
                    self.stats.misses += 1;
                    self.stats.read_bytes += (3 * MATRIX_BYTES) as u64;
                    self.queue_reads(block, expert, slot, &mut jobs);
                    loading.push((index, slot));
                    slot
                }
                slot => {
                    let entry = &mut self.slots[slot as usize];
                    entry.score = (entry.score + 1).min(max_score());
                    entry.hits = entry.hits.saturating_add(1);
                    if std::mem::take(&mut entry.prefetched) {
                        self.stats.prefetch_used += 1;
                    }
                    self.stats.hits += 1;
                    if self.io.failed[slot as usize].swap(false, Ordering::Relaxed) {
                        self.queue_reads(block, expert, slot, &mut jobs);
                        loading.push((index, slot));
                    } else if self.io.pending[slot as usize].load(Ordering::Acquire) != 0 {
                        // A prefetch is still filling it: needed now, so its
                        // queued jobs move ahead of the other prefetches.
                        self.promote_queued(slot);
                        loading.push((index, slot));
                    }
                    slot
                }
            };
            self.slots[slot as usize].pinned = self.call;
            out.push(self.matrices(block, slot));
        }
        if !jobs.is_empty() {
            let mut queue = self.io.queue.lock().unwrap_or_else(|e| e.into_inner());
            // Front of the queue: these are needed now, prefetches can wait.
            for job in jobs.into_iter().rev() {
                queue.0.push_front(job);
            }
            self.stats.max_queue_jobs = self.stats.max_queue_jobs.max(queue.0.len());
            drop(queue);
            self.io.wake.notify_all();
        }
    }

    /// Wait until the slots from `acquire_overlapped` are filled. A failed
    /// background read is retried here once before giving up.
    pub(super) fn wait_loaded(&mut self, block: u32, experts: &[usize], loading: &[(usize, u32)]) -> io::Result<()> {
        for &(index, slot) in loading {
            let pending = &self.io.pending[slot as usize];
            while pending.load(Ordering::Acquire) != 0 {
                std::hint::spin_loop();
                thread::yield_now();
            }
            if !self.io.failed[slot as usize].swap(false, Ordering::Relaxed) {
                continue;
            }
            let expert = experts[index];
            let mut result = Ok(());
            for matrix in 0..3 {
                let offset = self.tensors[block as usize][matrix] + (expert * MATRIX_BYTES) as u64;
                let aligned = offset & !(PAGE as u64 - 1);
                let need = (offset - aligned) as usize + MATRIX_BYTES;
                // SAFETY: the slot is owned by this call (pinned to it, no pending jobs).
                let window = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.base.as_ptr().add(slot as usize * SLOT_BYTES + matrix * WINDOW),
                        need.div_ceil(PAGE) * PAGE,
                    )
                };
                result = result.and_then(|()| read_window(&self.files[0], aligned, window, need));
            }
            if let Err(error) = result {
                self.abandon_loading(loading);
                return Err(error);
            }
        }
        Ok(())
    }

    /// Background read jobs for all three matrices of `expert` into `slot`.
    fn queue_reads(&mut self, block: usize, expert: usize, slot: u32, jobs: &mut Vec<IoJob>) {
        let pieces = self.pieces;
        self.io.failed[slot as usize].store(false, Ordering::Relaxed);
        self.io.pending[slot as usize].store((3 * pieces) as u32, Ordering::Release);
        for matrix in 0..3 {
            let offset = self.tensors[block][matrix] + (expert * MATRIX_BYTES) as u64;
            let aligned = offset & !(PAGE as u64 - 1);
            let need = (offset - aligned) as usize + MATRIX_BYTES;
            let pages = need.div_ceil(PAGE);
            for piece in 0..pieces {
                let first = pages * piece / pieces;
                let last = pages * (piece + 1) / pieces;
                let start = first * PAGE;
                jobs.push(IoJob {
                    prefetch: false,
                    slot,
                    file_offset: aligned + start as u64,
                    slab_offset: slot as usize * SLOT_BYTES + matrix * WINDOW + start,
                    len: (last - first) * PAGE,
                    need: (last * PAGE).min(need).saturating_sub(start),
                });
            }
        }
    }

    /// Start background reads for experts that `block` is likely to use.
    /// Slots touched by the current `acquire` are never evicted for this.
    pub(super) fn prefetch(&mut self, block: u32, experts: &[usize]) {
        self.balance();
        let block = block as usize;
        let mut jobs = Vec::new();
        for &expert in experts {
            let key = block * EXPERTS + expert;
            if self.map[key] != NONE {
                continue;
            }
            let slot = self.victim();
            let entry = &mut self.slots[slot as usize];
            if entry.key != NONE {
                self.map[entry.key as usize] = NONE;
            }
            entry.key = key as u32;
                    entry.hits = 0;
            entry.score = 0;
            entry.prefetched = true;
            entry.committed = true;
            entry.generation = entry.generation.wrapping_add(1);
            self.map[key] = slot;
            self.stats.prefetched += 1;
            self.stats.read_bytes += (3 * MATRIX_BYTES) as u64;
            let pieces = self.pieces;
            self.io.failed[slot as usize].store(false, Ordering::Relaxed);
            self.io.pending[slot as usize].store((3 * pieces) as u32, Ordering::Relaxed);
            for matrix in 0..3 {
                let offset = self.tensors[block][matrix] + (expert * MATRIX_BYTES) as u64;
                let aligned = offset & !(PAGE as u64 - 1);
                let need = (offset - aligned) as usize + MATRIX_BYTES;
                let pages = need.div_ceil(PAGE);
                for piece in 0..pieces {
                    let first = pages * piece / pieces;
                    let last = pages * (piece + 1) / pieces;
                    let start = first * PAGE;
                    jobs.push(IoJob {
                        prefetch: true,
                        slot,
                        file_offset: aligned + start as u64,
                        slab_offset: slot as usize * SLOT_BYTES + matrix * WINDOW + start,
                        len: (last - first) * PAGE,
                        need: (last * PAGE).min(need).saturating_sub(start),
                    });
                }
            }
        }
        if jobs.is_empty() {
            return;
        }
        let mut queue = self.io.queue.lock().unwrap_or_else(|e| e.into_inner());
        queue.0.extend(jobs);
        self.stats.max_queue_jobs = self.stats.max_queue_jobs.max(queue.0.len());
        drop(queue);
        self.io.wake.notify_all();
    }

    /// Count one decode use of each routed expert of `block`.
    pub(super) fn note_use(&mut self, block: u32, experts: impl Iterator<Item = usize>) {
        for expert in experts {
            let count = &mut self.usage[block as usize * EXPERTS + expert];
            *count = count.saturating_add(1);
        }
    }

    /// Write the most used experts, hottest first (u32 keys), then halve every
    /// count so old chats fade. Writes `<path>.tmp` and renames it.
    pub(super) fn save_hot(&mut self, path: &std::path::Path) -> io::Result<()> {
        let mut keys: Vec<u32> = (0..self.usage.len() as u32).filter(|&k| self.usage[k as usize] > 0).collect();
        keys.sort_by(|a, b| self.usage[*b as usize].cmp(&self.usage[*a as usize]).then(a.cmp(b)));
        let bytes: Vec<u8> = keys.iter().flat_map(|k| k.to_le_bytes()).collect();
        let temp = path.with_extension("tmp");
        std::fs::write(&temp, bytes)?;
        std::fs::rename(&temp, path)?;
        for count in &mut self.usage {
            *count /= 2;
        }
        Ok(())
    }

    /// Start background reads of a saved hot list (hottest first) into free
    /// slots, keeping `spare` slots free. Returns how many were queued.
    pub(super) fn preload_hot(&mut self, path: &std::path::Path, spare: usize) -> usize {
        let Ok(bytes) = std::fs::read(path) else {
            return 0;
        };
        // Page-locked slots already hold RAM; pageable ones take new RAM, so
        // queue only as many as fit above the growth-stop margin.
        let mut pageable_left = available_memory()
            .map_or(0, |free| free.saturating_sub(grow_stop()) / SLOT_BYTES);
        let mut queued = 0;
        for chunk in bytes.chunks_exact(4) {
            let key = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
            if key >= BLOCKS * EXPERTS {
                continue;
            }
            if self.free.len() <= spare {
                break;
            }
            // Seed the counts so the list survives the next save.
            self.usage[key] = self.usage[key].max(1);
            if self.map[key] != NONE {
                continue;
            }
            let pinned_free = self.free.last().is_some_and(|&slot| (slot as usize) < self.pinned_slots);
            if !pinned_free {
                if pageable_left == 0 {
                    continue;
                }
                pageable_left -= 1;
            }
            let before = self.stats.prefetched;
            self.prefetch((key / EXPERTS) as u32, &[key % EXPERTS]);
            queued += (self.stats.prefetched - before) as usize;
        }
        queued
    }

    /// Drop an expert from RAM, e.g. after it became resident in VRAM.
    pub(super) fn release(&mut self, block: u32, expert: usize) {
        let key = block as usize * EXPERTS + expert;
        let slot = self.map[key];
        if slot == NONE || self.io.pending[slot as usize].load(Ordering::Acquire) != 0 {
            return;
        }
        self.map[key] = NONE;
        let entry = &mut self.slots[slot as usize];
        entry.key = NONE;
        entry.score = 0;
        entry.prefetched = false;
        entry.generation = entry.generation.wrapping_add(1);
        self.free.push(slot);
    }

    /// Round 9 adaptive cache (NOVA_ADAPTIVE_CACHE): an expert that became
    /// VRAM-resident keeps its RAM copy as a shadow instead of freeing the
    /// slot. The shadow has the lowest clock score, so it is the first slot
    /// reused when RAM is needed; until then a VRAM eviction or a VRAM
    /// restore after a prompt finds the expert in RAM and needs no SSD read.
    pub(super) fn demote(&mut self, block: u32, expert: usize) {
        let key = block as usize * EXPERTS + expert;
        let slot = self.map[key];
        if slot == NONE || self.io.pending[slot as usize].load(Ordering::Acquire) != 0 {
            return;
        }
        let entry = &mut self.slots[slot as usize];
        entry.score = 0;
        entry.hits = 0;
        entry.prefetched = false;
        self.stats.shadows += 1;
    }

    /// Round 8 hot placement manages VRAM itself: no RAM evictions go to VRAM.
    pub(super) fn disable_victims(&mut self) {
        self.victim_admit = 0;
    }

    /// Experts the clock chose to evict that earned VRAM (NOVA_VRAM_VICTIM):
    /// (block, expert, matrices). Their slots stay held until the caller
    /// uploads and `release`s them, or calls `drop_victim`.
    pub(super) fn take_victims(&mut self, out: &mut Vec<(u32, usize, Matrices)>) {
        out.clear();
        for (key, slot) in std::mem::take(&mut self.victims) {
            let index = slot as usize;
            let entry = &mut self.slots[index];
            entry.victim = false;
            if entry.key != key
                || entry.parked
                || self.io.pending[index].load(Ordering::Acquire) != 0
                || self.io.failed[index].load(Ordering::Relaxed)
            {
                continue;
            }
            // Not re-queued if the upload is refused; it ages out normally.
            entry.hits = 0;
            let block = key as usize / EXPERTS;
            out.push((block as u32, key as usize % EXPERTS, self.matrices(block, slot)));
        }
    }

    /// An expert whose RAM copy is complete now and page-locked: its slot, the slot's
    /// generation (see `same`) and its matrices.
    pub(super) fn ready(&self, block: u32, expert: usize) -> Option<(u32, u32, Matrices)> {
        let slot = self.map[block as usize * EXPERTS + expert];
        if slot == NONE
            || slot as usize >= self.pinned_slots
            || self.io.pending[slot as usize].load(Ordering::Acquire) != 0
            || self.io.failed[slot as usize].load(Ordering::Relaxed)
        {
            return None;
        }
        Some((slot, self.slots[slot as usize].generation, self.matrices(block as usize, slot)))
    }

    /// True while `expert` still lives in `slot` with no reassignment since
    /// `generation` was read.
    pub(super) fn same(&self, block: u32, expert: usize, slot: u32, generation: u32) -> bool {
        self.map[block as usize * EXPERTS + expert] == slot
            && self.slots[slot as usize].generation == generation
    }

    fn matrices(&self, block: usize, slot: u32) -> Matrices {
        let tensors = &self.tensors[block];
        Matrices(std::array::from_fn(|matrix| {
            let head = (tensors[matrix] % PAGE as u64) as usize;
            // SAFETY: within the slab; the window holds `head + MATRIX_BYTES` bytes.
            unsafe {
                self.base
                    .as_ptr()
                    .add(slot as usize * SLOT_BYTES + matrix * WINDOW + head)
                    .cast_const()
            }
        }))
    }

    fn victim(&mut self) -> u32 {
        if let Some(slot) = self.free.pop() {
            return slot;
        }
        if self.sweep {
            let ring = self.stream.len();
            for _ in 0..ring {
                let index = self.stream.start + self.stream_hand;
                self.stream_hand = (self.stream_hand + 1) % ring;
                if !self.slots[index].parked
                    && self.slots[index].pinned != self.call
                    && self.io.pending[index].load(Ordering::Acquire) == 0
                {
                    return index as u32;
                }
            }
        }
        let count = self.slots.len();
        loop {
            let slot = &mut self.slots[self.hand];
            let index = self.hand;
            self.hand = (self.hand + 1) % count;
            if slot.parked
                || slot.pinned == self.call
                || self.io.pending[index].load(Ordering::Acquire) != 0
            {
                continue;
            }
            if slot.victim {
                continue;
            }
            if slot.score == 0 {
                if self.victim_admit > 0
                    && slot.hits >= self.victim_admit
                    && slot.key != NONE
                    && self.victims.len() < VICTIM_QUEUE
                {
                    // Worth keeping: hand it to VRAM (see `take_victims`)
                    // and look for another slot now.
                    slot.victim = true;
                    let key = slot.key;
                    self.victims.push((key, index as u32));
                    continue;
                }
                return index as u32;
            }
            slot.score -= 1;
        }
    }
}

fn check_tensor(tensor: &Tensor) -> io::Result<()> {
    if tensor.kind != q8::GGML_TYPE
        || tensor.bytes != Some((MATRIX_BYTES * EXPERTS) as u64)
        || tensor.dims.len() != 3
    {
        return Err(invalid("unexpected routed expert tensor layout"));
    }
    Ok(())
}

fn read_window(file: &File, offset: u64, window: &mut [u8], need: usize) -> io::Result<()> {
    let mut done = 0;
    while done < need {
        match read_at(file, offset + done as u64, &mut window[done..]) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            // Unbuffered reads return whole sectors; a short read only happens at EOF.
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(windows)]
fn read_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    use std::os::windows::fs::FileExt;
    file.seek_read(buf, offset)
}

#[cfg(unix)]
fn read_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    use std::os::unix::fs::FileExt;
    file.read_at(buf, offset)
}

#[cfg(windows)]
fn open_unbuffered(model: &ModelFile) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(model.path())
}

#[cfg(not(windows))]
fn open_unbuffered(model: &ModelFile) -> io::Result<File> {
    File::open(model.path())
}

pub(super) const RAM_RESERVE_BYTES: usize = 3584 * MIB;
/// Free-RAM band kept by `ExpertStore::balance`.
const SHED_BELOW: usize = 1536 * MIB;
/// Below this much free RAM the slab stops taking new (empty) slots.
const GROW_STOP_DEFAULT: usize = 3072 * MIB;

/// Free RAM (MiB) at which the slab stops growing; NOVA_RAM_GROW_STOP_MIB overrides.
fn grow_stop() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("NOVA_RAM_GROW_STOP_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(GROW_STOP_DEFAULT, |mib| mib.max(SHED_BELOW / MIB + 256) * MIB)
    })
}
/// NOVA_PROMOTE_PREFETCH=0 turns off moving needed prefetch jobs ahead (A/B).
fn promote_prefetch() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("NOVA_PROMOTE_PREFETCH").map_or(true, |v| v != "0"))
}
const BALANCE_EVERY: std::time::Duration = std::time::Duration::from_millis(20);
const SHED_TARGET: usize = 3072 * MIB;
const RESTORE_ABOVE: usize = 6144 * MIB;
const RESTORE_KEEP: usize = 4608 * MIB;

/// Give the pages of `len` bytes at `at` back to the OS without paging them
/// out; the range stays allocated and its contents become undefined.
#[cfg(windows)]
unsafe fn discard(at: *mut u8, len: usize) {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn DiscardVirtualMemory(address: *mut u8, size: usize) -> u32;
        fn VirtualAlloc(address: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
    }
    const MEM_RESET: u32 = 0x0008_0000;
    const PAGE_READWRITE: u32 = 0x04;
    if unsafe { DiscardVirtualMemory(at, len) } != 0 {
        unsafe { VirtualAlloc(at, len, MEM_RESET, PAGE_READWRITE) };
    }
}

#[cfg(not(windows))]
unsafe fn discard(_at: *mut u8, _len: usize) {}

#[cfg(windows)]
pub(super) fn available_memory() -> Option<usize> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0)
        .then(|| usize::try_from(status.avail_phys).ok())
        .flatten()
}

#[cfg(not(windows))]
pub(super) fn available_memory() -> Option<usize> {
    None
}

/// Round 9: installed physical RAM (for the pinned-memory roof).
#[cfg(windows)]
pub(super) fn total_memory() -> Option<usize> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0)
        .then(|| usize::try_from(status.total_phys).ok())
        .flatten()
}

#[cfg(not(windows))]
pub(super) fn total_memory() -> Option<usize> {
    None
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Scratch for CPU expert evaluation.
pub(super) struct CpuExperts {
    activation: Vec<f32>,
    /// `weight_e * down_e(activation_e)` per expert, for the pipelined path.
    partial: Vec<f32>,
    fast: bool,
    /// Round 9 multi-lane scratch: per (lane, expert) pair activations and
    /// weighted down outputs.
    lane_activation: Vec<f32>,
    lane_partial: Vec<f32>,
}

/// Round 9: one lane's CPU experts for `CpuExperts::compute_lanes`:
/// (index into the shared expert list, routing weight), in routing order.
pub(super) type LaneExperts = Vec<(usize, f32)>;

const GATE_ROWS_PER_TASK: usize = 32;
const DOWN_ROWS_PER_TASK: usize = 64;

impl CpuExperts {
    pub(super) fn new() -> Self {
        Self {
            activation: vec![0.0; exp::EXPERT_USED * MIDDLE],
            partial: vec![0.0; exp::EXPERT_USED * WIDTH],
            fast: q8::has_fast_kernels(),
            lane_activation: Vec::new(),
            lane_partial: Vec::new(),
        }
    }

    /// Round 9 small-batch verify: evaluate the CPU experts of several lanes
    /// (tokens) at once. `experts` is the union of the lanes' experts (each
    /// read from the SSD once); `lanes[l]` lists lane l's experts in routing
    /// order. Every weight row is applied to all lanes that use it while it
    /// is in cache (`q8::dot_row_raw_lanes`), and each lane's output is
    /// bit-identical to `compute` on that lane alone: the same dot products,
    /// `weight * value` products and additions in the same order.
    /// `late` (indices into `experts`) are still being read; `ready` polls
    /// them as in `compute_pipelined`. Returns nanoseconds blocked on reads.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_lanes(
        &mut self,
        pool: &Pool,
        experts: &[Matrices],
        lanes: &[LaneExperts],
        inputs: &[f32],
        outputs: &mut [f32],
        late: &[usize],
        mut ready: impl FnMut(usize) -> io::Result<bool>,
    ) -> io::Result<u64> {
        let count = lanes.len();
        assert!(inputs.len() == count * WIDTH && outputs.len() == count * WIDTH);
        // Pairs in lane-major order; users[e] = pairs that use expert e.
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for (lane, list) in lanes.iter().enumerate() {
            for &(expert, weight) in list {
                assert!(expert < experts.len());
                pairs.push((lane, expert, weight));
            }
        }
        if pairs.is_empty() {
            outputs.fill(0.0);
            return Ok(0);
        }
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); experts.len()];
        for (pair, &(_, expert, _)) in pairs.iter().enumerate() {
            users[expert].push(pair);
        }
        self.lane_activation.resize(pairs.len() * MIDDLE, 0.0);
        self.lane_partial.resize(pairs.len() * WIDTH, 0.0);
        let early: Vec<usize> = (0..experts.len())
            .filter(|e| !late.contains(e) && !users[*e].is_empty())
            .collect();
        if !early.is_empty() {
            self.lanes_gate_up(pool, experts, &users, &pairs, &early, inputs);
            self.lanes_down(pool, experts, &users, &pairs, &early);
        }
        let mut remaining: Vec<usize> = late.iter().copied().filter(|&e| !users[e].is_empty()).collect();
        let mut waited = 0u64;
        let mut now: Vec<usize> = Vec::with_capacity(remaining.len());
        while !remaining.is_empty() {
            now.clear();
            let mut failure = None;
            remaining.retain(|&index| match ready(index) {
                Ok(true) => {
                    now.push(index);
                    false
                }
                Ok(false) => true,
                Err(error) => {
                    failure.get_or_insert(error);
                    true
                }
            });
            if let Some(error) = failure {
                return Err(error);
            }
            if now.is_empty() {
                let started = std::time::Instant::now();
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
                thread::yield_now();
                waited += started.elapsed().as_nanos() as u64;
                continue;
            }
            self.lanes_gate_up(pool, experts, &users, &pairs, &now, inputs);
            self.lanes_down(pool, experts, &users, &pairs, &now);
        }
        // Per lane: sum = 0.0, then += weight*value in routing order, as `down`.
        let partial = &self.lane_partial;
        let mut first = 0;
        for (lane, list) in lanes.iter().enumerate() {
            let out = &mut outputs[lane * WIDTH..(lane + 1) * WIDTH];
            for (row, value) in out.iter_mut().enumerate() {
                let mut sum = 0.0;
                for pair in first..first + list.len() {
                    sum += partial[pair * WIDTH + row];
                }
                *value = sum;
            }
            first += list.len();
        }
        Ok(waited)
    }

    /// `lane_activation[p] = swiglu(gate_e x_l, up_e x_l)` for the pairs of
    /// the experts in `which`; each gate/up row is applied to all its lanes.
    fn lanes_gate_up(
        &mut self,
        pool: &Pool,
        experts: &[Matrices],
        users: &[Vec<usize>],
        pairs: &[(usize, usize, f32)],
        which: &[usize],
        inputs: &[f32],
    ) {
        let fast = self.fast;
        let activation = SyncPtr(self.lane_activation.as_mut_ptr());
        let in_blocks = WIDTH / q8::BLOCK_ELEMS;
        let in_stride = in_blocks * q8::BLOCK_BYTES;
        let chunks = MIDDLE / GATE_ROWS_PER_TASK;
        pool.run(which.len() * chunks, &|task, _| {
            let expert = which[task / chunks];
            let first = (task % chunks) * GATE_ROWS_PER_TASK;
            let [gate, up, _] = experts[expert].0;
            let list = &users[expert];
            let xs: Vec<*const f32> = list
                .iter()
                .map(|&pair| inputs[pairs[pair].0 * WIDTH..].as_ptr())
                .collect();
            let mut g = vec![0.0f32; list.len()];
            let mut u = vec![0.0f32; list.len()];
            for row in first..first + GATE_ROWS_PER_TASK {
                // SAFETY: rows inside MATRIX_BYTES matrices; inputs hold WIDTH
                // floats per lane; each task writes disjoint activation rows.
                unsafe {
                    q8::dot_row_raw_lanes(fast, gate.add(row * in_stride), &xs, in_blocks, &mut g);
                    q8::dot_row_raw_lanes(fast, up.add(row * in_stride), &xs, in_blocks, &mut u);
                    for (k, &pair) in list.iter().enumerate() {
                        *activation.get().add(pair * MIDDLE + row) = silu(g[k]) * u[k];
                    }
                }
            }
        });
    }

    /// `lane_partial[p] = weight_p * down_e(activation_p)` for the pairs of
    /// the experts in `which`.
    fn lanes_down(
        &mut self,
        pool: &Pool,
        experts: &[Matrices],
        users: &[Vec<usize>],
        pairs: &[(usize, usize, f32)],
        which: &[usize],
    ) {
        let fast = self.fast;
        let mid_blocks = MIDDLE / q8::BLOCK_ELEMS;
        let mid_stride = mid_blocks * q8::BLOCK_BYTES;
        let partial = SyncPtr(self.lane_partial.as_mut_ptr());
        let activation = &self.lane_activation;
        let chunks = WIDTH / DOWN_ROWS_PER_TASK;
        pool.run(which.len() * chunks, &|task, _| {
            let expert = which[task / chunks];
            let first = (task % chunks) * DOWN_ROWS_PER_TASK;
            let Matrices([_, _, down]) = experts[expert];
            let list = &users[expert];
            let xs: Vec<*const f32> =
                list.iter().map(|&pair| activation[pair * MIDDLE..].as_ptr()).collect();
            let mut values = vec![0.0f32; list.len()];
            for row in first..first + DOWN_ROWS_PER_TASK {
                // SAFETY: rows inside the down matrix; disjoint partial rows.
                unsafe {
                    q8::dot_row_raw_lanes(fast, down.add(row * mid_stride), &xs, mid_blocks, &mut values);
                    for (k, &pair) in list.iter().enumerate() {
                        *partial.get().add(pair * WIDTH + row) = values[k] * pairs[pair].2;
                    }
                }
            }
        });
    }

    /// `output = sum_e weight_e * down_e(swiglu(gate_e x, up_e x))`.
    pub(super) fn compute(
        &mut self,
        pool: &Pool,
        experts: &[Matrices],
        weights: &[f32],
        input: &[f32],
        output: &mut [f32],
    ) {
        assert!(experts.len() <= exp::EXPERT_USED && experts.len() == weights.len());
        assert!(input.len() == WIDTH && output.len() == WIDTH);
        if experts.is_empty() {
            output.fill(0.0);
            return;
        }
        let all: Vec<usize> = (0..experts.len()).collect();
        self.gate_up(pool, experts, &all, input);
        self.down(pool, experts, weights, output);
    }

    /// Same result as `compute`. The gate/up rows of experts not in `late`
    /// run first; `wait` then makes the `late` ones readable (they are being
    /// read from the SSD meanwhile). Every value is computed exactly as in
    /// `compute`, only the order of the work differs.
    pub(super) fn compute_overlapped(
        &mut self,
        pool: &Pool,
        experts: &[Matrices],
        weights: &[f32],
        input: &[f32],
        output: &mut [f32],
        late: &[usize],
        wait: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<()> {
        assert!(experts.len() <= exp::EXPERT_USED && experts.len() == weights.len());
        assert!(input.len() == WIDTH && output.len() == WIDTH);
        if experts.is_empty() {
            output.fill(0.0);
            return Ok(());
        }
        let early: Vec<usize> = (0..experts.len()).filter(|i| !late.contains(i)).collect();
        if !early.is_empty() {
            self.gate_up(pool, experts, &early, input);
        }
        let started = std::time::Instant::now();
        wait()?;
        crate::profile::add(crate::profile::Phase::ExpertWait, started);
        if !late.is_empty() {
            self.gate_up(pool, experts, late, input);
        }
        self.down(pool, experts, weights, output);
        Ok(())
    }

    /// Same result as `compute`, bit for bit, while some experts (`late`,
    /// indices into `experts`) are still being read from the SSD. Gate/up AND
    /// down of the experts already in RAM run first; each late expert is then
    /// processed as soon as `ready(index)` reports it readable, instead of
    /// waiting for every miss. Down outputs are kept per expert (`weight *
    /// value`, the same product `down` forms) and summed at the end in expert
    /// order, so every addition happens in the original order.
    /// Returns the nanoseconds spent blocked on reads.
    pub(super) fn compute_pipelined(
        &mut self,
        pool: &Pool,
        experts: &[Matrices],
        weights: &[f32],
        input: &[f32],
        output: &mut [f32],
        late: &[usize],
        mut ready: impl FnMut(usize) -> io::Result<bool>,
    ) -> io::Result<u64> {
        assert!(experts.len() <= exp::EXPERT_USED && experts.len() == weights.len());
        assert!(input.len() == WIDTH && output.len() == WIDTH);
        if experts.is_empty() {
            output.fill(0.0);
            return Ok(0);
        }
        let early: Vec<usize> = (0..experts.len()).filter(|i| !late.contains(i)).collect();
        if !early.is_empty() {
            self.gate_up(pool, experts, &early, input);
            self.down_each(pool, experts, weights, &early);
        }
        let mut remaining: Vec<usize> = late.to_vec();
        let mut waited = 0u64;
        let mut now: Vec<usize> = Vec::with_capacity(remaining.len());
        while !remaining.is_empty() {
            now.clear();
            let mut failure = None;
            remaining.retain(|&index| match ready(index) {
                Ok(true) => {
                    now.push(index);
                    false
                }
                Ok(false) => true,
                Err(error) => {
                    failure.get_or_insert(error);
                    true
                }
            });
            if let Some(error) = failure {
                return Err(error);
            }
            if now.is_empty() {
                // Nothing to do until a read lands: spin briefly, then yield.
                let started = std::time::Instant::now();
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
                thread::yield_now();
                waited += started.elapsed().as_nanos() as u64;
                continue;
            }
            self.gate_up(pool, experts, &now, input);
            self.down_each(pool, experts, weights, &now);
        }
        let count = experts.len();
        let partial = &self.partial;
        for (row, out) in output.iter_mut().enumerate() {
            let mut sum = 0.0;
            for expert in 0..count {
                sum += partial[expert * WIDTH + row];
            }
            *out = sum;
        }
        Ok(waited)
    }

    /// `partial[e] = weight_e * down_e(activation_e)` for the experts in `which`.
    fn down_each(&mut self, pool: &Pool, experts: &[Matrices], weights: &[f32], which: &[usize]) {
        let fast = self.fast;
        let mid_blocks = MIDDLE / q8::BLOCK_ELEMS;
        let mid_stride = mid_blocks * q8::BLOCK_BYTES;
        let partial = SyncPtr(self.partial.as_mut_ptr());
        let activation = &self.activation;
        let chunks = WIDTH / DOWN_ROWS_PER_TASK;
        pool.run(which.len() * chunks, &|task, _| {
            let expert = which[task / chunks];
            let first = (task % chunks) * DOWN_ROWS_PER_TASK;
            let Matrices([_, _, down]) = experts[expert];
            let weight = weights[expert];
            for row in first..first + DOWN_ROWS_PER_TASK {
                // SAFETY: rows inside the down matrix; each task writes a
                // disjoint range of `partial`.
                unsafe {
                    let value = q8::dot_row_raw(
                        fast,
                        down.add(row * mid_stride),
                        activation.as_ptr().add(expert * MIDDLE),
                        mid_blocks,
                    );
                    *partial.get().add(expert * WIDTH + row) = value * weight;
                }
            }
        });
    }

    /// `activation[e] = swiglu(gate_e x, up_e x)` for the experts in `which`.
    fn gate_up(&mut self, pool: &Pool, experts: &[Matrices], which: &[usize], input: &[f32]) {
        let fast = self.fast;
        let activation = SyncPtr(self.activation.as_mut_ptr());
        let in_blocks = WIDTH / q8::BLOCK_ELEMS;
        let in_stride = in_blocks * q8::BLOCK_BYTES;
        let chunks = MIDDLE / GATE_ROWS_PER_TASK;
        pool.run(which.len() * chunks, &|task, _| {
            let expert = which[task / chunks];
            let first = (task % chunks) * GATE_ROWS_PER_TASK;
            let [gate, up, _] = experts[expert].0;
            for row in first..first + GATE_ROWS_PER_TASK {
                // SAFETY: rows lie inside matrices of MATRIX_BYTES; each task
                // writes a disjoint range of the activation buffer.
                unsafe {
                    let g = q8::dot_row_raw(fast, gate.add(row * in_stride), input.as_ptr(), in_blocks);
                    let u = q8::dot_row_raw(fast, up.add(row * in_stride), input.as_ptr(), in_blocks);
                    *activation.get().add(expert * MIDDLE + row) = silu(g) * u;
                }
            }
        });
    }

    /// `output = sum_e weight_e * down_e(activation_e)`, experts added in order.
    fn down(&mut self, pool: &Pool, experts: &[Matrices], weights: &[f32], output: &mut [f32]) {
        let fast = self.fast;

        let mid_blocks = MIDDLE / q8::BLOCK_ELEMS;
        let mid_stride = mid_blocks * q8::BLOCK_BYTES;
        let result = SyncPtr(output.as_mut_ptr());
        let activation = &self.activation;
        pool.run(WIDTH / DOWN_ROWS_PER_TASK, &|task, _| {
            let first = task * DOWN_ROWS_PER_TASK;
            for row in first..first + DOWN_ROWS_PER_TASK {
                let mut sum = 0.0;
                for (expert, (&Matrices([_, _, down]), &weight)) in experts.iter().zip(weights).enumerate() {
                    // SAFETY: as above, and each task writes disjoint output rows.
                    let value = unsafe {
                        q8::dot_row_raw(
                            fast,
                            down.add(row * mid_stride),
                            activation.as_ptr().add(expert * MIDDLE),
                            mid_blocks,
                        )
                    };
                    sum += value * weight;
                }
                unsafe { *result.get().add(row) = sum };
            }
        });
    }
}

fn silu(x: f32) -> f32 {
    x * crate::ops::sigmoid(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random Q8_0 matrices with small, finite fp16 scales.
    fn matrix(seed: &mut u64) -> Vec<u8> {
        let mut bytes = vec![0u8; MATRIX_BYTES];
        for block in bytes.chunks_exact_mut(q8::BLOCK_BYTES) {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            // fp16 between ~0.0005 and ~0.002
            let scale: u16 = 0x1000 + (*seed as u16 & 0x07ff);
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for value in &mut block[2..] {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                *value = (*seed >> 32) as u8;
            }
        }
        bytes
    }

    #[test]
    fn pipelined_compute_is_bit_identical_to_compute() {
        let pool = Pool::new(4);
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let store: Vec<[Vec<u8>; 3]> = (0..exp::EXPERT_USED)
            .map(|_| [matrix(&mut seed), matrix(&mut seed), matrix(&mut seed)])
            .collect();
        let experts: Vec<Matrices> = store
            .iter()
            .map(|m| Matrices([m[0].as_ptr(), m[1].as_ptr(), m[2].as_ptr()]))
            .collect();
        let weights: Vec<f32> = (0..experts.len()).map(|i| 0.05 + i as f32 * 0.031).collect();
        let input: Vec<f32> = (0..WIDTH).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
        let mut cpu = CpuExperts::new();
        let mut expected = vec![0.0; WIDTH];
        cpu.compute(&pool, &experts, &weights, &input, &mut expected);
        for late in [vec![], vec![0], vec![3, 5], vec![0, 1, 2, 3, 4, 5, 6, 7], vec![7]] {
            // Late experts become ready one poll at a time, in a scrambled order.
            let mut polls = [0usize; exp::EXPERT_USED];
            let mut got = vec![f32::NAN; WIDTH];
            cpu.compute_pipelined(&pool, &experts, &weights, &input, &mut got, &late, |index| {
                polls[index] += 1;
                // Expert i becomes readable on its (7 - i) % 4 + 1-th poll.
                Ok(polls[index] > (7 - index) % 4)
            })
            .unwrap();
            assert!(
                got.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()),
                "late {late:?} differs"
            );
        }
        // The old overlapped path agrees as well.
        let mut got = vec![0.0; WIDTH];
        cpu.compute_overlapped(&pool, &experts, &weights, &input, &mut got, &[2, 6], || Ok(()))
            .unwrap();
        assert!(got.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn pipelined_compute_reports_read_failures() {
        let pool = Pool::new(2);
        let mut seed = 7u64;
        let store: Vec<[Vec<u8>; 3]> = (0..2).map(|_| [matrix(&mut seed), matrix(&mut seed), matrix(&mut seed)]).collect();
        let experts: Vec<Matrices> = store
            .iter()
            .map(|m| Matrices([m[0].as_ptr(), m[1].as_ptr(), m[2].as_ptr()]))
            .collect();
        let input = vec![0.1; WIDTH];
        let mut out = vec![0.0; WIDTH];
        let result = CpuExperts::new().compute_pipelined(&pool, &experts, &[0.5, 0.5], &input, &mut out, &[1], |_| {
            Err(io::Error::other("injected read failure"))
        });
        assert!(result.is_err());
    }
}
