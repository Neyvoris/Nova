//! A bounded RAM tier for exact, immutable tensor ranges. No prefetch or GPU I/O.
use crate::gguf::{FileRange, ModelFile};
use std::{collections::BTreeMap, io};

const MAX_ENTRIES: usize = 4096;

#[derive(Default, Debug, Clone, Copy)]
pub struct Counters {
    pub hits: u64,
    pub misses: u64,
    /// Bytes delivered by successful file reads on cache misses.
    pub requested_file_bytes: u64,
    pub evictions: u64,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct ReadCounters {
    /// Logical positional read requests, counting each request once.
    pub attempts: u64,
    pub failures: u64,
    /// Requested length of all attempted reads, including failed requests.
    pub attempted_bytes: u64,
}

struct Entry {
    data: Vec<u8>,
    touched: u64,
}

pub struct WeightCache<'a> {
    model: &'a ModelFile,
    budget: usize,
    max_slice: usize,
    entries: BTreeMap<FileRange, Entry>,
    lru: BTreeMap<u64, FileRange>,
    used: usize,
    tick: u64,
    counters: Counters,
    reads: ReadCounters,
}

impl<'a> WeightCache<'a> {
    pub fn new(model: &'a ModelFile, budget: usize, max_slice: usize) -> io::Result<Self> {
        if max_slice == 0 || max_slice > budget {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid cache budget",
            ));
        }
        Ok(Self {
            model,
            budget,
            max_slice,
            entries: BTreeMap::new(),
            lru: BTreeMap::new(),
            used: 0,
            tick: 0,
            counters: Counters::default(),
            reads: ReadCounters::default(),
        })
    }

    pub fn counters(&self) -> Counters {
        self.counters
    }
    pub fn read_counters(&self) -> ReadCounters {
        self.reads
    }
    pub fn payload_bytes(&self) -> usize {
        self.used
    }
    pub(crate) fn model(&self) -> &'a ModelFile {
        self.model
    }

    pub fn get(&mut self, tensor: &str, start: u64, size: usize) -> io::Result<&[u8]> {
        if tensor.is_empty() || tensor.len() > 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "request exceeds cache slice limit",
            ));
        }
        let bad = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "unknown or out-of-range tensor slice",
            )
        };
        let desc = self.model.tensors.get(tensor).ok_or_else(bad)?;
        let range = self
            .model
            .tensor_range(desc, start, size)
            .map_err(|_| bad())?;
        self.get_range(range)
    }

    pub(crate) fn get_range(&mut self, range: FileRange) -> io::Result<&[u8]> {
        let size = range.len();
        if size == 0 || size > self.max_slice {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "request exceeds cache slice limit",
            ));
        }
        let touched = self.next_tick();
        if let Some(entry) = self.entries.get_mut(&range) {
            self.counters.hits = self.counters.hits.saturating_add(1);
            self.lru.remove(&entry.touched);
            entry.touched = touched;
            self.lru.insert(touched, range);
        } else {
            self.load_range(range, touched)?;
        }
        Ok(&self.entries[&range].data)
    }

    fn next_tick(&mut self) -> u64 {
        if self.tick == u64::MAX {
            // Preserve a strict ordering even if the sequence number wraps.
            self.tick = 0;
            for range in std::mem::take(&mut self.lru).into_values() {
                self.tick += 1;
                self.entries
                    .get_mut(&range)
                    .expect("LRU entry exists")
                    .touched = self.tick;
                self.lru.insert(self.tick, range);
            }
        }
        self.tick += 1;
        self.tick
    }

    fn load_range(&mut self, range: FileRange, touched: u64) -> io::Result<()> {
        let size = range.len();
        self.counters.misses = self.counters.misses.saturating_add(1);
        // Make room for the incoming allocation while also bounding metadata.
        while self.used > self.budget - size || self.entries.len() >= MAX_ENTRIES {
            let (_, oldest) = self.lru.pop_first().expect("full cache has an LRU entry");
            let entry = self.entries.remove(&oldest).expect("LRU entry exists");
            self.used -= entry.data.len();
            self.counters.evictions = self.counters.evictions.saturating_add(1);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(size).map_err(io::Error::other)?;
        data.resize(size, 0);
        self.reads.attempts = self.reads.attempts.saturating_add(1);
        self.reads.attempted_bytes = self.reads.attempted_bytes.saturating_add(size as u64);
        if let Err(error) = self.model.read_range(range, &mut data) {
            self.reads.failures = self.reads.failures.saturating_add(1);
            return Err(error);
        }
        self.used += size;
        self.counters.requested_file_bytes = self
            .counters
            .requested_file_bytes
            .saturating_add(size as u64);
        self.entries.insert(range, Entry { data, touched });
        self.lru.insert(touched, range);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gguf::fixture::*, q8::BLOCK_BYTES};

    #[test]
    fn exact_ranges_keep_lru_order_and_skip_io_on_hits() {
        let fixture = Fixture::new();
        let model = fixture.open();
        let mut cache = WeightCache::new(&model, 2 * BLOCK_BYTES, BLOCK_BYTES).unwrap();
        let stride = BLOCK_BYTES as u64;
        assert_eq!(cache.get(TENSOR, 0, BLOCK_BYTES).unwrap()[2], 1);
        assert_eq!(cache.get(TENSOR, stride, BLOCK_BYTES).unwrap()[2], 2);
        cache.tick = u64::MAX;
        assert_eq!(cache.get(TENSOR, 0, BLOCK_BYTES).unwrap()[2], 1);
        assert!(cache.get(TENSOR, 3 * stride - 1, BLOCK_BYTES).is_err());
        assert_eq!(cache.get(TENSOR, 2 * stride, BLOCK_BYTES).unwrap()[2], 255);
        assert_eq!(cache.get(TENSOR, 0, BLOCK_BYTES).unwrap()[2], 1);
        assert_eq!(cache.counters().hits, 2);
        assert_eq!(cache.counters().misses, 3);
        assert_eq!(cache.counters().evictions, 1);
        assert_eq!(cache.counters().requested_file_bytes, 3 * stride);
        assert_eq!(cache.read_counters().attempts, 3);
        assert_eq!(cache.read_counters().attempted_bytes, 3 * stride);
        assert_eq!(cache.payload_bytes(), 2 * BLOCK_BYTES);
        cache.get(TENSOR, stride, BLOCK_BYTES).unwrap();
        assert_eq!(cache.read_counters().attempts, 4);
    }

    #[test]
    fn short_file_read_is_counted_and_never_admitted() {
        let fixture = Fixture::new();
        let model = fixture.open();
        let mut cache = WeightCache::new(&model, 2 * BLOCK_BYTES, BLOCK_BYTES).unwrap();
        cache.get(TENSOR, 0, BLOCK_BYTES).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&fixture.0)
            .unwrap()
            .set_len(model.tensors[TENSOR].offset + BLOCK_BYTES as u64 + 1)
            .unwrap();
        let error = cache
            .get(TENSOR, BLOCK_BYTES as u64, BLOCK_BYTES)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(cache.counters().misses, 2);
        assert_eq!(cache.counters().requested_file_bytes, BLOCK_BYTES as u64);
        assert_eq!(cache.read_counters().attempts, 2);
        assert_eq!(cache.read_counters().failures, 1);
        assert_eq!(
            cache.read_counters().attempted_bytes,
            (2 * BLOCK_BYTES) as u64
        );
        assert_eq!(cache.payload_bytes(), BLOCK_BYTES);
        assert_eq!(cache.get(TENSOR, 0, BLOCK_BYTES).unwrap()[2], 1);
        assert!(cache.get(TENSOR, BLOCK_BYTES as u64, BLOCK_BYTES).is_err());
        assert_eq!(cache.read_counters().failures, 2);
    }
}
