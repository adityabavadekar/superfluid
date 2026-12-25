//! Fixed-capacity 2-second raw frame ring buffer indexed by frame ID and
//! monotonic timestamp.
//!
//! Stores downscaled `640x360` luma (`u8`, ~230 KB per slot -> ~13.8 MB for
//! 60 slots) with full slot reuse so steady-state capture performs zero heap
//! allocations. Powers both:
//! - Forward target tracking from an action's historical `frame_id` (`t0`) to
//!   the live frame (`t_now`).
//! - Backward deictic frame lookup ("click that right there") by timestamp.

use crate::diff::{FRAME_H, FRAME_W};
use std::collections::VecDeque;
use std::sync::Arc;

/// 8-second raw luma ring at 30 FPS (`240 * 230 KB ~= 55 MB`) so pages with live
/// stopwatches, tickers, or video playback never evict a planning frame during
/// multi-second VLM/supervisor calls and trigger false `track_abort` drops.
pub const DEFAULT_CAPACITY: usize = 240;
pub const PINNED_SENT_CAPACITY: usize = 16;
pub const LUMA_LEN: usize = FRAME_W * FRAME_H;

/// One reusable ring slot holding a downscaled luma frame.
/// Wrapped in `Arc` so [`FrameRing::snapshot_from`] can hand immutable luma
/// buffers to target tracking in O(k) pointer clones and drop the mutex
/// immediately before running NCC computation.
pub struct RingSlot {
    pub id: u64,
    pub capture_ns: u64,
    pub luma: Arc<Vec<u8>>,
}

/// Lightweight immutable frame handle cloned out of [`FrameRing`] while holding
/// the lock for microseconds, allowing lock-free tracking on the executor task.
#[derive(Clone)]
pub struct FrameSnapshot {
    #[allow(dead_code)]
    pub id: u64,
    pub capture_ns: u64,
    pub luma: Arc<Vec<u8>>,
}

/// Bounded circular buffer with zero steady-state allocations.
/// Also pins up to [`PINNED_SENT_CAPACITY`] recent frames transmitted to
/// `superfluid-server` so multi-second LLM calls never lose their planning
/// frame to ring eviction when a few cursor/HUD/dropdown frames arrive mid-turn.
pub struct FrameRing {
    slots: Vec<RingSlot>,
    head: usize,
    len: usize,
    capacity: usize,
    pinned_sent: VecDeque<FrameSnapshot>,
}

impl FrameRing {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(2);
        let slots = (0..cap)
            .map(|_| RingSlot {
                id: 0,
                capture_ns: 0,
                luma: Arc::new(vec![0u8; LUMA_LEN]),
            })
            .collect();
        Self {
            slots,
            head: 0,
            len: 0,
            capacity: cap,
            pinned_sent: VecDeque::with_capacity(PINNED_SENT_CAPACITY),
        }
    }

    /// Pin frame `id` as recently transmitted to `superfluid-server` so
    /// subsequent actions bound to `id` can always compare against live frames
    /// even if >60 frames or a handful of newer sent frames elapse during an LLM turn.
    pub fn mark_sent(&mut self, id: u64) {
        if let Some(s) = self.get(id) {
            let snap = FrameSnapshot {
                id: s.id,
                capture_ns: s.capture_ns,
                luma: Arc::clone(&s.luma),
            };
            if self.pinned_sent.back().is_some_and(|b| b.id == id) {
                return;
            }
            if self.pinned_sent.len() == PINNED_SENT_CAPACITY {
                self.pinned_sent.pop_front();
            }
            self.pinned_sent.push_back(snap);
        }
    }

    /// Convert a `640x360` BGRX buffer into luma inside the next reusable slot.
    /// Zero allocation in steady state (`Arc::get_mut` succeeds whenever no
    /// tracker holds an old snapshot of this evicted slot).
    pub fn push_bgrx(&mut self, id: u64, capture_ns: u64, bgrx: &[u8]) {
        debug_assert_eq!(bgrx.len(), LUMA_LEN * 4);
        let slot = &mut self.slots[self.head];
        slot.id = id;
        slot.capture_ns = capture_ns;
        let dst_buf = Arc::make_mut(&mut slot.luma);
        for (dst, px) in dst_buf.iter_mut().zip(bgrx.chunks_exact(4)) {
            // Fast integer Rec.601 luma approximation: (29*B + 150*G + 77*R) >> 8.
            *dst =
                ((29u16 * px[0] as u16 + 150u16 * px[1] as u16 + 77u16 * px[2] as u16) >> 8) as u8;
        }
        self.head = (self.head + 1) % self.capacity;
        self.len = (self.len + 1).min(self.capacity);
    }

    /// Push an already-computed `640x360` luma frame (handy for unit tests).
    #[cfg(test)]
    pub fn push_luma(&mut self, id: u64, capture_ns: u64, luma: &[u8]) {
        debug_assert_eq!(luma.len(), LUMA_LEN);
        let slot = &mut self.slots[self.head];
        slot.id = id;
        slot.capture_ns = capture_ns;
        Arc::make_mut(&mut slot.luma).copy_from_slice(luma);
        self.head = (self.head + 1) % self.capacity;
        self.len = (self.len + 1).min(self.capacity);
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Oldest-to-newest iterator over live slots.
    fn ordered_indices(&self) -> impl Iterator<Item = usize> + '_ {
        let start = if self.len < self.capacity {
            0
        } else {
            self.head
        };
        (0..self.len).map(move |i| (start + i) % self.capacity)
    }

    /// Return the newest buffered frame, if any.
    #[allow(dead_code)]
    pub fn latest(&self) -> Option<&RingSlot> {
        if self.len == 0 {
            return None;
        }
        let idx = (self.head + self.capacity - 1) % self.capacity;
        Some(&self.slots[idx])
    }

    /// Look up a frame by its exact monotonic `id`.
    #[allow(dead_code)]
    pub fn get(&self, id: u64) -> Option<&RingSlot> {
        self.ordered_indices()
            .map(|idx| &self.slots[idx])
            .find(|s| s.id == id)
    }

    /// Backward deictic lookup: newest frame captured at or before `target_ns`.
    #[allow(dead_code)]
    pub fn find_at_or_before(&self, target_ns: u64) -> Option<&RingSlot> {
        let mut best: Option<&RingSlot> = None;
        for idx in self.ordered_indices() {
            let s = &self.slots[idx];
            if s.capture_ns <= target_ns {
                best = Some(s);
            } else {
                break;
            }
        }
        best
    }

    /// Return ordered frames starting from `start_id` through the newest slot.
    /// Yields empty if `start_id` has already been evicted.
    #[allow(dead_code)]
    pub fn frames_from(&self, start_id: u64) -> Vec<&RingSlot> {
        let mut out = Vec::new();
        let mut found = false;
        for idx in self.ordered_indices() {
            let s = &self.slots[idx];
            if s.id == start_id {
                found = true;
            }
            if found {
                out.push(s);
            }
        }
        out
    }

    /// Snapshot ordered frames starting from `start_id` through the newest slot,
    /// along with whether the ring itself is non-empty. Only bumps `Arc` refcounts
    /// so callers can drop the ring mutex immediately before running NCC tracking.
    ///
    /// If `start_id` was evicted from the 2-second ring but matches `last_sent`
    /// (the frame currently held by the server), returns `[last_sent, latest]` so
    /// NCC still verifies whether the target stayed put or moved.
    pub fn snapshot_from(&self, start_id: u64) -> (Vec<FrameSnapshot>, bool) {
        let mut out = Vec::new();
        let mut found = false;
        for idx in self.ordered_indices() {
            let s = &self.slots[idx];
            if s.id == start_id {
                found = true;
            }
            if found {
                out.push(FrameSnapshot {
                    id: s.id,
                    capture_ns: s.capture_ns,
                    luma: Arc::clone(&s.luma),
                });
            }
        }
        if out.is_empty()
            && let Some(pinned) = self.pinned_sent.iter().find(|p| p.id == start_id)
        {
            out.push(pinned.clone());
            if let Some(latest) = self.latest()
                && latest.id != start_id
            {
                out.push(FrameSnapshot {
                    id: latest.id,
                    capture_ns: latest.capture_ns,
                    luma: Arc::clone(&latest.luma),
                });
            }
        }
        (out, self.len > 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraps_and_supports_forward_and_deictic_lookup() {
        let mut ring = FrameRing::new(4);
        let mut buf = vec![0u8; LUMA_LEN];
        for i in 0..6u64 {
            buf[0] = i as u8;
            ring.push_luma(i, i * 100, &buf);
        }
        assert_eq!(ring.len(), 4);
        assert!(ring.get(0).is_none());
        assert!(ring.get(1).is_none());
        assert_eq!(ring.get(2).unwrap().luma[0], 2);
        assert_eq!(ring.latest().unwrap().id, 5);
        assert_eq!(ring.find_at_or_before(350).unwrap().id, 3);
        let seq: Vec<u64> = ring.frames_from(3).iter().map(|s| s.id).collect();
        assert_eq!(seq, vec![3, 4, 5]);
        assert!(ring.frames_from(0).is_empty());
    }

    #[test]
    fn pinned_sent_frame_survives_ring_eviction() {
        let mut ring = FrameRing::new(4);
        let mut buf = vec![42u8; LUMA_LEN];
        ring.push_luma(10, 100, &buf);
        ring.mark_sent(10);
        // Push 10 newer identical frames so slot 10 is evicted from the 4-slot ring.
        for id in 11..21u64 {
            buf[0] = id as u8;
            ring.push_luma(id, id * 100, &buf);
        }
        assert!(ring.get(10).is_none());
        let (snaps, has) = ring.snapshot_from(10);
        assert!(has);
        assert_eq!(snaps.len(), 2);
        assert_eq!(snaps[0].id, 10);
        assert_eq!(snaps[1].id, 20);
        // Unpinned evicted frame 11 still returns empty so stale refs abort.
        let (stale, _) = ring.snapshot_from(11);
        assert!(stale.is_empty());
    }
}
