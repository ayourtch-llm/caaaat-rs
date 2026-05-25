//! Wan VAE feature cache — the stateful list of per-conv temporal
//! contexts that the upstream Python passes through encoder/decoder as
//! `feat_cache` (a Python list) plus `feat_idx` (a one-element mutable
//! list serving as a cursor).
//!
//! In Rust we use one struct holding both. Modules that need cache
//! support call `cache.take_slot()` to get a `&mut FeatSlot`, optionally
//! consume the previous tensor, then write the new state via
//! `set_current_with(...)`. The cursor advances on every `take_slot`.
//!
//! Slot variants mirror the Python's three possible values:
//!   - `Empty`           — `None`         (very first call, before this
//!                                          slot has ever been written)
//!   - `Rep`             — the `"Rep"` sentinel string (used only by the
//!                          upsample3d first-call passthrough marker)
//!   - `Tensor(Tensor)`  — the last input chunk for the next conv call

use candle_core::Tensor;

#[derive(Debug, Clone)]
pub enum FeatSlot {
    Empty,
    Rep,
    Tensor(Tensor),
}

impl FeatSlot {
    pub fn as_tensor(&self) -> Option<&Tensor> {
        match self {
            FeatSlot::Tensor(t) => Some(t),
            _ => None,
        }
    }

    pub fn is_rep(&self) -> bool {
        matches!(self, FeatSlot::Rep)
    }

    pub fn is_empty(&self) -> bool {
        matches!(self, FeatSlot::Empty)
    }
}

/// Stateful list-of-slots + cursor. Each cache-aware module pulls one
/// slot per call. Resetting the cursor (`reset_idx`) between full
/// chunk passes is the caller's responsibility — matches the upstream
/// pattern `self._conv_idx = [0]` at the top of each frame loop.
#[derive(Debug)]
pub struct FeatCache {
    slots: Vec<FeatSlot>,
    idx: usize,
}

impl FeatCache {
    pub fn new(n_slots: usize) -> Self {
        Self {
            slots: vec![FeatSlot::Empty; n_slots],
            idx: 0,
        }
    }

    /// Reset the cursor (call between chunks).
    pub fn reset_idx(&mut self) {
        self.idx = 0;
    }

    /// Clear every slot back to Empty (call before a fresh encode/decode).
    pub fn clear(&mut self) {
        for s in self.slots.iter_mut() {
            *s = FeatSlot::Empty;
        }
        self.idx = 0;
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Advance the cursor and yield `(prev_slot, slot_index)`. The slot
    /// the caller writes back to is the one at `slot_index`; `prev_slot`
    /// is the value that was there before this call. Implementation
    /// detail: the previous slot is *cloned out* so the caller can read
    /// it freely and the in-cache copy can be overwritten with the new
    /// state without borrow conflicts.
    pub fn next(&mut self) -> (FeatSlot, usize) {
        if self.idx >= self.slots.len() {
            panic!(
                "FeatCache: cursor {} past end of {} slots — \
                 did you forget reset_idx() between chunks?",
                self.idx,
                self.slots.len()
            );
        }
        let i = self.idx;
        let prev = self.slots[i].clone();
        self.idx += 1;
        (prev, i)
    }

    /// Skip the next slot without consuming it (used by modules that
    /// take a cache slot conditionally).
    pub fn skip(&mut self) {
        self.idx += 1;
    }

    pub fn set(&mut self, idx: usize, slot: FeatSlot) {
        self.slots[idx] = slot;
    }
}
