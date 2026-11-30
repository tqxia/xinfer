//! Lock-free runtime counters shared between the GPU actor thread and caller
//! threads (such as `GET /metrics` on `xinfer_serve`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use serde::Serialize;

/// Shared atomic counters updated on the GPU actor thread and read lock-free
/// from any thread without touching CUDA.
#[derive(Default)]
pub struct EngineMetrics {
    active_slots: AtomicUsize,
    queued_requests: AtomicUsize,
    requests_completed: AtomicU64,
    prefill_tokens_total: AtomicU64,
    completion_tokens_total: AtomicU64,
    prefill_steps_total: AtomicU64,
    prefill_ns_total: AtomicU64,
    decode_steps_total: AtomicU64,
    decode_ns_total: AtomicU64,
    decode_active_rows_total: AtomicU64,
    decode_span_rows_total: AtomicU64,
}

/// Point-in-time JSON-serializable snapshot of [`EngineMetrics`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct EngineMetricsSnapshot {
    pub active_slots: usize,
    pub queued_requests: usize,
    pub requests_completed: u64,
    pub prefill_tokens_total: u64,
    pub completion_tokens_total: u64,
    pub prefill_steps_total: u64,
    pub prefill_us_total: u64,
    pub decode_steps_total: u64,
    pub decode_us_total: u64,
    pub decode_active_rows_total: u64,
    pub decode_span_rows_total: u64,
}

impl EngineMetrics {
    pub fn snapshot(&self) -> EngineMetricsSnapshot {
        EngineMetricsSnapshot {
            active_slots: self.active_slots.load(Ordering::Relaxed),
            queued_requests: self.queued_requests.load(Ordering::Relaxed),
            requests_completed: self.requests_completed.load(Ordering::Relaxed),
            prefill_tokens_total: self.prefill_tokens_total.load(Ordering::Relaxed),
            completion_tokens_total: self.completion_tokens_total.load(Ordering::Relaxed),
            prefill_steps_total: self.prefill_steps_total.load(Ordering::Relaxed),
            prefill_us_total: self.prefill_ns_total.load(Ordering::Relaxed) / 1_000,
            decode_steps_total: self.decode_steps_total.load(Ordering::Relaxed),
            decode_us_total: self.decode_ns_total.load(Ordering::Relaxed) / 1_000,
            decode_active_rows_total: self.decode_active_rows_total.load(Ordering::Relaxed),
            decode_span_rows_total: self.decode_span_rows_total.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn set_gauges(&self, active_slots: usize, queued_requests: usize) {
        self.active_slots.store(active_slots, Ordering::Relaxed);
        self.queued_requests
            .store(queued_requests, Ordering::Relaxed);
    }

    pub(crate) fn record_completed(&self) {
        self.requests_completed.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_completion_token(&self) {
        self.completion_tokens_total.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_prefill_step(&self, tokens: usize, elapsed_ns: u64) {
        self.prefill_steps_total.fetch_add(1, Ordering::Relaxed);
        self.prefill_tokens_total
            .fetch_add(tokens as u64, Ordering::Relaxed);
        self.prefill_ns_total
            .fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    pub(crate) fn record_decode_step(&self, active_rows: usize, span_rows: usize, elapsed_ns: u64) {
        self.decode_steps_total.fetch_add(1, Ordering::Relaxed);
        self.decode_active_rows_total
            .fetch_add(active_rows as u64, Ordering::Relaxed);
        self.decode_span_rows_total
            .fetch_add(span_rows as u64, Ordering::Relaxed);
        self.decode_ns_total
            .fetch_add(elapsed_ns, Ordering::Relaxed);
    }
}
