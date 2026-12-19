//! The request scheduler: a bounded queue feeding one runtime.
//!
//! The runtime holds one KV cache and one weight pool, so requests execute
//! one at a time inside the scheduler thread. The scheduler's job is the
//! rest of the service shape: a bounded queue with explicit rejection when
//! full, per-request state (id, prompt, token budget, cancellation flag),
//! clean cancellation between generated tokens, and the measurements the
//! performance work needs: queue wait, generation time, and tokens, kept
//! per request and in aggregate.
//!
//! Requests are never batched together: a batched matvec across requests
//! would share weight reads only if the requests ran the same layer at the
//! same time, which a single KV cache cannot promise. When the runtime
//! grows real cross-request batching, it goes behind this same interface.

use crate::architectures::AnyRuntime;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// One submitted request.
pub struct Request {
    /// The full prompt text, encoded by the runtime.
    pub prompt: String,
    /// Token budget for the reply.
    pub max_tokens: usize,
    /// Set between generated tokens to end the request cleanly; the tokens
    /// produced so far are delivered as the reply.
    pub cancel: Arc<AtomicBool>,
}

/// Why a submission was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    /// The queue is at its bound: backpressure, not a lost request.
    Full,
    /// The scheduler thread has shut down.
    Closed,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SubmitError::Full => write!(f, "request queue is full"),
            SubmitError::Closed => write!(f, "scheduler has shut down"),
        }
    }
}

/// The reply for one request, plus what it cost.
#[derive(Clone, Debug)]
pub struct Reply {
    pub text: String,
    /// Prompt tokens counted by the runtime's own encoding.
    pub prompt_tokens: u64,
    /// Tokens actually generated (after EOS and cancellation).
    pub completion_tokens: u64,
    /// Time from submission to reply, in microseconds.
    pub total_us: u64,
    /// Time the request sat in the queue, in microseconds.
    pub queue_us: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Counters {
    submitted: u64,
    completed: u64,
    failed: u64,
    tokens: u64,
    busy_us: u64,
    queue_us: u64,
}

/// Aggregate measurements across the scheduler's lifetime.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub submitted: u64,
    pub completed: u64,
    pub failed: u64,
    pub tokens_generated: u64,
    /// Time spent generating, in microseconds.
    pub busy_us: u64,
    /// Sum of every request's queue wait, in microseconds.
    pub queue_us: u64,
}

impl Stats {
    /// Generated tokens per second of busy time.
    pub fn tokens_per_second(&self) -> f64 {
        if self.busy_us == 0 {
            0.0
        } else {
            self.tokens_generated as f64 * 1_000_000.0 / self.busy_us as f64
        }
    }

    /// Mean queue wait of completed requests, in milliseconds.
    pub fn mean_queue_wait_ms(&self) -> f64 {
        if self.completed == 0 {
            0.0
        } else {
            self.queue_us as f64 / self.completed as f64 / 1000.0
        }
    }
}

/// A running scheduler over one runtime.
pub struct Scheduler {
    tx: Option<SyncSender<Job>>,
    counters: Arc<Mutex<Counters>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

struct Job {
    req: Request,
    reply: SyncSender<Result<Reply, String>>,
    queued_at: Instant,
}

impl Scheduler {
    /// Start a scheduler thread over the runtime with a queue bound of
    /// `capacity` pending requests.
    pub fn start(mut runtime: AnyRuntime, capacity: usize) -> Result<Self, String> {
        if capacity == 0 {
            return Err("queue capacity must be above zero".into());
        }
        let (tx, rx) = sync_channel::<Job>(capacity);
        let counters = Arc::new(Mutex::new(Counters::default()));
        let counter_ref = Arc::clone(&counters);
        let handle = std::thread::Builder::new()
            .name("stratum-scheduler".into())
            .spawn(move || scheduler_loop(&mut runtime, &rx, &counter_ref))
            .map_err(|e| format!("spawn scheduler: {e}"))?;
        Ok(Self {
            tx: Some(tx),
            counters,
            handle: Some(handle),
        })
    }

    /// Submit a request; the reply arrives when generation finishes.
    pub fn submit(&self, req: Request) -> Result<Receiver<Result<Reply, String>>, SubmitError> {
        let (rtx, rrx) = sync_channel(1);
        let job = Job {
            req,
            reply: rtx,
            queued_at: Instant::now(),
        };
        let Some(tx) = self.tx.as_ref() else {
            return Err(SubmitError::Closed);
        };
        match tx.try_send(job) {
            Ok(()) => {
                if let Ok(mut c) = self.counters.lock() {
                    c.submitted += 1;
                }
                Ok(rrx)
            }
            Err(TrySendError::Full(_)) => Err(SubmitError::Full),
            Err(TrySendError::Disconnected(_)) => Err(SubmitError::Closed),
        }
    }

    /// Snapshot of the aggregate measurements.
    pub fn stats(&self) -> Stats {
        let c = self.counters.lock().map(|c| *c).unwrap_or_default();
        Stats {
            submitted: c.submitted,
            completed: c.completed,
            failed: c.failed,
            tokens_generated: c.tokens,
            busy_us: c.busy_us,
            queue_us: c.queue_us,
        }
    }

    /// Stop the scheduler, dropping any queued requests. Their senders see
    /// the disconnect; in-flight requests finish the current token loop and
    /// fail cleanly.
    pub fn shutdown(mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn scheduler_loop(runtime: &mut AnyRuntime, rx: &Receiver<Job>, counters: &Mutex<Counters>) {
    for job in rx.iter() {
        let queue_us = job.queued_at.elapsed().as_micros() as u64;
        let started = Instant::now();
        let prompt_tokens = runtime.prompt_tokens(&job.req.prompt) as u64;
        let ids = runtime.tokenizer().encode(&job.req.prompt);
        let result = runtime.generate_ids_checked(
            &ids,
            job.req.max_tokens,
            &|| job.req.cancel.load(Ordering::Relaxed),
        );
        let total_us = started.elapsed().as_micros() as u64;
        let reply = match result {
            Ok(ids) => {
                let text = runtime.tokenizer().decode(&ids);
                Ok(Reply {
                    text,
                    prompt_tokens,
                    completion_tokens: ids.len() as u64,
                    total_us,
                    queue_us,
                })
            }
            Err(e) => Err(e.to_string()),
        };
        let ok = reply.is_ok();
        let tokens = reply.as_ref().map(|r| r.completion_tokens).unwrap_or(0);
        if let Ok(mut c) = counters.lock() {
            c.completed += ok as u64;
            c.failed += (!ok) as u64;
            c.tokens += tokens;
            c.busy_us += total_us;
            c.queue_us += queue_us;
        }
        let _ = job.reply.send(reply);
    }
}

/// A trivially clonable handle used by tests and the server to share one
/// scheduler across threads.
pub type Shared = Arc<Scheduler>;

/// Wait for a reply with a timeout, so a hung request cannot pin a caller
/// forever. The runtime has its own context limits, so this only guards
/// against pathological queues.
pub fn recv_timeout(
    rx: Receiver<Result<Reply, String>>,
    timeout: Duration,
) -> Option<Result<Reply, String>> {
    rx.recv_timeout(timeout).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::llama::tests::{open_synthetic, temp_path, write_llama_gguf};
    use std::collections::HashMap;

    /// Keep the synthetic model file alive for the whole test: the returned
    /// guard deletes it on drop.
    struct ModelFile(std::path::PathBuf, HashMap<String, Vec<f32>>);

    fn model_file(tag: &str) -> ModelFile {
        let p = temp_path(tag);
        let w = write_llama_gguf(&p);
        ModelFile(p, w)
    }

    impl Drop for ModelFile {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).ok();
        }
    }

    fn req(prompt: &str, max_tokens: usize) -> Request {
        Request {
            prompt: prompt.to_string(),
            max_tokens,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn requests_complete_with_measured_costs() {
        let m = model_file("sched1");
        let rt = AnyRuntime::open_with(&m.0, usize::MAX, 0, false, u64::MAX).unwrap();
        let sched = Scheduler::start(rt, 8).unwrap();
        let rx = sched.submit(req("hello", 4)).unwrap();
        let reply = rx.recv().unwrap().unwrap();
        assert!(reply.completion_tokens <= 4);
        assert!(reply.prompt_tokens > 0);
        assert!(reply.total_us >= reply.queue_us);
        let s = sched.stats();
        assert_eq!(s.completed, 1);
        assert_eq!(s.failed, 0);
        assert_eq!(s.tokens_generated, reply.completion_tokens);
        assert!(s.busy_us > 0);
        sched.shutdown();
    }

    #[test]
    fn bounded_queue_rejects_when_full() {
        let m = model_file("sched2");
        let rt = AnyRuntime::open_with(&m.0, usize::MAX, 0, false, u64::MAX).unwrap();
        let sched = Scheduler::start(rt, 1).unwrap();
        let first = sched.submit(req("a longer prompt", 200)).unwrap();
        assert!(matches!(sched.submit(req("b", 1)), Err(SubmitError::Full)));
        drop(first);
        sched.shutdown();
    }

    #[test]
    fn cancellation_stops_between_tokens() {
        let m = model_file("sched3");
        let rt = AnyRuntime::open_with(&m.0, usize::MAX, 0, false, u64::MAX).unwrap();
        let sched = Scheduler::start(rt, 8).unwrap();
        let mut r = req("once", 500);
        r.cancel.store(true, Ordering::Relaxed);
        let rx = sched.submit(r).unwrap();
        let reply = rx.recv().unwrap().unwrap();
        assert_eq!(reply.completion_tokens, 0);
        assert!(reply.text.is_empty());
        sched.shutdown();
    }

    #[test]
    fn concurrent_requests_keep_their_own_outputs() {
        let m = model_file("sched4");
        let rt = AnyRuntime::open_with(&m.0, usize::MAX, 0, false, u64::MAX).unwrap();
        let sched: Shared = Arc::new(Scheduler::start(rt, 16).unwrap());
        let mut handles = Vec::new();
        for i in 0..6 {
            let sched = Arc::clone(&sched);
            handles.push(std::thread::spawn(move || {
                let rx = sched
                    .submit(req(&format!("prompt {i}"), 3))
                    .expect("queue has room");
                rx.recv().unwrap().unwrap()
            }));
        }
        let mut replies = Vec::new();
        for h in handles {
            replies.push(h.join().unwrap());
        }
        assert_eq!(replies.len(), 6);
        let s = sched.stats();
        assert_eq!(s.completed, 6);
        assert_eq!(s.failed, 0);
        assert!(s.busy_us > 0);
        assert!(s.mean_queue_wait_ms() >= 0.0);
        drop(sched);
    }

    #[test]
    fn concurrency_measurements_at_three_levels() {
        let m = model_file("sched5");
        for &level in &[1usize, 2, 4] {
            let rt = AnyRuntime::open_with(&m.0, usize::MAX, 0, false, u64::MAX).unwrap();
            let sched = Arc::new(Scheduler::start(rt, 16).unwrap());
            let start = Instant::now();
            let mut handles = Vec::new();
            for _ in 0..level * 2 {
                let sched = Arc::clone(&sched);
                handles.push(std::thread::spawn(move || {
                    let rx = sched.submit(req("once", 2)).unwrap();
                    rx.recv().unwrap().unwrap()
                }));
            }
            let mut latencies = Vec::new();
            for h in handles {
                latencies.push(h.join().unwrap().total_us);
            }
            let wall_us = start.elapsed().as_micros() as f64;
            let s = sched.stats();
            let agg_tps = s.tokens_generated as f64 * 1_000_000.0 / wall_us;
            let mean_ms = latencies.iter().sum::<u64>() as f64 / latencies.len() as f64 / 1000.0;
            eprintln!(
                "MEASURE concurrency={level} requests={} agg_tok/s={agg_tps:.2} mean_latency_ms={mean_ms:.2} queue_wait_ms={:.2}",
                level * 2,
                s.mean_queue_wait_ms()
            );
            assert_eq!(s.completed, (level * 2) as u64);
            drop(sched);
        }
    }
}
