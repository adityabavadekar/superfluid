//! One bounded queue and one append-only JSONL writer for session telemetry.
//! Disk I/O, quantiles and warning deduplication run off the media path.
use crate::{VERSION, now_ns, unix_ms};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::Write,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    thread,
    time::{Duration, Instant},
};

static TX: OnceLock<SyncSender<Value>> = OnceLock::new();
static LOST: AtomicU64 = AtomicU64::new(0);

/// A full queue cannot stall WebRTC. Report any overflow on the next tick.
pub fn record(event: Value) {
    if let Some(tx) = TX.get()
        && tx.try_send(event).is_err()
    {
        LOST.fetch_add(1, Ordering::Relaxed);
    }
}

/// Forward dependency diagnostics without enabling verbose packet traces.
struct Diagnostics;
impl log::Log for Diagnostics {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Warn
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            let text = r.args().to_string();
            let detail = if text.to_lowercase().contains("token") {
                "[redacted]".into()
            } else {
                text.chars().take(320).collect::<String>()
            };
            record(json!({"event":r.level().as_str(),"component":r.target(),"detail":detail}));
        }
    }
    fn flush(&self) {}
}

pub struct Session {
    id: String,
    handle: thread::JoinHandle<Result<()>>,
}

impl Session {
    /// Open before dashboard binding so startup failures also get a session.
    pub fn start(decision_ms: u64, backend: &str, dedup: bool) -> Result<Self> {
        std::fs::create_dir_all("logs")?;
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open("logs/superfluid.jsonl")?;
        let id = format!("{:016x}", rand::random::<u64>());
        let mut writer = Writer {
            file,
            id: id.clone(),
            decision: decision_ms,
            window: Window::default(),
            previous: BTreeMap::new(),
            last_capture_ns: None,
            closing: false,
        };
        writer.line(
            "INFO",
            "runtime",
            "SESSION_START",
            json!({"decision_ms":decision_ms,"backend":backend,"dedup":dedup,"interval_s":5,"pid":std::process::id()}),
        )?;
        let (tx, rx) = mpsc::sync_channel::<Value>(2048);
        TX.set(tx)
            .map_err(|_| anyhow::anyhow!("duplicate telemetry session"))?;
        log::set_logger(&Diagnostics).map_err(|_| anyhow::anyhow!("logger already installed"))?;
        log::set_max_level(log::LevelFilter::Warn);
        let handle = thread::spawn(move || {
            let mut deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if Instant::now() >= deadline {
                    writer.flush()?;
                    deadline = Instant::now() + Duration::from_secs(5);
                }
                match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                    Ok(e) if e["event"] == "SESSION_END" => {
                        writer.flush()?;
                        return writer.line(
                            "INFO",
                            "runtime",
                            "SESSION_END",
                            json!({"status":e["status"]}),
                        );
                    }
                    Ok(e) => writer.process(e)?,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                }
            }
        });
        Ok(Self { id, handle })
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    /// Drain all previously enqueued records and write the last partial window.
    pub fn finish(self, ok: bool) -> Result<()> {
        if let Some(tx) = TX.get() {
            let _ = tx.send(json!({"event":"SESSION_END","status":if ok{"ok"}else{"error"}}));
        }
        self.handle
            .join()
            .map_err(|_| anyhow::anyhow!("telemetry worker panicked"))?
    }
}

#[derive(Default)]
struct Window {
    counts: BTreeMap<String, u64>,
    samples: BTreeMap<&'static str, Vec<(u64, u64)>>,
    warnings: BTreeMap<String, u64>,
    bytes: u64,
    raw_bytes: u64,
    resolution: Option<[u64; 2]>,
    min_quality: Option<u64>,
    max_attempts: u64,
    masked_tiles_max: u16,
    masked_coords: Option<Value>,
    changed_tiles_encoded: Vec<u64>,
    trigger_counts: BTreeMap<String, u64>,
    prompt_tokens: u64,
    completion_tokens: u64,
    estimated_cost_usd: f64,
}

struct Writer {
    file: File,
    id: String,
    decision: u64,
    window: Window,
    previous: BTreeMap<&'static str, u64>,
    last_capture_ns: Option<u64>,
    closing: bool,
}

fn ms(ns: u64) -> f64 {
    (ns / 1000) as f64 / 1000.0
}

impl Writer {
    fn line(&mut self, level: &str, component: &str, event: &str, data: Value) -> Result<()> {
        let row = json!({
            "unix_ms": unix_ms(),
            "elapsed_ms": ms(now_ns()),
            "session": self.id,
            "version": VERSION,
            "level": level,
            "component": component,
            "event": event,
            "data": data
        });
        self.file
            .write_all(format!("{row}\n").as_bytes())
            .context("append telemetry")?;
        Ok(())
    }

    fn sample(
        &mut self,
        role: &str,
        stage: &'static str,
        ns: u64,
        frame: u64,
        budget_ms: u64,
    ) -> Result<()> {
        let budget = budget_ms.saturating_mul(1_000_000);
        let threshold = self
            .previous
            .get(stage)
            .map_or(budget, |median| budget.min((median * 3).max(budget / 3)));
        self.window
            .samples
            .entry(stage)
            .or_default()
            .push((ns, frame));
        if ns > threshold {
            let n = self.window.warnings.entry(stage.into()).or_default();
            *n += 1;
            if *n == 1 {
                self.line(
                    "WARN",
                    role,
                    "SLOW_STAGE",
                    json!({"stage":stage,"frame":frame,"ms":ms(ns),"threshold_ms":ms(threshold)}),
                )?;
            }
        }
        Ok(())
    }

    fn process(&mut self, e: Value) -> Result<()> {
        let event = e["event"].as_str().unwrap_or("UNKNOWN");
        let frame = e["frame"].as_u64().unwrap_or_default();
        let reason = e["reason"].as_str().unwrap_or(event);
        *self.window.counts.entry(reason.into()).or_default() += 1;
        self.window.bytes += e["wire_bytes"].as_u64().unwrap_or_default();
        self.window.raw_bytes += e["raw_bytes"].as_u64().unwrap_or_default();
        if event == "CAPTURE" {
            if let Some(arr) = e["resolution"].as_array()
                && arr.len() == 2
                && let (Some(w), Some(h)) = (arr[0].as_u64(), arr[1].as_u64())
            {
                self.window.resolution = Some([w, h]);
            }
            if let Some(ts) = e["ns"].as_u64() {
                if let Some(prev) = self.last_capture_ns
                    && ts >= prev
                {
                    let gap = ts - prev;
                    self.window
                        .samples
                        .entry("capture_gap")
                        .or_default()
                        .push((gap, frame));
                }
                self.last_capture_ns = Some(ts);
            }
        }
        if let Some(q) = e["quality"].as_u64() {
            self.window.min_quality = Some(self.window.min_quality.map_or(q, |m| m.min(q)));
        }
        if let Some(att) = e["attempts"].as_u64() {
            self.window.max_attempts = self.window.max_attempts.max(att);
        }
        if let Some(mt) = e["active_mask_tiles"].as_u64() {
            self.window.masked_tiles_max = self.window.masked_tiles_max.max(mt as u16);
        }
        if e["masked_coords"].is_array() {
            self.window.masked_coords = Some(e["masked_coords"].clone());
        }
        if let Some(pt) = e["prompt_tokens"].as_u64() {
            self.window.prompt_tokens += pt;
        }
        if let Some(ct) = e["completion_tokens"].as_u64() {
            self.window.completion_tokens += ct;
        }
        if let Some(cost) = e["estimated_cost_usd"].as_f64() {
            self.window.estimated_cost_usd += cost;
        }
        if event == "ENCODED"
            && let Some(ct) = e["changed_tiles"].as_u64()
        {
            self.window.changed_tiles_encoded.push(ct);
            if let Some(arr) = e["trigger_coords"].as_array() {
                for item in arr {
                    if let Some(pair) = item.as_array()
                        && pair.len() == 2
                        && let (Some(c), Some(r)) = (pair[0].as_u64(), pair[1].as_u64())
                    {
                        *self
                            .window
                            .trigger_counts
                            .entry(format!("{c},{r}"))
                            .or_default() += 1;
                    }
                }
            }
        }
        match event {
            "CLOSING" => self.closing = true,
            "WARN"
                if self.closing
                    || e["detail"].as_str().is_some_and(|s| {
                        s.contains("pingAllCandidates called with no candidate pairs")
                    }) =>
            {
                *self
                    .window
                    .warnings
                    .entry("transport_lifecycle".into())
                    .or_default() += 1;
            }
            "SOURCE" | "CONNECTED" | "STOP" | "PREEMPT" | "SOURCE_RECOVERED" | "VLM_RESPONSE"
            | "LLM_CALL" | "INTENT" | "INTENT_IGNORED" | "ROUTED" | "STT_RESULT"
            | "STT_TURN_START" | "MIC_START" | "MIC_HEALTH" | "MIC_STOP" | "FLUX_CONNECTED"
            | "OVERLAY_START" | "OVERLAY_SAY" | "PREFILL_READY" | "PREFILL_REUSED"
            | "CHAIN_STEP" | "SERVICE_EVENT" => {
                let role = e["component"].as_str().unwrap_or(
                    if matches!(event, "SOURCE" | "SOURCE_RECOVERED") {
                        "client"
                    } else if matches!(
                        event,
                        "VLM_RESPONSE"
                            | "LLM_CALL"
                            | "INTENT"
                            | "INTENT_IGNORED"
                            | "ROUTED"
                            | "STT_RESULT"
                    ) {
                        "server"
                    } else {
                        "runtime"
                    },
                );
                self.line("INFO", role, event, e.clone())?;
            }
            "ERROR" | "WARN" | "SOURCE_GAP" | "SOURCE_STALL" | "STT_ERROR" | "FLUX_ERROR"
            | "FLUX_DISCONNECTED" | "OVERLAY_ERROR" | "LLM_ERROR" | "LLM_FAILOVER"
            | "SERVICE_ERROR" => {
                let level = if matches!(
                    event,
                    "ERROR"
                        | "STT_ERROR"
                        | "FLUX_ERROR"
                        | "OVERLAY_ERROR"
                        | "LLM_ERROR"
                        | "SERVICE_ERROR"
                ) {
                    "ERROR"
                } else {
                    "WARN"
                };
                let role = e["component"].as_str().unwrap_or("runtime");
                let n = self
                    .window
                    .warnings
                    .entry(format!("{role}.{event}"))
                    .or_default();
                *n += 1;
                if (*n == 1 || (level == "ERROR" && *n <= 5)) && self.window.warnings.len() < 48 {
                    self.line(level, role, event, e.clone())?;
                }
            }
            _ => {}
        }
        if event == "DECISION_START"
            && let Some(age) = e["age_ns"].as_u64()
        {
            self.sample("server", "decision_input_age", age, frame, 80)?;
        }
        for (field, role, budget) in [
            ("setup_ns", "runtime", 100),
            ("queue_ns", "client", 5),
            ("resize_ns", "client", 3),
            ("diff_ns", "client", 2),
            ("encode_ns", "client", 5),
            ("pack_ns", "client", 2),
            ("uplink_ns", "server", 10),
            ("frame_ns", "server", 20),
            ("decode_ns", "server", 8),
            ("decision_ns", "server", self.decision.saturating_add(35)),
            ("downlink_ns", "client", 5),
            ("wait_ns", "client", 20),
            ("track_ns", "client", 5),
            ("execution_ns", "client", 100),
            ("total_ns", "client", self.decision.saturating_add(150)),
        ] {
            if let Some(ns) = e[field].as_u64() {
                self.sample(role, field.trim_end_matches("_ns"), ns, frame, budget)?;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        let window = std::mem::take(&mut self.window);
        let lost = LOST.swap(0, Ordering::Relaxed);
        if window.counts.is_empty() && lost == 0 {
            return Ok(());
        }
        let mut timings = BTreeMap::new();
        for (stage, mut values) in window.samples {
            values.sort_unstable();
            let n = values.len();
            let median = values[(n - 1) / 2].0;
            let (max, frame) = values[n - 1];
            self.previous.insert(stage, median);
            timings.insert(
                stage,
                json!({
                    "n": n,
                    "p50": ms(median),
                    "p95": ms(values[(95 * n).div_ceil(100) - 1].0),
                    "max": ms(max),
                    "worst_frame": frame
                }),
            );
        }
        let mut summary = json!({
            "counts": window.counts,
            "wire_bytes": window.bytes,
            "raw_bytes": window.raw_bytes,
            "timings_ms": timings,
            "alerts": window.warnings,
            "lost": lost
        });
        if let Some(res) = window.resolution {
            summary["resolution"] = json!(res);
        }
        if let Some(q) = window.min_quality {
            summary["min_quality"] = json!(q);
        }
        if window.max_attempts > 0 {
            summary["max_encode_attempts"] = json!(window.max_attempts);
        }
        if window.masked_tiles_max > 0 {
            summary["masked_tiles_max"] = json!(window.masked_tiles_max);
        }
        if let Some(coords) = window.masked_coords {
            summary["masked_coords"] = coords;
        }
        if !window.changed_tiles_encoded.is_empty() {
            let mut ct = window.changed_tiles_encoded;
            ct.sort_unstable();
            summary["changed_tiles_encoded"] = json!({
                "min": ct[0],
                "p50": ct[(ct.len() - 1) / 2],
                "max": ct[ct.len() - 1]
            });
        }
        if !window.trigger_counts.is_empty() {
            summary["trigger_tiles"] = json!(window.trigger_counts);
        }
        if window.prompt_tokens > 0 || window.completion_tokens > 0 {
            summary["usage"] = json!({
                "prompt_tokens": window.prompt_tokens,
                "completion_tokens": window.completion_tokens,
                "estimated_cost_usd": window.estimated_cost_usd
            });
        }
        self.line(
            if lost > 0 { "WARN" } else { "INFO" },
            "client+server",
            "SUMMARY",
            summary,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spike_burst_is_bounded() -> Result<()> {
        std::fs::create_dir_all("scratch")?;
        let path = format!("scratch/spikes-{}.jsonl", rand::random::<u64>());
        let mut writer = Writer {
            file: File::create_new(&path)?,
            id: "check".into(),
            decision: 500,
            window: Window::default(),
            previous: BTreeMap::new(),
            last_capture_ns: None,
            closing: false,
        };
        for i in 1..=100 {
            writer.process(
                json!({"event":"SERVER_RECEIVE","frame":i,"uplink_ns":(10+i)*1_000_000}),
            )?;
        }
        writer.flush()?;
        let content = std::fs::read_to_string(&path)?;
        std::fs::remove_file(path)?;
        let lines = content
            .lines()
            .map(serde_json::from_str)
            .collect::<serde_json::Result<Vec<Value>>>()?;
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["event"], "SLOW_STAGE");
        assert_eq!(lines[0]["component"], "server");
        assert_eq!(lines[1]["data"]["alerts"]["uplink"], 100);
        assert_eq!(lines[1]["data"]["timings_ms"]["uplink"]["worst_frame"], 100);
        Ok(())
    }
}
