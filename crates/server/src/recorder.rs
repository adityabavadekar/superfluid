//! Opt-in automatic session video recorder and Markdown index generator.
//!
//! Disabled by default. When enabled via
//! `SUPERFLUID_RECORD_SESSIONS=1` (optional `SUPERFLUID_SESSIONS_DIR`, default
//! `sessions`), every client session records incoming JPEG screen frames via a
//! non-blocking bounded channel (`try_send`, never stalls capture or planning)
//! into `sessions/videos/<timestamp>_<session>.mp4` and auto-updates
//! `sessions/SESSIONS.md` with a Markdown table linking each video, session ID,
//! user prompts, total cost, and total elapsed time.

use bytes::Bytes;
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        mpsc::{self, RecvTimeoutError, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const FRAME_QUEUE_CAP: usize = 64;

/// Persistent metadata for one recorded session (stored in `sessions/index.json`
/// and rendered into `sessions/SESSIONS.md`).
#[derive(Debug, Clone)]
pub struct SessionEntry {
    pub session_id: String,
    pub started_utc: String,
    pub video_rel_path: String,
    pub prompts: Vec<String>,
    pub turns: usize,
    pub total_decision_ms: f64,
    pub session_elapsed_s: f64,
    pub total_cost_usd: f64,
    pub frames_written: u64,
    pub frames_dropped: u64,
}

impl SessionEntry {
    fn to_json(&self) -> Value {
        json!({
            "session_id": self.session_id,
            "started_utc": self.started_utc,
            "video_rel_path": self.video_rel_path,
            "prompts": self.prompts,
            "turns": self.turns,
            "total_decision_ms": self.total_decision_ms,
            "session_elapsed_s": self.session_elapsed_s,
            "total_cost_usd": self.total_cost_usd,
            "frames_written": self.frames_written,
            "frames_dropped": self.frames_dropped,
        })
    }

    fn from_json(v: &Value) -> Option<Self> {
        Some(Self {
            session_id: v["session_id"].as_str()?.to_string(),
            started_utc: v["started_utc"].as_str().unwrap_or("").to_string(),
            video_rel_path: v["video_rel_path"].as_str().unwrap_or("").to_string(),
            prompts: v["prompts"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|p| p.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default(),
            turns: v["turns"].as_u64().unwrap_or(0) as usize,
            total_decision_ms: v["total_decision_ms"].as_f64().unwrap_or(0.0),
            session_elapsed_s: v["session_elapsed_s"].as_f64().unwrap_or(0.0),
            total_cost_usd: v["total_cost_usd"].as_f64().unwrap_or(0.0),
            frames_written: v["frames_written"].as_u64().unwrap_or(0),
            frames_dropped: v["frames_dropped"].as_u64().unwrap_or(0),
        })
    }
}

struct ActiveRecording {
    entry: SessionEntry,
    started_at: Instant,
    frame_tx: Option<SyncSender<Bytes>>,
    writer: Option<JoinHandle<(u64, bool)>>,
    dropped_frames: u64,
}

struct RecorderInner {
    root_dir: PathBuf,
    videos_dir: PathBuf,
    history: Vec<SessionEntry>,
    active: Option<ActiveRecording>,
}

/// Thread-safe handle owned by `superfluid-server` to record sessions into
/// `<root_dir>/{videos/, SESSIONS.md}`.
#[derive(Clone)]
pub struct SessionRecorder {
    inner: Arc<Mutex<RecorderInner>>,
}

impl SessionRecorder {
    /// Initialize from environment (`SUPERFLUID_RECORD_SESSIONS=1|true|yes`).
    /// Returns `None` when disabled so default zero-disk behavior is preserved.
    pub fn from_env() -> Option<Self> {
        let enabled = std::env::var("SUPERFLUID_RECORD_SESSIONS")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);
        if !enabled {
            return None;
        }
        let dir = std::env::var("SUPERFLUID_SESSIONS_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "sessions".into());
        Self::new(PathBuf::from(dir)).ok()
    }

    /// Create a recorder writing under `root_dir` (`<root_dir>/videos/` and `<root_dir>/SESSIONS.md`).
    pub fn new(root_dir: PathBuf) -> std::io::Result<Self> {
        let videos_dir = root_dir.join("videos");
        fs::create_dir_all(&videos_dir)?;
        let index_path = root_dir.join("index.json");
        let history = fs::read_to_string(&index_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| {
                v.as_array()
                    .map(|arr| arr.iter().filter_map(SessionEntry::from_json).collect())
            })
            .unwrap_or_default();
        let rec = Self {
            inner: Arc::new(Mutex::new(RecorderInner {
                root_dir,
                videos_dir,
                history,
                active: None,
            })),
        };
        rec.sync_files_locked_outside();
        Ok(rec)
    }

    /// Root output directory (e.g. `sessions`).
    pub fn root_dir(&self) -> PathBuf {
        self.inner.lock().unwrap().root_dir.clone()
    }

    /// Begin recording a newly connected client session, finalizing any prior active recording.
    pub fn start_session(&self, session_id: &str) {
        let mut guard = self.inner.lock().unwrap();
        Self::finalize_active_locked(&mut guard);

        let (stamp_file, stamp_human) = utc_timestamps();
        let short_id: String = session_id
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .take(16)
            .collect();
        let short_id = if short_id.is_empty() {
            "session".into()
        } else {
            short_id
        };
        let filename = format!("{stamp_file}_{short_id}.mp4");
        let video_path = guard.videos_dir.join(&filename);
        let video_rel_path = format!("videos/{filename}");

        let (tx, rx) = mpsc::sync_channel::<Bytes>(FRAME_QUEUE_CAP);
        let writer = thread::Builder::new()
            .name("sf-recorder".into())
            .spawn(move || run_ffmpeg_writer(video_path, rx))
            .ok();

        guard.active = Some(ActiveRecording {
            entry: SessionEntry {
                session_id: session_id.to_string(),
                started_utc: stamp_human,
                video_rel_path,
                prompts: Vec::new(),
                turns: 0,
                total_decision_ms: 0.0,
                session_elapsed_s: 0.0,
                total_cost_usd: 0.0,
                frames_written: 0,
                frames_dropped: 0,
            },
            started_at: Instant::now(),
            frame_tx: writer.as_ref().map(|_| tx),
            writer,
            dropped_frames: 0,
        });
        Self::persist_locked(&guard);
    }

    /// Enqueue one JPEG frame without blocking capture or inference.
    pub fn push_frame(&self, jpeg: Bytes) {
        if jpeg.is_empty() {
            return;
        }
        let Ok(mut guard) = self.inner.try_lock() else {
            return;
        };
        if let Some(active) = &mut guard.active
            && let Some(tx) = &active.frame_tx
            && tx.try_send(jpeg).is_err()
        {
            active.dropped_frames += 1;
        }
    }

    /// Record one completed user turn's prompt, duration, and cost, updating `SESSIONS.md`.
    pub fn record_turn(&self, prompt: &str, decision_ms: f64, cost_usd: f64) {
        let mut guard = self.inner.lock().unwrap();
        let clean_prompt = prompt.trim();
        if let Some(active) = &mut guard.active {
            if !clean_prompt.is_empty() {
                active.entry.prompts.push(clean_prompt.to_string());
            }
            active.entry.turns += 1;
            active.entry.total_decision_ms += decision_ms.max(0.0);
            active.entry.total_cost_usd += cost_usd.max(0.0);
            active.entry.session_elapsed_s = active.started_at.elapsed().as_secs_f64();
            active.entry.frames_dropped = active.dropped_frames;
        }
        Self::persist_locked(&guard);
    }

    /// Flush and close the active MP4 file and write final `SESSIONS.md` metadata.
    pub fn finish(&self) {
        let mut guard = self.inner.lock().unwrap();
        Self::finalize_active_locked(&mut guard);
        Self::persist_locked(&guard);
    }

    fn sync_files_locked_outside(&self) {
        let guard = self.inner.lock().unwrap();
        Self::persist_locked(&guard);
    }

    fn finalize_active_locked(guard: &mut RecorderInner) {
        let Some(mut active) = guard.active.take() else {
            return;
        };
        active.frame_tx.take();
        let (written, ok) = active
            .writer
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or((0, false));
        active.entry.frames_written = written;
        active.entry.frames_dropped = active.dropped_frames;
        active.entry.session_elapsed_s = active.started_at.elapsed().as_secs_f64();
        if !ok || written == 0 {
            // Remove empty/corrupt stub video if no frames were recorded.
            let full = guard.root_dir.join(&active.entry.video_rel_path);
            let _ = fs::remove_file(full);
            if active.entry.turns == 0 {
                return;
            }
            active.entry.video_rel_path.clear();
        }
        // Upsert by session_id so retries replace cleanly.
        if let Some(pos) = guard
            .history
            .iter()
            .position(|e| e.session_id == active.entry.session_id)
        {
            guard.history[pos] = active.entry;
        } else {
            guard.history.push(active.entry);
        }
    }

    fn persist_locked(guard: &RecorderInner) {
        let mut all = guard.history.clone();
        if let Some(active) = &guard.active {
            let mut cur = active.entry.clone();
            cur.session_elapsed_s = active.started_at.elapsed().as_secs_f64();
            cur.frames_dropped = active.dropped_frames;
            if let Some(pos) = all.iter().position(|e| e.session_id == cur.session_id) {
                all[pos] = cur;
            } else {
                all.push(cur);
            }
        }
        let arr: Vec<Value> = all.iter().map(SessionEntry::to_json).collect();
        if let Ok(json_str) = serde_json::to_string_pretty(&arr) {
            let _ = fs::write(guard.root_dir.join("index.json"), json_str);
        }
        let md = render_sessions_markdown(&all);
        let _ = fs::write(guard.root_dir.join("SESSIONS.md"), md);
    }
}

/// Pipe incoming JPEG frames into `ffmpeg` using wall-clock timestamps and 500 ms
/// static-frame keepalive pulses so deduped static intervals play back accurately.
///
/// When `SUPERFLUID_RECORD_AUDIO=1` is set, also muxes the host's PulseAudio /
/// PipeWire microphone (`SUPERFLUID_RECORD_AUDIO_DEVICE`, default `"default"`)
/// into an AAC audio track, automatically falling back to video-only if audio
/// capture is unavailable.
fn run_ffmpeg_writer(out_path: PathBuf, rx: mpsc::Receiver<Bytes>) -> (u64, bool) {
    let mut child: Option<Child> = None;
    let mut written = 0u64;
    let mut last_frame: Option<Bytes> = None;
    let record_audio = std::env::var("SUPERFLUID_RECORD_AUDIO")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let audio_device = std::env::var("SUPERFLUID_RECORD_AUDIO_DEVICE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "default".into());

    let spawn_ffmpeg = |path: &Path, with_audio: bool| -> Option<Child> {
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-thread_queue_size",
            "128",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-use_wallclock_as_timestamps",
            "1",
            "-i",
            "pipe:0",
        ]);
        if with_audio {
            cmd.args([
                "-thread_queue_size",
                "1024",
                "-f",
                "pulse",
                "-i",
                &audio_device,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
            ]);
        }
        cmd.args([
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "24",
            "-g",
            "30",
            "-pix_fmt",
            "yuv420p",
        ]);
        if with_audio {
            cmd.args([
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                "-ac",
                "1",
                "-af",
                "aresample=async=1",
                "-shortest",
            ]);
        }
        cmd.args(["-movflags", "+frag_keyframe+empty_moov+default_base_moof"])
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()
    };

    loop {
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(frame) => {
                if child.is_none() {
                    child = if record_audio {
                        spawn_ffmpeg(&out_path, true).or_else(|| spawn_ffmpeg(&out_path, false))
                    } else {
                        spawn_ffmpeg(&out_path, false)
                    };
                    if child.is_none() {
                        return (0, false);
                    }
                }
                if let Some(c) = child.as_mut()
                    && let Some(stdin) = c.stdin.as_mut()
                {
                    if stdin.write_all(&frame).is_err() {
                        break;
                    }
                    written += 1;
                    last_frame = Some(frame);
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                // Keep static intervals alive at ~2 FPS so players scrub smoothly.
                if let (Some(frame), Some(c)) = (&last_frame, child.as_mut())
                    && let Some(stdin) = c.stdin.as_mut()
                    && stdin.write_all(frame).is_ok()
                {
                    written += 1;
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                // Push one final trailing copy so the closing screen stays visible cleanly.
                if let (Some(frame), Some(c)) = (&last_frame, child.as_mut())
                    && let Some(stdin) = c.stdin.as_mut()
                {
                    let _ = stdin.write_all(frame);
                    let _ = stdin.flush();
                    written += 1;
                }
                break;
            }
        }
    }

    let ok = if let Some(mut c) = child {
        drop(c.stdin.take());
        c.wait().map(|s| s.success()).unwrap_or(false)
    } else {
        false
    };
    (written, ok)
}

/// Render `sessions/SESSIONS.md` with newest sessions first.
pub fn render_sessions_markdown(entries: &[SessionEntry]) -> String {
    let mut out = String::from(
        "# Superfluid Sessions\n\n\
         Auto-generated index of recorded Superfluid sessions (`SUPERFLUID_RECORD_SESSIONS=1`).\n\n\
         | Started (UTC) | Session | Video | Prompts | Turns | Total Time | Total Cost |\n\
         |---|---|---|---|---:|---:|---:|\n",
    );
    for e in entries.iter().rev() {
        let video_cell = if e.video_rel_path.is_empty() {
            "—".to_string()
        } else {
            let label = Path::new(&e.video_rel_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&e.video_rel_path);
            format!("[{label}]({})", e.video_rel_path)
        };
        let prompts_cell = if e.prompts.is_empty() {
            "*(no prompts)*".to_string()
        } else {
            e.prompts
                .iter()
                .enumerate()
                .map(|(idx, p)| {
                    let clean = p.replace('|', "\\|").replace(['\n', '\r'], " ");
                    format!("{}. {}", idx + 1, clean)
                })
                .collect::<Vec<_>>()
                .join("<br>")
        };
        let time_s = if e.total_decision_ms > 0.0 {
            format!(
                "{:.1} s ({:.1} s sess)",
                e.total_decision_ms / 1000.0,
                e.session_elapsed_s
            )
        } else {
            format!("{:.1} s", e.session_elapsed_s)
        };
        out.push_str(&format!(
            "| {} | `{}` | {} | {} | {} | {} | ${:.5} |\n",
            e.started_utc,
            e.session_id,
            video_cell,
            prompts_cell,
            e.turns,
            time_s,
            e.total_cost_usd
        ));
    }
    out
}

/// Pure-std UTC timestamp formatter (`YYYYMMDD_HHMMSS` for filenames, `YYYY-MM-DD HH:MM:SS` for tables).
fn utc_timestamps() -> (String, String) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    // Howard Hinnant civil-from-days algorithm (UTC).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    (
        format!("{y:04}{m:02}{d:02}_{hour:02}{min:02}{sec:02}"),
        format!("{y:04}-{m:02}-{d:02} {hour:02}:{min:02}:{sec:02}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_sessions_markdown_with_links_prompts_time_and_cost() {
        let entries = vec![SessionEntry {
            session_id: "sess_abc123".into(),
            started_utc: "2026-12-24 18:20:00".into(),
            video_rel_path: "videos/20261224_182000_sess_abc123.mp4".into(),
            prompts: vec![
                "open google maps | find India Gate".into(),
                "zoom in".into(),
            ],
            turns: 2,
            total_decision_ms: 9400.0,
            session_elapsed_s: 14.2,
            total_cost_usd: 0.00235,
            frames_written: 18,
            frames_dropped: 0,
        }];
        let md = render_sessions_markdown(&entries);
        assert!(md.contains(
            "| Started (UTC) | Session | Video | Prompts | Turns | Total Time | Total Cost |"
        ));
        assert!(
            md.contains(
                "[20261224_182000_sess_abc123.mp4](videos/20261224_182000_sess_abc123.mp4)"
            )
        );
        assert!(md.contains("1. open google maps \\| find India Gate<br>2. zoom in"));
        assert!(md.contains("$0.00235"));
        assert!(md.contains("9.4 s"));
    }
}
