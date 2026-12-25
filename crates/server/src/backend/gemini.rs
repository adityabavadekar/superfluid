//! Direct streaming Gemini API backend (`thinkingBudget: 0`, locked prefix
//! system instruction, rolling 3-frame compaction, and token/cost accounting).
//!
//! Uses a shared persistent native Rust HTTP/2 + rustls connection pool
//! (`reqwest::Client` with `tcp_nodelay` and 90 s idle keep-alive) — zero
//! `curl` subprocess forks, zero temp header files, and `0 ms` DNS/TCP/TLS
//! overhead on warm turns.

use super::{PlanRequest, StreamingBackend, UsageStats};
use crate::prompts::{UNIFIED_DSL_SYSTEM, user_message_with_memory};
use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use std::{sync::OnceLock, time::Duration};
use superfluid_protocol::transport::BoxFuture;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Shared persistent HTTP/2 + TLS keep-alive client used across Gemini and
/// OpenAI-compatible providers (`0 ms` handshake on warm turns).
pub fn shared_http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .tcp_nodelay(true)
            .pool_idle_timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(4)
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(30))
            .build()
            .expect("build shared HTTP/2 client")
    })
}

/// Fire-and-forget TLS + HTTP/2 socket warmup for Gemini at speech onset (`POST /prefill`)
/// so even after a long idle period, DNS + TCP + TLS 1.3 are already established before
/// `EndOfTurn` fires (`$0` API cost).
pub fn warm_gemini_connection() {
    tokio::spawn(async {
        let warm_url = match (
            std::env::var("VERTEX_PROJECT")
                .ok()
                .filter(|s| !s.is_empty()),
            std::env::var("VERTEX_ACCESS_TOKEN")
                .ok()
                .filter(|s| !s.is_empty()),
        ) {
            (Some(_), Some(_)) => {
                let loc = std::env::var("VERTEX_LOCATION")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "asia-south1".into());
                format!("https://{loc}-aiplatform.googleapis.com/")
            }
            _ => "https://generativelanguage.googleapis.com/".into(),
        };
        let _ = shared_http_client()
            .head(&warm_url)
            .timeout(Duration::from_secs(3))
            .send()
            .await;
    });
}

/// Official Gemini API paid-tier pricing (USD per 1M input/output tokens) for
/// accurate session cost accounting in telemetry logs.
fn pricing_for_model(model: &str) -> (f64, f64) {
    let m = model.to_ascii_lowercase();
    if m.contains("3.1-flash-lite") {
        (0.25, 1.50)
    } else if m.contains("3-flash") {
        (0.50, 3.00)
    } else if m.contains("3.6-flash") || m.contains("3.8-flash") {
        (0.75, 3.75)
    } else if m.contains("2.5-flash-lite") {
        (0.10, 0.40)
    } else {
        // `gemini-2.5-flash` / `gemini-3.5-flash-lite` standard tier
        (0.30, 2.50)
    }
}

pub struct GeminiBackend {
    model: String,
    api_key: String,
}

impl GeminiBackend {
    pub fn from_env(model: String) -> Result<Self> {
        let raw = std::env::var("GEMINI_API_KEY")
            .context("GEMINI_API_KEY must be set when using --backend gemini")?;
        let api_key = raw
            .split(',')
            .map(str::trim)
            .find(|s| !s.is_empty())
            .unwrap_or("")
            .to_string();
        Self::with_key(model, api_key)
    }

    /// Construct with an explicit API key (used by dynamic `PoolBackend` configs).
    pub fn with_key(model: String, api_key: String) -> Result<Self> {
        if api_key.trim().is_empty() {
            bail!("GEMINI_API_KEY is empty");
        }
        Ok(Self { model, api_key })
    }

    pub fn build_payload(req: &PlanRequest) -> Value {
        let mut parts = Vec::new();
        let latest = if !req.jpeg.is_empty() {
            Some(&req.jpeg)
        } else {
            req.hot_frames.last().filter(|f| !f.is_empty())
        };
        if let Some(frame) = latest {
            parts.push(json!({
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": B64.encode(frame)
                }
            }));
        }

        let text = user_message_with_memory(req, true);
        parts.push(json!({"text": text}));

        // Keep initial `[system_instruction, initial_user(image+prompt)]` byte-identical
        // across multi-step turns and append `(model, user[+fresh_image])` deltas so
        // Gemini's implicit prefix cache reuses earlier context while older images prune cleanly.
        let mut contents = vec![json!({"role": "user", "parts": parts})];
        for turn in &req.chain_turns {
            contents.push(json!({"role": "model", "parts": [{"text": turn.assistant}]}));
            let mut u_parts = Vec::new();
            if let Some(frame) = &turn.jpeg
                && !frame.is_empty()
            {
                u_parts.push(json!({
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": B64.encode(frame)
                    }
                }));
            }
            u_parts.push(json!({"text": turn.user}));
            contents.push(json!({"role": "user", "parts": u_parts}));
        }

        let sys = req.system_prompt.as_deref().unwrap_or(UNIFIED_DSL_SYSTEM);
        let thinking_budget = req
            .thinking_budget_override
            .unwrap_or(if req.escalate_model { 512 } else { 0 });
        // Gemini counts `thinkingBudget` tokens against `maxOutputTokens`; ensure
        // enough headroom for the JSON/DSL payload even when thinking is active.
        let max_out = if req.system_prompt.is_some() {
            (thinking_budget + 1024).max(1536)
        } else {
            48
        };
        let media_res = req
            .media_resolution_override
            .map(str::to_string)
            .or_else(|| {
                std::env::var("SUPERFLUID_MEDIA_RESOLUTION")
                    .ok()
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "MEDIA_RESOLUTION_MEDIUM".into());
        let mut gen_cfg = json!({
            "temperature": 0,
            "maxOutputTokens": max_out,
            "mediaResolution": media_res,
            "thinkingConfig": {"thinkingBudget": thinking_budget}
        });
        if req.system_prompt.is_some()
            && (!crate::prompts::is_dsl_mode() || req.thinking_budget_override.is_some())
            && let Some(obj) = gen_cfg.as_object_mut()
        {
            obj.insert("responseMimeType".into(), json!("application/json"));
        }
        json!({
            "system_instruction": {"parts": [{"text": sys}]},
            "contents": contents,
            "generationConfig": gen_cfg
        })
    }
}

impl StreamingBackend for GeminiBackend {
    fn name(&self) -> &'static str {
        "gemini"
    }

    fn stream<'a>(
        &'a self,
        req: PlanRequest,
        chunks: mpsc::Sender<String>,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<UsageStats>> {
        Box::pin(async move {
            let body = serde_json::to_vec(&Self::build_payload(&req))?;
            // Optional Vertex AI regional endpoint (e.g. `VERTEX_LOCATION=asia-south1`,
            // `VERTEX_PROJECT=<id>`, `VERTEX_ACCESS_TOKEN=<oauth-token>`) for lower RTT
            // from South Asia; defaults to Gemini Developer API.
            let vertex_project = std::env::var("VERTEX_PROJECT")
                .ok()
                .filter(|s| !s.is_empty());
            let vertex_token = std::env::var("VERTEX_ACCESS_TOKEN")
                .ok()
                .filter(|s| !s.is_empty());
            let (url, req_builder) = if let (Some(project), Some(token)) =
                (vertex_project, vertex_token)
            {
                let loc = std::env::var("VERTEX_LOCATION")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "asia-south1".into());
                let v_url = format!(
                    "https://{loc}-aiplatform.googleapis.com/v1/projects/{project}/locations/{loc}/publishers/google/models/{}:streamGenerateContent?alt=sse",
                    self.model
                );
                let rb = shared_http_client()
                    .post(&v_url)
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {token}"))
                    .body(body);
                (v_url, rb)
            } else {
                let d_url = format!(
                    "https://generativelanguage.googleapis.com/v1beta/models/{}:streamGenerateContent?alt=sse",
                    self.model
                );
                let rb = shared_http_client()
                    .post(&d_url)
                    .header("content-type", "application/json")
                    .header("x-goog-api-key", &self.api_key)
                    .body(body);
                (d_url, rb)
            };
            let _ = &url;
            let send_fut = req_builder.send();
            let mut resp = tokio::select! {
                _ = cancel.cancelled() => return Ok(UsageStats::default()),
                res = send_fut => res.context("Gemini HTTP/2 request failed")?,
            };
            let status = resp.status();
            if !status.is_success() {
                let err_body = resp.text().await.unwrap_or_default();
                let snippet: String = err_body.chars().take(320).collect();
                bail!(
                    "gemini/{} failed (HTTP {}): {}",
                    self.model,
                    status.as_u16(),
                    snippet.trim()
                );
            }

            let mut usage = UsageStats::default();
            let mut saw_any = false;
            let mut line_buf = Vec::<u8>::with_capacity(2048);
            let mut raw_err = String::new();
            let mut process_line = |raw_line: &[u8]| {
                let Ok(line) = std::str::from_utf8(raw_line) else {
                    return;
                };
                let trimmed = line.trim();
                let Some(data) = trimmed.strip_prefix("data:") else {
                    if !trimmed.is_empty() && raw_err.len() < 320 {
                        raw_err.push_str(trimmed);
                        raw_err.push(' ');
                    }
                    return;
                };
                if let Ok(val) = serde_json::from_str::<Value>(data.trim()) {
                    if let Some(text) = val["candidates"][0]["content"]["parts"][0]["text"].as_str()
                        && !text.is_empty()
                    {
                        saw_any = true;
                        let _ = chunks.try_send(text.to_string());
                    }
                    if let Some(u) = val.get("usageMetadata") {
                        usage.prompt_tokens = u["promptTokenCount"]
                            .as_u64()
                            .unwrap_or(usage.prompt_tokens);
                        usage.completion_tokens = u["candidatesTokenCount"]
                            .as_u64()
                            .unwrap_or(usage.completion_tokens);
                        usage.cached_tokens = u["cachedContentTokenCount"]
                            .as_u64()
                            .unwrap_or(usage.cached_tokens);
                        let (in_usd, out_usd) = pricing_for_model(&self.model);
                        usage.estimated_cost_usd = (usage.prompt_tokens as f64 / 1_000_000.0)
                            * in_usd
                            + (usage.completion_tokens as f64 / 1_000_000.0) * out_usd;
                    }
                }
            };

            loop {
                let next = tokio::select! {
                    _ = cancel.cancelled() => return Ok(usage),
                    chunk = resp.chunk() => chunk.context("Gemini SSE chunk read failed")?,
                };
                let Some(bytes) = next else { break };
                line_buf.extend_from_slice(&bytes);
                while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = line_buf.drain(..=pos).collect();
                    process_line(&line);
                }
            }
            if !line_buf.is_empty() {
                process_line(&line_buf);
            }
            if !saw_any {
                bail!(
                    "gemini/{} returned empty SSE stream: {}",
                    self.model,
                    raw_err.trim()
                );
            }
            Ok(usage)
        })
    }
}
