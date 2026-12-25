//! Dynamic, config-driven inference pool (`PoolBackend`) with priority-first
//! model selection, multi-key rotation, cooldown failover, and TTFB hedging.
//!
//! Any OpenAI-compatible provider (Groq, OpenRouter, Together, Fireworks,
//! DeepSeek, vLLM, llama.cpp) or Gemini endpoint plugs in via a JSON config file
//! (`--providers <path>` or `config/providers.json`) with **zero code changes**.
//!
//! Scheduling rotates across distinct provider/key slots (`gemini`, `gemini#2`, ...)
//! while keeping each provider's `models` list **priority-first** (always preferring
//! index `0` on healthy turns and reserving secondary models for cooldown failover
//! or tail-spike hedging). If the primary slot does not produce a first chunk within
//! `SUPERFLUID_HEDGE_MS` (default `3500 ms`), the next matching candidate races in
//! parallel and the slower stream is cancelled immediately.

use super::{
    PlanRequest, StreamingBackend, UsageStats,
    gemini::{GeminiBackend, shared_http_client},
};
use crate::prompts::{UNIFIED_DSL_SYSTEM, user_message_with_memory};
use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use serde_json::{Map, Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use superfluid_protocol::transport::BoxFuture;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Wire protocol family spoken by a configured provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderKind {
    OpenAiCompat,
    Gemini,
}

/// One provider entry loaded from `providers.json` (or built-in defaults).
#[derive(Debug, Clone)]
pub struct ProviderConfig {
    pub name: String,
    pub kind: ProviderKind,
    pub endpoint: String,
    pub api_key_env: Option<String>,
    pub vision: bool,
    pub models: Vec<String>,
    pub extra_headers: BTreeMap<String, String>,
    pub extra_body: Map<String, Value>,
    pub max_tokens: u64,
}

/// Top-level pool configuration.
#[derive(Debug, Clone)]
pub struct PoolConfig {
    pub cooldown_secs: u64,
    pub providers: Vec<ProviderConfig>,
}

/// Resolved `(provider, model)` identity from the most recent call.
#[derive(Debug, Clone, Default)]
pub struct LastSelection {
    pub provider: String,
    pub model: String,
    pub failovers: usize,
}

struct ActiveProvider {
    cfg: ProviderConfig,
    api_key: Option<String>,
}

/// Round-robin multi-provider, multi-model inference pool with cooldown failover.
pub struct PoolBackend {
    providers: Vec<Arc<ActiveProvider>>,
    cooldown: Duration,
    next_provider: AtomicUsize,
    cooldowns: Mutex<BTreeMap<(usize, usize), Instant>>,
    last: Mutex<LastSelection>,
}

impl PoolBackend {
    /// Load from explicit `path`, else `config/providers.json` if present,
    /// else built-in env-driven defaults (`groq` text-only, `gemini` vision,
    /// optional `openrouter` if `OPENROUTER_API_KEY` is set).
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let cfg = if let Some(p) = path {
            Self::parse_json(
                &fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?,
            )?
        } else if Path::new("config/providers.json").exists() {
            Self::parse_json(&fs::read_to_string("config/providers.json")?)?
        } else {
            Self::default_config()
        };
        Self::from_config(cfg)
    }

    /// Built-in default pool honoring current env keys (Groq vision excluded).
    pub fn default_config() -> PoolConfig {
        let mut groq_extra = Map::new();
        groq_extra.insert("reasoning_effort".into(), json!("low"));
        PoolConfig {
            cooldown_secs: 45,
            providers: vec![
                ProviderConfig {
                    name: "groq".into(),
                    kind: ProviderKind::OpenAiCompat,
                    endpoint: "https://api.groq.com/openai/v1/chat/completions".into(),
                    api_key_env: Some("GROQ_API_KEY".into()),
                    vision: false,
                    models: vec!["openai/gpt-oss-120b".into(), "openai/gpt-oss-20b".into()],
                    extra_headers: BTreeMap::new(),
                    extra_body: groq_extra,
                    max_tokens: 1536,
                },
                ProviderConfig {
                    name: "gemini".into(),
                    kind: ProviderKind::Gemini,
                    endpoint: "https://generativelanguage.googleapis.com/v1beta/models".into(),
                    api_key_env: Some("GEMINI_API_KEY".into()),
                    vision: true,
                    models: vec!["gemini-3.1-flash-lite".into(), "gemini-2.5-flash".into()],
                    extra_headers: BTreeMap::new(),
                    extra_body: Map::new(),
                    max_tokens: 1536,
                },
                ProviderConfig {
                    name: "openrouter".into(),
                    kind: ProviderKind::OpenAiCompat,
                    endpoint: "https://openrouter.ai/api/v1/chat/completions".into(),
                    api_key_env: Some("OPENROUTER_API_KEY".into()),
                    vision: true,
                    models: vec!["google/gemini-2.5-flash".into()],
                    extra_headers: BTreeMap::new(),
                    extra_body: Map::new(),
                    max_tokens: 64,
                },
            ],
        }
    }

    /// Parse a JSON provider config document without adding extra dependencies.
    pub fn parse_json(text: &str) -> Result<PoolConfig> {
        let val: Value = serde_json::from_str(text).context("parse providers JSON")?;
        let cooldown_secs = val["cooldown_secs"].as_u64().unwrap_or(45);
        let arr = val["providers"]
            .as_array()
            .context("providers config missing 'providers' array")?;
        let mut providers = Vec::new();
        for item in arr {
            let name = item["name"]
                .as_str()
                .context("provider missing 'name'")?
                .to_string();
            let kind = match item["kind"].as_str().unwrap_or("openai_compat") {
                "gemini" => ProviderKind::Gemini,
                "openai_compat" | "openai" => ProviderKind::OpenAiCompat,
                other => bail!("unknown provider kind '{other}' for '{name}'"),
            };
            let endpoint = item["endpoint"]
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| match kind {
                    ProviderKind::Gemini => {
                        "https://generativelanguage.googleapis.com/v1beta/models".into()
                    }
                    ProviderKind::OpenAiCompat => String::new(),
                });
            if endpoint.trim().is_empty() {
                bail!("provider '{name}' missing 'endpoint'");
            }
            let api_key_env = item["api_key_env"].as_str().map(str::to_string);
            let vision = item["vision"].as_bool().unwrap_or(false);
            let models: Vec<String> = item["models"]
                .as_array()
                .context("provider missing 'models' array")?
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .filter(|m| !m.trim().is_empty())
                .collect();
            if models.is_empty() {
                bail!("provider '{name}' has no models");
            }
            let mut extra_headers = BTreeMap::new();
            if let Some(obj) = item["extra_headers"].as_object() {
                for (k, v) in obj {
                    if let Some(s) = v.as_str() {
                        extra_headers.insert(k.clone(), s.to_string());
                    }
                }
            }
            let extra_body = item["extra_body"].as_object().cloned().unwrap_or_default();
            let max_tokens = item["max_tokens"].as_u64().unwrap_or(64);
            providers.push(ProviderConfig {
                name,
                kind,
                endpoint,
                api_key_env,
                vision,
                models,
                extra_headers,
                extra_body,
                max_tokens,
            });
        }
        Ok(PoolConfig {
            cooldown_secs,
            providers,
        })
    }

    /// Construct a Groq-only OpenAI-compatible pool from `GROQ_API_KEY` (supports
    /// comma-separated multi-key rotation `GROQ_API_KEY="key1,key2"`).
    pub fn groq_from_env(override_model: Option<String>) -> Result<Self> {
        let model = override_model
            .filter(|s| !s.trim().is_empty())
            .or_else(|| std::env::var("GROQ_CHAT_MODEL").ok())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "openai/gpt-oss-120b".to_string());
        let mut groq_extra = Map::new();
        groq_extra.insert("reasoning_effort".into(), json!("low"));
        Self::from_config(PoolConfig {
            cooldown_secs: 45,
            providers: vec![ProviderConfig {
                name: "groq".into(),
                kind: ProviderKind::OpenAiCompat,
                endpoint: "https://api.groq.com/openai/v1/chat/completions".into(),
                api_key_env: Some("GROQ_API_KEY".into()),
                vision: false,
                models: vec![model],
                extra_headers: BTreeMap::new(),
                extra_body: groq_extra,
                max_tokens: 1536,
            }],
        })
    }

    /// Build a live pool, skipping providers whose required `api_key_env` is unset.
    /// Comma-separated keys (`GEMINI_API_KEY="key1,key2,..."`) automatically expand
    /// into separate round-robin / failover slots (`gemini`, `gemini#2`, ...).
    pub fn from_config(cfg: PoolConfig) -> Result<Self> {
        let mut active = Vec::new();
        for p in cfg.providers {
            if p.kind == ProviderKind::Gemini && p.api_key_env.is_none() {
                bail!("Gemini provider '{}' requires api_key_env", p.name);
            }
            match &p.api_key_env {
                Some(env_name) => {
                    let Ok(raw) = std::env::var(env_name) else {
                        continue;
                    };
                    let keys: Vec<String> = raw
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect();
                    if keys.is_empty() {
                        continue;
                    }
                    for (idx, key) in keys.into_iter().enumerate() {
                        let mut slot_cfg = p.clone();
                        if idx > 0 {
                            slot_cfg.name = format!("{}#{}", p.name, idx + 1);
                        }
                        active.push(Arc::new(ActiveProvider {
                            cfg: slot_cfg,
                            api_key: Some(key),
                        }));
                    }
                }
                None => {
                    active.push(Arc::new(ActiveProvider {
                        cfg: p,
                        api_key: None,
                    }));
                }
            }
        }
        if active.is_empty() {
            bail!(
                "provider pool has no active providers (check API keys in .env or config/providers.json)"
            );
        }
        Ok(Self {
            providers: active,
            cooldown: Duration::from_secs(cfg.cooldown_secs),
            next_provider: AtomicUsize::new(0),
            cooldowns: Mutex::new(BTreeMap::new()),
            last: Mutex::new(LastSelection::default()),
        })
    }

    /// Human-readable summary of active providers & models (never prints keys).
    pub fn summary(&self) -> String {
        self.providers
            .iter()
            .map(|p| {
                format!(
                    "{}[{}{}]({})",
                    p.cfg.name,
                    if p.cfg.vision { "vision" } else { "text" },
                    if p.cfg.kind == ProviderKind::Gemini {
                        ",gem"
                    } else {
                        ""
                    },
                    p.cfg.models.join("|")
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Most recent `(provider, model, failovers)` selected by `stream()`.
    #[allow(dead_code)]
    pub fn last_selection(&self) -> LastSelection {
        self.last.lock().unwrap().clone()
    }

    /// True if either `req.jpeg` or any chained turn carries an image.
    fn request_requires_vision(req: &PlanRequest) -> bool {
        !req.jpeg.is_empty()
            || req
                .chain_turns
                .iter()
                .any(|t| t.jpeg.as_ref().is_some_and(|j| !j.is_empty()))
    }

    /// Compute the priority-first candidate order `(provider_idx, model_idx)`.
    ///
    /// Rotates across distinct provider/key slots (`gemini`, `gemini#2`, ...) on
    /// every call while keeping each provider's `models` list strictly priority-first
    /// (all providers' model `0` ahead of any provider's fallback model `1`),
    /// honoring `require_vision` and skipping slots currently in cooldown.
    fn plan_candidates(&self, require_vision: bool, escalate_model: bool) -> Vec<(usize, usize)> {
        let now = Instant::now();
        let n_prov = self.providers.len();
        let start_p = self.next_provider.fetch_add(1, Ordering::Relaxed) % n_prov;
        let matching_providers: Vec<usize> = (0..n_prov)
            .map(|offset| (start_p + offset) % n_prov)
            .filter(|&i| !require_vision || self.providers[i].cfg.vision)
            .collect();
        if matching_providers.is_empty() {
            return Vec::new();
        }
        // For text-only calls, keep fast text-only tiers (all their models in
        // priority order) ahead of slower vision providers while keeping vision
        // providers as fallback.
        let mut all = Vec::new();
        let groups: Vec<Vec<usize>> = if !require_vision
            && matching_providers
                .iter()
                .any(|&i| !self.providers[i].cfg.vision)
        {
            let text_only: Vec<usize> = matching_providers
                .iter()
                .copied()
                .filter(|&i| !self.providers[i].cfg.vision)
                .collect();
            let vision_only: Vec<usize> = matching_providers
                .iter()
                .copied()
                .filter(|&i| self.providers[i].cfg.vision)
                .collect();
            vec![text_only, vision_only]
        } else {
            vec![matching_providers]
        };

        // Priority-first across model tiers (`model_idx = 0`, then `1`, ...) on healthy
        // turns, or escalated (`1..max`, then `0`) when recovering from stagnant steps.
        for group in groups {
            let max_models = group
                .iter()
                .map(|&i| self.providers[i].cfg.models.len())
                .max()
                .unwrap_or(0);
            let tier_order: Vec<usize> = if escalate_model && max_models > 1 {
                (1..max_models).chain(std::iter::once(0)).collect()
            } else {
                (0..max_models).collect()
            };
            for model_idx in tier_order {
                for &pi in &group {
                    if model_idx < self.providers[pi].cfg.models.len() {
                        all.push((pi, model_idx));
                    }
                }
            }
        }
        let cd = self.cooldowns.lock().unwrap();
        let healthy: Vec<(usize, usize)> = all
            .iter()
            .copied()
            .filter(|slot| cd.get(slot).is_none_or(|until| *until <= now))
            .collect();
        if healthy.is_empty() { all } else { healthy }
    }

    fn mark_cooldown(&self, slot: (usize, usize), extra: Duration) {
        self.cooldowns
            .lock()
            .unwrap()
            .insert(slot, Instant::now() + self.cooldown.max(extra));
    }

    fn build_openai_body(cfg: &ProviderConfig, model: &str, req: &PlanRequest) -> Value {
        let text = user_message_with_memory(req, cfg.vision);

        let user_content = if cfg.vision && !req.jpeg.is_empty() {
            json!([
                {
                    "type": "image_url",
                    "image_url": {"url": format!("data:image/jpeg;base64,{}", B64.encode(&req.jpeg))}
                },
                {"type": "text", "text": text}
            ])
        } else {
            json!(text)
        };

        let sys = req.system_prompt.as_deref().unwrap_or(UNIFIED_DSL_SYSTEM);
        let mut messages = vec![
            json!({"role": "system", "content": sys}),
            json!({"role": "user", "content": user_content}),
        ];
        for turn in &req.chain_turns {
            messages.push(json!({"role": "assistant", "content": turn.assistant}));
            let u_content = if cfg.vision
                && let Some(frame) = &turn.jpeg
                && !frame.is_empty()
            {
                json!([
                    {
                        "type": "image_url",
                        "image_url": {"url": format!("data:image/jpeg;base64,{}", B64.encode(frame))}
                    },
                    {"type": "text", "text": turn.user}
                ])
            } else {
                json!(turn.user)
            };
            messages.push(json!({"role": "user", "content": u_content}));
        }
        let temp = if req.escalate_model { 0.4 } else { 0.0 };
        let mut payload = json!({
            "model": model,
            "stream": true,
            "stream_options": {"include_usage": true},
            "temperature": temp,
            "max_tokens": cfg.max_tokens,
            "messages": messages
        });
        if let Some(obj) = payload.as_object_mut() {
            for (k, v) in &cfg.extra_body {
                obj.insert(k.clone(), v.clone());
            }
        }
        payload
    }

    async fn call_openai_compat(
        provider: &ActiveProvider,
        model: &str,
        req: &PlanRequest,
        chunks: &mpsc::Sender<String>,
        cancel: &CancellationToken,
    ) -> Result<UsageStats> {
        let body = serde_json::to_vec(&Self::build_openai_body(&provider.cfg, model, req))?;
        let mut rb = shared_http_client()
            .post(&provider.cfg.endpoint)
            .header("content-type", "application/json")
            .header("user-agent", "superfluid/0.4");
        if let Some(key) = &provider.api_key {
            rb = rb.header("authorization", format!("Bearer {key}"));
        }
        for (k, v) in &provider.cfg.extra_headers {
            rb = rb.header(k.as_str(), v.as_str());
        }
        let send_fut = rb.body(body).send();
        let mut resp = tokio::select! {
            _ = cancel.cancelled() => return Ok(UsageStats::default()),
            res = send_fut => res.with_context(|| format!("HTTP/2 request failed for {}", provider.cfg.name))?,
        };
        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            let snippet: String = err_body.chars().take(240).collect();
            bail!(
                "{}/{} failed (HTTP {}): {}",
                provider.cfg.name,
                model,
                status.as_u16(),
                snippet.trim()
            );
        }

        let mut usage = UsageStats::default();
        let mut saw_any = false;
        let mut done = false;
        let mut line_buf = Vec::<u8>::with_capacity(2048);
        let mut raw_err = String::new();
        let mut process_line = |raw_line: &[u8]| -> bool {
            let Ok(line) = std::str::from_utf8(raw_line) else {
                return false;
            };
            let trimmed = line.trim();
            let Some(data) = trimmed.strip_prefix("data:") else {
                if !trimmed.is_empty() && raw_err.len() < 240 {
                    raw_err.push_str(trimmed);
                    raw_err.push(' ');
                }
                return false;
            };
            let data = data.trim();
            if data == "[DONE]" {
                return true;
            }
            if let Ok(val) = serde_json::from_str::<Value>(data) {
                saw_any = true;
                if let Some(delta) = val["choices"][0]["delta"]["content"].as_str()
                    && !delta.is_empty()
                {
                    let _ = chunks.try_send(delta.to_string());
                }
                if let Some(u) = val.get("usage") {
                    usage.prompt_tokens =
                        u["prompt_tokens"].as_u64().unwrap_or(usage.prompt_tokens);
                    usage.completion_tokens = u["completion_tokens"]
                        .as_u64()
                        .unwrap_or(usage.completion_tokens);
                    usage.cached_tokens = u["prompt_tokens_details"]["cached_tokens"]
                        .as_u64()
                        .unwrap_or(usage.cached_tokens);
                }
            }
            false
        };

        loop {
            if done {
                break;
            }
            let next = tokio::select! {
                _ = cancel.cancelled() => return Ok(usage),
                chunk = resp.chunk() => chunk.with_context(|| format!("SSE read failed for {}", provider.cfg.name))?,
            };
            let Some(bytes) = next else { break };
            line_buf.extend_from_slice(&bytes);
            while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = line_buf.drain(..=pos).collect();
                if process_line(&line) {
                    done = true;
                    break;
                }
            }
        }
        if !line_buf.is_empty() && !done {
            let _ = process_line(&line_buf);
        }
        if !saw_any {
            bail!(
                "{}/{} returned empty stream: {}",
                provider.cfg.name,
                model,
                raw_err.trim()
            );
        }
        Ok(usage)
    }

    async fn call_gemini(
        provider: &ActiveProvider,
        model: &str,
        req: &PlanRequest,
        chunks: &mpsc::Sender<String>,
        cancel: &CancellationToken,
    ) -> Result<UsageStats> {
        let Some(key) = &provider.api_key else {
            bail!("gemini provider '{}' missing API key", provider.cfg.name);
        };
        let backend = GeminiBackend::with_key(model.to_string(), key.clone())?;
        backend
            .stream(req.clone(), chunks.clone(), cancel.clone())
            .await
    }

    fn spawn_slot(
        provider: Arc<ActiveProvider>,
        model: String,
        req: PlanRequest,
        cancel: CancellationToken,
    ) -> (
        mpsc::Receiver<String>,
        tokio::task::JoinHandle<Result<UsageStats>>,
    ) {
        let (tx, rx) = mpsc::channel::<String>(32);
        let handle = tokio::spawn(async move {
            match provider.cfg.kind {
                ProviderKind::OpenAiCompat => {
                    Self::call_openai_compat(&provider, &model, &req, &tx, &cancel).await
                }
                ProviderKind::Gemini => {
                    Self::call_gemini(&provider, &model, &req, &tx, &cancel).await
                }
            }
        });
        (rx, handle)
    }

    async fn drain_slot(
        first_chunk: String,
        mut rx: mpsc::Receiver<String>,
        handle: tokio::task::JoinHandle<Result<UsageStats>>,
        chunks: &mpsc::Sender<String>,
        cancel: &CancellationToken,
    ) -> Result<UsageStats> {
        let _ = chunks.send(first_chunk).await;
        while !cancel.is_cancelled() {
            let next = tokio::select! {
                _ = cancel.cancelled() => break,
                item = rx.recv() => item,
            };
            let Some(c) = next else { break };
            let _ = chunks.send(c).await;
        }
        handle
            .await
            .map_err(|e| anyhow::anyhow!("pool slot join error: {e}"))?
    }

    fn record_slot_error(
        &self,
        slot: (usize, usize),
        attempt: usize,
        will_failover: bool,
        e: &anyhow::Error,
    ) {
        let p = &self.providers[slot.0];
        let model = &p.cfg.models[slot.1];
        let msg = e.to_string();
        let is_rate_limit = msg.contains("429")
            || msg.to_lowercase().contains("rate limit")
            || msg.to_lowercase().contains("resource_exhausted");
        let cd = if is_rate_limit {
            Duration::from_secs(60)
        } else {
            self.cooldown
        };
        crate::dashboard::record(json!({
            "ns": superfluid_protocol::now_ns(),
            "event": "LLM_ERROR",
            "component": "pool",
            "provider": p.cfg.name,
            "model": model,
            "rate_limited": is_rate_limit,
            "cooldown_secs": cd.as_secs(),
            "attempt": attempt,
            "will_failover": will_failover,
            "error": msg.chars().take(280).collect::<String>()
        }));
        self.mark_cooldown(slot, cd);
    }
}

impl StreamingBackend for PoolBackend {
    fn name(&self) -> &'static str {
        "pool"
    }

    fn stream<'a>(
        &'a self,
        req: PlanRequest,
        chunks: mpsc::Sender<String>,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<UsageStats>> {
        Box::pin(async move {
            let require_vision = Self::request_requires_vision(&req);
            let candidates = self.plan_candidates(require_vision, req.escalate_model);
            if candidates.is_empty() {
                bail!("no matching providers available (require_vision={require_vision})");
            }
            let total_candidates = candidates.len();
            let mut last_err = None;
            let mut start_idx = 0usize;

            // TTFB tail-spike hedging: if the primary slot does not emit its first
            // token within `SUPERFLUID_HEDGE_MS` (default 2400 ms), race candidate #2
            // in parallel and cancel the slower stream on first chunk.
            let hedge_ms = std::env::var("SUPERFLUID_HEDGE_MS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(2400);
            let can_hedge = hedge_ms > 0
                && candidates.len() >= 2
                && (!require_vision || self.providers[candidates[1].0].cfg.vision);

            if can_hedge && !cancel.is_cancelled() {
                let slot0 = candidates[0];
                let slot1 = candidates[1];
                let p0 = self.providers[slot0.0].clone();
                let m0 = p0.cfg.models[slot0.1].clone();
                let c0 = cancel.child_token();
                let (mut rx0, h0) =
                    Self::spawn_slot(p0.clone(), m0.clone(), req.clone(), c0.clone());

                enum FirstWait {
                    Chunk(String),
                    Closed,
                    TimedOut,
                    Cancelled,
                }
                let wait0 = tokio::select! {
                    _ = cancel.cancelled() => FirstWait::Cancelled,
                    res = rx0.recv() => match res {
                        Some(s) => FirstWait::Chunk(s),
                        None => FirstWait::Closed,
                    },
                    _ = tokio::time::sleep(Duration::from_millis(hedge_ms)) => FirstWait::TimedOut,
                };

                match wait0 {
                    FirstWait::Cancelled => {
                        c0.cancel();
                        return Ok(UsageStats::default());
                    }
                    FirstWait::Chunk(first) => {
                        let usage = Self::drain_slot(first, rx0, h0, &chunks, &cancel).await?;
                        *self.last.lock().unwrap() = LastSelection {
                            provider: p0.cfg.name.clone(),
                            model: m0,
                            failovers: 0,
                        };
                        return Ok(usage);
                    }
                    FirstWait::Closed => {
                        let err = match h0.await {
                            Ok(Ok(usage)) => {
                                *self.last.lock().unwrap() = LastSelection {
                                    provider: p0.cfg.name.clone(),
                                    model: m0,
                                    failovers: 0,
                                };
                                return Ok(usage);
                            }
                            Ok(Err(e)) => e,
                            Err(e) => anyhow::anyhow!("pool slot join error: {e}"),
                        };
                        self.record_slot_error(slot0, 1, total_candidates > 1, &err);
                        last_err = Some(err);
                        start_idx = 1;
                    }
                    FirstWait::TimedOut => {
                        let p1 = self.providers[slot1.0].clone();
                        let m1 = p1.cfg.models[slot1.1].clone();
                        let c1 = cancel.child_token();
                        let (mut rx1, h1) =
                            Self::spawn_slot(p1.clone(), m1.clone(), req.clone(), c1.clone());

                        let mut h0_opt = Some(h0);
                        let mut h1_opt = Some(h1);
                        let mut rx0_alive = true;
                        let mut rx1_alive = true;

                        while rx0_alive || rx1_alive {
                            enum RaceEvent {
                                Cancelled,
                                Primary(Option<String>),
                                Hedge(Option<String>),
                            }
                            let ev = tokio::select! {
                                _ = cancel.cancelled() => RaceEvent::Cancelled,
                                r = rx0.recv(), if rx0_alive => RaceEvent::Primary(r),
                                r = rx1.recv(), if rx1_alive => RaceEvent::Hedge(r),
                            };
                            match ev {
                                RaceEvent::Cancelled => {
                                    c0.cancel();
                                    c1.cancel();
                                    return Ok(UsageStats::default());
                                }
                                RaceEvent::Primary(Some(first)) => {
                                    c1.cancel();
                                    let h0 = h0_opt.take().unwrap();
                                    let usage =
                                        Self::drain_slot(first, rx0, h0, &chunks, &cancel).await?;
                                    *self.last.lock().unwrap() = LastSelection {
                                        provider: p0.cfg.name.clone(),
                                        model: m0,
                                        failovers: 0,
                                    };
                                    return Ok(usage);
                                }
                                RaceEvent::Hedge(Some(first)) => {
                                    c0.cancel();
                                    crate::dashboard::record(json!({
                                        "ns": superfluid_protocol::now_ns(),
                                        "event": "LLM_HEDGE_WIN",
                                        "component": "pool",
                                        "primary_provider": p0.cfg.name,
                                        "primary_model": m0,
                                        "winner_provider": p1.cfg.name,
                                        "winner_model": m1,
                                        "hedge_ms": hedge_ms
                                    }));
                                    let h1 = h1_opt.take().unwrap();
                                    let usage =
                                        Self::drain_slot(first, rx1, h1, &chunks, &cancel).await?;
                                    *self.last.lock().unwrap() = LastSelection {
                                        provider: p1.cfg.name.clone(),
                                        model: m1,
                                        failovers: 1,
                                    };
                                    return Ok(usage);
                                }
                                RaceEvent::Primary(None) => {
                                    rx0_alive = false;
                                    if let Some(h0) = h0_opt.take()
                                        && let Ok(Err(e)) = h0.await
                                    {
                                        self.record_slot_error(
                                            slot0,
                                            1,
                                            rx1_alive || total_candidates > 2,
                                            &e,
                                        );
                                        last_err = Some(e);
                                    }
                                }
                                RaceEvent::Hedge(None) => {
                                    rx1_alive = false;
                                    if let Some(h1) = h1_opt.take()
                                        && let Ok(Err(e)) = h1.await
                                    {
                                        self.record_slot_error(
                                            slot1,
                                            2,
                                            rx0_alive || total_candidates > 2,
                                            &e,
                                        );
                                        last_err = Some(e);
                                    }
                                }
                            }
                        }
                        start_idx = 2;
                    }
                }
            }

            for (idx, (pi, mi)) in candidates.into_iter().enumerate().skip(start_idx) {
                if cancel.is_cancelled() {
                    return Ok(UsageStats::default());
                }
                let p = &self.providers[pi];
                let model = &p.cfg.models[mi];
                let res = match p.cfg.kind {
                    ProviderKind::OpenAiCompat => {
                        Self::call_openai_compat(p, model, &req, &chunks, &cancel).await
                    }
                    ProviderKind::Gemini => {
                        Self::call_gemini(p, model, &req, &chunks, &cancel).await
                    }
                };
                match res {
                    Ok(usage) => {
                        if idx > 0 {
                            crate::dashboard::record(json!({
                                "ns": superfluid_protocol::now_ns(),
                                "event": "LLM_FAILOVER",
                                "component": "pool",
                                "provider": p.cfg.name,
                                "model": model,
                                "vision": p.cfg.vision,
                                "failovers": idx
                            }));
                        }
                        *self.last.lock().unwrap() = LastSelection {
                            provider: p.cfg.name.clone(),
                            model: model.clone(),
                            failovers: idx,
                        };
                        return Ok(usage);
                    }
                    Err(e) => {
                        self.record_slot_error((pi, mi), idx + 1, idx + 1 < total_candidates, &e);
                        last_err = Some(e);
                    }
                }
            }
            Err(last_err.unwrap_or_else(|| anyhow::anyhow!("all providers in pool failed")))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_gemini_without_key_configuration() -> Result<()> {
        let cfg = PoolBackend::parse_json(
            r#"{"providers":[{"kind":"gemini","name":"gemini","models":["vision"]}]}"#,
        )?;
        assert!(PoolBackend::from_config(cfg).is_err());
        Ok(())
    }

    #[test]
    fn parses_dynamic_provider_config_and_uses_priority_first_models() -> Result<()> {
        let json = r#"{
            "cooldown_secs": 30,
            "providers": [
                {
                    "name": "groq",
                    "kind": "openai_compat",
                    "endpoint": "https://api.groq.com/openai/v1/chat/completions",
                    "vision": false,
                    "models": ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
                },
                {
                    "name": "openrouter",
                    "kind": "openai_compat",
                    "endpoint": "https://openrouter.ai/api/v1/chat/completions",
                    "vision": true,
                    "models": ["google/gemini-2.5-flash"]
                },
                {
                    "name": "local",
                    "kind": "openai_compat",
                    "endpoint": "http://localhost:8000/v1/chat/completions",
                    "vision": true,
                    "models": ["gemini-3.1-flash-lite", "gemini-2.5-flash"]
                }
            ]
        }"#;
        let cfg = PoolBackend::parse_json(json)?;
        let pool = PoolBackend::from_config(cfg)?;

        // Vision requests MUST exclude text-only Groq completely.
        let vision_order = pool.plan_candidates(true, false);
        assert!(
            vision_order
                .iter()
                .all(|&(pi, _)| pool.providers[pi].cfg.vision)
        );
        assert!(
            vision_order
                .iter()
                .all(|&(pi, _)| pool.providers[pi].cfg.name != "groq")
        );
        // Priority-first: primary models (idx 0) always precede fallback models (idx 1).
        let last_primary = vision_order.iter().rposition(|&(_, mi)| mi == 0).unwrap();
        let first_fallback = vision_order.iter().position(|&(_, mi)| mi == 1).unwrap();
        assert!(last_primary < first_fallback);

        // Escalation promotes stronger model tiers (idx 1) ahead of fast default (idx 0).
        let escalated = pool.plan_candidates(true, true);
        assert_eq!(escalated[0].1, 1);

        // Text requests prefer fast text-only providers first and keep model 0 sticky.
        let t1 = pool.plan_candidates(false, false);
        let t2 = pool.plan_candidates(false, false);
        assert_eq!(pool.providers[t1[0].0].cfg.name, "groq");
        assert_eq!(t1[0].1, 0);
        assert_eq!(t2[0].1, 0);

        // Cooldown removes a failing primary slot and promotes fallback model 1.
        pool.mark_cooldown((0, 0), Duration::from_secs(60));
        let t3 = pool.plan_candidates(false, false);
        assert!(!t3.contains(&(0, 0)));
        assert_eq!(t3[0], (0, 1));

        // Comma-separated multi-key env var expands into distinct failover slots
        // and rotates keys while keeping primary model 0 sticky on every key.
        unsafe { std::env::set_var("SUPERFLUID_TEST_MULTI_KEYS", "k1, k2 , ,k3") };
        let multi = PoolBackend::from_config(PoolConfig {
            cooldown_secs: 30,
            providers: vec![ProviderConfig {
                name: "gemini".into(),
                kind: ProviderKind::Gemini,
                endpoint: "https://generativelanguage.googleapis.com/v1beta/models".into(),
                api_key_env: Some("SUPERFLUID_TEST_MULTI_KEYS".into()),
                vision: true,
                models: vec!["gemini-3.1-flash-lite".into(), "gemini-2.5-flash".into()],
                extra_headers: BTreeMap::new(),
                extra_body: Map::new(),
                max_tokens: 1536,
            }],
        })?;
        unsafe { std::env::remove_var("SUPERFLUID_TEST_MULTI_KEYS") };
        let names: Vec<&str> = multi
            .providers
            .iter()
            .map(|p| p.cfg.name.as_str())
            .collect();
        assert_eq!(names, vec!["gemini", "gemini#2", "gemini#3"]);
        let m1 = multi.plan_candidates(true, false);
        let m2 = multi.plan_candidates(true, false);
        assert_eq!(m1[0].1, 0);
        assert_eq!(m2[0].1, 0);
        assert_ne!(m1[0].0, m2[0].0);

        let pruned_root_req = PlanRequest {
            epoch: 1,
            frame: 10,
            resolution: [1280, 800],
            jpeg: bytes::Bytes::new(),
            hot_frames: Vec::new(),
            user_prompt: "continue".into(),
            episodic_summary: String::new(),
            recalled_context: Vec::new(),
            system_prompt: None,
            chain_turns: vec![crate::backend::ChainTurn {
                assistant: "C 100 100".into(),
                user: "fresh frame".into(),
                jpeg: Some(bytes::Bytes::from_static(&[0xff, 0xd8, 0xff])),
            }],
            escalate_model: false,
            media_resolution_override: None,
            thinking_budget_override: None,
        };
        assert!(PoolBackend::request_requires_vision(&pruned_root_req));
        Ok(())
    }
}
