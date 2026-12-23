//! Dynamic, config-driven round-robin inference pool (`PoolBackend`).
//!
//! Any OpenAI-compatible provider (Groq, OpenRouter, Together, Fireworks,
//! DeepSeek, vLLM, llama.cpp) or Gemini endpoint plugs in via a JSON config file
//! (`--providers <path>` or `config/providers.json`) with **zero code changes**.
//!
//! Scheduling interleaves across providers while each provider rotates its own
//! `models` list in round-robin order. Failed or rate-limited `(provider, model)`
//! slots enter a temporary cooldown and fail over immediately to the next healthy
//! matching slot. Slots are capability-filtered by `vision` so frame requests
//! never route to text-only models (Groq vision is intentionally excluded).

use super::{
    PlanRequest, StreamingBackend, UsageStats,
    gemini::{GeminiBackend, shared_http_client},
    prompt::SYSTEM_PREFIX,
};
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
    next_model: AtomicUsize,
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
            if endpoint.is_empty() {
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
                            next_model: AtomicUsize::new(0),
                        }));
                    }
                }
                None => {
                    active.push(Arc::new(ActiveProvider {
                        cfg: p,
                        api_key: None,
                        next_model: AtomicUsize::new(0),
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

    /// Compute the interleaved candidate order `(provider_idx, model_idx)`
    /// starting at the next round-robin cursor, honoring `require_vision` and
    /// skipping slots currently in cooldown (unless *every* matching slot is cooling).
    fn plan_candidates(&self, require_vision: bool) -> Vec<(usize, usize)> {
        let now = Instant::now();
        let n_prov = self.providers.len();
        let start_p = self.next_provider.fetch_add(1, Ordering::Relaxed) % n_prov;
        let mut matching_providers: Vec<usize> = (0..n_prov)
            .map(|offset| (start_p + offset) % n_prov)
            .filter(|&i| !require_vision || self.providers[i].cfg.vision)
            .collect();
        if matching_providers.is_empty() {
            return Vec::new();
        }
        // For text-only calls, prefer fast text-only providers (e.g. Groq) ahead
        // of slower vision providers while keeping vision providers as failover.
        if !require_vision
            && matching_providers
                .iter()
                .any(|&i| !self.providers[i].cfg.vision)
        {
            matching_providers.sort_by_key(|&i| self.providers[i].cfg.vision);
        }
        let max_models = matching_providers
            .iter()
            .map(|&i| self.providers[i].cfg.models.len())
            .max()
            .unwrap_or(0);

        // Interleave providers across model rounds so consecutive requests
        // alternate providers AND rotate each provider's own model list.
        let mut all = Vec::new();
        for round in 0..max_models {
            for &pi in &matching_providers {
                let p = &self.providers[pi];
                let m_len = p.cfg.models.len();
                if round >= m_len {
                    continue;
                }
                let base = if round == 0 {
                    p.next_model.fetch_add(1, Ordering::Relaxed) % m_len
                } else {
                    (p.next_model.load(Ordering::Relaxed) + round - 1) % m_len
                };
                all.push((pi, base));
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
        let mut text = String::new();
        text.push_str("User command: ");
        text.push_str(&req.user_prompt);
        if cfg.vision && req.system_prompt.is_none() {
            text.push_str("\n(Coordinates: x=left->right 0..1000, y=top->bottom 0..1000. Emit:\nACT\nC 500 300)");
        }
        if !req.recalled_context.is_empty() {
            text.push_str("\n\nRecalled memory:\n");
            for item in &req.recalled_context {
                text.push_str("- ");
                text.push_str(item);
                text.push('\n');
            }
        }
        if !req.episodic_summary.is_empty() {
            text.push_str("\n\nRecent context:\n");
            text.push_str(&req.episodic_summary);
        }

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

        let sys = req.system_prompt.unwrap_or(SYSTEM_PREFIX);
        let mut messages = vec![
            json!({"role": "system", "content": sys}),
            json!({"role": "user", "content": user_content}),
        ];
        for (assistant_out, followup) in &req.chain_turns {
            messages.push(json!({"role": "assistant", "content": assistant_out}));
            messages.push(json!({"role": "user", "content": followup}));
        }
        let mut payload = json!({
            "model": model,
            "stream": true,
            "stream_options": {"include_usage": true},
            "temperature": 0,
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
        let cloned = PlanRequest {
            epoch: req.epoch,
            frame: req.frame,
            resolution: req.resolution,
            jpeg: req.jpeg.clone(),
            hot_frames: req.hot_frames.clone(),
            user_prompt: req.user_prompt.clone(),
            episodic_summary: req.episodic_summary.clone(),
            recalled_context: req.recalled_context.clone(),
            system_prompt: req.system_prompt,
            chain_turns: req.chain_turns.clone(),
        };
        backend.stream(cloned, chunks.clone(), cancel.clone()).await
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
            let require_vision = !req.jpeg.is_empty();
            let mut candidates = self.plan_candidates(require_vision);
            // If all vision providers fail (e.g. Gemini 429 quota), fall back gracefully
            // to healthy text-only providers (e.g. Groq) so URL/window/shell/say commands
            // still execute cleanly instead of returning an empty turn.
            if require_vision {
                for slot in self.plan_candidates(false) {
                    if !candidates.contains(&slot) {
                        candidates.push(slot);
                    }
                }
            }
            if candidates.is_empty() {
                bail!("no matching providers available (require_vision={require_vision})");
            }
            let total_candidates = candidates.len();
            let mut last_err = None;
            for (idx, (pi, mi)) in candidates.into_iter().enumerate() {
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
                            "attempt": idx + 1,
                            "will_failover": idx + 1 < total_candidates,
                            "error": msg.chars().take(280).collect::<String>()
                        }));
                        self.mark_cooldown((pi, mi), cd);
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
    fn parses_dynamic_provider_config_and_interleaves_round_robin() -> Result<()> {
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
                    "name": "gemini",
                    "kind": "gemini",
                    "vision": true,
                    "models": ["gemini-2.5-flash"]
                }
            ]
        }"#;
        let cfg = PoolBackend::parse_json(json)?;
        let pool = PoolBackend::from_config(cfg)?;

        // Vision requests MUST exclude text-only Groq completely.
        let vision_order = pool.plan_candidates(true);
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

        // Text requests prefer fast text-only providers first and rotate their models.
        let t1 = pool.plan_candidates(false);
        let t2 = pool.plan_candidates(false);
        assert_eq!(pool.providers[t1[0].0].cfg.name, "groq");
        assert_ne!(t1[0].1, t2[0].1); // rotates models within Groq

        // Cooldown removes a failing slot from the front of the rotation.
        pool.mark_cooldown((0, 0), Duration::from_secs(60));
        let t3 = pool.plan_candidates(false);
        assert!(!t3.contains(&(0, 0)));

        // Comma-separated multi-key env var expands into distinct failover slots.
        unsafe { std::env::set_var("SUPERFLUID_TEST_MULTI_KEYS", "k1, k2 , ,k3") };
        let multi = PoolBackend::from_config(PoolConfig {
            cooldown_secs: 30,
            providers: vec![ProviderConfig {
                name: "gemini".into(),
                kind: ProviderKind::Gemini,
                endpoint: "https://generativelanguage.googleapis.com/v1beta/models".into(),
                api_key_env: Some("SUPERFLUID_TEST_MULTI_KEYS".into()),
                vision: true,
                models: vec!["gemini-3.1-flash-lite".into()],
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
        Ok(())
    }
}
