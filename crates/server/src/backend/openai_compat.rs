//! Streaming OpenAI-compatible VLM adapter for local servers (Ollama, vLLM,
//! llama.cpp) running at `$0` API cost.
//!
//! Uses direct HTTP/1.1 SSE over `tokio::net::TcpStream` with zero extra TLS
//! client crates, locked [`SYSTEM_PREFIX`] caching, rolling 3-frame compaction,
//! and cancellation-aware streaming.

use super::{PlanRequest, StreamingBackend, UsageStats, prompt::SYSTEM_PREFIX};
use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use serde_json::{Value, json};
use superfluid_protocol::transport::BoxFuture;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::TcpStream,
    sync::mpsc,
};
use tokio_util::sync::CancellationToken;

pub struct OpenAiCompatBackend {
    addr: String,
    host_header: String,
    path: String,
    model: String,
}

impl OpenAiCompatBackend {
    /// Parse an `http://host:port/v1/chat/completions` base URL.
    pub fn new(endpoint: &str, model: String) -> Result<Self> {
        let stripped = endpoint
            .strip_prefix("http://")
            .context("OpenAiCompatBackend expects an http:// local endpoint")?;
        let (authority, rest) = match stripped.split_once('/') {
            Some((a, r)) => (a, format!("/{r}")),
            None => (stripped, "/v1/chat/completions".to_string()),
        };
        let addr = if authority.contains(':') {
            authority.to_string()
        } else {
            format!("{authority}:80")
        };
        Ok(Self {
            addr,
            host_header: authority.to_string(),
            path: rest,
            model,
        })
    }

    pub fn build_payload(&self, req: &PlanRequest) -> Value {
        let mut content = Vec::new();
        let mut prompt_text = String::new();
        if !req.episodic_summary.is_empty() {
            prompt_text.push_str("Recent context:\n");
            prompt_text.push_str(&req.episodic_summary);
            prompt_text.push_str("\n\n");
        }
        if !req.recalled_context.is_empty() {
            prompt_text.push_str("Recalled memory:\n");
            for item in &req.recalled_context {
                prompt_text.push_str("- ");
                prompt_text.push_str(item);
                prompt_text.push('\n');
            }
            prompt_text.push('\n');
        }
        prompt_text.push_str("User command: ");
        prompt_text.push_str(&req.user_prompt);

        let frames: Vec<&bytes::Bytes> = if req.hot_frames.is_empty() {
            vec![&req.jpeg]
        } else {
            req.hot_frames.iter().collect()
        };

        // Native Ollama `/api/chat` supports `think: false` and `keep_alive: -1`
        // to cut CPU reasoning overhead and prevent cold model reloads.
        // Send only the latest frame on local Ollama to avoid 3x vision-encode cost
        // on CPU, and place static user command before changing episodic context.
        if self.path.ends_with("/api/chat") {
            let latest = if !req.jpeg.is_empty() {
                Some(&req.jpeg)
            } else {
                frames.last().copied().filter(|f| !f.is_empty())
            };
            let images: Vec<String> = latest.into_iter().map(|f| B64.encode(f)).collect();
            let mut local_text = String::new();
            local_text.push_str("User command: ");
            local_text.push_str(&req.user_prompt);
            if !req.recalled_context.is_empty() {
                local_text.push_str("\n\nRecalled memory:\n");
                for item in &req.recalled_context {
                    local_text.push_str("- ");
                    local_text.push_str(item);
                    local_text.push('\n');
                }
            }
            if !req.episodic_summary.is_empty() {
                local_text.push_str("\n\nRecent context:\n");
                local_text.push_str(&req.episodic_summary);
            }
            return json!({
                "model": self.model,
                "stream": true,
                "think": false,
                "keep_alive": -1,
                "options": {"temperature": 0, "num_predict": 32},
                "messages": [
                    {"role": "system", "content": SYSTEM_PREFIX},
                    {"role": "user", "content": local_text, "images": images}
                ]
            });
        }

        // Put images before dynamic text so prompt/image prefix caching stays warm.
        for frame in frames {
            if !frame.is_empty() {
                let encoded = B64.encode(frame);
                content.push(json!({
                    "type": "image_url",
                    "image_url": {"url": format!("data:image/jpeg;base64,{encoded}")}
                }));
            }
        }
        content.push(json!({"type": "text", "text": prompt_text}));

        json!({
            "model": self.model,
            "stream": true,
            "stream_options": {"include_usage": true},
            "temperature": 0,
            "max_tokens": 32,
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": SYSTEM_PREFIX},
                {"role": "user", "content": content}
            ]
        })
    }
}

impl StreamingBackend for OpenAiCompatBackend {
    fn name(&self) -> &'static str {
        "local"
    }

    fn stream<'a>(
        &'a self,
        req: PlanRequest,
        chunks: mpsc::Sender<String>,
        cancel: CancellationToken,
    ) -> BoxFuture<'a, Result<UsageStats>> {
        Box::pin(async move {
            let body = serde_json::to_vec(&self.build_payload(&req))?;
            let mut stream = TcpStream::connect(&self.addr).await.with_context(|| {
                format!(
                    "local VLM not reachable at {} — start Ollama (`ollama serve`) or pass `--backend pool`",
                    self.addr
                )
            })?;
            let header = format!(
                "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                self.path,
                self.host_header,
                body.len()
            );
            stream.write_all(header.as_bytes()).await?;
            stream.write_all(&body).await?;
            stream.flush().await?;

            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            let mut status = String::new();
            reader.read_line(&mut status).await?;
            let is_ok = status.contains(" 200 ");
            loop {
                line.clear();
                let n = reader.read_line(&mut line).await?;
                if n == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
            }
            if !is_ok {
                let mut err_body = String::new();
                while err_body.len() < 512 {
                    line.clear();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                        break;
                    }
                    err_body.push_str(&line);
                }
                let lower = err_body.to_ascii_lowercase();
                if status.contains(" 404 ")
                    || lower.contains("not found")
                    || lower.contains("pull")
                    || lower.contains("does not exist")
                {
                    bail!(
                        "local model '{}' is not downloaded ({}). Download it from Hugging Face with: ollama pull {}",
                        self.model,
                        status.trim(),
                        self.model
                    );
                }
                bail!(
                    "local VLM '{}' returned error ({}): {}",
                    self.model,
                    status.trim(),
                    err_body.trim()
                );
            }

            let mut usage = UsageStats::default();
            loop {
                line.clear();
                tokio::select! {
                    _ = cancel.cancelled() => return Ok(usage),
                    res = reader.read_line(&mut line) => {
                        if res? == 0 {
                            break;
                        }
                    }
                }
                let trimmed = line.trim();
                // Support both OpenAI SSE (`data: {...}`) and Ollama NDJSON (`/api/chat`).
                let payload_str = if let Some(data) = trimmed.strip_prefix("data:") {
                    let data = data.trim();
                    if data == "[DONE]" {
                        break;
                    }
                    data
                } else if self.path.ends_with("/api/chat") && trimmed.starts_with('{') {
                    trimmed
                } else {
                    continue;
                };
                if let Ok(val) = serde_json::from_str::<Value>(payload_str) {
                    if let Some(err) = val["error"]
                        .as_str()
                        .or_else(|| val["error"]["message"].as_str())
                    {
                        let lower = err.to_ascii_lowercase();
                        if lower.contains("not found") || lower.contains("pull") {
                            bail!(
                                "local model '{}' is not downloaded: {err}. Run: ollama pull {}",
                                self.model,
                                self.model
                            );
                        }
                        bail!("local VLM '{}' error: {err}", self.model);
                    }
                    if let Some(delta) = val["choices"][0]["delta"]["content"]
                        .as_str()
                        .or_else(|| val["message"]["content"].as_str())
                        && !delta.is_empty()
                    {
                        let _ = chunks.send(delta.to_string()).await;
                    }
                    if let Some(u) = val.get("usage") {
                        usage.prompt_tokens =
                            u["prompt_tokens"].as_u64().unwrap_or(usage.prompt_tokens);
                        usage.completion_tokens = u["completion_tokens"]
                            .as_u64()
                            .unwrap_or(usage.completion_tokens);
                    }
                    if let Some(pt) = val["prompt_eval_count"].as_u64() {
                        usage.prompt_tokens = pt;
                    }
                    if let Some(ct) = val["eval_count"].as_u64() {
                        usage.completion_tokens = ct;
                    }
                    if val["done"].as_bool() == Some(true) {
                        break;
                    }
                }
            }
            Ok(usage)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_locked_prefix_payload_with_hot_frames() -> Result<()> {
        let backend = OpenAiCompatBackend::new(
            "http://127.0.0.1:11434/v1/chat/completions",
            "qwen2.5vl".into(),
        )?;
        let payload = backend.build_payload(&PlanRequest {
            epoch: 1,
            frame: 5,
            resolution: [640, 360],
            jpeg: bytes::Bytes::from_static(b"abc"),
            hot_frames: vec![
                bytes::Bytes::from_static(b"f1"),
                bytes::Bytes::from_static(b"f2"),
            ],
            user_prompt: "click search".into(),
            episodic_summary: "[f#1 Chrome window] NASA".into(),
            recalled_context: vec!["Artemis II".into()],
            system_prompt: None,
            chain_turns: Vec::new(),
        });
        assert_eq!(payload["messages"][0]["content"], SYSTEM_PREFIX);
        assert_eq!(payload["stream"], true);
        let parts = payload["messages"][1]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 3); // 2 hot frames + 1 text (prefix-cache order)
        assert_eq!(parts[0]["type"], "image_url");
        assert_eq!(parts[2]["type"], "text");
        Ok(())
    }

    #[test]
    fn ollama_payload_sends_single_latest_frame() -> Result<()> {
        let backend =
            OpenAiCompatBackend::new("http://127.0.0.1:11434/api/chat", "qwen3.5:0.8b".into())?;
        let payload = backend.build_payload(&PlanRequest {
            epoch: 1,
            frame: 9,
            resolution: [640, 360],
            jpeg: bytes::Bytes::from_static(b"latest"),
            hot_frames: vec![
                bytes::Bytes::from_static(b"old1"),
                bytes::Bytes::from_static(b"old2"),
                bytes::Bytes::from_static(b"latest"),
            ],
            user_prompt: "open chrome".into(),
            episodic_summary: "[f#1] prev".into(),
            recalled_context: Vec::new(),
            system_prompt: None,
            chain_turns: Vec::new(),
        });
        let imgs = payload["messages"][1]["images"].as_array().unwrap();
        assert_eq!(imgs.len(), 1);
        Ok(())
    }
}
