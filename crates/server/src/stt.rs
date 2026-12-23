//! Pluggable speech-to-text (`SttBackend`) abstraction with Sarvam AI REST
//! implementation (`https://api.sarvam.ai/speech-to-text`).
//!
//! Credentials stay strictly out of process arguments and logs by writing the
//! subscription header and temporary audio payload to short-lived `0600` files
//! under `scratch/` removed on drop.

use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::{
    fs::{self, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::PathBuf,
    process::Command,
};
use superfluid_protocol::{now_ns, transport::BoxFuture};

/// Transcript returned by an [`SttBackend`].
#[derive(Debug, Clone)]
pub struct SttResult {
    pub transcript: String,
    pub language_code: Option<String>,
    pub model: String,
    pub stt_ns: u64,
}

/// Pluggable STT provider interface (Sarvam, Whisper, Deepgram, etc.).
pub trait SttBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn transcribe<'a>(&'a self, audio: &'a [u8], ext: &'a str) -> BoxFuture<'a, Result<SttResult>>;
}

/// Removes a short-lived `0600` temp file on drop.
struct TempPrivateFile(PathBuf);

impl TempPrivateFile {
    fn write(prefix: &str, ext: &str, bytes: &[u8]) -> Result<Self> {
        fs::create_dir_all("scratch")?;
        let path = PathBuf::from(format!(
            "scratch/{prefix}-{}.{}",
            rand::random::<u64>(),
            ext
        ));
        let mut f = OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&path)
            .with_context(|| format!("create temp file {}", path.display()))?;
        f.write_all(bytes)?;
        f.flush()?;
        Ok(Self(path))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempPrivateFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Deepgram Nova-3 REST speech-to-text backend (`https://api.deepgram.com/v1/listen`).
pub struct DeepgramSttBackend {
    api_key: String,
    model: String,
}

impl DeepgramSttBackend {
    /// Construct from `DEEPGRAM_API_KEY` and optional `DEEPGRAM_STT_MODEL` env vars.
    pub fn from_env() -> Option<Self> {
        let api_key = std::env::var("DEEPGRAM_API_KEY").ok()?;
        if api_key.trim().is_empty() {
            return None;
        }
        let model = std::env::var("DEEPGRAM_STT_MODEL")
            .ok()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| "nova-3".to_string());
        Some(Self { api_key, model })
    }

    fn mime_for_ext(ext: &str) -> &'static str {
        match ext {
            "wav" => "audio/wav",
            "ogg" => "audio/ogg",
            "m4a" => "audio/mp4",
            "mp3" => "audio/mpeg",
            "flac" => "audio/flac",
            _ => "audio/webm",
        }
    }

    fn call_sync(api_key: &str, model: &str, audio: &[u8], ext: &str) -> Result<SttResult> {
        let hdr = TempPrivateFile::write(
            "dg-hdr",
            "hdr",
            format!(
                "Authorization: Token {api_key}\nContent-Type: {}\n",
                Self::mime_for_ext(ext)
            )
            .as_bytes(),
        )?;
        let audio_file = TempPrivateFile::write("dg-audio", ext, audio)?;
        let url = format!(
            "https://api.deepgram.com/v1/listen?model={model}&smart_format=true&detect_language=true"
        );
        let started = now_ns();
        let out = Command::new("curl")
            .args([
                "-sS",
                "--max-time",
                "25",
                "-w",
                "\n%{http_code}",
                "-X",
                "POST",
                &url,
                "-H",
            ])
            .arg(format!("@{}", hdr.path().display()))
            .arg("--data-binary")
            .arg(format!("@{}", audio_file.path().display()))
            .output()
            .context("spawn curl for Deepgram STT")?;
        let elapsed = now_ns().saturating_sub(started);
        if !out.status.success() {
            bail!(
                "deepgram curl failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        let raw = String::from_utf8_lossy(&out.stdout);
        let (body, code_str) = raw.rsplit_once('\n').unwrap_or((raw.as_ref(), "0"));
        let status: u16 = code_str.trim().parse().unwrap_or(0);
        if !(200..300).contains(&status) {
            let preview: String = body.chars().take(240).collect();
            bail!("deepgram STT HTTP {status}: {preview}");
        }
        let val: Value = serde_json::from_str(body).context("parse Deepgram STT JSON")?;
        let alt = &val["results"]["channels"][0]["alternatives"][0];
        let transcript = alt["transcript"].as_str().unwrap_or("").trim().to_string();
        let language_code = val["results"]["channels"][0]["detected_language"]
            .as_str()
            .map(str::to_string);
        Ok(SttResult {
            transcript,
            language_code,
            model: model.to_string(),
            stt_ns: elapsed,
        })
    }
}

impl SttBackend for DeepgramSttBackend {
    fn name(&self) -> &'static str {
        "deepgram"
    }

    fn transcribe<'a>(&'a self, audio: &'a [u8], ext: &'a str) -> BoxFuture<'a, Result<SttResult>> {
        let key = self.api_key.clone();
        let model = self.model.clone();
        let bytes = audio.to_vec();
        let ext = ext.to_string();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || Self::call_sync(&key, &model, &bytes, &ext))
                .await
                .context("deepgram STT worker join error")?
        })
    }
}

/// Sarvam AI REST speech-to-text backend.
pub struct SarvamSttBackend {
    api_key: String,
    model: String,
}

impl SarvamSttBackend {
    /// Construct from `SARVAM_API_KEY` and optional `SARVAM_STT_MODEL` env vars.
    /// Returns `None` when `SARVAM_API_KEY` is absent or empty.
    pub fn from_env() -> Option<Self> {
        let api_key = std::env::var("SARVAM_API_KEY").ok()?;
        if api_key.trim().is_empty() {
            return None;
        }
        let model = std::env::var("SARVAM_STT_MODEL")
            .ok()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| "saaras:v4".to_string());
        Some(Self { api_key, model })
    }

    /// Map an HTTP `Content-Type` header to a safe audio file extension.
    pub fn ext_from_content_type(content_type: Option<&str>) -> &'static str {
        let ct = content_type.unwrap_or("").to_ascii_lowercase();
        if ct.contains("wav") {
            "wav"
        } else if ct.contains("webm") {
            "webm"
        } else if ct.contains("ogg") || ct.contains("opus") {
            "ogg"
        } else if ct.contains("mp4") || ct.contains("m4a") || ct.contains("aac") {
            "m4a"
        } else if ct.contains("mpeg") || ct.contains("mp3") {
            "mp3"
        } else if ct.contains("flac") {
            "flac"
        } else {
            "webm"
        }
    }

    fn call_sync(api_key: &str, model: &str, audio: &[u8], ext: &str) -> Result<SttResult> {
        let safe_ext = match ext {
            "wav" | "ogg" | "m4a" | "mp3" | "flac" | "webm" => ext,
            _ => "webm",
        };
        let hdr = TempPrivateFile::write(
            "sarvam-hdr",
            "hdr",
            format!("api-subscription-key: {api_key}\n").as_bytes(),
        )?;
        let wav = TempPrivateFile::write("sarvam-audio", safe_ext, audio)?;
        let started = now_ns();
        let out = Command::new("curl")
            .args([
                "-sS",
                "--max-time",
                "25",
                "-w",
                "\n%{http_code}",
                "-X",
                "POST",
                "https://api.sarvam.ai/speech-to-text",
                "-H",
            ])
            .arg(format!("@{}", hdr.path().display()))
            .arg("-F")
            .arg(format!("file=@{}", wav.path().display()))
            .arg("-F")
            .arg(format!("model={model}"))
            .output()
            .context("spawn curl for Sarvam STT")?;
        let elapsed = now_ns().saturating_sub(started);
        if !out.status.success() {
            bail!(
                "sarvam curl failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        let raw = String::from_utf8_lossy(&out.stdout);
        let (body, code_str) = raw.rsplit_once('\n').unwrap_or((raw.as_ref(), "0"));
        let status: u16 = code_str.trim().parse().unwrap_or(0);
        if !(200..300).contains(&status) {
            let preview: String = body.chars().take(240).collect();
            bail!("sarvam STT HTTP {status}: {preview}");
        }
        let val: Value = serde_json::from_str(body).context("parse Sarvam STT JSON")?;
        let transcript = val["transcript"].as_str().unwrap_or("").trim().to_string();
        let language_code = val["language_code"].as_str().map(str::to_string);
        Ok(SttResult {
            transcript,
            language_code,
            model: model.to_string(),
            stt_ns: elapsed,
        })
    }
}

impl SttBackend for SarvamSttBackend {
    fn name(&self) -> &'static str {
        "sarvam"
    }

    fn transcribe<'a>(&'a self, audio: &'a [u8], ext: &'a str) -> BoxFuture<'a, Result<SttResult>> {
        let key = self.api_key.clone();
        let model = self.model.clone();
        let bytes = audio.to_vec();
        let ext = ext.to_string();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || Self::call_sync(&key, &model, &bytes, &ext))
                .await
                .context("sarvam STT worker join error")?
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_content_types_to_safe_extensions() {
        assert_eq!(
            SarvamSttBackend::ext_from_content_type(Some("audio/wav")),
            "wav"
        );
        assert_eq!(
            SarvamSttBackend::ext_from_content_type(Some("audio/webm;codecs=opus")),
            "webm"
        );
        assert_eq!(
            SarvamSttBackend::ext_from_content_type(Some("audio/ogg;codecs=opus")),
            "ogg"
        );
        assert_eq!(
            SarvamSttBackend::ext_from_content_type(Some("audio/mp4")),
            "m4a"
        );
        assert_eq!(SarvamSttBackend::ext_from_content_type(None), "webm");
    }
}
