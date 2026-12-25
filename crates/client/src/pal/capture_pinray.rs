//! Pinray-backed [`FrameSource`] implementation (Wayland Portal & X11 on Linux;
//! ScreenCaptureKit on macOS and DXGI/WGC on Windows via Pinray).

use super::{CapturedFrame, FrameEvent, FrameSource};
use anyhow::Result;
use pinray::{CaptureEvent, CaptureSession, PinrayError, SourceId, VideoCaptureTarget};
use std::{
    fs,
    io::Write,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::Duration,
};
use superfluid_protocol::now_ns;

/// A restored portal grant can silently target a secondary display. On KDE
/// Wayland ask the user to choose when more than one output is enabled.
/// Bound startup cost and preserve normal grant handling elsewhere.
pub async fn multiple_outputs() -> bool {
    if !cfg!(target_os = "linux") || std::env::var_os("WAYLAND_DISPLAY").is_none() {
        return false;
    }
    let probe = tokio::process::Command::new("kscreen-doctor")
        .arg("-j")
        .kill_on_drop(true)
        .output();
    let Ok(Ok(out)) = tokio::time::timeout(Duration::from_millis(500), probe).await else {
        return false;
    };
    out.status.success() && several_enabled(&out.stdout)
}

fn several_enabled(data: &[u8]) -> bool {
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(data) else {
        return false;
    };
    v["outputs"]
        .as_array()
        .is_some_and(|outputs| outputs.iter().filter(|o| o["enabled"] == true).count() > 1)
}

pub struct PinraySource {
    pub choose_screen: bool,
    pub target_fps: u32,
}

impl FrameSource for PinraySource {
    fn start(
        self: Box<Self>,
    ) -> (
        async_channel::Receiver<Result<CapturedFrame>>,
        async_channel::Receiver<FrameEvent>,
    ) {
        let (frame_tx, frame_rx) = async_channel::bounded(1);
        let (ev_tx, ev_rx) = async_channel::bounded(32);
        std::thread::spawn(move || {
            if let Err(e) = stream(&frame_tx, &ev_tx, self.choose_screen, self.target_fps) {
                let _ = frame_tx.force_send(Err(e));
            }
        });
        (frame_rx, ev_rx)
    }
}

fn stream(
    tx: &async_channel::Sender<Result<CapturedFrame>>,
    ev_tx: &async_channel::Sender<FrameEvent>,
    choose_screen: bool,
    target_fps: u32,
) -> Result<()> {
    // The portal may issue a new single-use grant on every start. Never log it.
    let token_path = grant_path();
    let mut builder = CaptureSession::builder()
        .video_target(VideoCaptureTarget::Display(SourceId::new("auto")))
        .frame_rate(Some(target_fps))
        .queue_depth(1);
    if !choose_screen
        && let Some(path) = &token_path
        && let Ok(token) = fs::read_to_string(path)
    {
        builder = builder.restore_token(token);
    }
    if choose_screen {
        eprintln!("Desktop capture • choose the display to control");
    } else {
        eprintln!("Desktop capture • select a display if prompted");
    }
    let mut session = builder.build()?;
    session.start()?;
    if let (Some(path), Some(token)) = (token_path, session.restore_token())
        && let Err(error) = save_grant(&path, &token)
    {
        let _ = ev_tx.try_send(FrameEvent::Warning {
            detail: format!("Could not remember display grant: {error}"),
        });
    }
    let _ = ev_tx.try_send(FrameEvent::Backend {
        name: format!("{:?}", session.backend_info().kind),
    });
    let mut id = 0u64;
    let mut last_seq: Option<u64> = None;
    let mut last_frame_ns = now_ns();
    let mut warned_stall = false;
    while !tx.is_closed() {
        match session.next_event(Some(Duration::from_millis(250))) {
            Ok(CaptureEvent::Video(video)) => {
                let received_ns = now_ns();
                if warned_stall {
                    let stalled_ms = received_ns.saturating_sub(last_frame_ns) / 1_000_000;
                    let _ = ev_tx.try_send(FrameEvent::Recovered { stalled_ms });
                    warned_stall = false;
                }
                if let Some(prev) = last_seq
                    && video.sequence > prev + 1
                {
                    let _ = ev_tx.try_send(FrameEvent::Gap {
                        reason: format!("seq_gap_{}", video.sequence - prev - 1),
                    });
                }
                last_seq = Some(video.sequence);
                last_frame_ns = received_ns;
                let frame = CapturedFrame {
                    id,
                    received_ns,
                    video,
                };
                let _ = tx.force_send(Ok(frame));
                id += 1;
            }
            Ok(CaptureEvent::Gap(g)) => {
                let _ = ev_tx.try_send(FrameEvent::Gap {
                    reason: format!("{:?}", g.reason),
                });
            }
            Ok(CaptureEvent::End) => anyhow::bail!("desktop capture ended"),
            Ok(CaptureEvent::Audio(_)) => continue,
            Err(PinrayError::Timeout(_)) => {
                let stalled_ms = now_ns().saturating_sub(last_frame_ns) / 1_000_000;
                if !warned_stall && stalled_ms >= 2_000 {
                    warned_stall = true;
                    let _ = ev_tx.try_send(FrameEvent::Stall { stalled_ms });
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
    session.stop()?;
    Ok(())
}

/// Only Wayland sessions use the user's private portal state.
fn grant_path() -> Option<PathBuf> {
    if std::env::var_os("WAYLAND_DISPLAY").is_none()
        && std::env::var("XDG_SESSION_TYPE").as_deref() != Ok("wayland")
    {
        return None;
    }
    let state = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))?;
    Some(state.join("superfluid/screen.token"))
}

/// Atomically rotate a user-only file outside the repository.
fn save_grant(path: &Path, token: &str) -> Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path.parent().unwrap())?;
    let tmp = path.with_extension(format!("{}.tmp", rand::random::<u64>()));
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&tmp)?;
    file.write_all(token.as_bytes())?;
    fs::rename(tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_active_outputs_require_selection() {
        assert!(super::several_enabled(
            br#"{"outputs":[{"enabled":true},{"enabled":true}]}"#
        ));
        assert!(!super::several_enabled(
            br#"{"outputs":[{"enabled":true},{"enabled":false}]}"#
        ));
        assert!(!super::several_enabled(b"invalid"));
    }

    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn private_token_rotation() -> Result<()> {
        std::fs::create_dir_all("scratch")?;
        let dir = PathBuf::from(format!("scratch/test-grant-{}", rand::random::<u64>()));
        let file = dir.join("screen.token");
        save_grant(&file, "first")?;
        save_grant(&file, "next")?;
        assert_eq!(fs::read_to_string(&file)?, "next");
        assert_eq!(fs::metadata(&file)?.permissions().mode() & 0o777, 0o600);
        fs::remove_file(file)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}
