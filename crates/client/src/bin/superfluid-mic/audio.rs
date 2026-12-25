//! 16 kHz mono signed little-endian capture. The source owns any OS recorder.
//! Only the producer reads PCM, so network cancellation never splits a sample.
use super::*;
use std::{io::Cursor, process::Stdio};
use tokio::{
    io::{AsyncRead, AsyncReadExt},
    process::{Child, Command},
    sync::watch,
};

pub struct Source {
    reader: Box<dyn AsyncRead + Unpin + Send>,
    _process: Option<Child>,
    replay: bool,
}
pub trait Capture {
    fn open(target: Option<&str>) -> Result<Source>;
}
pub struct PipeWire;
impl Capture for PipeWire {
    fn open(target: Option<&str>) -> Result<Source> {
        let mut cmd = Command::new("pw-record");
        cmd.args([
            "--raw",
            "--latency",
            "20ms",
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
        ]);
        if let Some(t) = target {
            cmd.args(["--target", t]);
        }
        let mut child = cmd
            .arg("-")
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        Ok(Source {
            reader: Box::new(child.stdout.take().unwrap()),
            _process: Some(child),
            replay: false,
        })
    }
}

/// Reject incompatible formats before connecting. Include silence for endpointing.
pub fn replay(data: &[u8]) -> Result<Source> {
    ensure!(
        data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WAVE"),
        "expected WAV"
    );
    let mut rest = &data[12..];
    let mut valid = false;
    while rest.len() >= 8 {
        let n = u32::from_le_bytes(rest[4..8].try_into()?) as usize;
        ensure!(n <= rest.len() - 8, "truncated WAV");
        let body = &rest[8..8 + n];
        match &rest[..4] {
            b"fmt " => {
                valid = body.starts_with(&[1, 0, 1, 0, 128, 62, 0, 0, 0, 125, 0, 0, 2, 0, 16, 0])
            }
            b"data" => {
                ensure!(
                    valid && n > 0 && n.is_multiple_of(2),
                    "expected mono PCM16 at 16 kHz"
                );
                let mut pcm = vec![0; 16000];
                pcm.extend(body);
                pcm.resize((pcm.len() + 96000).next_multiple_of(2560), 0);
                return Ok(Source {
                    reader: Box::new(Cursor::new(pcm)),
                    _process: None,
                    replay: true,
                });
            }
            _ => {}
        }
        rest = rest.get(8 + n + n % 2..).unwrap_or_default();
    }
    anyhow::bail!("missing PCM")
}
fn wav(pcm: &[u8]) -> Vec<u8> {
    let n = pcm.len() as u32;
    [
        b"RIFF".as_slice(),
        &(n + 36).to_le_bytes(),
        b"WAVEfmt ",
        &16u32.to_le_bytes(),
        &[1, 0, 1, 0, 128, 62, 0, 0, 0, 125, 0, 0, 2, 0, 16, 0],
        b"data",
        &n.to_le_bytes(),
        pcm,
    ]
    .concat()
}
async fn pactl(args: &[&str]) -> Option<String> {
    let out = timeout(
        Duration::from_secs(2),
        Command::new("pactl").args(args).kill_on_drop(true).output(),
    )
    .await
    .ok()?
    .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}
/// Avoid muting real speech when the default sink is a headset.
async fn monitor() -> Option<Source> {
    let sink = pactl(&["get-default-sink"]).await?;
    let list = pactl(&["list", "sinks"]).await?;
    let block = list
        .split("Sink #")
        .find(|s| s.contains(&format!("Name: {sink}")))?;
    let headset = |s: &str| {
        [
            "bluez_output",
            "headset",
            "headphone",
            "earphone",
            "hands-free",
            "a2dp",
        ]
        .iter()
        .any(|m| s.to_lowercase().contains(m))
    };
    if sink.is_empty()
        || headset(&sink)
        || block
            .lines()
            .any(|l| (l.contains("Active Port:") || l.contains("device.form_factor")) && headset(l))
    {
        return None;
    }
    PipeWire::open(Some(&format!("{sink}.monitor"))).ok()
}
/// DC rejection followed by smoothed gain. Detection uses pre-gain RMS.
struct Filter {
    x: f32,
    y: f32,
    gain: f32,
}
impl Filter {
    fn apply(&mut self, buf: &mut [u8]) -> f32 {
        let mut samples = [0.; 1280];
        let n = buf.len() / 2;
        let mut energy = 0.;
        for (slot, p) in samples.iter_mut().zip(buf.chunks_exact(2)) {
            let x = i16::from_le_bytes([p[0], p[1]]) as f32;
            self.y = 0.97 * (self.y + x - self.x);
            self.x = x;
            *slot = self.y;
            energy += self.y * self.y;
        }
        let rms = (energy / n as f32).sqrt();
        if rms >= 260. {
            self.gain = 0.8 * self.gain + 0.2 * (3200. / rms).clamp(1., 2.8)
        } else if rms < 120. {
            self.gain = 0.95 * self.gain + 0.05
        }
        for (p, x) in buf.chunks_exact_mut(2).zip(samples) {
            p.copy_from_slice(&((x * self.gain) as i16).to_le_bytes())
        }
        rms
    }
}
fn median(v: &mut [f32]) -> f32 {
    v.sort_unstable_by(f32::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) * 0.5
}
/// REST endpointing uses 30 ms frames, a 360 ms pre-roll and a 30 s memory cap.
#[derive(Default)]
struct Vad {
    pre: std::collections::VecDeque<Vec<u8>>,
    pcm: Vec<u8>,
    streak: u32,
    quiet: u32,
    elapsed: u32,
    barged: bool,
}
impl Vad {
    fn push(&mut self, frame: Vec<u8>, voiced: bool, silence: u32, api: &Api) {
        if voiced {
            self.streak += 1;
            self.quiet = 0
        } else {
            self.streak = 0;
            self.quiet += 30
        }
        if self.pcm.is_empty() {
            self.pre.push_back(frame);
            if self.pre.len() > 12 {
                self.pre.pop_front();
            }
            if self.streak >= 2 {
                self.pcm.extend(self.pre.drain(..).flatten());
            }
            return;
        }
        self.elapsed += 30;
        self.pcm.extend(frame);
        if voiced && self.elapsed >= 650 && !self.barged && api.busy() {
            self.barged = true;
            api.control("preempt", json!({"reason":"laptop_voice_barge_in"}));
        }
        if (!voiced && self.quiet >= silence) || self.elapsed >= 30000 {
            if self.elapsed >= 260 {
                api.submit(Job::Voice(wav(&self.pcm)))
            }
            *self = Self::default();
        }
    }
}
/// A closed monitor invalidates its last reading. Never reuse stale echo energy.
async fn reference(mut src: Source, tx: watch::Sender<f32>) {
    let mut buf = [0; 640];
    let mut value = 0.;
    while src.reader.read_exact(&mut buf).await.is_ok() {
        let e = buf
            .chunks_exact(2)
            .map(|p| (i16::from_le_bytes([p[0], p[1]]) as f32).powi(2))
            .sum::<f32>();
        value = 0.5 * (value + (e / 320.).sqrt());
        if tx.send(value).is_err() {
            break;
        }
    }
}
pub async fn capture(
    mut src: Source,
    args: &Args,
    api: &Api,
    stream: Option<async_channel::Sender<Vec<u8>>>,
) -> Result<()> {
    let flux = stream.is_some();
    let size = if flux { 2560 } else { 960 };
    let (tx, rx) = watch::channel(0.);
    // Probe the sink concurrently so pactl timeouts cannot stall the microphone.
    if src._process.is_some() {
        tokio::spawn(async move {
            if let Some(s) = monitor().await {
                reference(s, tx).await;
            }
        });
    } else {
        drop(tx)
    }
    let mut filter = Filter {
        x: 0.,
        y: 0.,
        gain: 1.5,
    };
    let mut cal = vec![];
    if !src.replay {
        for _ in 0..if flux { 6 } else { 20 } {
            let mut b = vec![0; size];
            src.reader.read_exact(&mut b).await?;
            cal.push(filter.apply(&mut b))
        }
    } else {
        cal.extend([80., 80.])
    }
    let mut floor = median(&mut cal[1..]);
    for x in &mut cal {
        *x = (*x - floor).abs()
    }
    let mad = median(&mut cal[1..]);
    api.log("MIC_CALIBRATED", json!({"noise_floor":floor,"mad":mad}));
    let mut vad = Vad::default();
    let mut health = Instant::now();
    let (mut levels, mut muted, mut drops, mut peak) = (Vec::new(), 0, 0, 0f32);
    loop {
        let mut b = vec![0; size];
        if let Err(e) = src.reader.read_exact(&mut b).await {
            if src.replay && e.kind() == std::io::ErrorKind::UnexpectedEof {
                return Ok(());
            }
            return Err(e.into());
        }
        let rms = filter.apply(&mut b);
        let lb = if rx.has_changed().is_err() {
            0.
        } else {
            *rx.borrow()
        };
        let echo = if flux {
            lb >= (floor * 5.).max(1500.) && rms <= (floor * 2.4).max(lb * 0.25)
        } else {
            lb >= (floor * 3.).max(600.) && rms <= lb * 0.9
        };
        if echo {
            b.fill(0);
            muted += 1
        }
        levels.push(rms);
        peak = peak.max(lb);
        if let Some(tx) = &stream {
            if src.replay {
                tx.send(b).await?;
                tokio::time::sleep(Duration::from_millis(80)).await
            } else if tx.force_send(b)?.is_some() {
                drops += 1
            }
        } else {
            let idle = vad.pcm.is_empty();
            let threshold = if idle {
                (floor * args.margin_mult).max(floor + (6. * mad).max(180.))
            } else {
                (floor * 1.45).max(floor + (2.5 * mad).max(80.))
            };
            if idle && !echo && rms < threshold {
                floor = 0.96 * floor + 0.04 * rms
            }
            vad.push(b, !echo && rms >= threshold, args.silence_ms, api);
        }
        if health.elapsed() >= Duration::from_secs(10) || levels.len() >= 500 {
            api.log(
                "MIC_HEALTH",
                json!({
                    "frames_captured": levels.len(), "frames_echo_muted": muted,
                    "frames_sent": api.health.sent.swap(0,Ordering::Relaxed),
                    "turns": api.health.turns.swap(0,Ordering::Relaxed),
                    "ws_connected": api.health.connected.load(Ordering::Relaxed),
                    "drops": drops, "noise_floor": floor, "hpf_rms_med": median(&mut levels),
                    "hpf_rms_max": levels.last(), "loopback_rms_max": peak
                }),
            );
            health = Instant::now();
            levels.clear();
            muted = 0;
            drops = 0;
            peak = 0.;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wav_format() {
        let mut b = wav(&[0; 960]);
        assert!(replay(&b).is_ok());
        b[22] = 2;
        assert!(replay(&b).is_err());
        assert!(replay(&b[..32]).is_err())
    }
}

#[cfg(test)]
mod checks {
    use super::*;

    #[test]
    fn rest_silence_and_barge_in() {
        let (jobs, mut rx) = mpsc::channel(4);
        let (events, _) = mpsc::channel(4);
        let api = Api {
            health: Health::default(),
            jobs,
            events,
            active: Arc::new(AtomicUsize::new(1)),
        };
        let mut vad = Vad::default();
        for (count, voice) in [(12, false), (30, true), (23, false)] {
            for _ in 0..count {
                vad.push(vec![0; 960], voice, 720, &api)
            }
        }
        assert!(matches!(rx.try_recv(), Ok(Job::Control("preempt", _))));
        assert!(rx.try_recv().is_err());
        vad.push(vec![0; 960], false, 720, &api);
        assert!(matches!(rx.try_recv(),Ok(Job::Voice(b)) if replay(&b).is_ok()));
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn capture_finishes_with_stalled_consumers() {
        let (jobs, _unread) = mpsc::channel(1);
        let (events, _logs) = mpsc::channel(1);
        let api = Api {
            health: Health::default(),
            jobs,
            events,
            active: Arc::default(),
        };
        api.control("prefill", json!({}));
        let (tx, rx) = async_channel::bounded(2);
        let src = Source {
            reader: Box::new(Cursor::new(vec![0; 2560 * 32])),
            _process: None,
            replay: false,
        };
        let args = Args::parse_from(["mic"]);
        let result = timeout(Duration::from_secs(1), capture(src, &args, &api, Some(tx)))
            .await
            .unwrap();
        assert_eq!(
            result
                .unwrap_err()
                .downcast::<std::io::Error>()
                .unwrap()
                .kind(),
            std::io::ErrorKind::UnexpectedEof
        );
        assert_eq!(rx.len(), 2);
    }

    #[test]
    #[ignore = "manual microbenchmark"]
    fn mic_cost() {
        use std::hint::black_box;
        use superfluid_client::speech_gate::{Gate, model::Model};
        let mut filter = Filter {
            x: 0.,
            y: 0.,
            gain: 1.5,
        };
        let mut block = [0; 2560];
        let m = Model::train();
        for name in ["filter", "gate"] {
            let mut samples = Vec::new();
            for _ in 0..2000 {
                let mut gate = Gate::default();
                let start = Instant::now();
                if name == "filter" {
                    black_box(filter.apply(black_box(&mut block)));
                } else {
                    black_box(gate.feed(&m, 1, "Update", black_box("open browser window now")));
                }
                samples.push(start.elapsed().as_nanos());
            }
            samples.sort_unstable();
            println!(
                "{name} ns p50={} p95={} p99={}",
                samples[999], samples[1899], samples[1979]
            );
        }
    }
}
