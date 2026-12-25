//! Independent microphone process. Audio capture, streaming and dashboard
//! requests have separate bounded queues and share no locks.
mod audio;
mod flux;
use anyhow::{Result, ensure};
use audio::Capture;
use clap::Parser;
use serde_json::{Value, json};
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::{sync::mpsc, time::timeout};

/// Stream PipeWire audio to Deepgram Flux with DEEPGRAM_API_KEY, otherwise use server REST VAD.
#[derive(Parser)]
#[command(version)]
struct Args {
    #[arg(long, default_value = "http://127.0.0.1:8787")]
    server: String,
    /// PipeWire source name
    #[arg(long)]
    target: Option<String>,
    /// REST trailing silence in milliseconds
    #[arg(long, default_value_t = 720)]
    silence_ms: u32,
    /// REST speech onset multiplier above ambient RMS
    #[arg(long, default_value_t = 2.6)]
    margin_mult: f32,
    /// Capture duration in seconds (0 runs until interrupted)
    #[arg(long, default_value_t = 0.)]
    seconds: f64,
    /// Limit Flux previews with the in-process single-speaker classifier
    #[arg(long)]
    speech_gate: bool,
    /// Use local endpointing and POST utterances to the server even with a Flux key
    #[arg(long)]
    force_rest: bool,
    /// Stream a mono PCM16 16 kHz WAV to Flux instead of opening the microphone
    #[arg(long)]
    test_wav: Option<String>,
}
enum Job {
    Control(&'static str, Value),
    Early(Value),
    Final(Value),
    Voice(Vec<u8>),
}
/// Counters are advisory and never synchronize PCM ownership.
#[derive(Default)]
struct Health {
    connected: std::sync::atomic::AtomicBool,
    sent: AtomicUsize,
    turns: AtomicUsize,
}
struct Api {
    health: Health,
    jobs: mpsc::Sender<Job>,
    events: mpsc::Sender<Value>,
    active: Arc<AtomicUsize>,
}
impl Api {
    fn busy(&self) -> bool {
        self.active.load(Ordering::Relaxed) > 0
    }
    fn submit(&self, j: Job) {
        if self.jobs.try_send(j).is_err() {
            self.log("MIC_REQUEST_DROP", json!({}));
            eprintln!("mic request queue saturated")
        }
    }
    fn control(&self, path: &'static str, v: Value) {
        self.submit(Job::Control(path, v))
    }
    fn log(&self, event: &str, mut fields: Value) {
        fields["event"] = json!(event);
        fields["component"] = json!("live_mic");
        if self.events.try_send(fields).is_err() {
            eprintln!("mic telemetry dropped")
        }
    }
}
/// Serialize quick speculative decisions. Long-running final requests must
/// leave the control lane available for a later barge-in.
async fn dispatch(
    client: reqwest::Client,
    base: String,
    mut jobs: mpsc::Receiver<Job>,
    active: Arc<AtomicUsize>,
) {
    let mut running = tokio::task::JoinSet::new();
    while let Some(job) = jobs.recv().await {
        while running.try_join_next().is_some() {}
        let req = match job {
            // Early clauses wait for planner completion just like finals. Keep
            // them off the ordered preview lane so a final can supersede them.
            Job::Early(v) => {
                if running.len() >= 16 {
                    eprintln!("mic early clause dropped at concurrency limit");
                    continue;
                }
                let req = client
                    .post(format!("{base}/intent"))
                    .json(&v)
                    .timeout(Duration::from_secs(30));
                running.spawn(async move {
                    if let Err(error) = req.send().await.and_then(|r| r.error_for_status()) {
                        eprintln!(
                            "mic early clause failed (timeout={}, status={:?})",
                            error.is_timeout(),
                            error.status()
                        );
                    }
                });
                continue;
            }
            Job::Control(path, v) => {
                let req = client
                    .post(format!("{base}/{path}"))
                    .json(&v)
                    .timeout(Duration::from_millis(500));
                if matches!(path, "overlay" | "prefill") {
                    if running.len() < 16 {
                        running.spawn(async move {
                            let _ = req.send().await;
                        });
                    }
                } else if let Err(error) = req.send().await.and_then(|r| r.error_for_status()) {
                    eprintln!(
                        "mic control failed ({path}, timeout={}, status={:?})",
                        error.is_timeout(),
                        error.status()
                    )
                }
                continue;
            }
            Job::Final(v) => client.post(format!("{base}/intent")).json(&v),
            Job::Voice(b) => client
                .post(format!("{base}/voice?live=1"))
                .header("Content-Type", "audio/wav")
                .header("X-Superfluid-Live", "1")
                .body(b),
        };
        if active.fetch_add(1, Ordering::Relaxed) >= 8 {
            active.fetch_sub(1, Ordering::Relaxed);
            eprintln!("mic final dropped at concurrency limit");
            continue;
        }
        let count = active.clone();
        running.spawn(async move {
            if req
                .timeout(Duration::from_secs(28))
                .send()
                .await
                .and_then(|r| r.error_for_status())
                .is_err()
            {
                eprintln!("mic final request failed")
            }
            count.fetch_sub(1, Ordering::Relaxed);
        });
    }
    while running.join_next().await.is_some() {}
}
/// Keep service events independent of planning. Only metadata enters this lane.
async fn telemetry(client: reqwest::Client, url: String, mut rx: mpsc::Receiver<Value>) {
    use tokio::io::AsyncWriteExt;
    while let Some(mut v) = rx.recv().await {
        if client
            .post(&url)
            .json(&v)
            .timeout(Duration::from_secs(1))
            .send()
            .await
            .and_then(|r| r.error_for_status())
            .is_err()
        {
            v["unix_ms"] = json!(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis()
            );
            let _ = tokio::fs::create_dir_all("logs").await;
            if let Ok(mut f) = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("logs/services.jsonl")
                .await
            {
                let _ = f.write_all(format!("{v}\n").as_bytes()).await;
            }
        }
    }
}
async fn stop(seconds: f64) {
    let timer = async {
        if seconds > 0. {
            tokio::time::sleep(Duration::from_secs_f64(seconds)).await
        } else {
            std::future::pending().await
        }
    };
    let terminate = async {
        #[cfg(unix)]
        if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            s.recv().await;
            return;
        }
        std::future::pending::<()>().await
    };
    tokio::select! {_=timer=>{},_=terminate=>{},_=tokio::signal::ctrl_c()=>{}}
}
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        Duration::try_from_secs_f64(args.seconds).is_ok(),
        "invalid seconds"
    );
    let key = std::env::var("DEEPGRAM_API_KEY").unwrap_or_default();
    let flux = !args.force_rest && !key.trim().is_empty();
    let source = if let Some(path) = &args.test_wav {
        ensure!(flux, "--test-wav requires Flux and DEEPGRAM_API_KEY");
        ensure!(
            std::fs::metadata(path)?.len() <= 32 * 1024 * 1024,
            "WAV exceeds 32 MiB"
        );
        audio::replay(&std::fs::read(path)?)?
    } else {
        audio::PipeWire::open(args.target.as_deref())?
    };
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let (jobs, rx) = mpsc::channel(32);
    let (events, logs) = mpsc::channel(32);
    let api = Api {
        health: Health::default(),
        jobs,
        events,
        active: Arc::default(),
    };
    let base = args.server.trim_end_matches('/');
    let worker = tokio::spawn(dispatch(
        client.clone(),
        base.into(),
        rx,
        api.active.clone(),
    ));
    let logger = tokio::spawn(telemetry(client.clone(), format!("{base}/telemetry"), logs));
    let mode = if flux { "deepgram_flux" } else { "rest_vad" };
    let model = flux::env("DEEPGRAM_FLUX_MODEL", "flux-general-en");
    api.log(
        "MIC_START",
        json!({
            "mode": mode, "model": flux.then_some(&model),
            "speech_gate_requested": args.speech_gate,
            "speech_gate": flux && args.speech_gate,
            "runtime": "rust", "frame_ms": if flux {80} else {30}
        }),
    );
    api.control("overlay", json!({"status":"Listening","thinking":false}));
    let result = if flux {
        let (tx, rx) = async_channel::bounded(24);
        let network = flux::run(rx, &api, &args, key.trim(), &model);
        tokio::pin!(network);
        tokio::select! {
        r=&mut network=>r,
        r=async{tokio::select!{r=audio::capture(source,&args,&api,Some(tx))=>r,_=stop(args.seconds)=>Ok(())}}=>{
        match timeout(Duration::from_secs(4),network).await{Ok(n)=>r.and(n),Err(_)=>r.and(Err(anyhow::anyhow!("Flux drain timeout")))}
        }
        }
    } else {
        tokio::select! {r=audio::capture(source,&args,&api,None)=>r,_=stop(args.seconds)=>Ok(())}
    };
    api.log("MIC_STOP", json!({"mode":mode,"error":result.is_err()}));
    drop(api);
    let _ = timeout(
        Duration::from_secs(if args.test_wav.is_some() { 30 } else { 3 }),
        async {
            let _ = tokio::join!(worker, logger);
        },
    )
    .await;
    let _ = client
        .post(format!("{base}/overlay"))
        .json(&json!({"status":"","thinking":false}))
        .timeout(Duration::from_millis(500))
        .send()
        .await;
    result
}

#[cfg(test)]
mod dispatch_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// The early request must survive the former 500 ms deadline while the
    /// final is delivered independently to a second connection.
    #[tokio::test]
    async fn slow_early_clause_does_not_hold_final() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (tx, rx) = mpsc::channel(4);
        let worker = tokio::spawn(dispatch(
            reqwest::Client::builder().no_proxy().build().unwrap(),
            base,
            rx,
            Arc::default(),
        ));
        tx.send(Job::Early(json!({"early_clause":true})))
            .await
            .unwrap();
        let (mut early, _) = timeout(Duration::from_secs(2), listener.accept())
            .await
            .unwrap()
            .unwrap();
        let mut buf = [0; 1024];
        early.read_exact(&mut buf[..4]).await.unwrap();
        tx.send(Job::Final(json!({"live":true}))).await.unwrap();
        drop(tx);
        let (mut final_conn, _) = timeout(Duration::from_secs(2), listener.accept())
            .await
            .unwrap()
            .unwrap();
        let response = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        final_conn.read_exact(&mut buf[..4]).await.unwrap();
        final_conn.write_all(response).await.unwrap();
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(!worker.is_finished());
        early.write_all(response).await.unwrap();
        timeout(Duration::from_secs(2), worker)
            .await
            .unwrap()
            .unwrap();
    }
}
