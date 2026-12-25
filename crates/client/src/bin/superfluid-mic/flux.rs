//! Flux transport and per-connection transcript state. A preview is never
//! a substitute for the final transcript. All timestamps are monotonic ms.
use super::*;
use futures_util::{SinkExt, StreamExt};
use superfluid_client::speech_gate::{Gate, model::Model};
use tokio_websockets::{ClientBuilder, Message};

pub fn env(name: &str, fallback: &str) -> String {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.into())
}
fn endpoint(model: &str) -> reqwest::Url {
    let mut url = reqwest::Url::parse("wss://api.deepgram.com/v2/listen").unwrap();
    let mut query = url.query_pairs_mut();
    query.extend_pairs([
        ("model", model),
        ("encoding", "linear16"),
        ("sample_rate", "16000"),
        ("eot_threshold", &env("DEEPGRAM_EOT_THRESHOLD", "0.62")),
        ("eager_eot_threshold", "0.5"),
        ("eot_timeout_ms", &env("DEEPGRAM_EOT_TIMEOUT_MS", "2000")),
    ]);
    let terms = env("DEEPGRAM_KEYTERMS", "");
    let mut seen = std::collections::HashSet::new();
    for term in [
        "GitHub",
        "Excalidraw",
        "LinkedIn",
        "YouTube",
        "ChatGPT",
        "Claude",
        "Sarvam",
        "Deepgram",
        "Google Scholar",
        "Firefox",
        "Chrome",
        "Gmail",
        "Google Drive",
        "Drive",
        "Google Docs",
        "Google Sheets",
        "Google Maps",
        "Terminal",
        "Files",
        "Superfluid",
        "Spotify",
        "VS Code",
    ]
    .into_iter()
    .chain(terms.split(',').map(str::trim))
    {
        if !term.is_empty() && seen.insert(term.to_lowercase()) {
            query.append_pair("keyterm", term);
        }
    }
    drop(query);
    url
}
fn words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect()
}
fn is_clause_filler(word: &str) -> bool {
    matches!(
        word,
        "hey"
            | "hi"
            | "hello"
            | "lo"
            | "bro"
            | "please"
            | "can"
            | "could"
            | "would"
            | "will"
            | "you"
            | "i"
            | "me"
            | "we"
            | "so"
            | "okay"
            | "ok"
            | "well"
            | "um"
            | "uh"
            | "like"
            | "just"
            | "actually"
            | "and"
            | "then"
            | "also"
            | "no"
            | "yes"
            | "yeah"
            | "wait"
            | "what"
            | "is"
            | "are"
            | "do"
            | "don"
            | "dont"
            | "t"
            | "the"
            | "a"
            | "an"
            | "my"
            | "this"
            | "that"
            | "it"
            | "there"
            | "here"
            | "to"
            | "for"
            | "in"
            | "on"
            | "at"
            | "of"
            | "from"
            | "into"
            | "with"
            | "up"
            | "down"
            | "out"
    )
}

fn is_incomplete_trailing_word(word: &str) -> bool {
    matches!(
        word,
        "google" | "crates" | "my" | "the" | "a" | "an" | "for" | "to"
    )
}

#[derive(Default)]
struct Clause {
    last: Vec<String>,
    growth: Option<u64>,
    prefix: Vec<String>,
    sent: bool,
}
impl Clause {
    /// Require >=2 non-filler content words across a pause before firing one early clause.
    fn update(&mut self, t: u64, text: &str, preview: bool) -> Option<String> {
        let w = words(text);
        if !w.starts_with(&self.prefix) {
            self.prefix.clear()
        }
        if w.len() > self.last.len() {
            let n = w.iter().zip(&self.last).take_while(|(a, b)| a == b).count();
            if n >= 2 && self.prefix.is_empty() && self.growth.is_some_and(|old| t - old >= 260) {
                let candidate = &w[..n];
                let first_content = candidate.iter().position(|tok| !is_clause_filler(tok));
                let ends_incomplete = candidate
                    .last()
                    .is_some_and(|last| is_incomplete_trailing_word(last));
                if let Some(start_idx) = first_content
                    && !ends_incomplete
                {
                    let trimmed = &candidate[start_idx..];
                    let content_count = trimmed.iter().filter(|tok| !is_clause_filler(tok)).count();
                    if content_count >= 2 {
                        self.prefix = w[..n].to_vec();
                    }
                }
            }
            self.growth = Some(t);
        }
        self.last = w;
        if !self.sent
            && !preview
            && !self.prefix.is_empty()
            && self.last.len() >= self.prefix.len() + 2
        {
            self.sent = true;
            let start_idx = self
                .prefix
                .iter()
                .position(|tok| !is_clause_filler(tok))
                .unwrap_or(0);
            Some(self.prefix[start_idx..].join(" "))
        } else {
            None
        }
    }
}
#[derive(Default)]
struct Turns {
    gate: Gate,
    clause: Clause,
    start: Option<u64>,
    scope: Option<u64>,
    pending: String,
}
impl Turns {
    fn scoped(&self, mut v: Value) -> Value {
        if let Some(id) = self.scope {
            v["speech_turn"] = json!(id)
        }
        v
    }
    fn retract(&mut self, api: &Api, reason: &str, force: bool) {
        if !self.pending.is_empty() || force {
            api.control("preempt", self.scoped(json!({"reason":reason})));
            self.pending.clear()
        }
    }
    fn feed(
        &mut self,
        api: &Api,
        model: &str,
        classifier: Option<&Model>,
        t: u64,
        event: &str,
        text: &str,
    ) {
        let gated = classifier.is_some();
        let hint = classifier.map(|m| self.gate.feed(m, t, event, text));
        if event == "StartOfTurn" {
            api.health.turns.fetch_add(1, Ordering::Relaxed);
            if gated {
                self.retract(api, "preflight_stale", false)
            } else {
                self.pending.clear();
                self.retract(api, "flux_start_of_turn", api.busy())
            }
            self.start = Some(t);
            self.clause = Clause::default();
            self.scope = gated.then(rand::random);
            api.log(
                "STT_TURN_START",
                json!({"provider":"deepgram-flux","model":model}),
            );
            api.control("prefill", json!({}));
            api.control("overlay", json!({"status":"Listening","thinking":false}));
            return;
        }
        if gated && self.scope.is_none() {
            self.scope = Some(rand::random())
        }
        let preview = match event {
            "TurnResumed" => {
                self.retract(api, "flux_turn_resumed", !gated && api.busy());
                false
            }
            "EndOfTurn" => {
                if gated && self.pending != text {
                    self.retract(api, "preflight_stale", false)
                }
                if !text.is_empty() {
                    api.submit(Job::Final(self.scoped(json!({"prompt":text,"live":true,"stt_provider":"deepgram-flux","stt_model":model,"stt_ms":t-self.start.unwrap_or(t)}))));
                }
                self.pending.clear();
                self.scope = None;
                self.start = None;
                self.clause = Clause::default();
                false
            }
            "Update" | "EagerEndOfTurn" if gated => {
                if hint == Some("retract") {
                    self.retract(api, "preflight_stale", false)
                }
                hint == Some("preview")
            }
            "Update" => {
                if !self.pending.is_empty() && words(text) != words(&self.pending) {
                    self.retract(api, "preflight_stale", false)
                }
                if let Some(prefix) = self.clause.update(t, text, !self.pending.is_empty()) {
                    api.submit(Job::Early(
                        json!({"prompt":prefix,"live":true,"early_clause":true}),
                    ));
                }
                false
            }
            "EagerEndOfTurn" => words(text).len() >= 2 && words(text) != words(&self.pending),
            _ => false,
        };
        if preview {
            self.pending = text.into();
            api.control(
                "intent",
                self.scoped(json!({"prompt":text,"live":true,"speculative":true})),
            );
        }
    }
}
/// Separate socket halves keep receiving turn events during upload backpressure.
async fn session(
    builder: ClientBuilder<'_>,
    rx: &async_channel::Receiver<Vec<u8>>,
    api: &Api,
    model: &str,
    classifier: Option<&Model>,
    turns: &mut Turns,
) -> Result<()> {
    let connecting = Instant::now();
    let (ws, _) = timeout(Duration::from_secs(8), builder.connect()).await??;
    api.log(
        "FLUX_CONNECTED",
        json!({"model":model,"connect_ms":connecting.elapsed().as_millis()}),
    );
    api.health.connected.store(true, Ordering::Relaxed);
    let (mut sink, mut input) = ws.split();
    let start = Instant::now();
    let send = async {
        let mut ping = tokio::time::interval(Duration::from_secs(10));
        ping.tick().await;
        loop {
            let message = tokio::select! {
            b=rx.recv()=>match b{Ok(b)=>Message::binary(b),Err(_)=>break},
            _=ping.tick()=>Message::ping(Vec::new())
            };
            let audio = message.is_binary();
            timeout(Duration::from_secs(3), sink.send(message)).await??;
            if audio {
                api.health.sent.fetch_add(1, Ordering::Relaxed);
            }
        }
        sink.send(Message::text(r#"{"type":"CloseStream"}"#))
            .await?;
        Ok::<_, anyhow::Error>(())
    };
    let receive = async {
        while let Some(msg) = timeout(Duration::from_secs(22), input.next()).await? {
            let msg = msg?;
            if msg.is_close() {
                break;
            }
            if let Some(raw) = msg.as_text() {
                let v: Value = serde_json::from_str(raw)?;
                match v["type"].as_str() {
                    Some("TurnInfo") => turns.feed(
                        api,
                        model,
                        classifier,
                        start.elapsed().as_millis() as u64,
                        v["event"].as_str().unwrap_or(""),
                        v["transcript"].as_str().unwrap_or("").trim(),
                    ),
                    Some("Error" | "FatalError") => anyhow::bail!("Flux error"),
                    _ => {}
                }
            }
        }
        ensure!(rx.is_closed() && rx.is_empty(), "unexpected disconnect");
        Ok(())
    };
    tokio::pin!(receive);
    tokio::select! {r=&mut receive=>r,r=send=>{r?;timeout(Duration::from_millis(2500),receive).await?}}
}
pub async fn run(
    rx: async_channel::Receiver<Vec<u8>>,
    api: &Api,
    args: &Args,
    key: &str,
    model: &str,
) -> Result<()> {
    let url = endpoint(model);
    let mut auth = http::HeaderValue::from_str(&format!("Token {key}"))?;
    auth.set_sensitive(true);
    let classifier = args.speech_gate.then(Model::train);
    let mut delay = 600;
    loop {
        let builder = ClientBuilder::new()
            .uri(url.as_str())?
            .add_header(http::header::AUTHORIZATION, auth.clone())?;
        let mut turns = Turns::default();
        let start = Instant::now();
        let result = session(builder, &rx, api, model, classifier.as_ref(), &mut turns).await;
        api.health.connected.store(false, Ordering::Relaxed);
        if classifier.is_some() {
            turns.retract(api, "flux_disconnect", false)
        }
        if result.is_ok() {
            return Ok(());
        }
        api.log("FLUX_DISCONNECTED", json!({"retry_ms":delay}));
        ensure!(
            args.test_wav.is_none() && !rx.is_closed(),
            "Flux connection failed"
        );
        if start.elapsed().as_secs() > 10 {
            delay = 600
        }
        tokio::time::sleep(Duration::from_millis(delay)).await;
        delay = (delay * 2).min(6000);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn harness() -> (Api, mpsc::Receiver<Job>) {
        let (jobs, rx) = mpsc::channel(32);
        let (events, _) = mpsc::channel(32);
        (
            Api {
                health: Health::default(),
                jobs,
                events,
                active: Arc::default(),
            },
            rx,
        )
    }
    #[test]
    fn gated_revisions_and_interruptions_are_scoped() {
        for event in ["Update", "TurnResumed", "EndOfTurn"] {
            let (api, mut jobs) = harness();
            let mut turns = Turns::default();
            let m = Model::train();
            let mut feed = |t, e, s| turns.feed(&api, "test", Some(&m), t, e, s);
            feed(0, "StartOfTurn", "");
            for t in [1, 150, 700] {
                feed(t, "Update", "open browser window now")
            }
            feed(710, event, "open settings");
            if event != "EndOfTurn" {
                feed(800, "EndOfTurn", "open settings")
            }
            let mut scope = None;
            let mut actions = vec![];
            while let Ok(j) = jobs.try_recv() {
                match j {
                    Job::Control("intent", v) => {
                        actions.push("preview");
                        assert_eq!(v["speculative"], true);
                        assert!(scope.is_none());
                        scope = v["speech_turn"].as_u64();
                    }
                    Job::Control("preempt", v) => {
                        actions.push("retract");
                        assert!(scope.is_some());
                        assert_eq!(scope, v["speech_turn"].as_u64())
                    }
                    Job::Final(v) => {
                        actions.push("final");
                        assert_eq!(v["prompt"], "open settings");
                        assert_eq!(scope, v["speech_turn"].as_u64());
                    }
                    _ => {}
                }
            }
            assert_eq!(actions, ["preview", "retract", "final"])
        }
    }
    #[test]
    fn default_clause_once() {
        let mut c = Clause::default();
        assert_eq!(c.update(0, "open browser", false), None);
        assert_eq!(
            c.update(270, "open browser then search", false).as_deref(),
            Some("open browser")
        );
        assert_eq!(c.update(290, "open browser then search now", false), None);
    }
    #[test]
    fn clause_skips_filler_prefixes_and_fires_on_real_action() {
        let mut c = Clause::default();
        assert_eq!(c.update(0, "hey can you", false), None);
        assert_eq!(c.update(300, "hey can you open my", false), None);
        assert_eq!(c.update(600, "hey can you open my gmail", false), None);
        assert_eq!(
            c.update(900, "hey can you open my gmail and find mail", false)
                .as_deref(),
            Some("open my gmail")
        );
    }
    #[test]
    #[ignore = "local scratch corpus stress benchmark"]
    fn replay_clause_stream_corpus() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scratch/voice_phrase_corpus.txt");
        let text = std::fs::read_to_string(&path).expect("corpus file missing");
        let (mut pass, mut total) = (0usize, 0usize);
        let mut fails = Vec::new();
        for line in text.lines() {
            let s = line.trim();
            if !s.starts_with("clause_stream|") {
                continue;
            }
            let parts: Vec<&str> = s.splitn(3, '|').collect();
            let (exp, phrase) = (parts[1].trim(), parts[2].trim());
            total += 1;
            let ws: Vec<&str> = phrase.split_whitespace().collect();
            let mut c = Clause::default();
            let mut fired: Option<String> = None;
            for k in 1..=ws.len() {
                let partial = ws[..k].join(" ");
                if let Some(f) = c.update((k as u64) * 300, &partial, false) {
                    fired = Some(f);
                    break;
                }
            }
            let ok = if exp == "NONE" {
                fired.is_none()
            } else {
                fired.as_deref().is_some_and(|f| f.contains(exp))
            };
            if ok {
                pass += 1;
            } else {
                fails.push(format!("exp={exp:?} got={fired:?} phrase={phrase:?}"));
            }
        }
        eprintln!(
            "CORPUS clause_stream  : {pass}/{total} ({:.1}%)",
            100.0 * (pass as f64) / (total as f64)
        );
        if !fails.is_empty() {
            eprintln!("CLAUSE FAILURES ({}):\n{}", fails.len(), fails.join("\n"));
            panic!("{} clause failures", fails.len());
        }
    }
    #[test]
    fn long_randomized_changing_instructions_stream_without_llm() {
        let fillers = [
            "",
            "hey",
            "can you",
            "um okay so",
            "please",
            "hey can you please",
        ];
        let verbs = ["open", "launch", "check", "find", "browse"];
        let targets = [
            "calendar",
            "weather",
            "calculator",
            "terminal",
            "documentation",
            "inbox",
            "spreadsheet",
            "notes",
            "dashboard",
            "settings",
        ];
        let tails = [
            "and put it on the left half of the screen while keeping the editor on the right",
            "then scroll down to the bottom and check the latest entry carefully",
            "and filter by the newest items from this week",
            "then open a second window next to it and compare both pages",
        ];
        let pivots = [
            "actually no wait switch to",
            "sorry never mind open",
            "no wait instead launch",
        ];
        let mut seed: u64 = 0x5EED_2026_1225;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };

        let mut early_fired = 0usize;
        let mut early_lead_words_sum = 0usize;
        let mut pivots_preempted = 0usize;
        let mut finals_exact = 0usize;
        let n_trials = 60usize;

        for trial in 0..n_trials {
            let f = fillers[next() % fillers.len()];
            let v1 = verbs[next() % verbs.len()];
            let t1 = targets[next() % targets.len()];
            let tail = tails[next() % tails.len()];
            let do_pivot = trial % 2 == 1;
            let t2 = targets[(next() + 1) % targets.len()];
            let pivot = pivots[next() % pivots.len()];

            let full = if do_pivot {
                format!("{f} {v1} {t1} {tail} {pivot} {t2} on the right side")
            } else {
                format!("{f} {v1} {t1} {tail}")
            };
            let ws: Vec<&str> = full.split_whitespace().collect();
            let (api, mut jobs) = harness();
            let mut turns = Turns::default();
            let mut t_ms = 100u64;
            turns.feed(&api, "flux", None, t_ms, "StartOfTurn", "");
            let mut saw_early_at: Option<usize> = None;
            let mut saw_pivot_retract = false;

            for k in 1..=ws.len() {
                t_ms += 280;
                let partial = ws[..k].join(" ");
                if do_pivot && k == ws.len() - 6 {
                    turns.feed(&api, "flux", None, t_ms, "EagerEndOfTurn", &partial);
                    t_ms += 150;
                    turns.feed(&api, "flux", None, t_ms, "TurnResumed", &partial);
                } else {
                    turns.feed(&api, "flux", None, t_ms, "Update", &partial);
                }
                while let Ok(job) = jobs.try_recv() {
                    match job {
                        Job::Early(v) => {
                            let p = v["prompt"].as_str().unwrap_or("");
                            assert!(
                                p.contains(v1) && p.contains(t1),
                                "trial {trial}: expected early clause to contain '{v1} {t1}', got {p:?}"
                            );
                            if saw_early_at.is_none() {
                                saw_early_at = Some(k);
                                early_fired += 1;
                                early_lead_words_sum += ws.len().saturating_sub(k);
                            }
                        }
                        Job::Control("preempt", _) => {
                            saw_pivot_retract = true;
                        }
                        _ => {}
                    }
                }
            }
            t_ms += 200;
            let final_text = ws.join(" ");
            turns.feed(&api, "flux", None, t_ms, "EndOfTurn", &final_text);
            while let Ok(job) = jobs.try_recv() {
                match job {
                    Job::Control("preempt", _) => saw_pivot_retract = true,
                    Job::Final(v) if v["prompt"] == final_text => finals_exact += 1,
                    _ => {}
                }
            }
            if do_pivot && saw_pivot_retract {
                pivots_preempted += 1;
            }
        }
        assert_eq!(early_fired, n_trials);
        assert_eq!(finals_exact, n_trials);
        assert_eq!(pivots_preempted, n_trials / 2);
        let avg_lead = early_lead_words_sum as f64 / n_trials as f64;
        eprintln!(
            "STREAM_STRESS: {early_fired}/{n_trials} early mid-speech triggers (avg {avg_lead:.1} words before end of sentence), {pivots_preempted}/{} mid-sentence pivots preempted, {finals_exact}/{n_trials} exact finals (0 LLM calls)",
            n_trials / 2
        );
    }
    #[tokio::test]
    async fn local_flux_drains_final_after_close_stream() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}/listen", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (s, _) = listener.accept().await.unwrap();
            let (_, mut ws) = tokio_websockets::ServerBuilder::new()
                .accept(s)
                .await
                .unwrap();
            assert!(ws.next().await.unwrap().unwrap().is_binary());
            assert!(
                ws.next()
                    .await
                    .unwrap()
                    .unwrap()
                    .as_text()
                    .unwrap()
                    .contains("CloseStream")
            );
            for e in ["StartOfTurn", "EagerEndOfTurn", "EndOfTurn"] {
                ws.send(Message::text(
                    json!({"type":"TurnInfo","event":e,"transcript":"open browser"}).to_string(),
                ))
                .await
                .unwrap()
            }
            ws.close().await.unwrap();
        });
        let (api, mut jobs) = harness();
        let (tx, rx) = async_channel::bounded(1);
        tx.send(vec![0; 2560]).await.unwrap();
        drop(tx);
        session(
            ClientBuilder::new().uri(&url).unwrap(),
            &rx,
            &api,
            "test",
            None,
            &mut Turns::default(),
        )
        .await
        .unwrap();
        server.await.unwrap();
        assert!(matches!(jobs.try_recv(), Ok(Job::Control("prefill", _))));
        assert!(matches!(jobs.try_recv(), Ok(Job::Control("overlay", _))));
        assert!(matches!(jobs.try_recv(),Ok(Job::Control("intent",v)) if v["speculative"]==true));
        assert!(
            matches!(jobs.try_recv(),Ok(Job::Final(v)) if v["prompt"]=="open browser"&&v.get("speech_turn").is_none())
        );
    }
}
