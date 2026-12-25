//! Offline JSON-lines adapter for legacy replay benchmarks.
use serde_json::Value;
use std::io::{self, BufRead, Write};
use superfluid_client::speech_gate::{Gate, model};
/// The pipe is private to the mic process. A ready handshake keeps initial
/// training out of the first partial. Never echo transcript contents to logs.
fn main() -> anyhow::Result<()> {
    let model = model::Model::train();
    let mut gate = Gate::default();
    let mut out = io::stdout().lock();
    writeln!(out, "ready")?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let action = gate.feed(
            &model,
            row["ms"].as_u64().unwrap_or_default(),
            row["event"].as_str().unwrap_or_default(),
            row["text"].as_str().unwrap_or_default(),
        );
        writeln!(out, "{action}")?;
        out.flush()?;
    }
    Ok(())
}
