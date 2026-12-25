# Superfluid

Read the system design specification in `docs/dev/SYSTEM_DESIGN_SPEC.md`. The core engineering
challenge is keeping capture, decisions and execution independent under load.
Aim for sub-second capture-to-completion latency. Measure before optimizing.

- Always put one-off scripts, plans and local experiment output in `scratch/`,
  never in `/tmp` or `.gemini`. Put reusable scripts such as `dev.sh` in
  `scripts/`.
- Always use clean trait abstractions / PAL boundaries so Linux (Wayland/X11),
  macOS, Windows, and alternative transports/models plug in without modifying
  core loops (`Observe`, `Listen`, `Plan`, `Execute`).
- Always document code throughout the project. Explain module responsibilities,
  function contracts, units, ownership, concurrency and non-obvious tradeoffs.
  Keep README examples and CLI help current with changes.
- The client (`superfluid-client`) and primary server (`superfluid-server`) are
  Rust crates in a Cargo workspace sharing `superfluid-protocol`. Keep any
  future Python model serving in a separate service. Never require a Python
  process for the dashboard.
- Use Rust and Tokio for the runtime. Always use uv as the command runner.
  Use `uv run cargo fmt`, `uv run cargo clippy --workspace --all-targets -- -D warnings`
  and `uv run cargo test --workspace --locked`. Use `uv add` for Python tooling.
- Keep reference clones in ignored `refs/`. Do not depend on them at runtime.
- Keep queues bounded. Prefer fresh frames, log drops, and never block capture
  on a decision or action. Correlate stages by frame ID, intent epoch and
  monotonic ns. Keep activity detection, dedup and target velocity tracking
  client-side.
- Require a configured inference provider at startup. Never simulate inference.
  Keep input actuation in dry-run mode until explicitly armed. Never log screen contents, restore tokens, API keys, or preview nonces.
- Keep Cargo.toml, pyproject.toml and both locks in sync on version changes.
  Binaries and dashboard read the workspace Cargo version. Document wire changes.
- Check `logs/superfluid.jsonl` by session ID and version when diagnosing latency.
  Preserve bounded five-second summaries and rate-limited `SLOW_STAGE` alerts.
  Keep per-frame output opt-in.

## Benchmark and research docs

- Lead with the measured result, its user-visible impact and the decision it supports.
  Prefer compact tables over narrative. Keep setup and interpretation brief.
- Show baseline vs candidate, absolute and percentage change, sample counts,
  units, P50/P95 where relevant, and success/failure counts with denominators.
  Include edge cases, regressions and the next experiment by expected impact.
- Label measured, simulated, estimated and externally reported numbers separately.
  State timing boundaries, exclusions, hardware, version/session and reproduction
  steps when available. Link sources and raw evidence. Never invent missing metrics.
- Avoid textbook explanations, long prose and raw data dumps. Keep detailed
  traces and one-off experiment output in scratch/ and summarize only key findings.

## Feature documentation

- Maintain `features.md` with one impact-driven feature line followed by exactly
  two bullets per feature: the first bullet is a longer plain-English description
  of the user-visible capability, and the second starts with `How: ` (no bold
  label) summarizing the gist of how it works.
- Never mention code identifiers, file paths, function or struct names, env vars,
  or wire snippets in `features.md`. Keep descriptions crisp rather than textbook
  prose.
