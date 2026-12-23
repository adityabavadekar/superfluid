# Superfluid

Real-time, full-duplex computer-use agent built as a Rust/Tokio Cargo workspace (`v0.4.0`), decoupling capture, planning, and input execution for sub-second interaction.

- **End-to-end latency:** `499–770 ms` warm HTTP/2 turns (`gemini-3.1-flash-lite`, down from `3,103 ms` baseline)
- **Visual grounding:** `100%` hit rate (`4.0 px` median error) on crisp `960×600` box-filtered frames (single `64 KiB` WebRTC packet)
- **Zero-drop parsing & local CV:** `238/238` (`11.8 µs`) pure-Rust `json_repair` + `8.45 ms` pure-Rust UIED-port detector (`109×` faster than Python)

## Workspace

- **`crates/protocol`** — 26-byte wire header + LZ4 packing, compact action DSL, WebRTC/HTTP signaling types, bounded JSONL telemetry.
- **`crates/client`** — Cross-OS PAL traits (`FrameSource`, `AudioSource`, `InputActuator`, `A11yProvider`), Wayland/X11 Pinray capture, cursor-aware luma dedup, 2 s frame ring + 48×48 NCC velocity tracker, 3-tier safety firewall + double-Escape kill switch, `960×600` TurboJPEG encoder, automatic `/etc/keyd` remap inversion, and `dry_run` default (`--arm-input` enables `/dev/uinput`).
- **`crates/server`** — Axum dashboard (`web/`) + WebRTC signaling, speech-onset `POST /prefill` (KWin + TurboJPEG + TLS/HTTP/2 socket warmup), persistent native Rust HTTP/2 `PoolBackend` (`gemini-3.1-flash-lite` primary, `gemini-2.5-flash` failover, Groq text-only), forgiving `json_repair` tool parser, Deepgram Flux v2 (`scripts/live_mic.py`) + Sarvam STT, and Minecraft-themed voxel overlay HUD (`scripts/overlay_hud.py`).

## Quick Start

```sh
cp .env.example .env          # add GEMINI_API_KEY (and DEEPGRAM_API_KEY for live mic)
uv sync --locked
./scripts/dev.sh              # safe $0 mock + dry-run mode
```

Armed live desktop session:

```sh
SUPERFLUID_BACKEND=pool ./scripts/dev.sh --arm-input --live-mic
```

Optional local Hugging Face VLM via Ollama (GPU recommended; cloud `pool` is faster on CPU-only laptops):

```sh
ollama pull hf.co/mradermacher/MAI-UI-2B-GGUF:Q4_K_M
SUPERFLUID_BACKEND=local ./scripts/dev.sh --arm-input
```

Open the dashboard at `http://127.0.0.1:8787/`. Session logs write to `logs/superfluid.jsonl`.

## Verification

```sh
uv run cargo fmt
uv run cargo clippy --workspace --all-targets -- -D warnings
uv run cargo test --workspace --locked
```

Linux builds require Clang, `pkg-config`, PipeWire, and `libturbojpeg` dev headers.
