# Superfluid

Superfluid is a real-time Linux desktop agent built in Rust with **<1s latency** across
its capture and actuation runtime (16.6 ms capture-to-server, 34.1 ms input execution).
Tell it to open a page, find a link or fill in a form. It keeps watching the screen and
listening while the model thinks. If the page shifts, it tracks the target. If you change
your mind, it cancels the old plan.

The core runtime is fast enough (35.6 ms closed-loop median without a model) that
end-to-end speed depends almost entirely on model inference optimizations and GPU or API
latency.

## Demo · Chandrayaan research in 9 steps

One browser-only prompt took Superfluid from Wikipedia to a date calculator, maps
and arXiv in **59 seconds** ($0.01).

The run used `gemini-3.1-flash-lite` for 7 calls and `gemini-2.5-flash` for 2.

[![Accelerated preview of Superfluid researching the Chandrayaan missions in Firefox](docs/assets/chandrayaan.gif)](docs/assets/chandrayaan.mp4)

[Full recording (MP4, 1:08)](docs/assets/chandrayaan.mp4) · Preview at 6× speed

**Prompt**

> Using only the browser: get the launch dates of Chandrayaan-2 and Chandrayaan-3 from
> Wikipedia, plus Chandrayaan-3's launch centre. Calculate the days between the two launches on
> timeanddate.com. Find the driving distance from Chennai Central to that launch centre on
> OpenStreetMap. Search "Chandrayaan-3" on arXiv, sort by newest announcement and note the first
> title. Finally, report everything in a table with the source URL for each value.

Superfluid calculated **1,453 days** on timeanddate.com, checked OpenStreetMap and
Google for the driving distance (~114 km), pulled the newest arXiv title verbatim,
and displayed the full source-linked table live in the overlay HUD.

## How it works

![Screen and audio capture feed the Rust planner over WebRTC. The Linux client verifies actions before sending input.](docs/assets/architecture.png)

Four Rust loops run concurrently. A slow model call never has to pause screen capture.

- **Observe** compares frames locally and replaces stale frames when the encoder falls behind.
- **Listen** streams speech recognition. A revised command cancels the old plan and invalidates queued actions.
- **Plan** waits for an active task, then sends each complete action as the model streams it.
- **Execute** matches the target against the latest frame and skips the click if tracking fails.

The client filters unchanged frames locally. With no active task, the planner makes **zero vision model calls**.

## Tools and actions

The model streams one command per line. For “Open the Rust documentation and find
ownership,” the first response can be as short as this.

```text
OPEN https://doc.rust-lang.org/book/
NEXT Find the chapter on ownership
```

Once the page loads, the planner sees a fresh frame and can search the focused browser.

```text
K PrimaryMod+f
T Understanding Ownership
K Escape
NEXT Follow the matching chapter link
```

- **Tools** use `OPEN`, `APP`, `DESK`, `CMD` (read-only), `SAY` and `NOOP`.
- **Pointer actions** use `C` for click, `D` for double-click, `R` for right-click, `M` for hover and `G` for drag.
- **Keys, text and scrolling** use `K chord`, `T text`, `S dx dy` for scrolling and `W ms` for waits.
- **Task state** uses `PLAN` for subtasks, `MEMO` for context and `NEXT` to request another observation.

Coordinates run from 0 to 1000 on each axis. For example, `C 500 500` clicks the center of the selected display.

## System latency

Frame delivery and input execution stayed **under one second** in 99.7% and 95.7%
of five-second windows, respectively. Their medians were **16.64 ms** and **34.10 ms**.
Including planning, capture to completed action took **4.51 s** at the median.

![System latency across 159 configured sessions, from capture and speech through planning, transport and input](docs/assets/system-latency.svg)

- Local filtering skipped **74%** of frames as unchanged or background activity.
- The frame was already **436 ms old** when planning began. Input execution took **34 ms**.
- Bars compare medians within each group. Overlapping stages cannot be added together.

### Where the latency dropped

- **Frame delivery** fell from **83.53 to 7.71 ms** (91%) with buffer reuse, TurboJPEG and compiler optimizations.
- **WebRTC upload** fell from **5.78 to 2.82 ms** (51%) with compressed messages in a separate transport test.
- **Streaming** saved an estimated **59 ms** to first action across 276 Gemini 3.1 Flash Lite calls.

## Model latency

**Gemini 3.1 Flash Lite preview** was the fastest vision model at **1.80 s** per response.
Times include network travel from India to the Gemini API or a remote Tesla T4.

![Median and P95 response times for Gemini, Qwen, UI-TARS, GPT-OSS and calls without a recorded model name](docs/assets/model-latency.svg)

- Gemini 3.1 Flash Lite had the lowest vision model P95 at **4.28 s**.
- On a Tesla T4, Qwen3-VL 4B responded **2.65 s faster** than 8B at the median (43%).

## Observations

Key patterns observed across 159+ live sessions on cloud APIs and remote Tesla T4 GPUs:

- **Runtime is rarely the bottleneck:** Once capture, tracking, and actuation sit under 40 ms, over 98% of wall time is vision model prefill, decode, and network travel.
- **Prompt format beats model size on compact VLMs:** Dropping JSON schemas for a single-line command format cut 4B first-token latency by 65% and raised valid clicks from 25% to 94%.
- **Unbounded history silently kills speed:** Keeping raw past screenshots and snapshots pushed 8B latency from 2.4 s to 14.1 s over 13 steps; compacting history cut wall time by more than half.
- **Tiny UI quirks beat hard reasoning as failure causes:** Fading 2 px scrollbars, clipped modals, cascading dropdowns, and narrow drag handles caused more failures than multi-site research.
- **Models read their own overlays:** If a status banner stays visible in the next frame, compact VLMs read their own text ("page still loading") and loop; short toast lifetimes fixed it.
- **Strict local tracking can drop real clicks:** Pure local patch matching falsely aborted stationary buttons on hover tints or cursor overlap until paired with a full-frame scene-cut check.

See [ARCHITECTURE.md](ARCHITECTURE.md) for system design and edge cases, and [BENCHMARKS.md](BENCHMARKS.md) for full latency tables and ablations.

## Run locally

Use Linux with Wayland and PipeWire or X11. Install Rust with Edition 2024 support,
uv, Clang, pkg-config, PipeWire development headers and libturbojpeg.

```sh
uv sync --locked
cp .env.example .env
```

Set `GEMINI_API_KEY` in `.env`, or add these settings to `.env` with your installed model name.

```sh
SUPERFLUID_BACKEND=local
SUPERFLUID_MODEL=your-installed-model
SUPERFLUID_ENDPOINT=http://127.0.0.1:11434/v1/chat/completions
```

Run `./scripts/dev.sh` and open the [dashboard](http://127.0.0.1:8787/).
Startup fails without a configured provider. Input stays in dry run by default.
Cloud requests can still incur charges.

- `./scripts/dev.sh --arm-input` enables **desktop input and shell execution**. Input requires access to `/dev/uinput`.
- Add `--live-mic` for voice commands with `DEEPGRAM_API_KEY` set.

<details>
<summary>Run the client and server on separate machines</summary>

On a trusted LAN, export the provider key in the server shell before starting the server.

```sh
uv run cargo run --locked -p superfluid-server -- --port 8787 --allow-lan
```

On the desktop, replace HOST_IP with the server address.

```sh
uv run cargo run --locked -p superfluid-client -- --server http://HOST_IP:8787 --allow-lan
```

</details>

## Limitations

- **Platform coverage:** Tested on Linux (Wayland/PipeWire and X11) only; macOS and Windows PAL backends are not yet built.
- **Display & overlay:** Single active display; overlay HUD requires X11 or XWayland.
- **Model latency floor:** End-to-end time still depends on vision model inference (1.8 to 6+ s) and network travel.
- **Wayland 60 Hz bursts:** Synthetic clicks faster than 16.7 ms can coalesce (0% drops when paced).
- **Long multi-step drift:** Complex chains can still miss fine drag handles, trailing rows, or early Save/Print modals.
- **Background watching:** Continuous user-defined alert rules and dynamic per-context speech vocabulary are not yet implemented.

Licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
