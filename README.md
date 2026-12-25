# Superfluid

Superfluid is a real-time Linux desktop agent built in Rust with **<1s latency** across
its capture and actuation runtime (16.6 ms capture-to-server, 34.1 ms input execution).
Tell it to open a page, find a link or fill in a form. It keeps watching the screen and
listening while the model thinks. If the page shifts, it tracks the target. If you change
your mind, it cancels the old plan.

The core runtime is fast enough (35.6 ms closed-loop median without a model) that
end-to-end speed depends almost entirely on model inference optimizations and GPU or API
latency.

## Demo · crates.io multi-step inspection in 9 steps

We asked Superfluid to look up `tokio` on crates.io. In **42 seconds**, it found the
download count, checked the latest releases and showed the results in a table on
screen. The run cost **$0.01**.

The run used `gemini-2.5-flash` for 6 calls and `gemini-3.1-flash-lite` for 3, with
**30.0 ms** frame delivery P50, **16.4 ms** Wayland input execution P50, and flat **3.7K**
prompt context.

[![Accelerated preview of Superfluid inspecting tokio on crates.io in Firefox](docs/assets/crates_demo.gif)](docs/assets/crates_demo.mp4)

[Full recording (MP4, 0:50)](docs/assets/crates_demo.mp4) · Preview at 4× speed

**Prompt**

> Open https://crates.io and search for tokio in the search bar. From the search results, note
> the exact all-time downloads count for tokio, then click into the official tokio crate page,
> note its latest version, minimum Rust version, and license, then switch to its Versions tab
> and note the 2 most recent version numbers. Finally, report all exact values in a Markdown
> table with the source URL.

<details>
<summary>More demos · Chandrayaan 5-site research (9 steps, 59 s, $0.01)</summary>

<br>

[![Accelerated preview of Superfluid researching the Chandrayaan missions in Firefox](docs/assets/chandrayaan.gif)](docs/assets/chandrayaan.mp4)

[Full recording (MP4, 1:08)](docs/assets/chandrayaan.mp4) · Preview at 6× speed · `gemini-3.1-flash-lite` (7) + `gemini-2.5-flash` (2)

**Prompt**

> Using only the browser: get the launch dates of Chandrayaan-2 and Chandrayaan-3 from
> Wikipedia, plus Chandrayaan-3's launch centre. Calculate the days between the two launches on
> timeanddate.com. Find the driving distance from Chennai Central to that launch centre on
> OpenStreetMap. Search "Chandrayaan-3" on arXiv, sort by newest announcement and note the first
> title. Finally, report everything in a table with the source URL for each value.

Calculated **1,453 days** on timeanddate.com, checked driving distance (~114 km), extracted the
newest arXiv paper title verbatim, and displayed the source-linked table live in the HUD.

</details>

<details>
<summary>More demos · Aim Tracker closed-loop precision (20/20 hits, 0 misses, self-hosted Qwen3-VL-4B)</summary>

<br>

[![Accelerated preview of Superfluid clearing 20 of 20 random Aim Tracker targets](docs/assets/aim_tracker_demo.gif)](docs/assets/aim_tracker_demo.mp4)

[Full recording (MP4, 0:39)](docs/assets/aim_tracker_demo.mp4) · Preview at 3× speed · Self-hosted `Qwen3-VL-4B` (Q4_K_M on Kaggle 2x T4, $0 API cost)

**Prompt**

> Click the red-and-white bullseye target once and emit NEXT on the next line to keep clicking
> each new target until the '20 / 20 Targets Cleared' completion banner appears.

Cleared **20/20 random targets** with **0 misses**, **12.0 px** mean click error, and
**1,642 ms** median reaction time (including ~270 ms tunnel RTT).

</details>

## How it works

![Screen and audio capture feed the Rust planner over WebRTC. The Linux client verifies actions before sending input.](docs/assets/architecture.png)

Four Rust loops run concurrently. A slow model call never has to pause screen capture.

<details>
<summary><h2>Click here to see how Superfluid stays responsive</h2></summary>

- **Observe** compares frames locally and replaces stale frames when the encoder falls behind.
- **Listen** streams speech recognition. A revised command cancels the old plan and invalidates queued actions.
- **Plan** routes shortcuts directly and streams model actions for tasks that need screen context.
- **Execute** matches the target against the latest frame and skips the click if tracking fails.

### From speech to the first action

- **While you speak**, the server decodes the latest frame and looks up the active window. It reuses that work if the screen context is still fresh.
- **Before you finish**, an optional lightweight Rust classifier checks partial Deepgram Flux transcripts for stable wording. It allows one speculative plan per turn.
- **If you correct yourself**, Superfluid discards the preview. It holds speculative actions until the final transcript matches. A new instruction invalidates queued actions from the previous turn.
- **Direct commands** like “switch tab”, “scroll down” and `K Enter` take a deterministic route with **zero LLM calls**.
- **Streamed actions** can run as soon as a command line or JSON array operation is complete. A standalone JSON tool call waits for the full response.

### When the model falls behind

- **Screen deduplication.** The client skips identical frames and filters background motion before encoding. If the encoder falls behind, the newest frame replaces the queued one. With no active task, the planner makes **zero vision model calls**.
- **Slow responses.** If the first model sends no data for 2.4 seconds, the provider pool can race a second request. The first stream to respond wins. Both requests can incur charges.
- **Rate limits.** The pool rotates configured API keys and temporarily skips failing model and provider combinations.
- **Human takeover.** On Linux with input device access, moving the mouse or touchpad interrupts execution and clears queued actions. Press Escape twice within 700 ms for a hard stop.

### Desktop shortcuts and target rebinding

- **System context.** The model sees the desktop environment, session type, launcher, default apps and available command-line tools. On Linux, `PrimaryMod` maps to Ctrl, so `K PrimaryMod+f` sends Ctrl+F.
- **Launcher shortcuts.** The client supplies the shortcut for its desktop environment so the server can open the launcher when direct activation fails.
- **Small controls.** If a click lands just outside a clearly identified control, the planner can shift it inside without drawing boxes over the screenshot.
- **Moving targets.** Before a click, the client tracks a 48 × 48 pixel patch across buffered frames. It adjusts the coordinates for motion and input delay, or drops the click if confidence falls too low.

### Screen context and memory

- **Coordinates.** Rulers along the top and left edges mark a 0–1000 grid. A crosshair shows where the last click landed.
- **Working memory.** The planner keeps up to three recent frames, groups older steps by page and trims duplicate screenshots. The original goal, plan and saved facts stay in context.
- **Recall.** A short session history records actions and results. A request like “copy those headlines into the editor” can retrieve up to four relevant entries from a bounded local archive.

### Popups, ads and unfinished tasks

- **Page loads.** After the client acknowledges navigation, the planner gives the page time to change and settle before taking a fresh observation. A timeout bounds the wait.
- **Popups.** When a click opens a dialog, the planner checks the foreground first. If controls are clipped, the prompt tells it to scroll inside the dialog or zoom out.
- **Ads and page instructions.** The [planner prompt](crates/server/src/prompts.rs) tells the model to ignore ads, prize banners, chat widgets and instructions embedded in pages. It asks for confirmation before checkout.
- **Visual checks.** After a page change, the planner checks that typed values and selections stuck before moving on. If an intermediate step omits `NEXT`, the saved plan can trigger another observation.

### How the planner breaks a loop

1. **Flag the repeat.** The repetition penalty is feedback in the next prompt. An identical step or a back-and-forth loop triggers `Note: repeated step.` and can escalate the next call to a stronger model.
2. **Interrupt and review.** After two repeat detections or two stalled steps, a supervisor reviews the screenshot, goal and action history. It can suggest a different strategy, ask for help or stop.
3. **Apply guidance.** The planner receives the diagnosis, a new strategy and a `Do NOT repeat` list. The supervisor never sends input directly. Persistent stalls return control to you.
4. **Resume after a question.** Reply within three minutes with “continue” or “the second one” to restore the goal, plan, notes and step history. Explicit cancellation ends the turn.

### Tools and actions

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

</details>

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

We ran seven benchmark suites across 159+ live sessions, 1,250+ model calls (cloud APIs and
self-hosted Tesla T4 GPUs), 660 relocation clicks, and adversarial UI fixtures.

- **Runtime is not the bottleneck.** Without a model call, closed-loop execution runs in
  about 36 to 41 ms with sub-pixel accuracy, so over 98% of live wait time comes from vision
  model inference and network travel.

- **Rechecking before clicking pays off.** When UI controls moved, stale coordinates missed
  every time, whereas a quick fresh check added about 10 ms and hit all 120 targets. Reusing
  cached accessibility handles was also consistently faster than walking the tree from scratch.

- **Prompt format beats model size on compact vision models.** Switching from JSON to a
  streaming single-line command format cut first-token latency by 65% on Qwen3-VL 4B and
  lifted valid clicks from 25% to 94%.

- **Clean screenshots beat numbered boxes and edge rulers.** We tested plain screenshots
  against lower resolutions, edge coordinate rulers, and numbered Set-of-Mark boxes drawn
  over controls. Numbered boxes actually hurt accuracy (11 of 20 hits vs. 14 of 20 on plain
  screenshots) by cluttering and occluding targets. Letting the client snap near-misses
  invisibly worked best.

- **UIED did not help; native Rust detection is over 100x faster.** We tried UIED for visual
  element detection, but it added over 900 ms per frame and produced four times as many noisy
  boxes without improving click accuracy. Replacing it with a native Rust detector brought
  detection down to 8.4 ms at the median, fast enough to run every step. Turning off thinking
  tokens on Gemini image calls also cut response time by nearly 70%.

- **Unbounded history quietly slows multi-step runs.** Keeping raw past screenshots caused
  prompt size to balloon past 10K tokens on long tasks. Summarizing older pages and keeping
  only the latest three turns cut 8B wall time in half (181 s down to 83 s).

- **Small UI quirks fail more runs than complex reasoning.** Clipped modals, thin fading
  scrollbars, cascading dropdowns, and tiny drag handles caused the toughest stalls. Our
  zero-model reactive detector uncovered the hidden button in all 8 test dialogs in around
  a second without touching normal sites.

- **Self-hosted serving and overlays need strict hygiene.** Fixing GPU memory fragmentation
  reclaimed over 4 GB of VRAM on a Tesla T4, disabling thinking mode unblocked Qwen3.5-9B,
  and shortening status toasts stopped smaller models from reading their own "page loading"
  message in a loop.

- **Local loop timing makes 4B models usable for live tracking.** Removing a 500 ms per-step
  wait and matching clicks to their exact pre-action frame let self-hosted Qwen3-VL 4B clear
  all 20 random Aim Tracker targets with zero misses.

**Sites and apps tested** include crates.io, Wikipedia, timeanddate.com, Google Maps,
OpenStreetMap, arXiv, IRCTC, redBus, GitHub, YouTube, play2048.co, StackEdit,
LibreOffice Calc and Writer, Calculator, GNOME Text Editor and Files.

[System design and edge cases](ARCHITECTURE.md) · [Full benchmarks and reproduction steps](BENCHMARKS.md)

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
- Add `--live-mic` for voice commands with `DEEPGRAM_API_KEY` set. Add `--speech-gate` to enable the local transcript classifier with Deepgram Flux.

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
