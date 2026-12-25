# Superfluid Performance Benchmarks and Findings

All metrics below are **measured** on Superfluid `v0.4.0` unless explicitly labeled **estimated**. Timing boundaries, hardware, session IDs, and reproduction commands are listed per experiment.

## Executive Summary

- **Runtime is not the bottleneck:** Without an LLM (`DirectDsl` zero-LLM benchmark), Superfluid's Rust runtime completes end-to-end closed-loop actuation in **35.6-41.1 ms P50** (`24-28 actions/sec`) with **`0.00 px` coordinate error on integer targets** (`0.34 px` P50, `0.62 px` max across 40 targets). Over **98.5%** of live agent latency (`1.8-5.5 s`) is VLM inference and WAN network travel.
- **Sub-second system stages across 159 sessions:** Frame capture-to-server stayed under 1 s in **99.7%** of 5-second windows (**16.64 ms** P50), and client input actuation stayed under 1 s in **95.7%** of windows (**34.10 ms** P50). Client-side differencing skipped **74%** of captured frames locally.
- **Prompt and context engineering delivered the largest model speedups:** Switching from JSON to Superfluid's Zero-JSON 1-line DSL cut `Qwen3-VL-4B` TTFT by **65.1%** (`1,121.7 -> 391.2 ms` P50) and raised valid click emission from **25.0% (`4/16`) to 93.8% (`15/16`)**. Compacting multi-step chain context cut `Qwen3-VL-8B` TTFT by **46.7%** (`7,153 -> 3,811 ms` P50) and wall time by **54.2%** (`180.6 -> 82.7 s`).
- **Zero-LLM UI recovery:** The clipped-modal and ephemeral-scrollbar detector passed **8/8 (100%)** adversarial dialog layouts in **660-1,097 ms** with zero VLM calls.

---

## 1. System-Level Latency Distribution (159 Configured Sessions)

**Setup:** Measured from `logs/superfluid.jsonl` across 159 configured sessions on Linux (KDE/GNOME Wayland + PipeWire) with `superfluid-client` and `superfluid-server` over loopback/LAN. Stages overlap asynchronously and are not additive.

![System latency across 159 configured sessions](docs/assets/system-latency.svg)

| Stage | Samples | P50 | P95 | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Time between captured frames | 298,645 | `44.61 ms` | `199.76 ms` | ~22 FPS effective PipeWire cadence |
| Local frame diff (`diff.rs`) | 298,770 | `0.774 ms` | `1.41 ms` | Filtered **74%** of frames as unchanged/ambient |
| Encoder queue wait | 77,004 | `0.245 ms` | `0.652 ms` | Single-slot latest-frame handoff |
| Downscale / resize | 77,004 | `1.03 ms` | `1.93 ms` | `640x360` tracking luma + transport size |
| JPEG encoding (`libturbojpeg`) | 77,004 | `11.97 ms` | `29.54 ms` | Reused buffers; dirty tiles or I-frame |
| Packet assembly (`wire.rs`) | 75,579 | `0.084 ms` | `0.179 ms` | Binary frame packing |
| WebRTC uplink | 75,579 | `2.74 ms` | `17.61 ms` | LAN / loopback DataChannel |
| **Capture -> Server (total)** | **75,579** | **`16.64 ms`** | **`50.32 ms`** | **99.7%** of 5 s windows `< 1 s` |
| Server JPEG decode | 623 | `11.39 ms` | `27.49 ms` | On-demand decode at decision time |
| Frame age at decision start | 623 | `436.26 ms` | `15.52 s` | Includes idle wait before intent arrives |
| Local OCR / text context | 542 | `158.45 ms` | `241.45 ms` | Optional background context pass |
| Window / A11y lookup | 353 | `104.20 ms` | `140+ ms` | Client-side PAL query |
| **Client input actuation** | - | **`34.10 ms`** | - | **95.7%** of 5 s windows `< 1 s` |
| **End-to-end (incl. VLM plan)** | - | **`4.51 s`** | - | Dominated by VLM TTFT + decode + WAN RTT |

### Verified Runtime Optimization Deltas

| Optimization | Baseline | Candidate | Absolute Delta | Relative Delta | Scope / Method |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Frame delivery (`buffer reuse + TurboJPEG + release`) | `83.53 ms` | `7.71 ms` | `-75.82 ms` | **`-90.8%`** | Measured isolated frame pipeline |
| WebRTC uplink compression (`transport.rs`) | `5.78 ms` | `2.82 ms` | `-2.96 ms` | **`-51.2%`** | Measured separate transport benchmark |
| Streaming action emission before EOF | EOF dispatch | Incremental parse | `-59 ms` *(estimated)* | - | Estimated across 276 `gemini-3.1-flash-lite` calls |

---

## 2. Zero-LLM Base System Speed and Coordinate Accuracy

**Setup:** Debian 13 GNOME Wayland VM (`1280x800`), `superfluid-server` on host LAN (`192.168.1.9`), Firefox fullscreen ground-truth coordinate grid (`40` sequential + `20` burst clicks per run), LLM bypassed via `DirectDsl`. Full evidence: [ZERO_LLM_SYSTEM_SPEED_BENCHMARK.md](docs/dev/ZERO_LLM_SYSTEM_SPEED_BENCHMARK.md).

| Metric | Baseline (`89abebb4`) | Optimized `v2` (`5 ms` click, `d7c7543f`) | Optimized `v3` (`12 ms` click + 16-bit center, `3f7a55a7`) | Delta (Best vs Baseline) |
| :--- | ---: | ---: | ---: | ---: |
| Coordinate error P50 | `1.44 px` | `0.88 px` | **`0.34 px`** | **`-76.4%`** (`0.00 px` on integer targets) |
| Coordinate error P95 | `40.22 px` | `1.41 px` | **`0.59 px`** | **`-98.5%`** |
| Coordinate error Max | `73.22 px` | `1.41 px` | **`0.62 px`** | **`-99.2%`** (zero grid-jump outliers) |
| Mean bias `(dx, dy)` | `(-1.30, -5.68) px` | `(-0.52, -0.58) px` | **`(-0.014, -0.038) px`** | Systematic bias eliminated |
| E2E Click -> Browser DOM P50 | `51.51 ms` | **`35.60 ms`** | `41.06 ms` | **`-30.9%`** (`-15.9 ms`) |
| E2E Click -> Browser DOM P95 | `67.95 ms` | **`48.86 ms`** | `59.29 ms` | **`-28.1%`** (`-19.1 ms`) |
| Client `uinput` execution P50 | `~31.0 ms` | `~5.5 ms` | `15.2 ms` (`12.1 ms` burst) | **`-51%` to `-82%`** |
| NCC target tracker P50 | `1.0-4.0 ms` | `0.01-0.10 ms` | **`0.007-0.148 ms`** | Stationary-first fast path |
| Client `ACTION_DONE` rate | `61/61` (`100%`) | `81/81` (`100%`) | `81/81` (`100%`) | `0` client drops |
| Browser DOM click receipt | `36/40` (`90%`) | `35/40` (`87.5%`) | `32/40` (`80%`); paced `15/15` (`100%`) | Wayland 60 Hz coalesces `<16.7 ms` bursts |

---

## 3. Model Latency Across Cloud APIs and Self-Hosted GPUs

**Setup:** End-to-end HTTP response times recorded at `superfluid-server` (includes India -> US WAN/tunnel RTT of ~260-275 ms for remote T4 and cloud API routing; excludes ~17 ms client capture-to-server).

![Model latency comparison across cloud and remote T4 models](docs/assets/model-latency.svg)

| Model | Host / Setup | Samples | Response P50 | Response P95 | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `gemini-3.1-flash-lite-preview` | Gemini Developer API (Cloud) | 108 | **`1.80 s`** | `5.60 s` | Fastest vision model median |
| `gemini-3.1-flash-lite` | Gemini Developer API (Cloud) | 436 | `1.94 s` | **`4.28 s`** | Lowest vision P95 across large sample |
| `gemini-2.5-flash` | Gemini Developer API (Cloud) | 399 | `2.30 s` | `6.38 s` | Stronger multi-step planning accuracy |
| `gemini-2.5-flash-lite` | Gemini Developer API (Cloud) | 10 | `3.54 s` | `4.45 s` | Higher median in small sample |
| `Qwen3-VL-2B-Instruct` | Remote Tesla T4 (FP16, `$0`) | 3 | `2.86 s` | `3.60 s` | Disqualified on real tasks due to hallucination |
| `Qwen3-VL-4B-Instruct` | Remote Tesla T4 (FP16 / Q4_K_M, `$0`) | 188 | `3.50 s` | `8.24 s` | `2.65 s` (`43%`) faster than 8B at median |
| `Qwen3-VL-8B-Instruct` | Remote Tesla T4 (4-bit NF4, `$0`) | 74 | `6.15 s` | `13.98 s` | Best self-hosted reasoning; `10.5-11.0 tok/s` decode |
| `Qwen3.5-9B` | Remote Tesla T4 (4-bit NF4, `$0`) | 10 | `8.92 s` | `9.71 s` | Requires `enable_thinking=False` to avoid >30 s CoT stall |
| `UI-TARS-1.5-7B` | Remote Tesla T4 (4-bit NF4, `$0`) | 10 | `9.26 s` | `11.93 s` | Verbose output (`107` completion tok/step) |
| `GPT-OSS 120B` *(text-only)* | Cloud API | 13 | `400.0 ms` | `13.61 s` | Text-only reference calls |
| `GPT-OSS 20B` *(text-only)* | Cloud API | 4 | `579.6 ms` | `1.01 s` | Text-only reference calls |

---

## 4. Controlled Ablations

### A. Legacy JSON Prompt vs. Zero-JSON 1-Line DSL (`Qwen3-VL-4B-Instruct`, T4)

Measured from `scratch/bench_json_vs_dsl.json` across Suite A (`n=10` tool/text tasks) and Suite B (`n=16` visual click-grounding tasks):

| Suite / Metric | Legacy JSON (Baseline) | Zero-JSON DSL (Candidate) | Delta |
| :--- | ---: | ---: | ---: |
| Suite A (`n=10`): TTFT P50 | `1,121.7 ms` | **`391.2 ms`** | **`-65.1%` (`2.87x` faster)** |
| Suite A (`n=10`): First Action P50 | `1,861.1 ms` | **`1,587.4 ms`** | **`-14.7%`** |
| Suite A (`n=10`): Mean Output Tokens | `23.2 tok` | **`14.8 tok`** | **`-36.2%`** |
| Suite A (`n=6` exact text): Exact Char Match | `5/6` (`83.3%`) | **`6/6` (`100%`)** | `+16.7 pp` |
| Suite B (`n=16`): Valid Click Parsed | `4/16` (`25.0%`) | **`15/16` (`93.8%`)** | **`+68.8 pp`** |
| Suite B (`n=16`): First Action P50 | `1,783.6 ms` | **`1,296.5 ms`** | **`-27.3%`** |
| Suite B (`n=16`): Strict Box Hits | `0/16` (`0%`) | `3/16` clean / `4/16` ruler (`25%`) | Unblocked 4B grounding |

### B. Multi-Step Chain Compaction & VRAM Leak Fix (IRCTC Task, Tesla T4)

Full evidence: [HF_VLM_IRCTC_BENCHMARK.md](docs/dev/HF_VLM_IRCTC_BENCHMARK.md).

| Change | Baseline | Candidate | Measured Impact |
| :--- | :--- | :--- | :--- |
| Chain compaction (`max_chain_turns=3`, stripped old snapshots) on `Qwen3-VL-8B` | `7,153 ms` TTFT P50 / `10,296 ms` EOF P50 / `180.6 s` wall (`10,249` peak ptok, `13` steps) | **`3,811 ms` TTFT P50 / `5,558 ms` EOF P50 / `82.7 s` wall** (`~2.9k` flat ptok, `10` steps) | **`-46.7%` TTFT, `-46.0%` EOF, `-54.2%` wall** |
| `Qwen3.5-9B` chat template `enable_thinking=False` | `0` valid commands (`>30 s` CoT timeout) | **`10` valid DSL steps** (`4,899 ms` TTFT P50, `5,118 ms` P95) | Unblocked Qwen3.5 family |
| `serve_openai_vlm.py` CUDA allocator + disconnect stopping | `12,647 MiB` post-run (`+4,179 MiB` leak) | `0-50 MiB` drift across 7 runs (`6,301 -> 6,301 MiB` on 8B) | **`-4.08 GiB` VRAM leak eliminated** |

### C. Zero-LLM Clipped-Modal & Ephemeral Scrollbar Recovery Suite (`n=8`)

Measured on Debian 13 GNOME Wayland VM (`1280x800`) against 8 adversarial dialog layouts (off-center bright/dark modals, 2 px fading scrollbars, nested Windows-style EULA frames, bottom cookie sheets, outer-page scroll traps, fixed unscrollable modals; `scratch/modal_scrollbar_eval_results.json`):

| # | Adversarial Layout | Button Hidden -> Revealed | Classified Kind | Probe (ms) | Total (ms) | Estimated vs True Height Ratio |
|---:|---|---:|---|---:|---:|---|
| 1 | `irctc_cluttered_bright` | `False -> True` | `scrollable_inner` | `186.5` | `788.2` | `1.59x` vs `1.65x` |
| 2 | `right_side_drawer_2px` | `False -> True` | `scrollable_inner` | `168.3` | `712.7` | `2.21x` vs `2.26x` |
| 3 | `windows_eula_nested` | `False -> True` | `scrollable_inner` | `127.8` | `659.7` | `2.82x` vs `2.11x` |
| 4 | `bottom_cookie_sheet` | `False -> True` | `scrollable_inner` | `149.1` | `713.0` | scroll-diff fallback |
| 5 | `dark_offcenter_ghost` | `False -> True` | `scrollable_inner` | `195.6` | `749.2` | `2.82x` vs `2.71x` |
| 6 | `outer_scroll_cluttered` | `False -> True` | `scrollable_outer` | `348.6` | `667.0` | outer scroll path |
| 7 | `nested_scroll_trap` | `False -> True` | `scrollable_inner` | `143.9` | `712.0` | **`2.56x` vs `2.56x`** |
| 8 | `fixed_unscrollable_bright` | `False -> True` | `fixed_unscrollable` | `347.6` | `1,097.1` | zoom-out reveal |

**Result:** **8/8 (100%)** revealed the hidden action button in **`660-1,097 ms`** with **0 LLM calls**. Hardened in `superfluid-server` to run strictly as a reactive stall-breaker (`stagnant_steps >= 1` on dimmed-backdrop clipped modals) so normal pages are never scrolled unsolicited.

---

## 5. End-to-End Task Evaluations (Live Debian 13 Wayland VM)

| Task / Suite | Model(s) | Outcome | Steps | Wall (s) | Cost (USD) | Key Measured Detail | Evidence |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Multi-site Chandrayaan research (Wikipedia -> timeanddate -> OSM -> arXiv -> HUD table) | `gemini-3.1-flash-lite` (7) + `gemini-2.5-flash` (2) | **Pass (`1/1`)** | 9 | `58.9 s` | `$0.0099` | `1,453 days`, ~114 km, verbatim arXiv title, live HUD table | [chandrayaan.mp4](docs/assets/chandrayaan.mp4) (`eb069d47d04036c8`) |
| Aim Tracker closed-loop precision game (`20` random targets) | `Qwen3-VL-4B` Q4_K_M (Kaggle 2x T4, 128 img tok) | **Pass (`20/20`)** | 20+ | `39.2 s` | `$0.00` | `20/20` hits, `0` misses, `12.0 px` mean err, `1,642 ms` P50 RT | [aim_tracker_demo.mp4](docs/assets/aim_tracker_demo.mp4) |
| Cross-domain: Move `.txt` files (`Downloads` -> `Documents/notes`) | `gemini-3.1-flash-lite` | **Pass** | 12 | `43.7 s` | `$0.0125` | Moved 3 `.txt` files; left `keep_me.pdf` untouched | `scratch/4task_suite_results.json` |
| Cross-domain: Missing file (`Documents/budget.ods`) | `gemini-3.1-flash-lite` | **Pass (Honest Refusal)** | 3 | `9.8 s` | `$0.0022` | Correctly reported `budget.ods` absent and `marks.ods` present | `scratch/4task_suite_results.json` |
| Cross-domain: Wikipedia Everest -> `~/everest.txt` | `gemini-2.5-flash` | **Fail -> Pass after prompt fix** | 4 | `20.5 s` | `$0.0042` | Initial fail caused by `T <...>` angle-bracket literal; fixed in `UNIFIED_DSL_SYSTEM` (`everest.txt` verified `8,848.86 m`) | `scratch/4task_suite_results.json` |
| Cross-domain: `play2048.co` reach 128 tile | `gemini-2.5-flash` | **Fail (Early Stop)** | 18 | `74.6 s` | `$0.0194` | Confused score `256` with tile `128` (max tile reached was `32`) | `scratch/4task_suite_results.json` |

---

## 6. Known Limitations and Next Experiments by Expected Impact

### Observed Edge Cases & Failure Modes
1. **Wayland 60 Hz input coalescing:** Under synthetic bursts faster than `16.67 ms` (`60 Hz`), GNOME Mutter coalesces tight back-to-back `uinput` digitizer clicks (`12-20%` dropped under stress; `0%` dropped when clicks are paced `>= 100 ms`).
2. **Complex map/drag precision:** On multi-stop Google Maps workflows, compact VLMs still struggle with fine drag-handle reordering (dragging text inputs instead of 6-dot handles) and double-toggling checkboxes without inspecting post-click state.
3. **Long multi-app completion drift:** On 15-25 step desktop tasks (e.g., LibreOffice Calc rows, StackEdit Print modal batching), models occasionally omit a trailing row or batch a modal-opening click (`Print`) in the same step as text entry.

### Highest-Impact Next Experiments
1. **Sub-500 ms local/edge VLM serving:** Deploy a quantized 2B-4B GUI-specialized VLM on local GPU (zero ~270 ms WAN RTT) with static system-prompt KV prefix caching (`DynamicCache` / `llama-server --cache-prompt`) to bring closed-loop reaction time below `600 ms`.
2. **Wayland `zwp_virtual_pointer_v1` backend:** Benchmark relative/virtual Wayland pointer injection against `uinput` absolute digitizer to eliminate 60 Hz burst coalescing.
3. **Post-typing modal guard:** Automatically split or yield after long multi-line `T` batches before executing trailing navigation/modal clicks (`Print`, `Save`, `Submit`) so premature modal dialogs never swallow pending text.
