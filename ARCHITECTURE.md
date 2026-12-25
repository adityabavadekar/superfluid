# Superfluid Architecture and Implementation

Superfluid is a real-time Linux desktop agent written in Rust. Its central design goal is keeping screen observation, voice listening, planning, and desktop input completely independent under load. A slow model response never pauses frame capture, never blinds target tracking, and never delays human takeover.

![Superfluid system architecture](docs/assets/architecture.png)

---

## 1. System Structure

Superfluid splits cleanly into four components so the planner can run on the same desktop, on a separate machine over a local network, or on a remote host without changing how the controlled machine behaves.

| Component | Where It Runs | Role |
| :--- | :--- | :--- |
| Desktop Client | Controlled Linux machine | Captures the display, filters unchanged frames locally, buffers recent frames for tracking, verifies coordinates, enforces safety rules, executes input and OS actions, and detects physical human takeover. |
| Voice Listener | Controlled machine | Streams microphone audio to speech recognition, detects turn boundaries, emits early reversible previews while the user is still finishing a sentence, and cancels stale plans on revision. |
| Planner Server | Local host or remote server | Receives frames and intents over WebRTC, manages the vision model pool, streams actions as tokens arrive, tracks multi-step task state and memory, hosts the live web dashboard, and records optional session videos. |
| Status Overlay (HUD) | Controlled machine | Lightweight click-through top bar and Markdown card renderer that shows live agent status, responses, and formatted tables directly on Wayland and XWayland. |

Neither the agent nor the web dashboard requires a Python runtime. Self-hosted open-weights vision models run in an isolated external inference service.

---

## 2. Four Independent Concurrent Loops

Each stage runs on its own loop connected by bounded queues so backpressure never cascades across the pipeline:

1. **Observe:** Continuously captures the display through Linux Wayland PipeWire portals or X11. Compares each incoming frame locally against the previous frame, ignoring static pixels, top-bar clock ticks, dock animations, and stationary cursor blinks. Roughly three-quarters of frames are filtered out before encoding. When the encoder falls behind, older frames are dropped in favor of the latest frame.
2. **Listen:** Streams spoken commands continuously without requiring push-to-talk. Reversible navigation can begin early once a spoken clause stabilizes, while offhand remarks and background chatter route to silent no-ops or brief overlay replies.
3. **Plan:** Stays completely idle (zero vision model calls) until a command or active multi-step task is running. As the vision model streams its reply, an incremental parser extracts and sends each complete action over the live channel without waiting for the entire response to finish.
4. **Execute:** Receives timestamped actions tied to the planning frame, matches the target visually against the live screen, checks the deterministic safety firewall, injects OS input, and sends back an explicit completion, drop, or block acknowledgement so the planner never assumes a failed click succeeded.

---

## 3. Platform Abstraction Boundaries

All operating-system specifics stay behind clean platform traits on the client so core loops never branch on desktop environment or display server:

- **Screen capture:** Uses Linux Desktop Portal and PipeWire on Wayland with X11 fallback, rotating private portal restore tokens without logging them.
- **Input actuation:** Defaults to safe dry-run mode until explicitly armed. Armed Linux execution uses a high-resolution 16-bit virtual pointer with half-pixel center rounding to eliminate systematic coordinate drift, normalizes shortcut modifiers across platforms, and accounts for system key remappers.
- **Application and window control:** Discovers installed desktop applications dynamically, switches windows across KDE Wayland, Hyprland, and X11, picks desktop-aware launcher shortcuts, and restricts shell inspection commands to read-only operations with secret-path protection.
- **Accessibility context:** Queries Linux accessibility metadata for focused window identity and normalized element bounds while redacting password fields.
- **Human takeover:** Monitors local input devices directly so physical pointer movement or a double-Escape tap immediately cancels active agent work.

---

## 4. Perception, Tracking, Memory, and Recovery

### Visual Target Tracking and Verification
Because vision inference takes seconds while a webpage can animate or shift in milliseconds, the client keeps a rolling 8-second ring of downscaled grayscale frames plus a pinned buffer of recently sent planning frames. Before clicking, the client compares a small patch around the predicted target from the planning frame against the current live frame:

- If the target has not moved, a stationary-first fast path verifies it in fractions of a millisecond without searching nearby grid lines.
- If the target shifted (such as a sliding drawer or animated list), the tracker follows it across intermediate frames and applies velocity lead compensation for actuator delay.
- If local visual match collapses, a fast full-frame check separates genuine scene cuts (abort the click safely) from stationary buttons whose local pixels changed only because of a hover highlight, focus ring, or cursor arrow (proceed at the stationary coordinate).

### Bounded Multi-Step Context and Three-Tier Memory
Retaining full screenshots and verbose transcripts across long workflows causes prompt length and latency to grow quadratically. Superfluid bounds active chain history to a short rolling window, groups older steps by page, and carries facts forward in compact memos so prompt size stays flat across 20+ step workflows. Longer-term context lives across three tiers: a small set of hot recent frames, a redacted episodic ledger of actions and user turns, and on-demand archive recall.

### Reactive Clipped-Modal Recovery and Supervisor Escalation
When a webpage displays a blocking dialog whose primary button is pushed below the screen (often behind a thin scrollbar that fades out within a fraction of a second), Superfluid detects the dimmed-backdrop clipped container locally without calling a vision model. Strictly after the actor stalls on that dialog, the server runs a brief scroll probe, catches fading scrollbars via frame differences, estimates remaining scroll height, and scrolls or zooms out until the hidden control appears. If the fast actor still loops on a deceptive or unfamiliar layout, a higher-level supervisor inspects the full-resolution screen and returns strategic guidance without emitting raw coordinates.

---

## 5. Design Questions and Edge Cases Handled

| Edge Case or Design Question | How Superfluid Handles It |
| :--- | :--- |
| **30 FPS capture vs. 2 FPS inference (backpressure)** | Single-slot latest-frame handoffs drop stale frames whenever encoding or planning is busy. Local differencing skips unchanged frames, clock ticks, and dock noise before any network traffic occurs. |
| **UI shifts or CSS animations while the model thinks** | Client-side visual patch tracking re-binds clicks from the planning frame to the live screen with velocity lead. Real scene cuts abort clicks safely; static hover tints and cursor overlap do not cause false aborts. |
| **Visual-vs-action race (blank white loading screen)** | After URL navigation or major view transitions, the planner waits for visual stabilization and recognizes loading states rather than acting on a blank intermediate frame or re-opening the same URL. |
| **Human takeover and kill switch** | Physical mouse motion or double-Escape immediately advances a shared cancellation epoch, halts in-flight model streams, discards queued actions, and releases held mouse buttons within milliseconds. |
| **Changing instructions mid-sentence** | Revised voice or text commands bump the monotonic epoch, preempting active plans and rejecting any actions tagged with older epochs. Early clauses only preview safe reversible steps; live end-to-end voice barge-in evaluation remains an ongoing test area. |
| **API hangs, tail spikes, and silent rate limits** | A multi-provider pool rotates keys, places rate-limited or failing slots on temporary cooldown, and races backup requests when a primary call stalls past a latency threshold. |
| **Do we really need JSON for actions?** | For streaming desktop actions, JSON adds token overhead and causes frequent formatting failures on compact vision models. Superfluid defaults to a single-line command format that streams line by line, cuts first-token latency by 65%, and lifts compact-model valid clicks from 25% to 94%, while keeping structured JSON for strategic supervisor handoffs. |
| **Streaming commands before full model completion** | Completed line-level actions dispatch over WebRTC immediately while the model is still generating later lines, avoiding wait-until-EOF stalls on multi-op batches. Single structured tool calls still wait for completion. |
| **Continuous awareness without burning credits** | An idle gate keeps vision inference at zero when no task is active while cheap local differencing watches for changes. User-defined always-on background watch triggers (such as alerting on chart spikes or incoming DMs) are not yet implemented. |
| **Clipped dialogs, fading scrollbars, and cascading dropdowns** | A zero-model reactive stall-breaker reveals hidden buttons inside dimmed clipped modals without auto-scrolling normal pages. Form rules force stopping after typing into dynamic dropdowns so live sub-options are selected rather than overwritten. |
| **Offhand speech and untrusted webpage content** | Offhand remarks route to silent no-ops or brief overlay replies. A deterministic client-side firewall blocks or escalates sensitive authentication windows, deceptive checkout screens, and risky terminal commands, while system rules treat ads and in-page prompts as untrusted. |
| **HUD self-feedback and parser collisions** | Mid-task status toasts expire quickly so vision models do not read their own status text in subsequent screenshots. Multi-line formatted overlay tables preserve line breaks and ignore mixed-case prose words that resemble command verbs. |

---

## 6. Safety, Privacy, and Observability

- **Safe by default:** Desktop input and OS shell execution stay in dry-run mode until explicitly armed on the client.
- **No secret leakage:** Raw screen contents, Wayland restore tokens, API keys, and preview nonces are never written to logs.
- **Bounded telemetry:** Every session writes five-second median and tail latency summaries, drop counts, token usage, and estimated cost to structured logs keyed by session ID and workspace version, viewable live in the built-in web dashboard alongside optional session recordings.
