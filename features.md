# Superfluid Features

Real-time desktop control with independent capture, planning, and execution loops
- Your screen keeps flowing smoothly even while the planner is thinking through a slow or complex step, preventing frozen previews and piled-up delays across multi-step tasks.
- How: Capture, inference, and actuation run on decoupled loops linked by bounded single-slot queues that drop stale frames and keep only the newest visual state.

Zero-cost idle awareness that wakes only when you ask
- Running Superfluid all day consumes no paid model credits while you browse, code, or watch video, yet it still stays ready to act the instant you issue a command or start speaking.
- How: An idle gate freezes model calls at zero frames per second when no task is active, while lightweight client-side frame differencing skips unchanged pixels, clocks, and dock noise.

Instant interruption and human takeover at any moment
- If you move your mouse, grab the touchpad, change your mind mid-sentence, or double-tap Escape, the agent stops immediately and hands full control back to you—even mid-drag or mid-typing.
- How: A local hardware input monitor detects physical movement and Escape taps, advancing a shared cancellation epoch that aborts active planning and safely releases held mouse buttons within milliseconds.

Moving-target tracking and safe action verification
- Clicking links, tabs, or buttons that shift while the model is thinking won't blindly hit the wrong control or dismiss a dialog you didn't expect, and failed actions are caught instead of assumed done.
- How: Before executing a click, the client matches a visual patch from the planning frame to the live screen with velocity lead compensation, aborts on scene cuts, and reports explicit execution acknowledgements back to the server.

Streaming action execution before the reply finishes
- Multi-step action batches begin moving and clicking as soon as the first operation arrives rather than waiting for the entire model response to finish downloading.
- How: An incremental streaming parser inspects incoming response chunks on the fly and dispatches each completed action string over the live data channel immediately.

Client/server split with remote desktop execution
- You can run the planner on a separate laptop or cloud host while controlling another Linux machine or virtual machine safely, with zero confusion about which machine gets inspected or clicked.
- How: OS discovery, window switching, launcher control, read-only shell queries, and input actuation all execute behind the client's platform layer over authenticated remote calls, leaving the server purely for routing and the dashboard.

Multi-provider pool with tail-spike hedging and key rotation
- When a single API call stalls or hits a rate limit during a live task, Superfluid recovers automatically instead of leaving you staring at a frozen cursor.
- How: Requests rotate across configured provider keys, enforce temporary cooldowns on rate-limited or failing slots, and race a backup candidate whenever the primary stalls past a configurable latency threshold.

Autonomous multi-step chaining with popup and stagnation recovery
- High-level requests—opening a site, dismissing stacked modals, searching, and confirming the final result—run end to end without making you micromanage every click, and stop cleanly if genuinely blocked.
- How: After each verified step, the server waits for visual stabilization on page transitions, detects dimmed-backdrop overlays and clipped modals, tracks stagnant screens, escalates to stronger thinking tiers, and consults a high-resolution supervisor when a loop occurs.

Magnetic click micro-snapping for near-miss targets
- Tiny checkboxes, close icons, and compact toolbar buttons are easier to hit reliably even when the vision model lands a few pixels outside the border.
- How: A pure visual detector identifies unambiguous interactive boxes on the current frame and gently nudges near-miss clicks to the target center without touching clicks that already land inside an element.

Built-in safety firewall and untrusted-UI defense
- Destructive terminal actions, sensitive authentication windows, deceptive checkout screens, and prompt-like traps embedded inside webpages are stopped before they can cause damage.
- How: A deterministic three-tier client firewall escalates privileged windows, checkout contexts, and risky commands for explicit confirmation, while system rules treat ads, popups, and in-page instructions as untrusted.

Three-tier visual and episodic memory
- Follow-up instructions can refer to things you saw moments ago or earlier in the session without keeping the entire desktop history in every prompt.
- How: The server maintains a small rolling window of recent frames, a compact ledger of past actions and utterances, and an on-demand archive queried only when you ask about earlier content.

Hands-free live voice control with speculative pre-planning
- You can speak naturally to your computer without holding a push-to-talk key, and reversible navigation begins quickly while background chatter and offhand remarks are ignored.
- How: A separate live microphone service tracks speech turns with adaptive gating, sends safe navigation previews ahead of final silence, and lets a compact prompt route conversational replies to the overlay or silent no-ops.

Cross-OS floating status overlay and live web dashboard
- You always see whether Superfluid is ready, listening, thinking, paused, or explaining an issue right on screen, and you can inspect live frames and latency breakdowns from your phone or browser.
- How: A lightweight click-through status pill displays live server state on Wayland and XWayland, while the server hosts an integrated web dashboard with no separate Python backend required.

Opt-in session video recording and automatic index
- When you want to review why a run succeeded or failed, you can open a playable recording of any session alongside its prompts, duration, and cost from a single table.
- How: Enabling session recording streams incoming desktop frames through a non-blocking bounded pipe into a fragmented video encoder and updates a Markdown summary table after every turn.
