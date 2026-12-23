#!/usr/bin/env python3
"""PipeWire full-duplex mic listener for Superfluid (Deepgram Flux v2 WebSocket,
falling back to REST VAD -> `POST /voice?live=1` when `DEEPGRAM_API_KEY` is unset).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import io
import json
import math
import os
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import wave

import numpy as np

RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2
SILENCE_FRAME = b"\x00" * FRAME_BYTES

# Deepgram Flux optimal streaming frame size: 80 ms @ 16 kHz s16le = 2560 B.
FLUX_FRAME_MS = 80
FLUX_FRAME_BYTES = (RATE * FLUX_FRAME_MS // 1000) * 2
FLUX_SILENCE_FRAME = b"\x00" * FLUX_FRAME_BYTES

HEADSET_MARKERS = ("bluez_output", "headset", "headphone", "earphone", "hands-free", "a2dp")


class HighPassFilter:
    """Fast ~200 Hz single-pole IIR high-pass filter to strip laptop fan rumble."""

    def __init__(self, alpha: float = 0.92) -> None:
        self.alpha = alpha
        self.prev_x = 0.0
        self.prev_y = 0.0

    def process(self, pcm_bytes: bytes) -> tuple[bytes, float]:
        x = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        if x.size == 0:
            return pcm_bytes, 0.0
        y = np.empty_like(x)
        px, py, a = self.prev_x, self.prev_y, self.alpha
        for i in range(x.size):
            xi = float(x[i])
            py = a * (py + xi - px)
            px = xi
            y[i] = py
        self.prev_x, self.prev_y = px, py
        rms = float(np.sqrt(np.mean(y * y)))
        clipped = np.clip(y, -32768.0, 32767.0).astype(np.int16)
        return clipped.tobytes(), rms


def pcm_rms(chunk: bytes) -> float:
    n = len(chunk) // 2
    if n == 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", chunk)
    return math.sqrt(sum(s * s for s in samples) / n)


def to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(pcm)
    return buf.getvalue()


def default_speaker_monitor() -> tuple[str | None, str]:
    """Return `(monitor_source, reason)` ONLY when default output is a loudspeaker.

    Bluetooth/wired headphones and headsets do not acoustically couple into the
    laptop mic; gating against a headset monitor falsely mutes the user's voice.
    """
    if not shutil.which("pactl"):
        return None, "off"
    try:
        sink = subprocess.check_output(
            ["pactl", "get-default-sink"], text=True, stderr=subprocess.DEVNULL, timeout=2
        ).strip()
        if not sink:
            return None, "off"
        sink_lc = sink.lower()
        if any(m in sink_lc for m in HEADSET_MARKERS):
            return None, "off (headset)"
        out = subprocess.check_output(
            ["pactl", "list", "sinks"], text=True, stderr=subprocess.DEVNULL, timeout=2
        )
        for blk in out.split("Sink #")[1:]:
            if f"Name: {sink}" not in blk:
                continue
            blk_lc = blk.lower()
            for line in blk_lc.splitlines():
                if "active port:" in line or "device.form_factor" in line:
                    if any(m in line for m in HEADSET_MARKERS):
                        return None, "off (headset)"
            break
        return f"{sink}.monitor", "on (speaker)"
    except Exception:
        return None, "off"


def default_mic_name() -> str:
    if not shutil.which("pactl"):
        return "default PipeWire mic"
    try:
        src = subprocess.check_output(
            ["pactl", "get-default-source"], text=True, stderr=subprocess.DEVNULL, timeout=2
        ).strip()
        return src or "default PipeWire mic"
    except Exception:
        return "default PipeWire mic"


def pw_record_cmd(target: str | None = None) -> list[str]:
    cmd = [
        "pw-record",
        "--raw",
        "--latency",
        "20ms",
        "--rate",
        str(RATE),
        "--channels",
        "1",
        "--format",
        "s16",
    ]
    if target:
        cmd.extend(["--target", target])
    cmd.append("-")
    return cmd


def read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


class LoopbackMonitor:
    """Tracks HPF-filtered live RMS of the laptop loudspeaker output for echo gating."""

    def __init__(self, monitor_source: str | None) -> None:
        self.rms = 0.0
        self._proc: subprocess.Popen[bytes] | None = None
        self._stop = threading.Event()
        self._hpf = HighPassFilter(alpha=0.92)
        if monitor_source and shutil.which("pw-record"):
            try:
                self._proc = subprocess.Popen(
                    pw_record_cmd(monitor_source),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                threading.Thread(target=self._loop, daemon=True).start()
            except Exception:
                self._proc = None

    def _loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while not self._stop.is_set():
            chunk = read_exact(self._proc.stdout, FRAME_BYTES)
            if len(chunk) < FRAME_BYTES:
                break
            _, hpf_rms = self._hpf.process(chunk)
            self.rms = self.rms * 0.5 + hpf_rms * 0.5

    def close(self) -> None:
        self._stop.set()
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except Exception:
                pass


def post_json(url: str, payload: dict, timeout: float = 28.0) -> dict | None:
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception as exc:
        print(f"[mic err] {exc}", file=sys.stderr, flush=True)
        return None


def set_overlay_status(server: str, status: str, thinking: bool = False) -> None:
    post_json(f"{server}/overlay", {"status": status, "thinking": thinking}, timeout=2.0)


def mic_hw_info() -> dict:
    """Query default PipeWire mic volume %, mute state, and default sink for diagnostics."""
    info: dict[str, object] = {}
    if not shutil.which("pactl"):
        return info
    try:
        vol = subprocess.check_output(
            ["pactl", "get-source-volume", "@DEFAULT_SOURCE@"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        for tok in vol.split():
            if tok.endswith("%") and tok[:-1].isdigit():
                info["mic_volume_pct"] = int(tok[:-1])
                break
    except Exception:
        pass
    try:
        mute = subprocess.check_output(
            ["pactl", "get-source-mute", "@DEFAULT_SOURCE@"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
        info["mic_muted"] = "yes" in mute.lower()
    except Exception:
        pass
    try:
        info["default_sink"] = subprocess.check_output(
            ["pactl", "get-default-sink"], text=True, stderr=subprocess.DEVNULL, timeout=2
        ).strip()
    except Exception:
        pass
    return info


def emit_telemetry(server: str, event: str, **fields: object) -> None:
    """Record a structured service event to `POST /telemetry` (fallback: `logs/services.jsonl`)."""
    payload = {"component": "live_mic", "event": event, **fields}
    # Always mirror startup/error/disconnect events to logs/services.jsonl so failures
    # before or after server lifetime remain inspectable.
    def _send() -> None:
        ok = False
        try:
            req = urllib.request.Request(
                f"{server}/telemetry",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0):
                ok = True
        except Exception:
            ok = False
        if not ok or event in ("MIC_START", "MIC_STOP", "FLUX_ERROR", "FLUX_DISCONNECTED"):
            try:
                os.makedirs("logs", exist_ok=True)
                with open("logs/services.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"unix_ms": int(time.time() * 1000), **payload}) + "\n")
            except Exception:
                pass

    threading.Thread(target=_send, daemon=True).start()


DEFAULT_KEYTERMS = (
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
    "Superfluid",
    "Spotify",
    "VS Code",
)


def flux_keyterms() -> list[str]:
    extra = [t.strip() for t in os.environ.get("DEEPGRAM_KEYTERMS", "").split(",") if t.strip()]
    seen: set[str] = set()
    out: list[str] = []
    for term in (*DEFAULT_KEYTERMS, *extra):
        if term.lower() not in seen:
            seen.add(term.lower())
            out.append(term)
    return out


async def run_deepgram_flux(args: argparse.Namespace, api_key: str) -> None:
    import websockets

    model = os.environ.get("DEEPGRAM_FLUX_MODEL", "flux-general-en").strip() or "flux-general-en"
    mic_label = args.test_wav or args.target or default_mic_name()
    monitor_src, echo_label = (None, "off (test)") if args.test_wav else default_speaker_monitor()
    loopback = LoopbackMonitor(monitor_src)
    hpf = HighPassFilter(alpha=0.92)

    eot_threshold = os.environ.get("DEEPGRAM_EOT_THRESHOLD", "0.62").strip() or "0.62"
    eot_timeout_ms = os.environ.get("DEEPGRAM_EOT_TIMEOUT_MS", "2000").strip() or "2000"
    params: list[tuple[str, str]] = [
        ("model", model),
        ("encoding", "linear16"),
        ("sample_rate", str(RATE)),
        ("eot_threshold", eot_threshold),
        ("eager_eot_threshold", "0.5"),
        ("eot_timeout_ms", eot_timeout_ms),
    ]
    for kt in flux_keyterms():
        params.append(("keyterm", kt))
    url = f"wss://api.deepgram.com/v2/listen?{urllib.parse.urlencode(params)}"

    proc: subprocess.Popen[bytes] | None = None
    wav_pcm: bytes | None = None
    noise_floor = 80.0

    if args.test_wav:
        with wave.open(args.test_wav, "rb") as wf:
            assert wf.getframerate() == RATE and wf.getnchannels() == 1 and wf.getsampwidth() == 2, (
                f"test_wav must be 16kHz mono s16le (got {wf.getframerate()}Hz {wf.getnchannels()}ch)"
            )
            wav_pcm = (b"\x00" * (RATE // 2)) + wf.readframes(wf.getnframes()) + (b"\x00" * (RATE * 3))
    else:
        proc = subprocess.Popen(pw_record_cmd(args.target), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdout is not None
        # Auto-adapt baseline for loudspeaker echo gating (reads 6 * 80ms = ~480ms).
        cal_rms: list[float] = []
        for i in range(6):
            c = read_exact(proc.stdout, FLUX_FRAME_BYTES)
            if len(c) < FLUX_FRAME_BYTES:
                break
            _, rms = hpf.process(c)
            if i >= 1:
                cal_rms.append(rms)
        noise_floor = statistics.median(cal_rms) if cal_rms else 80.0

    hw = mic_hw_info()
    print(
        f"Laptop mic  {mic_label} • Deepgram Flux ({model}) • hpf=200Hz "
        f"• echo_ref={echo_label} • floor={noise_floor:.0f} -> {args.server}",
        flush=True,
    )
    emit_telemetry(
        args.server,
        "MIC_START",
        mode="deepgram_flux",
        model=model,
        mic=mic_label,
        echo_ref=echo_label,
        noise_floor=round(noise_floor, 1),
        frame_ms=FLUX_FRAME_MS,
        **hw,
    )

    in_flight_lock = threading.Lock()
    in_flight = 0
    started_at = time.monotonic()
    health_lock = threading.Lock()
    health_frames = 0
    health_echo_muted = 0
    health_rms_samples: list[float] = []
    health_lb_max = 0.0
    health_turns = 0
    ws_connected = False
    last_health_t = time.monotonic()

    def dispatch_turn(transcript: str, turn_ms: float) -> None:
        nonlocal in_flight
        with in_flight_lock:
            in_flight += 1
        t0 = time.monotonic()
        try:
            res = post_json(
                f"{args.server}/intent",
                {
                    "prompt": transcript,
                    "live": True,
                    "stt_provider": "deepgram-flux",
                    "stt_model": model,
                    "stt_ms": round(turn_ms, 1),
                },
            )
            if not res:
                return
            dt = (time.monotonic() - t0) * 1000
            if res.get("ignored"):
                print(f"[flux ignored:{res.get('reason')}] \"{transcript}\" ({dt:.0f}ms)", flush=True)
            else:
                tier = res.get("tier") or res.get("route")
                acts = res.get("actions") or res.get("say") or []
                print(f"[flux {tier}] \"{transcript}\" -> {acts} ({dt:.0f}ms)", flush=True)
        finally:
            with in_flight_lock:
                in_flight = max(0, in_flight - 1)

    loop = asyncio.get_running_loop()
    pcm_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=24)
    stop_flag = threading.Event()

    def enqueue_latest(frame: bytes | None) -> None:
        if frame is not None and pcm_queue.full():
            try:
                pcm_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            pcm_queue.put_nowait(frame)
        except asyncio.QueueFull:
            pass

    def reader_thread() -> None:
        if wav_pcm is not None:
            for i in range(0, len(wav_pcm), FLUX_FRAME_BYTES):
                if stop_flag.is_set():
                    break
                chunk = wav_pcm[i : i + FLUX_FRAME_BYTES]
                if len(chunk) < FLUX_FRAME_BYTES:
                    chunk = chunk + b"\x00" * (FLUX_FRAME_BYTES - len(chunk))
                clean, _ = hpf.process(chunk)
                try:
                    loop.call_soon_threadsafe(enqueue_latest, clean)
                except Exception:
                    break
                time.sleep(FLUX_FRAME_MS / 1000.0)
            try:
                loop.call_soon_threadsafe(enqueue_latest, None)
            except Exception:
                pass
            return

        assert proc is not None and proc.stdout is not None
        nonlocal health_frames, health_echo_muted, health_lb_max, last_health_t
        while not stop_flag.is_set():
            raw = read_exact(proc.stdout, FLUX_FRAME_BYTES)
            if len(raw) < FLUX_FRAME_BYTES:
                break
            clean, rms = hpf.process(raw)
            lb_rms = loopback.rms if monitor_src is not None else 0.0
            if monitor_src is not None:
                is_echo = lb_rms >= max(600.0, noise_floor * 3.0) and rms <= lb_rms * 0.9
            else:
                is_echo = False
            frame_out = FLUX_SILENCE_FRAME if is_echo else clean
            with health_lock:
                health_frames += 1
                if is_echo:
                    health_echo_muted += 1
                health_rms_samples.append(rms)
                if lb_rms > health_lb_max:
                    health_lb_max = lb_rms
                now_h = time.monotonic()
                if now_h - last_health_t >= 10.0:
                    med_r = statistics.median(health_rms_samples) if health_rms_samples else 0.0
                    max_r = max(health_rms_samples) if health_rms_samples else 0.0
                    emit_telemetry(
                        args.server,
                        "MIC_HEALTH",
                        frames_sent=health_frames,
                        frames_echo_muted=health_echo_muted,
                        hpf_rms_med=round(med_r, 1),
                        hpf_rms_max=round(max_r, 1),
                        loopback_rms_max=round(health_lb_max, 1),
                        ws_connected=ws_connected,
                        turns=health_turns,
                    )
                    health_frames = 0
                    health_echo_muted = 0
                    health_rms_samples.clear()
                    health_lb_max = 0.0
                    last_health_t = now_h
            try:
                loop.call_soon_threadsafe(enqueue_latest, frame_out)
            except Exception:
                pass

    threading.Thread(target=reader_thread, daemon=True).start()

    try:
        backoff = 0.6
        while not stop_flag.is_set():
            if args.seconds > 0 and (time.monotonic() - started_at) >= args.seconds:
                break
            try:
                ws_t0 = time.monotonic()
                async with websockets.connect(
                    url,
                    additional_headers={"Authorization": f"Token {api_key}"},
                    ping_interval=10,
                    ping_timeout=10,
                ) as ws:
                    backoff = 0.6
                    finished_eof = False

                    async def sender() -> None:
                        nonlocal finished_eof
                        while True:
                            if args.seconds > 0 and (time.monotonic() - started_at) >= args.seconds:
                                await ws.send(json.dumps({"type": "CloseStream"}))
                                finished_eof = True
                                return
                            try:
                                chunk = await asyncio.wait_for(pcm_queue.get(), timeout=0.25)
                            except asyncio.TimeoutError:
                                continue
                            if chunk is None:
                                await ws.send(json.dumps({"type": "CloseStream"}))
                                finished_eof = True
                                return
                            await ws.send(chunk)

                    async def receiver() -> None:
                        nonlocal ws_connected, health_turns
                        last_partial = ""
                        turn_start_t = 0.0
                        async for msg in ws:
                            if isinstance(msg, bytes):
                                continue
                            try:
                                data = json.loads(msg)
                            except Exception:
                                continue
                            msg_type = data.get("type")
                            if msg_type == "Connected":
                                ws_connected = True
                                connect_ms = round((time.monotonic() - ws_t0) * 1000.0, 1)
                                print(f"[flux] connected (v2/listen, {connect_ms:.0f}ms)", flush=True)
                                emit_telemetry(
                                    args.server,
                                    "FLUX_CONNECTED",
                                    model=model,
                                    connect_ms=connect_ms,
                                )
                                threading.Thread(
                                    target=set_overlay_status,
                                    args=(args.server, "Listening", False),
                                    daemon=True,
                                ).start()
                                continue
                            if msg_type == "FatalError":
                                print(f"[flux error] {data}", file=sys.stderr, flush=True)
                                emit_telemetry(
                                    args.server,
                                    "FLUX_ERROR",
                                    model=model,
                                    error=str(data)[:300],
                                )
                                return
                            if msg_type != "TurnInfo":
                                continue
                            ev = data.get("event")
                            transcript = (data.get("transcript") or "").strip()
                            if ev == "StartOfTurn":
                                turn_start_t = time.monotonic()
                                emit_telemetry(
                                    args.server,
                                    "STT_TURN_START",
                                    provider="deepgram-flux",
                                    turn_event=ev,
                                )
                                # Pre-warm local screen baseline ($0 API cost) while user is
                                # still speaking so EndOfTurn skips decode + KWin window query.
                                threading.Thread(
                                    target=post_json,
                                    args=(f"{args.server}/prefill", {}, 3.0),
                                    daemon=True,
                                ).start()
                                threading.Thread(
                                    target=set_overlay_status,
                                    args=(args.server, "Listening", False),
                                    daemon=True,
                                ).start()
                                with in_flight_lock:
                                    busy = in_flight > 0
                                if busy:
                                    threading.Thread(
                                        target=post_json,
                                        args=(f"{args.server}/preempt", {"reason": "flux_start_of_turn"}, 3.0),
                                        daemon=True,
                                    ).start()
                            elif ev == "Update":
                                if transcript and transcript != last_partial:
                                    last_partial = transcript
                                    print(f"[flux ...] {transcript}", flush=True)
                            elif ev == "TurnResumed":
                                emit_telemetry(
                                    args.server,
                                    "STT_TURN_START",
                                    provider="deepgram-flux",
                                    turn_event=ev,
                                )
                                with in_flight_lock:
                                    busy = in_flight > 0
                                if busy:
                                    threading.Thread(
                                        target=post_json,
                                        args=(f"{args.server}/preempt", {"reason": "flux_turn_resumed"}, 3.0),
                                        daemon=True,
                                    ).start()
                            elif ev == "EndOfTurn":
                                last_partial = ""
                                turn_ms = (
                                    (time.monotonic() - turn_start_t) * 1000.0
                                    if turn_start_t > 0
                                    else 0.0
                                )
                                turn_start_t = 0.0
                                if transcript:
                                    with health_lock:
                                        health_turns += 1
                                    threading.Thread(
                                        target=dispatch_turn,
                                        args=(transcript, turn_ms),
                                        daemon=True,
                                    ).start()

                    send_task = asyncio.create_task(sender())
                    recv_task = asyncio.create_task(receiver())
                    done, pending = await asyncio.wait(
                        {send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if finished_eof and recv_task in pending:
                        try:
                            await asyncio.wait_for(recv_task, timeout=2.5)
                        except asyncio.TimeoutError:
                            pass
                    for p in pending:
                        p.cancel()
                    for d in done:
                        if not d.cancelled():
                            exc = d.exception()
                            if exc:
                                raise exc
                    ws_connected = False
                    if finished_eof or args.test_wav:
                        break
                    print("[flux] stream closed by server; reconnecting...", file=sys.stderr, flush=True)
                    emit_telemetry(
                        args.server,
                        "FLUX_DISCONNECTED",
                        model=model,
                        reason="server_closed",
                        reconnect_s=backoff,
                    )
            except asyncio.CancelledError:
                break
            except Exception as exc:
                ws_connected = False
                print(
                    f"[flux disconnected: {exc}] reconnecting in {backoff:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                emit_telemetry(
                    args.server,
                    "FLUX_DISCONNECTED",
                    model=model,
                    error=str(exc)[:300],
                    reconnect_s=backoff,
                )
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.8, 6.0)
    finally:
        stop_flag.set()
        emit_telemetry(args.server, "MIC_STOP", mode="deepgram_flux", model=model)
        set_overlay_status(args.server, "", False)
        loopback.close()
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                pass


def run_fallback_vad(args: argparse.Namespace) -> None:
    mic_label = args.target or default_mic_name()
    monitor_src, echo_label = default_speaker_monitor()
    loopback = LoopbackMonitor(monitor_src)
    hpf = HighPassFilter(alpha=0.92)

    proc = subprocess.Popen(pw_record_cmd(args.target), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None

    cal_rms: list[float] = []
    for i in range(20):
        c = read_exact(proc.stdout, FRAME_BYTES)
        if len(c) < FRAME_BYTES:
            break
        _, rms = hpf.process(c)
        if i >= 2:
            cal_rms.append(rms)
    noise_floor = statistics.median(cal_rms) if cal_rms else 100.0
    mad = statistics.median([abs(x - noise_floor) for x in cal_rms]) if cal_rms else 25.0
    hw = mic_hw_info()
    print(
        f"Laptop mic  {mic_label} • REST VAD • hpf=200Hz • echo_ref={echo_label} "
        f"• auto_floor={noise_floor:.0f} (mad={mad:.0f}) -> {args.server}/voice?live=1",
        flush=True,
    )
    emit_telemetry(
        args.server,
        "MIC_START",
        mode="rest_vad",
        mic=mic_label,
        echo_ref=echo_label,
        noise_floor=round(noise_floor, 1),
        mad=round(mad, 1),
        **hw,
    )
    set_overlay_status(args.server, "Listening", False)

    in_flight_lock = threading.Lock()
    in_flight = 0

    def send_utterance(pcm: bytes) -> None:
        nonlocal in_flight
        with in_flight_lock:
            in_flight += 1
        wav = to_wav(pcm)
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(
                f"{args.server}/voice?live=1",
                data=wav,
                headers={"Content-Type": "audio/wav", "X-Superfluid-Live": "1"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=28) as r:
                res = json.loads(r.read().decode())
            dt = (time.monotonic() - t0) * 1000
            intent = res.get("intent") or {}
            transcript = res.get("transcript") or ""
            if not transcript:
                return
            if intent.get("ignored"):
                print(
                    f"[mic ignored:{intent.get('reason')}] \"{transcript}\" ({dt:.0f}ms)",
                    flush=True,
                )
            else:
                tier = intent.get("tier") or intent.get("route")
                acts = intent.get("actions") or intent.get("say") or []
                print(f"[mic {tier}] \"{transcript}\" -> {acts} ({dt:.0f}ms)", flush=True)
        except Exception as exc:
            print(f"[mic err] {exc}", file=sys.stderr, flush=True)
        finally:
            with in_flight_lock:
                in_flight = max(0, in_flight - 1)

    pre_roll: collections.deque[bytes] = collections.deque(maxlen=12)
    utterance = bytearray()
    speaking = False
    voiced_streak = 0
    speech_start = 0.0
    last_voice = 0.0
    barge_sent = False
    started_at = time.monotonic()

    try:
        while True:
            if args.seconds > 0 and (time.monotonic() - started_at) >= args.seconds:
                break
            raw = read_exact(proc.stdout, FRAME_BYTES)
            if len(raw) < FRAME_BYTES:
                break
            clean, rms = hpf.process(raw)
            if monitor_src is not None:
                lb_rms = loopback.rms
                is_echo = lb_rms >= max(600.0, noise_floor * 3.0) and rms <= lb_rms * 0.9
            else:
                is_echo = False
            start_thresh = max(noise_floor * args.margin_mult, noise_floor + max(180.0, mad * 6.0))
            keep_thresh = max(noise_floor * 1.45, noise_floor + max(80.0, mad * 2.5))
            now = time.monotonic()

            active_voice = not is_echo and (
                (rms >= keep_thresh) if speaking else (rms >= start_thresh)
            )
            if active_voice:
                voiced_streak += 1
                last_voice = now
                if not speaking and voiced_streak >= 2:
                    speaking = True
                    speech_start = now
                    barge_sent = False
                    utterance = bytearray(b"".join(pre_roll))
                if speaking:
                    utterance.extend(clean)
                    with in_flight_lock:
                        busy = in_flight > 0
                    if busy and not barge_sent and (now - speech_start) >= 0.65:
                        barge_sent = True
                        threading.Thread(
                            target=post_json,
                            args=(f"{args.server}/preempt", {"reason": "laptop_voice_barge_in"}, 3.0),
                            daemon=True,
                        ).start()
            else:
                voiced_streak = 0
                if not speaking:
                    if not is_echo:
                        noise_floor = noise_floor * 0.96 + rms * 0.04
                    pre_roll.append(clean)
                else:
                    utterance.extend(clean)
                    if (now - last_voice) * 1000 >= args.silence_ms:
                        speaking = False
                        dur_ms = (now - speech_start) * 1000
                        pcm_copy = bytes(utterance)
                        utterance.clear()
                        if dur_ms >= 260:
                            threading.Thread(
                                target=send_utterance, args=(pcm_copy,), daemon=True
                            ).start()
    except KeyboardInterrupt:
        pass
    finally:
        emit_telemetry(args.server, "MIC_STOP", mode="rest_vad")
        set_overlay_status(args.server, "", False)
        loopback.close()
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Always-on laptop PipeWire mic listener for Superfluid.")
    ap.add_argument("--server", default="http://127.0.0.1:8787")
    ap.add_argument("--target", default=None, help="Optional PipeWire mic source name.")
    ap.add_argument("--silence-ms", type=int, default=720)
    ap.add_argument("--margin-mult", type=float, default=2.6)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--force-rest", action="store_true", help="Force REST VAD mode even if DEEPGRAM_API_KEY is set.")
    ap.add_argument("--test-wav", default=None, help="Stream a 16kHz mono s16le WAV through Flux to verify end-to-end.")
    args = ap.parse_args()

    dg_key = os.environ.get("DEEPGRAM_API_KEY", "").strip()
    if dg_key and not args.force_rest:
        try:
            asyncio.run(run_deepgram_flux(args, dg_key))
            return
        except KeyboardInterrupt:
            return
        except Exception as exc:
            print(f"[flux fallback to REST VAD] {exc}", file=sys.stderr, flush=True)
    run_fallback_vad(args)


if __name__ == "__main__":
    main()
