#!/usr/bin/env python3
"""OpenAI-compatible streaming Vision-Language API server for Hugging Face VLMs.

Serves standard OpenAI endpoints over HTTP/1.1 with SSE streaming:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions   (text + `image_url` data URIs, `stream: true|false`)

Configuration is strictly via CLI flags and environment variables (zero hardcoded
endpoints, credentials, or model IDs):
  - `VLM_MODEL`    (default: `Qwen/Qwen3-VL-4B-Instruct`)
  - `VLM_PORT`     (default: `8000`)
  - `VLM_API_KEY`  (optional Bearer token; when set, `/v1/*` requires `Authorization: Bearer ...`)
  - `VLM_DTYPE`    (`float16` | `bfloat16` | `auto`, default: `float16` for T4 Tensor Cores)
  - `VLM_MAX_PIXELS` (optional cap on decoded image longest side, default: `960`)

Example:
  VLM_API_KEY="replace-me" python3 scripts/serve_openai_vlm.py --model Qwen/Qwen3-VL-4B-Instruct --port 8000
"""

from __future__ import annotations

import argparse
import base64
import gc
import hmac
import io
import json
import os
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# Reduce PyTorch CUDA allocator fragmentation across variable image/token sizes.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)


class _CancelStopper(StoppingCriteria):
    """Abort `model.generate()` immediately when an HTTP client disconnects."""

    def __init__(self, cancel_ev: threading.Event) -> None:
        self.cancel_ev = cancel_ev

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        return self.cancel_ev.is_set()


class VlmEngine:
    """Thread-safe hot HF Vision-Language model runner with streaming output."""

    def __init__(
        self,
        model_id: str,
        dtype_name: str,
        max_side: int,
        quant: str = "none",
    ) -> None:
        self.model_id = model_id
        self.max_side = max_side
        self.quant = quant.lower()
        self.lock = threading.Lock()
        self.requests_served = 0
        dtype_map = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "auto": "auto",
        }
        dtype = dtype_map.get(dtype_name.lower(), torch.float16)
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(model_id)
        load_kwargs: dict[str, Any] = {
            "attn_implementation": "sdpa",
            "device_map": "cuda",
        }
        if self.quant in ("4bit", "nf4"):
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["dtype"] = torch.float16
        elif self.quant == "8bit":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["dtype"] = torch.float16
        else:
            load_kwargs["dtype"] = dtype

        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
        self.model.eval()
        torch.cuda.synchronize()
        self.load_s = round(time.perf_counter() - t0, 2)
        self.vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2)
        # Warm up both text-only and small-image CUDA paths once at startup.
        self._warmup()
        self._release_cuda_cache()

    def _release_cuda_cache(self) -> None:
        """Reclaim transient KV-cache/vision allocations so VRAM stays flat."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def vram_stats(self) -> dict[str, float]:
        if not torch.cuda.is_available():
            return {"allocated_gb": 0.0, "reserved_gb": 0.0}
        return {
            "allocated_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
            "reserved_gb": round(torch.cuda.memory_reserved() / (1024**3), 2),
        }

    def _apply_template(self, msgs: list[dict[str, Any]]) -> str:
        """Apply chat template with `enable_thinking=False` when supported (e.g. Qwen3.5)."""
        try:
            return self.processor.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.processor.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _warmup(self) -> None:
        dummy = Image.new("RGB", (64, 64), (32, 32, 32))
        for imgs in ([], [dummy]):
            content: list[dict[str, Any]] = []
            if imgs:
                content.append({"type": "image"})
            content.append({"type": "text", "text": "hi"})
            msgs = [{"role": "user", "content": content}]
            txt = self._apply_template(msgs)
            kwargs: dict[str, Any] = {"text": [txt], "padding": True, "return_tensors": "pt"}
            if imgs:
                kwargs["images"] = imgs
            inputs = self.processor(**kwargs).to("cuda")
            with torch.inference_mode():
                _ = self.model.generate(**inputs, max_new_tokens=4, do_sample=False)
            del inputs
        torch.cuda.synchronize()

    def _decode_image(self, url: str) -> Image.Image:
        if url.startswith("data:"):
            _, b64 = url.split(",", 1)
            raw = base64.b64decode(b64)
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "openai-vlm-server/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = resp.read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        if self.max_side > 0 and max(im.size) > self.max_side:
            scale = self.max_side / float(max(im.size))
            nw = max(16, int(round(im.size[0] * scale)))
            nh = max(16, int(round(im.size[1] * scale)))
            im = im.resize((nw, nh), Image.Resampling.BOX)
        return im

    def prepare(self, messages: list[dict[str, Any]]) -> tuple[dict[str, Any], int]:
        chat: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, str):
                chat.append({"role": role, "content": content})
            elif isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for p in content:
                    ptype = p.get("type", "")
                    if ptype == "text":
                        parts.append({"type": "text", "text": str(p.get("text", ""))})
                    elif ptype == "image_url":
                        u = p.get("image_url", {})
                        url = u.get("url", "") if isinstance(u, dict) else str(u)
                        if url:
                            images.append(self._decode_image(url))
                            parts.append({"type": "image"})
                chat.append({"role": role, "content": parts})
        prompt_text = self._apply_template(chat)
        kwargs: dict[str, Any] = {"text": [prompt_text], "padding": True, "return_tensors": "pt"}
        if images:
            kwargs["images"] = images
        inputs = self.processor(**kwargs).to("cuda")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        return inputs, prompt_tokens

    def stream_generate(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
    ):
        with self.lock:
            inputs = None
            gen_kwargs: dict[str, Any] | None = None
            cancel_ev = threading.Event()
            th: threading.Thread | None = None
            try:
                inputs, prompt_tokens = self.prepare(messages)
                streamer = TextIteratorStreamer(
                    self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True
                )
                gen_kwargs = {
                    **inputs,
                    "streamer": streamer,
                    "max_new_tokens": max(1, min(max_tokens, 2048)),
                    "do_sample": temperature > 0.0,
                    "stopping_criteria": StoppingCriteriaList([_CancelStopper(cancel_ev)]),
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = temperature
                err_box: list[BaseException] = []

                def worker() -> None:
                    try:
                        with torch.inference_mode():
                            self.model.generate(**gen_kwargs)
                    except BaseException as exc:
                        err_box.append(exc)

                th = threading.Thread(target=worker, daemon=True)
                th.start()
                full_parts: list[str] = []
                for piece in streamer:
                    if piece:
                        full_parts.append(piece)
                        yield ("delta", piece, prompt_tokens, 0)
                th.join(timeout=60)
                if err_box:
                    raise err_box[0]
                full_text = "".join(full_parts)
                comp_tokens = (
                    len(self.processor.tokenizer.encode(full_text, add_special_tokens=False))
                    if full_text
                    else 0
                )
                yield ("done", full_text, prompt_tokens, comp_tokens)
            finally:
                # Signal abort immediately on BrokenPipeError / GeneratorExit so
                # cancelled speculative turns don't keep running or pinning VRAM.
                cancel_ev.set()
                if th is not None and th.is_alive():
                    th.join(timeout=30)
                gen_kwargs = None
                inputs = None
                self.requests_served += 1
                if self.requests_served % 8 == 0:
                    gc.collect()
                self._release_cuda_cache()


def make_handler(engine: VlmEngine, api_key: str | None):
    class OpenAiHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Avoid logging payloads, headers, or credentials.
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _write_chunk(self, data: bytes) -> None:
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

        def _authorized(self) -> bool:
            if not api_key:
                return True
            hdr = self.headers.get("Authorization", "")
            if not hdr.startswith("Bearer "):
                return False
            supplied = hdr[7:].strip()
            return hmac.compare_digest(supplied, api_key)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                vs = engine.vram_stats()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": engine.model_id,
                        "quant": engine.quant,
                        "max_side": engine.max_side,
                        "load_s": engine.load_s,
                        "vram_gb": vs["allocated_gb"],
                        "vram_reserved_gb": vs["reserved_gb"],
                        "requests": engine.requests_served,
                    },
                )
                return
            if path == "/v1/models":
                if not self._authorized():
                    self._send_json(401, {"error": {"message": "unauthorized"}})
                    return
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "owned_by": "local-hf",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "not found"}})
                return
            if not self._authorized():
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"invalid json: {exc}"}})
                return

            messages = body.get("messages") or []
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
            temperature = float(body.get("temperature") or 0.0)
            stream = bool(body.get("stream", False))
            model_name = body.get("model") or engine.model_id
            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            try:
                if not stream:
                    text = ""
                    p_toks = 0
                    c_toks = 0
                    for kind, payload, pt, ct in engine.stream_generate(
                        messages, max_tokens, temperature
                    ):
                        if kind == "done":
                            text, p_toks, c_toks = payload, pt, ct
                    self._send_json(
                        200,
                        {
                            "id": req_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": text},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": p_toks,
                                "completion_tokens": c_toks,
                                "total_tokens": p_toks + c_toks,
                            },
                        },
                    )
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for kind, payload, pt, ct in engine.stream_generate(
                    messages, max_tokens, temperature
                ):
                    if kind == "delta":
                        chunk_obj = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": payload},
                                    "finish_reason": None,
                                }
                            ],
                        }
                        self._write_chunk(f"data: {json.dumps(chunk_obj)}\n\n".encode("utf-8"))
                    else:
                        end_obj = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": "stop"}
                            ],
                            "usage": {
                                "prompt_tokens": pt,
                                "completion_tokens": ct,
                                "total_tokens": pt + ct,
                            },
                        }
                        self._write_chunk(f"data: {json.dumps(end_obj)}\n\n".encode("utf-8"))
                self._write_chunk(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except BrokenPipeError:
                return
            except Exception as exc:
                err = {"error": {"message": str(exc)[:300]}}
                if not stream:
                    self._send_json(500, err)
                else:
                    try:
                        self._write_chunk(f"data: {json.dumps(err)}\n\n".encode("utf-8"))
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except Exception:
                        pass

    return OpenAiHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI-compatible streaming VLM server")
    ap.add_argument("--model", default=os.environ.get("VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct"))
    ap.add_argument("--host", default=os.environ.get("VLM_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("VLM_PORT", "8000")))
    ap.add_argument("--dtype", default=os.environ.get("VLM_DTYPE", "float16"))
    ap.add_argument("--quant", default=os.environ.get("VLM_QUANT", "none"), choices=["none", "4bit", "nf4", "8bit"])
    ap.add_argument("--max-side", type=int, default=int(os.environ.get("VLM_MAX_PIXELS", "960")))
    args = ap.parse_args()

    api_key = os.environ.get("VLM_API_KEY", "").strip() or None
    print(
        f"Loading {args.model} (dtype={args.dtype}, quant={args.quant}, max_side={args.max_side})...",
        flush=True,
    )
    engine = VlmEngine(args.model, args.dtype, args.max_side, quant=args.quant)
    vs = engine.vram_stats()
    print(
        f"Ready in {engine.load_s}s | VRAM alloc={vs['allocated_gb']} GiB reserved={vs['reserved_gb']} GiB | "
        f"auth={'bearer' if api_key else 'off'} | http://{args.host}:{args.port}/v1",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, api_key))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
