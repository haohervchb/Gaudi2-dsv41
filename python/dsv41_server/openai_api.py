#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone OpenAI-Compatible ASGI HTTP/SSE Server for DeepSeek-V4.1-Flash on 4x Gaudi2.

Speaks directly to the 4-GPU pod server over its local Unix domain socket using `protocol.py`
and uses the official `deepseek-recipe` library for DeepSeek-V4.1 chat templating, `<think>`
reasoning extraction, and tool-call parsing.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import secrets
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import orjson
import uvicorn
from deepseek_recipe import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ConversionError,
    ConversionOptions,
    DeepseekV41Encoding,
    InferenceChunk,
    InferenceFinishReason,
    ModelVersion,
    PromptUsage,
    StreamProcessor,
    Tokenizer,
)

from . import protocol as P

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_ALIASES = ("DeepSeek-V4.1-Flash", "deepseek-v4.1-flash", "deepseek-flash")
_FINISH_MAP = {
    P.FINISH_EOS: InferenceFinishReason.Stop,
    P.FINISH_STOP: InferenceFinishReason.Stop,
    P.FINISH_LENGTH: InferenceFinishReason.Length,
}

ASGIReceive = Callable[[], Awaitable[dict[str, Any]]]
ASGISend = Callable[[dict[str, Any]], Awaitable[None]]


class PodClient:
    """Async multiplexed client over the 4-GPU pod's Unix domain socket."""

    def __init__(self, socket_path: str) -> None:
        self.socket_path = str(socket_path)
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._rx_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._queues: dict[str, asyncio.Queue[Any]] = {}
        self.pod_state: P.State = P.State(state=P.STATE_STARTING)
        self._closed = False

    async def start(self) -> None:
        self._rx_task = asyncio.create_task(self._connection_loop())

    async def close(self) -> None:
        self._closed = True
        if self._rx_task is not None:
            self._rx_task.cancel()
            try:
                await self._rx_task
            except asyncio.CancelledError:
                pass
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:
                pass

    async def _connection_loop(self) -> None:
        while not self._closed:
            try:
                reader, writer = await asyncio.open_unix_connection(self.socket_path, limit=P.MAX_LINE)
                self._reader, self._writer = reader, writer
                await self.send(P.Status())
                while not self._closed:
                    raw = await reader.readline()
                    if not raw:
                        break
                    try:
                        msg = P.decode(raw)
                    except P.ProtocolError:
                        continue
                    if isinstance(msg, P.State):
                        self.pod_state = msg
                    elif hasattr(msg, "id"):
                        q = self._queues.get(msg.id)
                        if q is not None:
                            q.put_nowait(msg)
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            finally:
                self.pod_state = P.State(state=P.STATE_STARTING, detail="disconnected")
                for rid, q in list(self._queues.items()):
                    q.put_nowait(P.Finished(id=rid, reason=P.FINISH_ENGINE_FAILURE, detail="pod disconnected"))
                self._reader = None
                if self._writer is not None:
                    try:
                        self._writer.close()
                    except Exception:
                        pass
                    self._writer = None
            if not self._closed:
                await asyncio.sleep(0.25)

    async def send(self, msg: Any) -> None:
        async with self._write_lock:
            if self._writer is None:
                raise RuntimeError("Pod backend is not connected")
            self._writer.write(P.encode(msg))
            await self._writer.drain()

    def register(self, rid: str) -> asyncio.Queue[Any]:
        q: asyncio.Queue[Any] = asyncio.Queue()
        self._queues[rid] = q
        return q

    def unregister(self, rid: str) -> None:
        self._queues.pop(rid, None)


class DeepSeekV41Codec:
    """Thin wrapper around `deepseek-recipe` for OpenAI Chat Completions."""

    def __init__(self, tokenizer_path: str, *, context_limit: int = 1_048_560, default_thinking: bool = True) -> None:
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.encoding = DeepseekV41Encoding().with_tokenizer(self.tokenizer)
        self.context_limit = int(context_limit)
        names = {m: ModelVersion.DeepseekV41Flash for m in MODEL_ALIASES}
        self.options = ConversionOptions(default_thinking_mode=default_thinking).with_model_versions_by_name(names)
        self._user_token_id: int = 128803
        try:
            tj = orjson.loads(Path(tokenizer_path).read_bytes())
            for at in tj.get("added_tokens", ()):
                if at.get("content") == "<｜User｜>":
                    self._user_token_id = int(at["id"])
                    break
        except Exception:
            pass

    def _compute_prefix_hints(self, ids: list[int]) -> list[int]:
        """Identify exact shared system/tools and prior-turn `<｜User｜>` boundaries with zero re-tokenization."""
        n = len(ids)
        if n < 280:
            return []
        u_tok = self._user_token_id
        hints: list[int] = []
        try:
            first_u = ids.index(u_tok)
        except ValueError:
            return []
        sys_end = first_u + 1
        if sys_end >= 256 and (n - sys_end) >= 4:
            hints.append(sys_end)
        # Also mark the boundary right before the final user turn on multi-turn histories.
        last_u = first_u
        for idx in range(n - 1, first_u, -1):
            if ids[idx] == u_tok:
                last_u = idx
                break
        if last_u > first_u:
            turn_end = last_u + 1
            if turn_end >= 256 and (n - turn_end) >= 4 and (not hints or (turn_end - hints[-1]) >= 512):
                hints.append(turn_end)
        return hints

    def prepare(self, raw_body: bytes) -> dict[str, Any]:
        try:
            raw = orjson.loads(raw_body)
        except Exception as exc:
            raise ValueError(f"Invalid JSON request body: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("Request body must be a JSON object")

        msgs = raw.get("messages")
        if isinstance(msgs, list):
            changed = False
            norm_msgs = []
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == "developer":
                    norm_msgs.append({**m, "role": "system"})
                    changed = True
                else:
                    norm_msgs.append(m)
            if changed:
                raw = {**raw, "messages": norm_msgs}
                raw_body = orjson.dumps(raw)

        req_model = str(raw.get("model") or MODEL_ALIASES[0])
        if req_model not in MODEL_ALIASES:
            raw = {**raw, "model": MODEL_ALIASES[0]}
            raw_body = orjson.dumps(raw)

        top_k = int(raw.get("top_k", P.DEFAULT_TOP_K))
        if top_k < 0:
            raise ValueError("top_k must be >= 0")

        req = ChatCompletionRequest(raw_body)
        converted = req.convert(self.options)
        inf_opts = converted.inference_options
        ids = self.encoding.encode(converted.conversation)
        prompt_tokens = len(ids)
        if prompt_tokens > self.context_limit - 2:
            raise ValueError(f"Prompt length {prompt_tokens} exceeds context limit {self.context_limit}")
        max_tokens = converted.resolve_max_tokens(prompt_tokens, self.context_limit)
        temperature = round(inf_opts.temperature, 6) if inf_opts.temperature is not None else P.DEFAULT_TEMPERATURE
        top_p = round(inf_opts.top_p, 6) if inf_opts.top_p is not None else P.DEFAULT_TOP_P
        seed = inf_opts.seed if inf_opts.seed is not None else secrets.randbits(63)
        return {
            "converted": converted,
            "model": req_model,
            "stream": bool(converted.stream),
            "ids": ids,
            "prompt_tokens": prompt_tokens,
            "prefix_hints": self._compute_prefix_hints(ids),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": top_k,
            "seed": int(seed),
        }


async def _read_body(receive: ASGIReceive) -> bytes:
    chunks: list[bytes] = []
    while True:
        ev = await receive()
        if ev["type"] == "http.request":
            part = ev.get("body", b"")
            if part:
                chunks.append(part)
            if not ev.get("more_body", False):
                break
        elif ev["type"] == "http.disconnect":
            break
    return b"".join(chunks)


async def _send_json(send: ASGISend, status: int, obj: Any) -> None:
    body = orjson.dumps(obj)
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"access-control-allow-origin", b"*"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def _send_raw_json(send: ASGISend, status: int, raw: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(raw)).encode("ascii")),
                (b"access-control-allow-origin", b"*"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": raw, "more_body": False})


def _headers_map(scope: dict[str, Any]) -> dict[str, str]:
    return {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}


class OpenAIApp:
    """Zero-framework ASGI application for OpenAI-compatible inference."""

    def __init__(
        self,
        *,
        pod_socket: str,
        tokenizer_path: str,
        context_limit: int = 1_048_560,
        api_key: str = "",
    ) -> None:
        self.pod = PodClient(pod_socket)
        self.codec = DeepSeekV41Codec(tokenizer_path, context_limit=context_limit)
        self.api_key = str(api_key or "")

    def _authorized(self, headers: dict[str, str]) -> bool:
        if not self.api_key:
            return True
        return headers.get("authorization", "") == f"Bearer {self.api_key}"

    async def __call__(self, scope: dict[str, Any], receive: ASGIReceive, send: ASGISend) -> None:
        stype = scope["type"]
        if stype == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    try:
                        await self.pod.start()
                        await send({"type": "lifespan.startup.complete"})
                    except Exception as exc:
                        await send({"type": "lifespan.startup.failed", "message": str(exc)})
                        return
                elif msg["type"] == "lifespan.shutdown":
                    await self.pod.close()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
            return

        if stype != "http":
            return

        method = scope.get("method", "GET").upper()
        path = scope.get("path", "/")
        headers = _headers_map(scope)

        if method == "OPTIONS":
            await send(
                {
                    "type": "http.response.start",
                    "status": 204,
                    "headers": [
                        (b"access-control-allow-origin", b"*"),
                        (b"access-control-allow-methods", b"GET, POST, OPTIONS"),
                        (b"access-control-allow-headers", b"authorization, content-type, x-cache-scope"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return

        if method == "GET" and path == "/health":
            ready = self.pod.pod_state.state == P.STATE_READY
            await _send_json(
                send,
                200,
                {
                    "status": "ok" if ready else "starting",
                    "state": self.pod.pod_state.state,
                    "running": self.pod.pod_state.running,
                    "queued": self.pod.pod_state.queued,
                },
            )
            return

        if method == "GET" and path == "/ready":
            if self.pod.pod_state.state == P.STATE_READY:
                await _send_json(send, 200, {"ready": True, "engine": "ready"})
            else:
                await _send_json(send, 503, {"ready": False, "engine": self.pod.pod_state.state})
            return

        if not self._authorized(headers):
            await _send_json(
                send,
                401,
                {"error": {"message": "Invalid API key", "type": "authentication_error"}},
            )
            return

        if method == "GET" and path == "/v1/models":
            now = int(time.time())
            await _send_json(
                send,
                200,
                {
                    "object": "list",
                    "data": [{"id": m, "object": "model", "created": now, "owned_by": "deepseek"} for m in MODEL_ALIASES],
                },
            )
            return

        if method == "POST" and path == "/v1/chat/completions":
            await self._handle_chat(headers, receive, send)
            return

        await _send_json(send, 404, {"error": {"message": f"Not found: {path}", "type": "not_found_error"}})

    async def _handle_chat(self, headers: dict[str, str], receive: ASGIReceive, send: ASGISend) -> None:
        if self.pod.pod_state.state != P.STATE_READY:
            await _send_json(send, 503, {"error": {"message": "Engine is not ready", "type": "server_error"}})
            return

        body = await _read_body(receive)
        try:
            prep = await asyncio.to_thread(self.codec.prepare, body)
        except (ValueError, ConversionError) as exc:
            await _send_json(send, 400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return

        rid = f"chatcmpl-{secrets.token_hex(12)}"
        created = int(time.time())
        converted = prep["converted"]
        gen = ChatCompletionRequest.chunk_generator(converted, rid, prep["model"])
        processor = StreamProcessor(gen, converted.parsing_options, self.codec.tokenizer)
        q = self.pod.register(rid)

        cache_scope = headers.get("x-cache-scope") or "default"
        use_u32 = len(prep["ids"]) >= 2048
        submit = P.Submit(
            id=rid,
            tokens=[] if use_u32 else prep["ids"],
            tokens_u32=P.pack_tokens(prep["ids"]) if use_u32 else "",
            max_tokens=prep["max_tokens"],
            temperature=prep["temperature"],
            top_p=prep["top_p"],
            top_k=prep["top_k"],
            seed=prep["seed"],
            cache_scope=cache_scope,
            prefix_hints=prep["prefix_hints"],
        )

        try:
            await self.pod.send(submit)
        except Exception as exc:
            self.pod.unregister(rid)
            processor.close()
            await _send_json(send, 503, {"error": {"message": str(exc), "type": "server_error"}})
            return

        if prep["stream"]:
            await self._stream_chat(rid, prep, processor, q, receive, send)
        else:
            await self._unary_chat(rid, created, prep, processor, q, send)

    async def _stream_chat(
        self,
        rid: str,
        prep: dict[str, Any],
        processor: StreamProcessor,
        q: asyncio.Queue[Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        disconnected = asyncio.Event()

        async def _watch_disconnect() -> None:
            try:
                while not disconnected.is_set():
                    ev = await receive()
                    if ev["type"] == "http.disconnect":
                        disconnected.set()
                        return
            except Exception:
                disconnected.set()

        watch_task = asyncio.create_task(_watch_disconnect())
        try:
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"text/event-stream"),
                        (b"cache-control", b"no-cache"),
                        (b"x-accel-buffering", b"no"),
                        (b"access-control-allow-origin", b"*"),
                    ],
                }
            )

            ready_sent = False

            def _emit_ready(cached_tokens: int) -> list[bytes]:
                nonlocal ready_sent
                if ready_sent:
                    return []
                ready_sent = True
                ready_ev = processor.push(
                    InferenceChunk.ready(
                        prompt_usage=PromptUsage(
                            prompt_tokens=prep["prompt_tokens"],
                            prompt_cache_hit_tokens=max(0, int(cached_tokens)),
                        )
                    )
                )
                return [b"data: " + ev.to_json().encode("utf-8") + b"\n\n" for ev in ready_ev]

            while True:
                if disconnected.is_set():
                    try:
                        await self.pod.send(P.Cancel(id=rid))
                    except Exception:
                        pass
                    break
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    await send({"type": "http.response.body", "body": b": keepalive\n\n", "more_body": True})
                    continue

                if isinstance(msg, P.Accepted):
                    continue
                if isinstance(msg, P.Rejected):
                    err = {"error": {"message": msg.detail or msg.reason, "type": "invalid_request_error"}}
                    await send({"type": "http.response.body", "body": b"data: " + orjson.dumps(err) + b"\n\n", "more_body": True})
                    break
                if isinstance(msg, P.Tokens):
                    out_frames = _emit_ready(msg.cached_tokens)
                    stop_hit = False
                    for tok in msg.ids:
                        for ev in processor.push(InferenceChunk.tokens([tok])):
                            out_frames.append(b"data: " + ev.to_json().encode("utf-8") + b"\n\n")
                        if processor.finished:
                            stop_hit = True
                            break
                    if out_frames:
                        await send({"type": "http.response.body", "body": b"".join(out_frames), "more_body": True})
                    if stop_hit:
                        try:
                            await self.pod.send(P.Cancel(id=rid, save_prefix=True))
                        except Exception:
                            pass
                        break
                elif isinstance(msg, P.Finished):
                    out_frames = _emit_ready(msg.cached_tokens)
                    reason = _FINISH_MAP.get(msg.reason, InferenceFinishReason.Stop)
                    evs = processor.push(InferenceChunk.finish(reason)) + processor.finish()
                    for ev in evs:
                        out_frames.append(b"data: " + ev.to_json().encode("utf-8") + b"\n\n")
                    if out_frames:
                        await send({"type": "http.response.body", "body": b"".join(out_frames), "more_body": True})
                    break

            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": False})
        finally:
            disconnected.set()
            watch_task.cancel()
            try:
                await watch_task
            except asyncio.CancelledError:
                pass
            self.pod.unregister(rid)
            processor.close()

    async def _unary_chat(
        self,
        rid: str,
        created: int,
        prep: dict[str, Any],
        processor: StreamProcessor,
        q: asyncio.Queue[Any],
        send: ASGISend,
    ) -> None:
        resp_acc: ChatCompletionResponse | None = None

        def _ensure_ready(cached_tokens: int) -> ChatCompletionResponse:
            nonlocal resp_acc
            if resp_acc is None:
                cached = max(0, int(cached_tokens))
                resp_acc = ChatCompletionResponse(rid, prep["model"], created, prep["prompt_tokens"], cached)
                for ev in processor.push(
                    InferenceChunk.ready(
                        prompt_usage=PromptUsage(
                            prompt_tokens=prep["prompt_tokens"],
                            prompt_cache_hit_tokens=cached,
                        )
                    )
                ):
                    resp_acc.accumulate(ev)
            return resp_acc

        try:
            while True:
                msg = await q.get()
                if isinstance(msg, P.Accepted):
                    continue
                if isinstance(msg, P.Rejected):
                    await _send_json(
                        send,
                        400,
                        {"error": {"message": msg.detail or msg.reason, "type": "invalid_request_error"}},
                    )
                    return
                if isinstance(msg, P.Tokens):
                    acc = _ensure_ready(msg.cached_tokens)
                    stop_hit = False
                    for tok in msg.ids:
                        for ev in processor.push(InferenceChunk.tokens([tok])):
                            acc.accumulate(ev)
                        if processor.finished:
                            stop_hit = True
                            break
                    if stop_hit:
                        try:
                            await self.pod.send(P.Cancel(id=rid, save_prefix=True))
                        except Exception:
                            pass
                        break
                elif isinstance(msg, P.Finished):
                    if msg.reason == P.FINISH_ENGINE_FAILURE:
                        await _send_json(
                            send,
                            500,
                            {"error": {"message": msg.detail or "Engine failure", "type": "server_error"}},
                        )
                        return
                    acc = _ensure_ready(msg.cached_tokens)
                    reason = _FINISH_MAP.get(msg.reason, InferenceFinishReason.Stop)
                    for ev in processor.push(InferenceChunk.finish(reason)) + processor.finish():
                        acc.accumulate(ev)
                    break
            acc = _ensure_ready(0)
            await _send_raw_json(send, 200, acc.to_json().encode("utf-8"))
        finally:
            self.pod.unregister(rid)
            processor.close()


def build_app(
    *,
    pod_socket: str,
    tokenizer_path: str,
    context_limit: int = 1_048_560,
    api_key: str = "",
) -> OpenAIApp:
    return OpenAIApp(
        pod_socket=pod_socket,
        tokenizer_path=tokenizer_path,
        context_limit=context_limit,
        api_key=api_key,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OpenAI-compatible HTTP/SSE server for DeepSeek-V4.1-Flash on 4x Gaudi2")
    ap.add_argument("--pod-socket", default=os.environ.get(P.SOCKET_ENV, "/tmp/dsv41_pod0.sock"))
    ap.add_argument("--tokenizer", required=True, help="Path to model directory or tokenizer.json")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--context-limit", type=int, default=1_048_560)
    ap.add_argument("--api-key", default=os.environ.get("DSV41_API_KEY", ""))
    args = ap.parse_args(argv)

    tok_path = Path(args.tokenizer)
    if tok_path.is_dir():
        tok_path = tok_path / "tokenizer.json"
    if not tok_path.is_file():
        raise SystemExit(f"Tokenizer file not found: {tok_path}")

    app = build_app(
        pod_socket=args.pod_socket,
        tokenizer_path=str(tok_path),
        context_limit=args.context_limit,
        api_key=args.api_key,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
