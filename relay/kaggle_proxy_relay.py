"""Local OpenAI-compatible relay to the Kaggle Model Proxy.

Why: the Kaggle proxy bearer token is minted from KAGGLE_API_TOKEN and lives ~1 hour, while the PLE kit passes one
static MODEL_API_KEY for a whole multi-day run. This relay listens on 127.0.0.1 (put the kit's Caddy gate in front of
it), re-mints the token shortly before expiry, maps model names, and adds a "description" to any tool that lacks one
(the proxy's gpt-oss chat template fails with "'dict object' has no attribute 'function'" otherwise).

usage: python kaggle_proxy_relay.py [--port 8001]   (needs kagglesdk and KAGGLE_API_TOKEN in the environment)
Model mapping: requests for "gpt-oss-120b" / "gpt-oss:120b" go to "openai/gpt-oss-120b"; other names pass through.
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALIASES = {"gpt-oss-120b": "openai/gpt-oss-120b", "gpt-oss:120b": "openai/gpt-oss-120b"}
_lock = threading.Lock()
_tok = {"base": None, "key": None, "exp": 0.0}


def token():
    # Any other OpenAI-compatible upstream (e.g. Groq): UPSTREAM_BASE=https://api.groq.com/openai/v1 + UPSTREAM_KEY
    if os.environ.get("UPSTREAM_BASE"):
        return os.environ["UPSTREAM_BASE"].rstrip("/"), os.environ.get("UPSTREAM_KEY", "")
    with _lock:
        if time.time() > _tok["exp"] - 600:
            from kagglesdk import KaggleClient
            from kagglesdk.models.types.model_proxy_api_service import ApiCreateDefaultModelProxyTokenRequest
            with KaggleClient() as c:
                t = c.models.model_proxy_api_client.create_default_model_proxy_token(
                    ApiCreateDefaultModelProxyTokenRequest())
            _tok.update(base=t.base_uri.rstrip("/") + "/openapi", key=t.token,
                        exp=calendar.timegm(t.expiry_time.utctimetuple()))
            print(time.strftime("%H:%M:%S"), "minted proxy token, expires", t.expiry_time, flush=True)
        return _tok["base"], _tok["key"]


def fix_body(raw: bytes) -> bytes:
    body = json.loads(raw)
    body["model"] = ALIASES.get(body.get("model"), body.get("model"))
    if os.environ.get("UPSTREAM_BASE"):
        # strict OpenAI schema upstreams (Groq) reject extra message fields such as gpt-oss's "channel"
        keep = {"role", "content", "name", "tool_calls", "tool_call_id"}
        body["messages"] = [{k: v for k, v in m.items() if k in keep} if isinstance(m, dict) else m
                            for m in body.get("messages") or []]
    for t in body.get("tools") or []:
        f = t.get("function") if isinstance(t, dict) else None
        if isinstance(f, dict) and not f.get("description"):
            f["description"] = f.get("name", "tool")
    return json.dumps(body).encode()


_PY_GEN = re.compile(r'^\s*\{\s*"name"\s*:\s*"(python3?)"\s*,\s*"arguments"\s*:\s*(.*?)\s*\}?\s*$', re.S)


def python_as_bash(payload: bytes, err: bytes):
    """gpt-oss sometimes calls its built-in `python` tool, which the request did not offer; strict upstreams reject
    that with tool_use_failed and return the generation. When the request offers a `bash` tool, run the same code
    through it (python3 heredoc) instead of failing the turn. Returns a chat.completion dict, or None."""
    try:
        tools = {(t.get("function") or {}).get("name") for t in json.loads(payload).get("tools") or []}
        gen = json.loads(err)["error"].get("failed_generation") or ""
    except Exception:  # noqa: BLE001
        return None
    m = _PY_GEN.match(gen)
    if "bash" not in tools or not m:
        return None
    code = m.group(2)
    try:                                   # arguments may be a JSON string or an object with a code field
        v = json.loads(code)
        code = v if isinstance(v, str) else (v.get("code") or v.get("input") or json.dumps(v))
    except Exception:  # noqa: BLE001
        pass
    cmd = "python3 - <<'PY_RELAY_EOF'\n" + code + "\nPY_RELAY_EOF"
    return {"id": "relay-py", "object": "chat.completion", "created": int(time.time()), "model": "openai/gpt-oss-120b",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": f"call_py_{int(time.time() * 1000)}", "type": "function",
                                "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}]}}]}


def to_sse(resp: dict) -> bytes:
    """Replay a complete chat.completion as an OpenAI chat.completion.chunk event stream."""
    base = {"id": resp.get("id", "relay"), "object": "chat.completion.chunk", "created": resp.get("created", 0),
            "model": resp.get("model", "")}
    events = []
    for ch in resp.get("choices") or []:
        msg = ch.get("message") or {}
        delta = {"role": "assistant", "content": msg.get("content")}
        for k in ("reasoning", "reasoning_content"):
            if msg.get(k):
                delta[k] = msg[k]
        if msg.get("tool_calls"):
            delta["tool_calls"] = [dict(tc, index=i) for i, tc in enumerate(msg["tool_calls"])]
        idx = ch.get("index", 0)
        events.append(dict(base, choices=[{"index": idx, "delta": delta, "finish_reason": None}]))
        events.append(dict(base, choices=[{"index": idx, "delta": {}, "finish_reason": ch.get("finish_reason")}]))
    if resp.get("usage"):
        events.append(dict(base, choices=[], usage=resp["usage"]))
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"


def empty_answer(data: bytes) -> bool:
    """True when a chat.completion carries neither text nor tool calls (nor reasoning)."""
    try:
        m = ((json.loads(data).get("choices") or [{}])[0].get("message")) or {}
    except Exception:  # noqa: BLE001
        return False
    return not (m.get("content") or m.get("tool_calls") or m.get("reasoning") or m.get("reasoning_content"))


def summarize(payload: bytes, data: bytes) -> None:
    """Log the shape of a request/answer pair (keys, sizes, finish reason), never its text."""
    try:
        q, a = json.loads(payload), json.loads(data)
        ch = (a.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        print("shape req:", {k: (len(v) if isinstance(v, (list, str)) else v) for k, v in q.items()
                             if k not in ("model",)},
              "| ans finish:", ch.get("finish_reason"), "msg keys:", sorted(m),
              "content len:", len(m.get("content") or ""), "tool_calls:", len(m.get("tool_calls") or []),
              "reasoning len:", len(m.get("reasoning") or m.get("reasoning_content") or ""),
              "usage out:", (a.get("usage") or {}).get("completion_tokens"), flush=True)
    except Exception as e:  # noqa: BLE001
        print("shape: unparsable", type(e).__name__, flush=True)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):  # quiet
        pass

    def _send(self, code, data: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            data = [{"id": k, "object": "model"} for k in ALIASES] + [{"id": "openai/gpt-oss-120b", "object": "model"}]
            return self._send(200, json.dumps({"object": "list", "data": data}).encode())
        self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._send(404, b'{"error":"not found"}')
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            payload = fix_body(raw)
        except Exception as e:  # noqa: BLE001
            return self._send(400, json.dumps({"error": f"bad json: {e}"}).encode())
        # Always ask upstream without streaming, then replay the answer as an SSE stream:
        # - the Kaggle proxy streams gpt-oss chunks with "delta": null and finish_reason "" (text and tool calls lost);
        # - Groq validates tool-call JSON server side and fails a stream mid-way, which cannot be retried.
        b = json.loads(payload)
        want_sse = bool(b.pop("stream", False))
        b.pop("stream_options", None)
        payload = json.dumps(b).encode()
        for attempt in range(6):
            base, key = token()
            req = urllib.request.Request(base + "/chat/completions", data=payload,
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                                  "User-Agent": "ple-relay/1.0"})  # Cloudflare (Groq) blocks urllib's default UA: error 1010
            try:
                with urllib.request.urlopen(req, timeout=1800) as r:
                    ctype = r.headers.get("Content-Type", "application/json")
                    if "event-stream" in ctype:
                        self.send_response(r.status)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        while True:
                            chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                            self.wfile.flush()
                        self.wfile.write(b"0\r\n\r\n")
                        return
                    data = r.read()
                    summarize(payload, data)
                    if r.status == 200 and empty_answer(data) and attempt < 5:
                        # the Kaggle proxy drops gpt-oss output it cannot parse (message {}), though tokens were
                        # generated; sampling again usually yields a parsable turn
                        print(time.strftime("%H:%M:%S"), "upstream returned an empty message, retrying", flush=True)
                        continue
                    if want_sse and r.status == 200:
                        return self._send(200, to_sse(json.loads(data)), "text/event-stream")
                    return self._send(r.status, data, ctype)
            except urllib.error.HTTPError as e:
                data = e.read()
                if e.code == 400 and b"tool_use_failed" in data:
                    shim = python_as_bash(payload, data)
                    if shim is not None:
                        print(time.strftime("%H:%M:%S"), "model called its built-in python tool: sent as bash", flush=True)
                        return self._send(200, to_sse(shim) if want_sse else json.dumps(shim).encode(),
                                          "text/event-stream" if want_sse else "application/json")
                if e.code == 400 and (b"tool call" in data.lower() or b"tool_use_failed" in data) and attempt < 5:
                    print(time.strftime("%H:%M:%S"), "upstream rejected a tool call, retrying", flush=True)
                    continue
                if e.code == 401 and os.environ.get("UPSTREAM_BASE"):
                    return self._send(e.code, data)
                if e.code == 401:
                    _tok["exp"] = 0          # force re-mint and retry
                    continue
                if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(10 * (attempt + 1))
                    continue
                return self._send(e.code, data)
            except Exception as e:  # noqa: BLE001
                if attempt < 5:
                    time.sleep(10 * (attempt + 1))
                    continue
                return self._send(502, json.dumps({"error": f"relay: {type(e).__name__}: {e}"}).encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    token()
    print(f"relay on {a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
