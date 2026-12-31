"""Replay model server: answers the harness from a recorded run (relay RELAY_RECORD file) instead of a model.

Each request is matched by its message signature (replay_sig.py) to an unused recorded call; the recorded answer is
sent back, so the harness re-runs the same conversation against the real task container in minutes and at no model
cost. Every call is matched on its own. One the recording never saw (a question a harness change reworded) is DIVERGED,
and --after decides who answers it; the calls after it are still matched to the recording:

  stop  a short final text and no tool call (no model at all; counted, so the size of the change is known)
  live  the live model relay (--live-url): only the reworded questions cost model time

--inject FILE takes a JSON object {"<call number>": <answer>} to replace chosen answers (call numbers start at 1).
An answer is a chat.completion message dict, or {"reasoning_only": "<text>"} for a turn whose tool call was lost.
Every call and the divergence point are logged to stdout (no message text).

usage: python replay_model.py --record model_calls.jsonl [--after stop|live] [--live-url URL] [--inject FILE] [--port N]
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from replay_sig import first_difference, signature, tool_indexes

ARGS = None
CALLS: list[dict] = []
USED: set[int] = set()
STATE = {"n": 0, "diverged": None, "served": 0, "live": 0, "stopped": 0}
LOCK = threading.Lock()
INJECT: dict[str, dict] = {}
TOLERATED: set[int] = set()  # tool-result message indexes already reported as differing (loose mode)


class Recorded(Exception):
    """A recorded error answer (status + body) to send back as it was."""

    def __init__(self, status: int, body: dict):
        super().__init__(status)
        self.status, self.body = status, body


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def completion(message: dict, finish: str) -> dict:
    return {"id": "replay", "object": "chat.completion", "created": int(time.time()), "model": "replay",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


def to_sse(resp: dict) -> bytes:
    m = resp["choices"][0]["message"]
    delta = {"role": "assistant"}
    for k in ("content", "reasoning_content"):
        if m.get(k):
            delta[k] = m[k]
    if m.get("tool_calls"):
        delta["tool_calls"] = [dict(c, index=i) for i, c in enumerate(m["tool_calls"])]
    chunks = [{"id": resp["id"], "object": "chat.completion.chunk", "created": resp["created"], "model": resp["model"],
               "choices": [{"index": 0, "delta": delta, "finish_reason": resp["choices"][0]["finish_reason"]}],
               "usage": resp.get("usage")}]
    return b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"


def answer(body: dict) -> dict:
    sig = signature(body)
    with LOCK:
        STATE["n"] += 1
        n = STATE["n"]
        inj = INJECT.get(str(n))
        if inj is not None:
            log(f"call {n}: injected answer")
            if "reasoning_only" in inj:
                return completion({"role": "assistant", "content": None, "reasoning_content": inj["reasoning_only"]},
                                  "stop")
            return completion(inj, "tool_calls" if inj.get("tool_calls") else "stop")
        if True:
            # loose: tool output may differ from the recording (file dates, timings, ordering) without ending the
            # replay; the model's and the harness's own messages must still match exactly
            skip = tool_indexes(body) if ARGS.tools == "loose" else set()
            for i, c in enumerate(CALLS):
                if i not in USED and len(c["sig"]) == len(sig) and first_difference(c["sig"], sig, skip) is None:
                    USED.add(i)
                    STATE["served"] += 1
                    new = [j for j in sorted(skip) if j < len(sig) - 1 and c["sig"][j] != sig[j] and j not in TOLERATED]
                    TOLERATED.update(new)
                    if new:
                        log(f"call {n}: tool output #{','.join(map(str, new))} differs from the recording (tolerated)")
                    log(f"call {n}: replayed recorded call {i + 1} ({len(sig) - 1} messages, HTTP {c.get('status', 200)})")
                    if c.get("status", 200) != 200:
                        raise Recorded(c["status"], c["resp"])
                    return c["resp"]
            # nearest unused recorded call with the same prefix tells where the harness changed the conversation
            best = max(range(len(CALLS)), key=lambda i: first_difference(CALLS[i]["sig"], sig, skip) or 0,
                       default=None)
            at = first_difference(CALLS[best]["sig"], sig, skip) if best is not None else 0
            role = (body.get("messages") or [{}])[at]["role"] if at is not None and at < len(sig) else "?"
            STATE["diverged"] = STATE["diverged"] or n
            STATE["unmatched"] = STATE.get("unmatched", 0) + 1
            log(f"DIVERGED at call {n}: first new message is #{at} (role {role}); nearest recorded call "
                f"{(best or 0) + 1}; {len(CALLS) - len(USED)} recorded calls unused; after={ARGS.after}")
    if ARGS.after == "live":
        STATE["live"] += 1
        req = urllib.request.Request(ARGS.live_url.rstrip("/") + "/chat/completions",
                                     data=json.dumps(dict(body, stream=False)).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            log(f"call {n}: forwarded to live model")
            return json.loads(r.read())
    STATE["stopped"] += 1
    log(f"call {n}: not in the recording, sent a final answer")
    return completion({"role": "assistant", "content": "Replay finished: no further model output is recorded."},
                      "stop")


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        pass

    def _send(self, code, data: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._send(200, json.dumps({"object": "list", "data": [{"id": "replay", "object": "model"}]}).encode())
        if self.path.rstrip("/").endswith("/replay/state"):
            return self._send(200, json.dumps(dict(STATE, recorded=len(CALLS), unused=len(CALLS) - len(USED))).encode())
        self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._send(404, b'{"error":"not found"}')
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        try:
            resp = answer(body)
        except Recorded as e:
            return self._send(e.status, json.dumps(e.body).encode())
        except Exception as e:  # noqa: BLE001
            log("error:", type(e).__name__, str(e)[:200])
            return self._send(502, json.dumps({"error": {"message": f"replay: {type(e).__name__}"}}).encode())
        if body.get("stream"):
            return self._send(200, to_sse(resp), "text/event-stream")
        self._send(200, json.dumps(resp).encode())


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--record", required=True)
    p.add_argument("--after", choices=("stop", "live"), default="stop")
    p.add_argument("--live-url", default="http://127.0.0.1:8002/v1")
    p.add_argument("--inject")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--tools", choices=("loose", "strict"), default="loose",
                   help="loose: a tool result that differs from the recording is logged, not a divergence")
    ARGS = p.parse_args()
    with open(ARGS.record, encoding="utf-8") as f:
        CALLS.extend(json.loads(line) for line in f if line.strip())
    if ARGS.inject:
        INJECT.update(json.load(open(ARGS.inject, encoding="utf-8")))
    log(f"replay of {len(CALLS)} recorded calls on 127.0.0.1:{ARGS.port}, after={ARGS.after}, "
        f"{len(INJECT)} injected answer(s)")
    ThreadingHTTPServer(("127.0.0.1", ARGS.port), H).serve_forever()


if __name__ == "__main__":
    main()
