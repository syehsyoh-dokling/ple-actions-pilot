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
import random
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import vertex   # the file beside this one

ALIASES = {"gpt-oss-120b": "openai/gpt-oss-120b", "gpt-oss:120b": "openai/gpt-oss-120b"}
# Gemini models the Kaggle proxy itself serves (checked 12-29): the second model of the cross-model runs. The runner sends every
# gemini-* name to the Gemini API, whose free tier is too small for one task, so for these names the relay stays on the Kaggle proxy.
PROXY_GEMINI = ("gemini-3-flash-preview", "gemini-3.1-flash-lite", "gemini-3.6-flash")
ALIASES.update({m: "google/" + m for m in PROXY_GEMINI})
if os.environ.get("MODEL") in PROXY_GEMINI and "generativelanguage.googleapis.com" in os.environ.get("UPSTREAM_BASE", ""):
    for _k in ("UPSTREAM_BASE", "UPSTREAM_KEY"):
        os.environ.pop(_k, None)
    os.environ["RELAY_API"] = "chat"
_lock = threading.Lock()
_toks = {}          # account index -> {"base", "key", "exp"}: kept per account, so a switch back mints nothing
_mint = {}          # account index -> {"until": no mint before this time, "wait": last pause}
# renew this long before expiry; random, since Kaggle hands every parallel job the same token (same expiry)
RENEW_SEC = random.uniform(90, 300)
LAST_SEC = 45       # keep serving a token until this close to expiry when it cannot be renewed
# Kaggle accounts, in order of use: KAGGLE_API_TOKEN, then _3, _2, _4, _5 (each has its own daily quota); one without a secret is left out.
# When the proxy answers 403 "exceeds your quota" the relay moves to the next account; an account spent more than
# RETRY_SPENT_SEC ago is tried again (a refusal is free, and the quota comes back bit by bit).
ACCOUNTS = [v for v in [os.environ.get("KAGGLE_API_TOKEN")] + [os.environ.get(f"KAGGLE_API_TOKEN_{i}") for i in (3, 2, 4, 5)]
            if v and v.strip()]
RETRY_SPENT_SEC = float(os.environ.get("RETRY_SPENT_SEC", "240"))
SMALL_ROOM = int(os.environ.get("SMALL_ROOM", "20000"))
MINT_WAIT_SEC = float(os.environ.get("MINT_WAIT_SEC", "900"))   # how long one request waits for a proxy token
_acct = {"i": 0, "spent": {}}   # current account index; index -> time its quota ran out


def quota_spent(code: int, data: bytes) -> bool:
    low = data.lower()
    # 404 "requested model ... was not found" for a model the other accounts serve: this account lost proxy access
    # (dessy 12-04 22:06Z: every model 404 while its quota was unused) - move on like a spent quota
    return (code == 403 and (b"exceeds your" in low or b"quota" in low)) or (
        code == 404 and b"requested model" in low and b"not found" in low)


def next_account(used: int | None = None) -> bool:
    """Marks the account a failed request used as spent and moves to the next usable one; False when every account
    is spent. Requests run in parallel: when another request has already moved past `used`, the current account
    was never tried by this one, so it is kept and the request is retried on it (12-19: account 3 was marked spent
    in the second it was minted by the late 403s of account 2, and never served a call)."""
    with _lock:
        now = time.time()
        if used is not None and used != _acct["i"]:
            _acct["spent"].setdefault(used, now)
            return True
        _acct["spent"][_acct["i"]] = now
        n = len(ACCOUNTS)
        for step in range(1, n + 1):
            j = (_acct["i"] + step) % n
            t = _acct["spent"].get(j)
            if j != _acct["i"] and (t is None or now - t > RETRY_SPENT_SEC):
                _acct["i"] = j
                _acct["spent"].pop(j, None)
                print(time.strftime("%H:%M:%S"), f"quota spent on account {(_acct['i'] - step) % n + 1};"
                      f" switched to account {j + 1} of {n}", flush=True)
                return True
        print(time.strftime("%H:%M:%S"), f"quota spent on every account ({n})", flush=True)
        return False


def token():
    """(account index, base url, key) for the next request; raises MintRefused when no account has a token."""
    # Any other OpenAI-compatible upstream (e.g. Groq): UPSTREAM_BASE=https://api.groq.com/openai/v1 + UPSTREAM_KEY
    if os.environ.get("UPSTREAM_BASE"):
        return _acct["i"], os.environ["UPSTREAM_BASE"].rstrip("/"), os.environ.get("UPSTREAM_KEY", "")
    with _lock:
        i, now = _acct["i"], time.time()
        n = max(1, len(ACCOUNTS))
        order = [i] + [j for j in ((i + k) % n for k in range(1, n))
                       if now - _acct["spent"].get(j, 0) > RETRY_SPENT_SEC]
        err = None
        for j in order:
            t = _toks.get(j)
            if t and now < t["exp"] - RENEW_SEC:
                break
            err = _mint_for(j) or err
            t = _toks.get(j)
            if t and now < t["exp"] - LAST_SEC:
                break
        else:
            # every usable account refuses a new token: say when to come back instead of asking again at once
            until = min(_mint[j]["until"] for j in order if j in _mint)
            raise MintRefused(max(1.0, until - time.time()), err)
        if j != i:
            print(time.strftime("%H:%M:%S"), f"no proxy token for account {i + 1}; using account {j + 1} of {n}", flush=True)
            _acct["i"] = j
            _acct["spent"].pop(j, None)
        return j, t["base"], t["key"]


class MintRefused(Exception):
    """No account could mint a proxy token; `wait` seconds until the next attempt is allowed."""

    def __init__(self, wait, cause):
        super().__init__(f"no proxy token, next attempt in {wait:.0f} s ({cause})")
        self.wait = wait


def _mint_for(j: int):
    """Mints a proxy token for account j (the caller holds _lock). Kaggle limits how often one may be minted (429), and
    asking again at once keeps the limit in force (12-23: 24 of 29 live tasks lost, up to 4199 refusals in one job),
    so a refusal pauses minting for this account: 30 s, doubling to 300 s. Returns the error text, or None."""
    m = _mint.setdefault(j, {"until": 0.0, "wait": 0.0})
    if time.time() < m["until"]:
        return m.get("err") or "minting is paused"
    try:
        t = _create_token(ACCOUNTS[j] if ACCOUNTS else None)
        exp = calendar.timegm(t.expiry_time.utctimetuple())
    except Exception as e:  # noqa: BLE001
        code = getattr(getattr(e, "response", None), "status_code", None)
        m["wait"] = min(300.0, max(30.0, m["wait"] * 2))
        try:                    # Kaggle says how long the limit lasts (12-23: 6260 s): asking earlier is pointless
            told = float((getattr(getattr(e, "response", None), "headers", None) or {}).get("Retry-After") or 0)
        except (TypeError, ValueError):
            told = 0.0
        pause = max(m["wait"], told)
        m["until"] = time.time() + pause + m["wait"] * random.uniform(0.0, 0.5)   # parallel jobs must not return together
        m["err"] = f"{type(e).__name__} {code or ''}".strip()
        print(time.strftime("%H:%M:%S"), f"token refused for account {j + 1}: {m['err']};"
              f" paused {m['until'] - time.time():.0f} s", flush=True)
        return m["err"]
    _toks[j] = {"base": t.base_uri.rstrip("/") + "/openapi", "key": t.token, "exp": exp}
    # Kaggle may hand back the token it already issued, with little time left: do not ask for it on every request
    left = exp - time.time()
    m.update(until=time.time() + max(30.0, min(left - LAST_SEC, left / 2)), wait=0.0, err="renewed a moment ago")
    print(time.strftime("%H:%M:%S"), f"minted proxy token (account {j + 1} of {max(1, len(ACCOUNTS))}), expires",
          t.expiry_time, flush=True)
    return None


def _create_token(api):
    from kagglesdk import KaggleClient
    from kagglesdk.models.types.model_proxy_api_service import ApiCreateDefaultModelProxyTokenRequest
    with KaggleClient(api_token=api) as c:
        return c.models.model_proxy_api_client.create_default_model_proxy_token(ApiCreateDefaultModelProxyTokenRequest())


_REC_LOCK = threading.Lock()


def record(body: dict, data: bytes, status: int = 200) -> None:
    """With RELAY_RECORD set, append the request signature and the answer the harness got (one JSON line per call),
    so a later run can replay this conversation without a model (relay/replay_model.py)."""
    path = os.environ.get("RELAY_RECORD")
    if not path:
        return
    try:
        from replay_sig import signature
        try:
            resp = json.loads(data)
        except ValueError:
            resp = {"error": {"message": data[:2000].decode(errors="replace")}}
        line = json.dumps({"t": time.time(), "sig": signature(body), "n_tools": len(body.get("tools") or []),
                           "status": status, "effort": body.get("reasoning_effort"), "resp": resp},
                          ensure_ascii=False)
        with _REC_LOCK, open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:  # noqa: BLE001
        print(time.strftime("%H:%M:%S"), "record failed:", type(e).__name__, flush=True)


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


def chat_to_responses(body: dict) -> dict:
    """Translate a chat.completions request into a Responses API request (messages -> input items)."""
    items, instructions = [], []
    for m in body.get("messages") or []:
        role, content = m.get("role"), m.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if role in ("system", "developer"):
            instructions.append(content or "")
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": m.get("tool_call_id"), "output": content or ""})
        elif role == "assistant":
            if content:
                items.append({"role": "assistant", "content": content})
            for tc in m.get("tool_calls") or []:
                f = tc.get("function") or {}
                items.append({"type": "function_call", "call_id": tc.get("id"), "name": f.get("name"),
                              "arguments": f.get("arguments") or "{}"})
        else:
            items.append({"role": "user", "content": content or ""})
    out = {"model": body.get("model"), "input": items,
           "tools": [{"type": "function", "name": t["function"]["name"],
                      "description": t["function"].get("description") or t["function"]["name"],
                      "parameters": t["function"].get("parameters") or {"type": "object", "properties": {}}}
                     for t in body.get("tools") or [] if isinstance(t, dict) and t.get("function")]}
    if instructions:
        out["instructions"] = "\n\n".join(instructions)
    limit = body.get("max_completion_tokens") or body.get("max_tokens")
    if limit:
        out["max_output_tokens"] = limit
    if body.get("reasoning_effort"):
        out["reasoning"] = {"effort": body["reasoning_effort"]}
    for k in ("temperature", "top_p"):   # sampling settings pass through (the harness freezes extraction calls)
        if body.get(k) is not None:
            out[k] = body[k]
    if body.get("tool_choice") in ("auto", "none", "required"):
        out["tool_choice"] = body["tool_choice"]
    if not out["tools"]:
        out.pop("tools")
        out.pop("tool_choice", None)
    return out


def _trailing_json(text: str):
    """The JSON object a text ends with, if any (gpt-oss call arguments that lost their recipient header)."""
    end = text.rstrip()
    if not end.endswith("}"):
        return None
    depth = 0
    for i in range(len(end) - 1, -1, -1):
        depth += {"}": 1, "{": -1}.get(end[i], 0)
        if depth == 0:
            try:
                v = json.loads(end[i:])
                return v if isinstance(v, dict) else None
            except Exception:  # noqa: BLE001
                return None
    return None


def match_tool(args: dict, tools: list) -> str | None:
    """The one offered tool whose parameter schema fits `args`: all required keys present, no unknown keys.
    Ties go to the tool with the most required keys matched; an unresolved tie returns None."""
    best, score, tie = None, -1, False
    for t in tools:
        f = t.get("function") or {}
        p = f.get("parameters") or {}
        props, req = set((p.get("properties") or {})), set(p.get("required") or [])
        if not req <= set(args) or not set(args) <= props:
            continue
        s = len(req)
        if s > score:
            best, score, tie = f.get("name"), s, False
        elif s == score:
            tie = True
    return None if tie else best


_HARMONY = re.compile(r"<\|channel\|>\s*commentary(?:\s+to=(?:functions\.)?([\w\-]+))?[^<]*?(?:<\|constrain\|>\w+)?"
                      r"\s*<\|message\|>(.*?)(?:<\|end\|>|<\|call\|>|$)", re.S)


def fitting_tools(args: dict, tools: list) -> list:
    """Every offered tool whose schema fits `args` (all required keys present, no unknown keys)."""
    out = []
    for t in tools:
        f = t.get("function") or {}
        p = f.get("parameters") or {}
        props, req = set((p.get("properties") or {})), set(p.get("required") or [])
        if req <= set(args) <= props:
            out.append(f.get("name"))
    return out


def leaked_call(text: str, tools: list, history: list | None = None):
    """The last tool call written as raw harmony markup in a text: (name, args) or (None, None). The name comes from
    its `to=functions.<name>` header when present, else from the one tool whose schema fits the arguments, else
    (several fit) from the most recent earlier call of the conversation to one of them."""
    names = {(t.get("function") or {}).get("name") for t in tools}
    recent = [c.get("function", {}).get("name") for m in reversed(history or []) for c in (m.get("tool_calls") or [])]
    for m in reversed(list(_HARMONY.finditer(text))):
        args = _trailing_json(m.group(2).strip())
        if not isinstance(args, dict):
            continue
        name = m.group(1) if m.group(1) in names else match_tool(args, tools)
        if not name:
            fit = fitting_tools(args, tools)
            name = next((n for n in recent if n in fit), None)
        if name:
            return name, args
    return None, None


def responses_to_chat(resp: dict, tools: list, history: list | None = None) -> dict:
    """Translate a Responses API answer into a chat.completion, recovering a tool call whose header was lost."""
    text, reasoning, calls = [], [], []
    for o in resp.get("output") or []:
        if o.get("type") == "message":
            text += [c.get("text", "") for c in o.get("content") or [] if c.get("type") in ("output_text", "text")]
        elif o.get("type") == "reasoning":
            reasoning += [s.get("text", "") for s in (o.get("summary") or []) + (o.get("content") or [])]
        elif o.get("type") == "function_call":
            calls.append({"id": o.get("call_id"), "type": "function",
                          "function": {"name": o.get("name"), "arguments": o.get("arguments") or "{}"}})
    recovered = False
    if not calls and not "".join(text).strip():
        args = _trailing_json("".join(reasoning))
        name = match_tool(args, tools) if args else None
        if name:
            calls.append({"id": f"call_rec_{int(time.time() * 1000)}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}})
            recovered = True
    joined = "".join(text)
    if not calls and "<|channel|>" in joined:
        # gpt-oss harmony markup leaked into the text: a tool call whose header the proxy did not parse
        name, args = leaked_call(joined, tools, history)
        if name:
            calls.append({"id": f"call_rec_{int(time.time() * 1000)}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}})
            text, recovered = [], True
    msg = {"role": "assistant", "content": "".join(text) or None}
    if reasoning:
        msg["reasoning_content"] = "\n".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    u = resp.get("usage") or {}
    finish = "tool_calls" if calls else ("length" if (resp.get("incomplete_details") or {}).get("reason")
                                         == "max_output_tokens" else "stop")
    return {"id": resp.get("id", "relay"), "object": "chat.completion", "created": int(time.time()),
            "model": resp.get("model", ""), "recovered": recovered,
            "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
            "usage": {"prompt_tokens": u.get("input_tokens", 0), "completion_tokens": u.get("output_tokens", 0),
                      "total_tokens": u.get("total_tokens", 0)}}


def empty_answer(data: bytes) -> bool:
    """True when a chat.completion carries neither text nor tool calls (nor reasoning)."""
    try:
        m = ((json.loads(data).get("choices") or [{}])[0].get("message")) or {}
    except Exception:  # noqa: BLE001
        return False
    return not (m.get("content") or m.get("tool_calls"))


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
        if code != 200 and getattr(self, "_rec_body", None) is not None:
            record(self._rec_body, data, code)  # error answers are part of the conversation a replay repeats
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
        self._rec_body = b
        payload = json.dumps(b).encode()
        # Kaggle proxy: its chat endpoint drops gpt-oss turns whose tool-call header it cannot parse; its Responses
        # endpoint keeps them as reasoning text ending in the call's JSON arguments, which responses_to_chat recovers.
        use_responses = not os.environ.get("UPSTREAM_BASE") and os.environ.get("RELAY_API", "responses") == "responses"
        on_vertex = vertex.takes(b.get("model"))     # the two models of the runs, when a Google service account is there
        use_responses = use_responses and not on_vertex
        send = json.dumps(vertex.body_for(b) if on_vertex else chat_to_responses(b)).encode() if on_vertex or use_responses else payload
        small = False           # the judge's request asked again with less room reserved (see SMALL_ROOM)
        for attempt in range(9 if "claude" in str(b.get("model")).lower() else 6):
            give_up = time.time() + MINT_WAIT_SEC
            while True:
                if on_vertex:
                    try:
                        used, base, key = None, vertex.base(), vertex.key()
                        break
                    except Exception as e:  # noqa: BLE001
                        return self._send(502, json.dumps({"error": f"relay: no Google token ({type(e).__name__})"}).encode())
                try:
                    used, base, key = token()   # the account this attempt bills (a failure marks only this one spent)
                    break
                except MintRefused as e:
                    if time.time() + e.wait > give_up:
                        return self._send(503, json.dumps({"error": f"relay: {e}"}).encode())
                    time.sleep(e.wait + 0.5)
            req = urllib.request.Request(base + ("/responses" if use_responses else "/chat/completions"), data=send,
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                                  "User-Agent": "ple-relay/1.0",  # Cloudflare (Groq) blocks urllib's default UA: error 1010
                                                  # e.g. {"anthropic-workspace-id": ...} for a key not scoped to a workspace
                                                  **json.loads(os.environ.get("UPSTREAM_HEADERS") or "{}")})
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
                    if use_responses and r.status == 200:
                        conv = responses_to_chat(json.loads(data), b.get("tools") or [], b.get("messages") or [])
                        if conv.pop("recovered"):
                            print(time.strftime("%H:%M:%S"), "recovered a tool call from reasoning text", flush=True)
                        data, ctype = json.dumps(conv).encode(), "application/json"
                    summarize(payload, data)
                    if small and r.status == 200 and re.search(rb'"finish_reason":\s*"(?:length|max_tokens)"', data):
                        # cut short by the smaller room: no answer, so that nothing is graded on half a reply
                        return self._send(403, json.dumps({"error": "relay: the smaller output room was not enough"}).encode())
                    # not when the budget ran out (finish "length"): a model that thinks past max tokens does it again,
                    # and each retry is billed in full (Sonnet 12-01 burned the day quota on 5x 8k-token retries)
                    if r.status == 200 and empty_answer(data) and attempt < 5 and b'"length"' not in data:
                        # the Kaggle proxy drops gpt-oss output it cannot parse (message {}), though tokens were
                        # generated; sampling again usually yields a parsable turn
                        print(time.strftime("%H:%M:%S"), "upstream returned an empty message, retrying", flush=True)
                        continue
                    if r.status == 200:
                        record(b, data)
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
                if on_vertex:
                    print(time.strftime("%H:%M:%S"), f"vertex: HTTP {e.code}",
                          re.sub(rb"\s+", b" ", data[:240]).decode("utf-8", "replace"), flush=True)
                    if e.code == 401 and attempt < 2:
                        vertex.drop_key()
                        continue
                elif e.code == 401:
                    with _lock:              # refused before its expiry: drop it (once) and mint again
                        if (_toks.get(used) or {}).get("key") == key:
                            _toks.pop(used, None)
                            _mint.pop(used, None)
                    continue
                if not on_vertex and not os.environ.get("UPSTREAM_BASE") and len(ACCOUNTS) > 1 and quota_spent(e.code, data):
                    # what the upstream said (no secret in it): a day quota and a per-minute cap read alike here
                    reason = re.sub(rb"\s+", b" ", data[:240]).decode("utf-8", "replace")
                    print(time.strftime("%H:%M:%S"), f"account {used + 1}: HTTP {e.code} {reason}", flush=True)
                    if next_account(used):
                        continue             # same request on the next Kaggle account
                    asked = json.loads(send)     # the room is named differently on the two endpoints
                    names = [k for k in ("max_output_tokens", "max_completion_tokens", "max_tokens") if (asked.get(k) or 0) > SMALL_ROOM]
                    if not small and names and "claude" in str(b.get("model")).lower():
                        # the proxy holds back the whole output room asked for, though an answer uses 2-16k of it:
                        # when no account can hold it, the same request goes round once more with less room
                        small = True
                        send = json.dumps({**asked, **{k: SMALL_ROOM for k in names}}).encode()
                        with _lock:
                            _acct["spent"].clear()
                        print(time.strftime("%H:%M:%S"), f"asked again with {SMALL_ROOM} tokens of output room", flush=True)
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
    try:
        token()
    except MintRefused as e:
        print(time.strftime("%H:%M:%S"), "start without a token:", e, flush=True)   # the first request waits for one
    if vertex.ready():
        print("gpt-oss-120b and Gemini go to Vertex AI", flush=True)
    print(f"relay on {a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
