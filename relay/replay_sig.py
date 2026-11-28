"""Request signature shared by the relay's recorder and the replay model server.

A chat request is reduced to one hash per message, after removing what changes between two runs of the same
conversation (tool-call ids, the harness's "minutes left" footer, temp-dir names, timings), so a replay can tell
exactly where the harness sent something different from the recorded run.
"""
import hashlib
import json
import re

_VOLATILE = [
    (re.compile(r"\n?\[\d+ minutes left for this step\]"), ""),
    (re.compile(r"/tmp/[A-Za-z0-9_.\-]*\.[A-Za-z0-9]{6,}"), "/tmp/<tmp>"),
    (re.compile(r"\(\d+(?:\.\d+)? ?s\)"), "(<t>s)"),
    (re.compile(r"call_[A-Za-z0-9_]+"), "call_<id>"),
]


def _norm_text(text):
    s = text if isinstance(text, str) else json.dumps(text, sort_keys=True)
    for rx, rep in _VOLATILE:
        s = rx.sub(rep, s)
    return s.strip()


def norm_message(m):
    """Role, text and tool calls (name + arguments) of one message, without ids."""
    calls = [(c.get("function") or {}).get("name", "") + " " + _norm_text((c.get("function") or {}).get("arguments", ""))
             for c in m.get("tool_calls") or []]
    return json.dumps([m.get("role"), _norm_text(m.get("content") or ""), calls], ensure_ascii=False)


def signature(body):
    """One short hash per message of a chat.completions request body, then one for the call options (reasoning
    effort, tool choice): a retry with another effort is a different call."""
    sig = [hashlib.sha256(norm_message(m).encode()).hexdigest()[:16] for m in body.get("messages") or []]
    opts = json.dumps([body.get("reasoning_effort"), body.get("tool_choice"), bool(body.get("tools"))])
    return sig + ["opt:" + hashlib.sha256(opts.encode()).hexdigest()[:12]]


def first_difference(a, b):
    """Index of the first message whose hash differs (or the shorter length)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None
