"""Vertex AI as a second way to the two models of the runs (gpt-oss-120b and Gemini), paid from the owner's Google
Cloud credits. In use when GOOGLE_API_KEY holds a service account key (JSON); a plain API key leaves the relay as it
was. The judge's calls (anthropic/...) never come here. VERTEX_GCLOUD=1 takes the login of the local gcloud instead,
for a test on a laptop. No key or token is ever printed."""
import base64, json, os, subprocess, tempfile, threading, time, urllib.parse, urllib.request

MODELS = {"openai/gpt-oss-120b": "openai/gpt-oss-120b-maas", "google/gemini-3-flash-preview": "google/gemini-3-flash-preview"}
KEEP = {"role", "content", "name", "tool_calls", "tool_call_id"}
_lock = threading.Lock()
_tok = {"key": "", "exp": 0.0}


def _account():
    raw = (os.environ.get("GOOGLE_API_KEY") or "").strip("\ufeff \r\n\t")   # a BOM from a Windows pipe is no part of it
    if not raw.startswith("{"):
        return None
    try:
        d = json.loads(raw)
    except ValueError:
        return None
    return d if d.get("type") == "service_account" and d.get("private_key") else None


ACCOUNT = _account()
PROJECT = (ACCOUNT or {}).get("project_id") or os.environ.get("VERTEX_PROJECT", "")


OFF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vertex_off")   # while this file is there, nothing goes to Google (nothing billed)


def ready() -> bool:
    return not os.path.exists(OFF) and bool(PROJECT and (ACCOUNT or os.environ.get("VERTEX_GCLOUD")))


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def assertion(acc: dict, now: float) -> str:
    """The signed statement a service account trades for an access token (RS256, signed with the openssl program)."""
    head = {"alg": "RS256", "typ": "JWT", "kid": acc.get("private_key_id", "")}
    claim = {"iss": acc["client_email"], "scope": "https://www.googleapis.com/auth/cloud-platform",
             "aud": "https://oauth2.googleapis.com/token", "iat": int(now), "exp": int(now) + 3600}
    text = _b64(json.dumps(head).encode()) + "." + _b64(json.dumps(claim).encode())
    fd, path = tempfile.mkstemp()          # readable by this user only; gone right after signing
    try:
        with os.fdopen(fd, "w", newline="\n") as f:
            f.write(acc["private_key"])
        sig = subprocess.run(["openssl", "dgst", "-sha256", "-sign", path], input=text.encode(), capture_output=True, check=True).stdout
    finally:
        os.unlink(path)
    return text + "." + _b64(sig)


def key() -> str:
    with _lock:
        if time.time() > _tok["exp"] - 300:
            if ACCOUNT:
                body = urllib.parse.urlencode({"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                                               "assertion": assertion(ACCOUNT, time.time())}).encode()
                with urllib.request.urlopen("https://oauth2.googleapis.com/token", data=body, timeout=30) as r:
                    d = json.loads(r.read())
                _tok.update(key=d["access_token"], exp=time.time() + float(d.get("expires_in", 3600)))
            else:
                p = subprocess.run([os.path.expandvars(os.environ["VERTEX_GCLOUD"]), "auth", "print-access-token"],
                                   capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=90, check=True)
                _tok.update(key=p.stdout.strip(), exp=time.time() + 1500)
        return _tok["key"]


def drop_key() -> None:
    with _lock:
        _tok["exp"] = 0.0


def base() -> str:
    return "https://aiplatform.googleapis.com/v1/projects/" + PROJECT + "/locations/global/endpoints/openapi"


def takes(model: str) -> bool:
    return ready() and model in MODELS


def body_for(b: dict) -> dict:
    """The same request in the form Vertex accepts."""
    out = {k: v for k, v in b.items() if k != "max_completion_tokens"}
    out["model"] = MODELS[b["model"]]
    if b.get("max_completion_tokens") and not b.get("max_tokens"):
        out["max_tokens"] = b["max_completion_tokens"]
    msgs = []
    for m in b.get("messages") or []:
        m = {k: v for k, v in m.items() if k in KEEP}
        if out["model"].startswith("google/") and m.get("tool_calls"):
            # Gemini 3 wants the signature of its own thinking back with each call; the harness does not keep it, and this
            # documented value tells the API to go on without
            m["tool_calls"] = [c if (c.get("extra_content") or {}).get("google") else
                               {**c, "extra_content": {"google": {"thought_signature": "skip_thought_signature_validator"}}}
                               for c in m["tool_calls"]]
        msgs.append(m)
    out["messages"] = msgs
    return out
