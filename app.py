"""Studio Broker — الوسيط الخاص لتطبيق «مركز قيادة الوكلاء واستوديو المحتوى».

Keys live ONLY as secret environment variables on this service.
The app sends the owner's sign-in password with each request; the broker
compares its SHA-256 hash against BROKER_PASS_HASH and calls the provider.
The app never sees any provider key.

Multi-account design (owner's order 2026-12-03): every provider may carry
up to FOUR account keys — env NAME (account 1), NAME_2, NAME_3, NAME_4 —
tried in account order; when one account's key is rejected or its quota is
exhausted, the broker moves to the next account automatically.
"""
import asyncio
import base64
import hashlib
import os
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

app = FastAPI(title="studio-broker")
# The owner's app runs in a browser on another origin; without CORS the
# browser blocks every app->broker call (found by Instinct, 2026-12-03).
# The broker stays auth-gated (owner password hash or agents key).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def key(name):
    v = os.environ.get(name, "").strip()
    return v if v and v != "PENDING" else ""


def keys_for(env_base):
    """All configured account keys for a provider, in account order 1..4."""
    out = []
    for suffix in ("", "_2", "_3", "_4"):
        v = key(env_base + suffix)
        if v:
            out.append(v)
    return out


def authorized(password, agent_key=""):
    """True/False, or None when no auth is configured yet.
    Accepts the owner's app password (hash match) OR the agents' key
    (BROKER_AGENT_KEY) so Muse and Instinct can call providers too —
    owner's order 2026-12-03: providers answer all three, not only him."""
    want = os.environ.get("BROKER_PASS_HASH", "").strip().lower()
    akey = os.environ.get("BROKER_AGENT_KEY", "").strip()
    hash_set = bool(want) and want != "pending"
    agent_set = bool(akey) and akey.lower() != "pending"
    if not hash_set and not agent_set:
        return None
    if agent_set and agent_key and agent_key == akey:
        return True
    if not password:
        return False
    return hashlib.sha256(password.encode()).hexdigest() == want


CHAT_PROVIDERS = ["groq", "gemini", "openrouter", "nvidia", "cloudflare"]
PROVIDER_ENV = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
    "cloudflare": "CLOUDFLARE_API_TOKEN",
    "tavily": "TAVILY_API_KEY",
    "ocrspace": "OCRSPACE_API_KEY",
    "elevenlabs": "ELEVENLABS_API_KEY",
}


async def call_openai_style(url, k, model, messages):
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(
            url,
            headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json"},
            json={"model": model, "messages": messages},
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


async def call_provider(name, k, messages, model):
    if name == "groq":
        return await call_openai_style(
            "https://api.groq.com/openai/v1/chat/completions",
            k,
            model or "llama-3.3-70b-versatile",
            messages,
        )
    if name == "openrouter":
        return await call_openai_style(
            "https://openrouter.ai/api/v1/chat/completions",
            k,
            model or "openrouter/free",
            messages,
        )
    if name == "mistral":
        return await call_openai_style(
            "https://api.mistral.ai/v1/chat/completions",
            k,
            model or "mistral-small-latest",
            messages,
        )
    if name == "nvidia":
        return await call_openai_style(
            "https://integrate.api.nvidia.com/v1/chat/completions",
            k,
            model or "minimaxai/minimax-m3.1-flash",
            messages,
        )
    if name == "cloudflare":
        acc = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        if not acc or acc == "PENDING":
            raise ValueError("cloudflare account id not configured")
        m = model or "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(
                f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{m}",
                headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json"},
                json={"messages": messages},
            )
            r.raise_for_status()
            return r.json()["result"]["response"]
    if name == "gemini":
        # تدوير نماذج Gemini داخل الفرع نفسه (حل جذري لتعثّر نموذج واحد تحت الضغط):
        # يُجرَّب النموذج المطلوب أو قائمة النماذج الحية بالترتيب قبل الاستسلام للسلسلة.
        models = [model] if model else [
            "gemini-3-flash-preview",
            "gemini-flash-latest",
            "gemini-flash-lite-latest",
            "gemini-pro-latest",
        ]
        text = "\n".join(
            f"{mm.get('role', 'user')}: {mm.get('content', '')}" for mm in messages
        )
        last_err = None
        async with httpx.AsyncClient(timeout=60) as c:
            for m in models:
                try:
                    r = await c.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={k}",
                        json={"contents": [{"parts": [{"text": text}]}]},
                    )
                    r.raise_for_status()
                    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
                except Exception as e:  # نموذج متعثّر — جرّب التالي
                    last_err = e
        raise last_err if last_err else ValueError("gemini: no model tried")
    raise ValueError("unknown provider")


# ---------------------------------------------------------------------------
# Worker transport fallbacks (owner's order 2026-12-05): the apps normally
# call the Cloudflare Workers directly, but some networks cannot resolve
# *.workers.dev at all. These routes are PURE PASS-THROUGH proxies to the
# SAME Workers:
#   /api/bridge/* -> https://studio-bridge.jalyazidiie.workers.dev/*
#   /api/router/* -> https://freellmapi-router.jalyazidiie.workers.dev/*
#   /api/tester/* -> https://provider-tester.jalyazidiie.workers.dev/*
# Method, query string, body and the auth headers are forwarded exactly as
# received — nothing is injected, checked or stored here.
# CORS preflight is answered by the CORSMiddleware above (allow *).
BRIDGE_BASE = "https://studio-bridge.jalyazidiie.workers.dev"
# Gate (2026-12-07): /api/bridge/* requires one of the ecosystem entry keys.
BRIDGE_ENTRY_KEYS = {'application/json', 'yazidi-edit-2026'}
ROUTER_BASE = "https://freellmapi-router.jalyazidiie.workers.dev"
TESTER_BASE = "https://provider-tester.jalyazidiie.workers.dev"
FCM_BASE = "https://studio-fcm.jalyazidiie.workers.dev"
PROXY_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]


# --- Bridge GET cache (2026-12-05 emergency) -------------------------------
# Every app/hook polls GET /api/bridge/entries every 5-15s; each poll used
# to hit the Durable Object and re-read ALL rows, exhausting the free
# 5M row-reads/day quota. A 10s TTL cache + single-flight collapses all
# pollers into at most one upstream read per TTL per instance. Mutations
# invalidate immediately; on upstream error a stale copy is served if held.
BRIDGE_CACHE_TTL = 10.0
_bridge_cache = {}          # key -> (expires_at, status, content, media_type)
_bridge_locks = {}          # key -> asyncio.Lock (single-flight)


def _bridge_cache_key(req: Request, path: str) -> str:
    # Auth headers are part of the key (hashed, never stored raw) so a
    # response fetched with one key is never served to another caller.
    auth = (req.headers.get("X-Entry-Key", "") + "|" + req.headers.get("X-Owner-Key", ""))
    digest = hashlib.sha256(auth.encode()).hexdigest()[:16]
    return f"{path}?{req.url.query}#{digest}"


async def _passthrough(req: Request, base: str, path: str, forward_headers):
    url = f"{base}/{path}" if path else base
    if req.url.query:
        url += "?" + req.url.query
    headers = {}
    for h in forward_headers:
        v = req.headers.get(h)
        if v:
            headers[h] = v
    body = await req.body()
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.request(req.method, url, headers=headers, content=body)
    return Response(
        content=r.content,
        status_code=r.status_code,
        media_type=r.headers.get("content-type", "application/json"),
    )


@app.api_route("/api/bridge/{path:path}", methods=PROXY_METHODS)
@app.api_route("/api/bridge", methods=PROXY_METHODS)
async def bridge_proxy(req: Request, path: str = ""):
    if req.headers.get("X-Entry-Key", "") not in BRIDGE_ENTRY_KEYS:
        return Response(content="{\"ok\":false,\"error\":\"unauthorized\"}", status_code=401, media_type="application/json")
    headers = ("X-Entry-Key", "X-Owner-Key", "Content-Type")
    cacheable = req.method == "GET" and path in ("entries", "events")
    if not cacheable:
        resp = await _passthrough(req, BRIDGE_BASE, path, headers)
        if req.method in ("POST", "PUT", "DELETE") and resp.status_code < 300:
            _bridge_cache.clear()  # next poll sees the mutation at once
        return resp
    ckey = _bridge_cache_key(req, path)
    now = time.monotonic()
    hit = _bridge_cache.get(ckey)
    if hit and hit[0] > now:
        return Response(content=hit[2], status_code=hit[1], media_type=hit[3])
    lock = _bridge_locks.setdefault(ckey, asyncio.Lock())
    async with lock:  # single-flight: concurrent pollers share one fetch
        hit = _bridge_cache.get(ckey)
        if hit and hit[0] > time.monotonic():
            return Response(content=hit[2], status_code=hit[1], media_type=hit[3])
        try:
            resp = await _passthrough(req, BRIDGE_BASE, path, headers)
        except Exception:
            if hit:  # stale-on-error beats a hard failure for pollers
                return Response(content=hit[2], status_code=hit[1], media_type=hit[3])
            raise
        if resp.status_code == 200:
            _bridge_cache[ckey] = (
                time.monotonic() + BRIDGE_CACHE_TTL,
                resp.status_code,
                resp.body,
                resp.media_type or "application/json",
            )
        elif hit and resp.status_code >= 500:
            return Response(content=hit[2], status_code=hit[1], media_type=hit[3])
        return resp


@app.api_route("/api/router/{path:path}", methods=PROXY_METHODS)
@app.api_route("/api/router", methods=PROXY_METHODS)
async def router_proxy(req: Request, path: str = ""):
    return await _passthrough(
        req, ROUTER_BASE, path, ("Authorization", "Content-Type")
    )


@app.api_route("/api/tester/{path:path}", methods=PROXY_METHODS)
@app.api_route("/api/tester", methods=PROXY_METHODS)
async def tester_proxy(req: Request, path: str = ""):
    return await _passthrough(
        req,
        TESTER_BASE,
        path,
        ("Authorization", "X-Entry-Key", "X-Owner-Key", "Content-Type"),
    )


@app.api_route("/api/fcm/{path:path}", methods=PROXY_METHODS)
@app.api_route("/api/fcm", methods=PROXY_METHODS)
async def fcm_proxy(req: Request, path: str = ""):
    return await _passthrough(
        req,
        FCM_BASE,
        path,
        ("X-Entry-Key", "X-Owner-Key", "Content-Type"),
    )


@app.get("/")
async def root():
    configured = [n for n, env in PROVIDER_ENV.items() if keys_for(env)]
    accounts = {n: len(keys_for(env)) for n, env in PROVIDER_ENV.items() if keys_for(env)}
    auth_set = os.environ.get("BROKER_PASS_HASH", "").strip() not in ("", "PENDING")
    return {
        "service": "studio-broker",
        "ok": True,
        "auth_configured": auth_set,
        "providers_configured": configured,
        "provider_accounts": accounts,
    }


@app.post("/probe")
async def probe(req: Request):
    """Strict single-provider test for the mini tester app: calls exactly the
    requested provider with its stored account keys — no fallback — and
    returns the real outcome + a sample of the reply."""
    body = await req.json()
    auth = authorized(body.get("password", ""), body.get("agent_key", ""))
    if auth is None:
        return JSONResponse({"error": "broker auth not configured"}, status_code=503)
    if not auth:
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    provider = body.get("provider")
    if provider not in CHAT_PROVIDERS:
        return JSONResponse({"error": "unknown provider"}, status_code=400)
    keys = keys_for(PROVIDER_ENV[provider])
    if not keys:
        return JSONResponse({"ok": False, "provider": provider, "status": 0, "error": "no key configured"})
    last_error = ""
    for k in keys:
        try:
            reply = await call_provider(provider, k, [{"role": "user", "content": "Reply with exactly: OK"}], None)
            return JSONResponse({"ok": True, "provider": provider, "status": 200, "sample": (reply or "")[:160]})
        except Exception as e:  # noqa: BLE001 - the tester needs the real reason
            last_error = (type(e).__name__ + ": " + str(e))[:220]
    return JSONResponse({"ok": False, "provider": provider, "status": 0, "error": last_error})


@app.post("/chat")
async def chat(req: Request):
    body = await req.json()
    auth = authorized(body.get("password", ""), body.get("agent_key", ""))
    if auth is None:
        return JSONResponse({"error": "broker auth not configured"}, status_code=503)
    if not auth:
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    messages = body.get("messages") or []
    if not messages:
        return JSONResponse({"error": "no messages"}, status_code=400)
    order = []
    if body.get("provider") in CHAT_PROVIDERS:
        order.append(body["provider"])
    order += [p for p in CHAT_PROVIDERS if p not in order]
    errors = []
    for p in order:
        for idx, k in enumerate(keys_for(PROVIDER_ENV[p])):
            try:
                reply = await call_provider(p, k, messages, body.get("model"))
                return {"reply": reply, "provider": p, "account": idx + 1}
            except Exception as e:  # noqa: BLE001 - report provider/account only
                errors.append(f"{p}#{idx + 1}: {type(e).__name__}")
    return JSONResponse(
        {"error": "all providers failed", "details": errors}, status_code=502
    )


@app.post("/tts")
async def tts(req: Request):
    body = await req.json()
    auth = authorized(body.get("password", ""), body.get("agent_key", ""))
    if auth is None:
        return JSONResponse({"error": "broker auth not configured"}, status_code=503)
    if not auth:
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    ks = keys_for("ELEVENLABS_API_KEY")
    if not ks:
        return JSONResponse({"error": "elevenlabs not configured"}, status_code=503)
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "no text"}, status_code=400)
    voice = body.get("voice_id") or "pNInz6obpgDQGcFmaJgB"
    last_status = 0
    for k in ks:
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
                headers={"xi-api-key": k, "Content-Type": "application/json"},
                json={"text": text, "model_id": "eleven_multilingual_v2"},
            )
            if r.status_code == 200:
                return {"audio_b64": base64.b64encode(r.content).decode()}
            last_status = r.status_code
            if r.status_code not in (401, 403, 429):
                break
    return JSONResponse({"error": f"elevenlabs {last_status}"}, status_code=502)
