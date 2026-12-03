"""Studio Broker — الوسيط الخاص لتطبيق «مركز قيادة الوكلاء واستوديو المحتوى».

Keys live ONLY as secret environment variables on this service.
The app sends the owner's sign-in password with each request; the broker
compares its SHA-256 hash against BROKER_PASS_HASH and calls the provider.
The app never sees any provider key.
"""
import base64
import hashlib
import os

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="studio-broker")


def key(name):
    v = os.environ.get(name, "").strip()
    return v if v and v != "PENDING" else ""


def authorized(password):
    """True/False, or None when the broker password is not configured yet."""
    want = os.environ.get("BROKER_PASS_HASH", "").strip().lower()
    if not want or want == "pending":
        return None
    if not password:
        return False
    return hashlib.sha256(password.encode()).hexdigest() == want


CHAT_PROVIDERS = ["groq", "gemini", "openrouter", "mistral"]
PROVIDER_ENV = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "mistral": "MISTRAL_API_KEY",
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


async def call_provider(name, messages, model):
    if name == "groq":
        return await call_openai_style(
            "https://api.groq.com/openai/v1/chat/completions",
            key("GROQ_API_KEY"),
            model or "llama-3.3-70b-versatile",
            messages,
        )
    if name == "openrouter":
        return await call_openai_style(
            "https://openrouter.ai/api/v1/chat/completions",
            key("OPENROUTER_API_KEY"),
            model or "meta-llama/llama-3.3-70b-instruct:free",
            messages,
        )
    if name == "mistral":
        return await call_openai_style(
            "https://api.mistral.ai/v1/chat/completions",
            key("MISTRAL_API_KEY"),
            model or "mistral-small-latest",
            messages,
        )
    if name == "gemini":
        k = key("GEMINI_API_KEY")
        m = model or "gemini-2.0-flash"
        text = "\n".join(
            f"{mm.get('role', 'user')}: {mm.get('content', '')}" for mm in messages
        )
        async with httpx.AsyncClient(timeout=60) as c:
            r = await c.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={k}",
                json={"contents": [{"parts": [{"text": text}]}]},
            )
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise ValueError("unknown provider")


@app.get("/")
async def root():
    configured = [n for n, env in PROVIDER_ENV.items() if key(env)]
    auth_set = os.environ.get("BROKER_PASS_HASH", "").strip() not in ("", "PENDING")
    return {
        "service": "studio-broker",
        "ok": True,
        "auth_configured": auth_set,
        "providers_configured": configured,
    }


@app.post("/chat")
async def chat(req: Request):
    body = await req.json()
    auth = authorized(body.get("password", ""))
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
        if not key(PROVIDER_ENV[p]):
            continue
        try:
            reply = await call_provider(p, messages, body.get("model"))
            return {"reply": reply, "provider": p}
        except Exception as e:  # noqa: BLE001 - report provider name only
            errors.append(f"{p}: {type(e).__name__}")
    return JSONResponse(
        {"error": "all providers failed", "details": errors}, status_code=502
    )


@app.post("/tts")
async def tts(req: Request):
    body = await req.json()
    auth = authorized(body.get("password", ""))
    if auth is None:
        return JSONResponse({"error": "broker auth not configured"}, status_code=503)
    if not auth:
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    k = key("ELEVENLABS_API_KEY")
    if not k:
        return JSONResponse({"error": "elevenlabs not configured"}, status_code=503)
    text = (body.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "no text"}, status_code=400)
    voice = body.get("voice_id") or "pNInz6obpgDQGcFmaJgB"
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
            headers={"xi-api-key": k, "Content-Type": "application/json"},
            json={"text": text, "model_id": "eleven_multilingual_v2"},
        )
        if r.status_code != 200:
            return JSONResponse(
                {"error": f"elevenlabs {r.status_code}"}, status_code=502
            )
        return {"audio_b64": base64.b64encode(r.content).decode()}
