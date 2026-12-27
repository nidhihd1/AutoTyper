"""Streaming AI providers and OS keychain storage."""
import json
import requests
try:
    import keyring
except ImportError:
    keyring = None

SERVICE = "ai_autotyper"
CLOUD = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/{}:streamGenerateContent?alt=sse",
    "openai": "https://api.openai.com/v1/chat/completions",
    "claude": "https://api.anthropic.com/v1/messages",
}


def load_key(provider):
    try:
        return keyring.get_password(SERVICE, provider) or ""
    except Exception:
        return ""


def save_key(provider, key):
    try:
        if key:
            keyring.set_password(SERVICE, provider, key)
        else:
            keyring.delete_password(SERVICE, provider)
    except Exception:
        pass  # no keychain available: the key stays in memory only


def stream_ai(provider, prompt, model, key, system, stop):
    """Yield reply text as it arrives from Gemini, OpenAI or Claude."""
    url, user = CLOUD[provider], [{"role": "user", "content": prompt}]
    if provider == "gemini":
        url, headers = url.format(model), {"x-goog-api-key": key}
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        if system:
            body["system_instruction"] = {"parts": [{"text": system}]}
    elif provider == "openai":
        headers = {"Authorization": f"Bearer {key}"}
        if system:
            user = [{"role": "system", "content": system}] + user
        body = {"model": model, "messages": user, "stream": True}
    else:
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        body = {"model": model, "max_tokens": 8192, "messages": user, "stream": True}
        if system:
            body["system"] = system
    with requests.post(url, json=body, headers=headers, stream=True, timeout=240) as r:
        if r.status_code != 200:
            raise RuntimeError(f"{provider} {r.status_code}: {r.text[:200]}")
        for raw in r.iter_lines():
            if stop.is_set():
                return
            line = raw.decode("utf-8")
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("type") == "error" or "error" in d and d["error"]:
                raise RuntimeError(f"{provider}: {d.get('error')}")
            if provider == "gemini":
                for c in d.get("candidates", [])[:1]:
                    for p in c.get("content", {}).get("parts", []):
                        if not p.get("thought"):
                            yield p.get("text", "")
            elif provider == "openai":
                for c in d.get("choices", [])[:1]:
                    yield c.get("delta", {}).get("content") or ""
            elif d.get("type") == "content_block_delta":
                yield d["delta"].get("text", "")