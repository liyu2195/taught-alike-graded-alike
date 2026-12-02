"""(2026-11-23) Minimal clients for the Gemini and OpenAI APIs (plain HTTPS, keys from the environment only:
GEMINI_API_KEY, OPENAI_API_KEY; a key is sent in a header, never in a URL). One user message in, text and token counts out.
call(provider, model, text, max_tokens, think) -> dict(text, tin, tout, tth, finish, err)
  think: Gemini 2.5: an integer thinking budget (0 = off); Gemini 3 and 4: a thinking level ("minimal", "low", ...);
         OpenAI: a reasoning effort ("none", "minimal", "low", ...) or None to send no setting.
run_many(fn, items, workers) runs fn over items in threads and yields (item, result) as they finish."""
import os, json, time, random, urllib.request, urllib.error, concurrent.futures as cf
SAFETY = [{"category": c, "threshold": "BLOCK_NONE"} for c in ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")]
def _post(url, headers, body, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=dict(headers, **{"Content-Type": "application/json"}), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read().decode())
        except Exception: return e.code, {"error": {"message": str(e)}}
    except Exception as e:
        return 0, {"error": {"message": f"{type(e).__name__}: {e}"}}
def gemini(model, text, max_tokens, think, temperature=0, enum=None):
    gc = {"maxOutputTokens": max_tokens}
    if enum: gc["responseMimeType"] = "text/x.enum"; gc["responseSchema"] = {"type": "STRING", "enum": list(enum)}      # the answer must be one of these strings
    if temperature is not None: gc["temperature"] = temperature
    if isinstance(think, int): gc["thinkingConfig"] = {"thinkingBudget": think}
    elif isinstance(think, str): gc["thinkingConfig"] = {"thinkingLevel": think}
    body = {"contents": [{"role": "user", "parts": [{"text": text}]}], "generationConfig": gc, "safetySettings": SAFETY}
    st, d = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, body)
    if st != 200: return dict(text=None, tin=0, tout=0, tth=0, finish=None, err=f"{st}: {str(d.get('error', {}).get('message', d))[:300]}", status=st)
    u = d.get("usageMetadata", {}); c = (d.get("candidates") or [{}])[0]
    t = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
    return dict(text=t, tin=u.get("promptTokenCount", 0), tout=u.get("candidatesTokenCount", 0), tth=u.get("thoughtsTokenCount", 0), finish=c.get("finishReason") or (d.get("promptFeedback") or {}).get("blockReason"), err=None, status=200)
def openai(model, text, max_tokens, think, temperature=None, enum=None):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_completion_tokens": max_tokens}
    if enum: body["response_format"] = {"type": "json_schema", "json_schema": {"name": "choice", "strict": True, "schema": {"type": "object", "properties": {"choice": {"type": "string", "enum": list(enum)}}, "required": ["choice"], "additionalProperties": False}}}
    if think is not None: body["reasoning_effort"] = think
    if temperature is not None: body["temperature"] = temperature
    st, d = _post("https://api.openai.com/v1/chat/completions", {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}, body)
    if st != 200: return dict(text=None, tin=0, tout=0, tth=0, finish=None, err=f"{st}: {str(d.get('error', {}).get('message', d))[:300]}", status=st)
    u = d.get("usage", {}); c = (d.get("choices") or [{}])[0]
    return dict(text=(c.get("message") or {}).get("content"), tin=u.get("prompt_tokens", 0), tout=u.get("completion_tokens", 0), tth=(u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0), finish=c.get("finish_reason"), err=None, status=200)
def call(provider, model, text, max_tokens, think, tries=6, **kw):
    fn = gemini if provider == "gemini" else openai
    for k in range(tries):
        r = fn(model, text, max_tokens, think, **kw)
        if r["err"] is None or r["status"] in (400, 401, 403, 404): return r        # a request error will not get better by repeating it
        time.sleep(min(60, 2 ** k + random.random() * 2))
    return r
def run_many(fn, items, workers=12):
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for f in cf.as_completed(futs): yield futs[f], f.result()
