import json, os, urllib.request
key = os.environ["OPENROUTER_API_KEY"]
import collect
probes, _ = collect.prompts(5, 0)
for pid, p in enumerate(probes):
    body = {"model": "meta-llama/llama-3.1-8b-instruct", "messages": [{"role": "user", "content": p}], "temperature": 0,
            "max_tokens": 40, "logprobs": True, "top_logprobs": 5, "provider": {"order": ["CoreWeave"], "allow_fallbacks": False}}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=120).read())
    c = r["choices"][0]
    toks = [t["token"] for t in (c.get("logprobs") or {}).get("content") or []]
    print(f"--- prompt {pid}: {p[:60]!r}")
    print("REPLY TEXT    :", repr(c["message"]["content"][:110]))
    print("LOGPROB TOKENS:", repr("".join(toks)[:110]))
    print("provider:", r.get("provider"), "| first tokens:", toks[:4])
