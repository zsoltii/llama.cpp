#!/usr/bin/env python3
# cancelrepro.py PORT: reproduce "inconsistent sequence positions" after a cancelled MTP generation
# 1. stream a completion of prompt A (~6k tokens), disconnect after N tokens
# 2. send prompt A + the received text + a large extra text (cache_prompt: the prefix is reused)
import json, sys, time, urllib.request, http.client

port = int(sys.argv[1])
n_cancel = int(sys.argv[2]) if len(sys.argv) > 2 else 400
R = "/home/zsoltii/IdeaProjects/llama.cpp/docs-dev/llama-server-perf/"
seed = open(R + "testdata/seed-hu.txt").read()
wiki = open(R + "bench/corpus/long-wiki.txt").read()
A = seed[:20000] + "\n\nContinue the story:\n"
extra = seed[20000:20000 + 160000]


def stream_cancel(prompt, n_keep):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    body = json.dumps({"prompt": prompt, "n_predict": 3000, "stream": True, "cache_prompt": True, "seed": 1}).encode()
    conn.request("POST", "/completion", body, {"Content-Type": "application/json"})
    r = conn.getresponse()
    text, n = "", 0
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:"):
            continue
        d = json.loads(line[5:])
        text += d.get("content", "")
        n += 1
        if n >= n_keep:
            break
    conn.close()  # cancels the task
    return text, n


def complete(prompt, n):
    body = json.dumps({"prompt": prompt, "n_predict": n, "cache_prompt": True, "seed": 1}).encode()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"}), timeout=1200))
    return r


text, n = stream_cancel(A, n_cancel)
print(f"first request cancelled after {n} chunks, {len(text)} chars", flush=True)
time.sleep(1.0)
t0 = time.time()
r = complete(A + text + "\n\n" + extra, 64)
t = r.get("timings", {})
print(f"second request: {time.time() - t0:.1f} s, prompt_n {t.get('prompt_n')}, cache_n {t.get('cache_n')}, predicted {t.get('predicted_n')}, stop {r.get('stop_type')}", flush=True)
print(("OK" if r.get("content") else "EMPTY/ERROR: " + str(r)[:300]), flush=True)
