#!/usr/bin/env python3
# cancelfuzz.py PORT ROUNDS: cancel / continue cycles with random cancel points and prompt sizes, report server errors
import json, random, sys, time, urllib.request, http.client
port, rounds = int(sys.argv[1]), int(sys.argv[2])
R = "/home/zsoltii/IdeaProjects/llama.cpp/docs-dev/llama-server-perf/"
seed = open(R + "testdata/seed-hu.txt").read()
rnd = random.Random(7)

def post_stream_cancel(prompt, n_keep):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    conn.request("POST", "/completion", json.dumps({"prompt": prompt, "n_predict": 3000, "stream": True, "cache_prompt": True, "seed": rnd.randrange(1000)}).encode(), {"Content-Type": "application/json"})
    r = conn.getresponse(); text, n = "", 0
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data:"): continue
        d = json.loads(line[5:]); text += d.get("content", ""); n += 1
        if n >= n_keep: break
    conn.close()
    return text

def complete(prompt, n):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps({"prompt": prompt, "n_predict": n, "cache_prompt": True, "seed": 1}).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=1800))
    except Exception as e:
        return {"error": str(e)}

prompt = seed[:12000] + "\n\nContinue the story:\n"
for i in range(rounds):
    keep = rnd.choice([1, 2, 3, 5, 8, 13, 50, 120, 400, 900])
    text = post_stream_cancel(prompt, keep)
    time.sleep(rnd.choice([0.0, 0.2, 1.0]))
    add = seed[len(prompt):len(prompt) + rnd.choice([0, 300, 3000, 20000])]
    new = prompt + text.rstrip(" ")[:-rnd.choice([0, 1, 3])] + add
    r = complete(new, rnd.choice([1, 2, 5, 40]))
    ok = "content" in r and "error" not in r
    print(f"round {i:2d} keep {keep:4d} new_chars {len(new)-len(prompt):6d} -> {'ok' if ok else 'FAIL ' + str(r)[:160]}", flush=True)
    prompt = new + (r.get("content") or "")
