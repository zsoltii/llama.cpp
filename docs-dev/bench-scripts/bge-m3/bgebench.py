#!/usr/bin/env python3
# bgebench.py URL MODE CLIENTS SECONDS: bge-m3 embedding server load test
#   MODE query: one short question per request; index: 16 chunks of ~500 tokens per request
# prints requests/s, texts/s, p50/p95 latency, and whether the responses carry a sparse part
import json, sys, threading, time, urllib.request, random

url, mode, nclients, seconds = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
R = "/home/zsoltii/IdeaProjects/llama.cpp/docs-dev/llama-server-perf/testdata/"
text = open(R + "alaptorveny-2011.txt").read() + "\n\n" + open(R + "seed-hu.txt").read()
paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]
words = text.split()
# ~500-token chunks: about 330 Hungarian words
chunks = [" ".join(words[i:i + 330]) for i in range(0, len(words) - 330, 330)]
questions = [" ".join(p.split()[:12]) + "?" for p in paras]

lat, ntexts, nreq, sparse_seen = [], [0], [0], [False]
lock = threading.Lock()
stop = time.time() + seconds


def worker(seed):
    rnd = random.Random(seed)
    while time.time() < stop:
        if mode == "query":
            content = [rnd.choice(questions)]
        else:
            i = rnd.randrange(0, len(chunks) - 16)
            content = chunks[i:i + 16]
        req = urllib.request.Request(url + "/embeddings", json.dumps({"content": content}).encode(),
                                     {"Content-Type": "application/json"})
        t0 = time.time()
        r = json.load(urllib.request.urlopen(req, timeout=600))
        dt = time.time() - t0
        with lock:
            lat.append(dt)
            nreq[0] += 1
            ntexts[0] += len(content)
            if isinstance(r, list) and r and "sparse" in r[0]:
                sparse_seen[0] = True


t_start = time.time()
th = [threading.Thread(target=worker, args=(s,)) for s in range(nclients)]
for t in th:
    t.start()
for t in th:
    t.join()
el = time.time() - t_start
lat.sort()
p = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] * 1000
print(f"{mode:5s} clients {nclients:3d}: {nreq[0]/el:7.1f} req/s {ntexts[0]/el:7.1f} texts/s "
      f"p50 {p(0.5):6.0f} ms p95 {p(0.95):6.0f} ms sparse={sparse_seen[0]}")
