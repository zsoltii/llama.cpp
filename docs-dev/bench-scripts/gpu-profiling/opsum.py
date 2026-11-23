# sum GGML_VK_PERF_LOGGER blocks per op over all graphs of one kind (decode: blocks without n>=16 matmuls)
import re, sys, collections
blks = open(sys.argv[1], errors="replace").read().split("Vulkan Timings:")[1:]
rx = re.compile(r"^(.*): (\d+) x ([\d.]+) us = ([\d.]+) us")
tot = collections.Counter(); cnt = collections.Counter(); nb = 0
for b in blks:
    ops = [rx.match(l.strip()) for l in b.splitlines()]
    ops = [m for m in ops if m]
    if not ops or any(int(n) >= 16 for n in re.findall(r" n=(\d+)", " ".join(m.group(1) for m in ops))): continue
    nb += 1
    for m in ops:
        tot[m.group(1)] += float(m.group(4)); cnt[m.group(1)] += int(m.group(2))
s = sum(tot.values())
print(f"graphs {nb}  per-graph total {s/nb:.0f} us")
for k, v in tot.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 25):
    print(f"{v/nb:8.1f} us {cnt[k]/nb:6.1f}x  {k}")
