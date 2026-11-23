import json, sys, glob, os
d = sys.argv[1]
rows = {}
for f in sorted(glob.glob(d + "/*.jsonl")):
    tag = os.path.basename(f)[:-6]
    for l in open(f):
        try: r = json.loads(l)
        except: continue
        t = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
        rows.setdefault(tag, {})[f"{t}d{r.get('n_depth',0)}"] = r["avg_ts"]
for tag, v in rows.items():
    print(f"{tag:28} " + "  ".join(f"{k}={x:.1f}" for k, x in v.items()))
