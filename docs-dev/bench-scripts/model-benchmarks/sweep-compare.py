#!/usr/bin/env python3
"""sweep-compare.py NEW.txt OLD.txt [OLD2.txt ...]: change of the f16/ub 2048 rows of a bestsweep-style file against older sweeps.
Lines: '<name> <backend> kv=f16 ub=2048 pp=.. tg=.. tg@16k=..'. The newest old value wins when several old files have the model."""
import re, sys

def load(path):
    d = {}
    for l in open(path):
        m = re.match(r'(\S+) (cuda|vk) kv=f16 ub=2048 (.*)', l)
        if not m:
            continue
        vals = dict(kv.split('=') for kv in m.group(3).split() if '=' in kv)
        try:
            d[(m.group(1), m.group(2))] = {k: float(v) for k, v in vals.items()}
        except ValueError:
            pass
    return d

new = load(sys.argv[1])
old = {}
for p in sys.argv[2:]:
    old.update(load(p))
print(f"{'model':48} {'bk':4} {'pp':>8} {'tg':>8} {'pp@16k':>8} {'tg@16k':>8}   (new vs old, %)")
for (n, bk), v in sorted(new.items(), key=lambda x: (x[0][1], x[0][0])):
    o = old.get((n, bk))
    if not o:
        print(f"{n:48} {bk:4} no old value")
        continue
    cells = []
    for k in ('pp', 'tg', 'pp@16k', 'tg@16k'):
        cells.append(f"{100*(v[k]/o[k]-1):+7.1f}%" if k in v and k in o and o[k] else "      -")
    print(f"{n:48} {bk:4} " + ' '.join(cells) + f"   pp {o.get('pp',0):.0f}->{v.get('pp',0):.0f}  tg {o.get('tg',0):.0f}->{v.get('tg',0):.0f}")
