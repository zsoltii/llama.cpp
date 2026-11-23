import re, sys, collections
blks = open(sys.argv[1], errors="replace").read().split("Vulkan Timings:")[1:][3:]
rx = re.compile(r"^(.*): (\d+) x ([\d.]+) us = ([\d.]+) us")
bpw = dict(iq4_xs=4.25, iq3_s=3.4375, iq3_xxs=3.0625, iq2_s=2.5625, q4_K=4.5, q5_K=5.5, q6_K=6.5625, q3_K=3.4375, q8_0=8.5, q5_0=5.5, f16=16, f32=32, mxfp4=4.25, q4_0=4.5)
cls = collections.Counter(); n_disp = 0; byts = 0; mv_t = 0
for b in blks:
    for l in b.splitlines():
        m = rx.match(l.strip())
        if not m: continue
        name, c, t = m.group(1), int(m.group(2)), float(m.group(4))
        n_disp += c
        mm = re.search(r"MUL_MAT(?:_ID)?_VEC (\w+) m=(\d+) n=(\d+) k=(\d+)(?: n_expert=(\d+))?", name)
        if mm and int(mm.group(2)) >= 1024:
            mv_t += t; byts += c * int(mm.group(2)) * int(mm.group(4)) * bpw.get(mm.group(1), 8) / 8 * (int(mm.group(3)) if mm.group(5) else 1)
            cls["big matvec"] += t
        elif t / c < 15: cls["small (<15us avg)"] += t
        else: cls["other"] += t
nb = len(blks)
for k, v in cls.items(): print(f"{k:20} {v/nb/1000:7.2f} ms")
print(f"dispatches/graph {n_disp/nb:.0f}; big matvec {byts/nb/1e6:.0f} MB at {byts/mv_t/1e3:.0f} GB/s")
