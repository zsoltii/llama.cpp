import re,sys,collections
blks=open(sys.argv[1],errors="replace").read().split("Vulkan Timings:")[1:]
line_re=re.compile(r"^(.*): (\d+) x ([\d.]+) us = ([\d.]+) us")
b=blks[int(sys.argv[2]) if len(sys.argv)>2 else -1]
ops=[]
for ln in b.splitlines():
    m=line_re.match(ln.strip())
    if m: ops.append((m.group(1),int(m.group(2)),float(m.group(4))))
tot=sum(o[2] for o in ops); print("total ms",tot/1000, "nops", sum(o[1] for o in ops))
for n,c,t in sorted(ops,key=lambda o:-o[2])[:int(sys.argv[3]) if len(sys.argv)>3 else 8]: print(f"{t/1000:8.2f} ms x{c:4d} {n[:170]}")
