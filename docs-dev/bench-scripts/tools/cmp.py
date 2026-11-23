import re,sys,statistics
txt=open(sys.argv[1]).read().split('\n')
res={}  # topic -> {side: {case: us}}
topic=None; side=None
for l in txt:
    if l.startswith('### ') and 'BASE' not in l: topic=l[4:].strip(); continue
    m=re.match(r'-- perf (\S+) (\S+) (branch|base)',l)
    if m: side=m.group(3); continue
    m=re.match(r'^(\S+\(.*\)):\s+(\d+) runs -\s+([\d.]+) us/run',l)
    if m and topic and side:
        res.setdefault(topic,{}).setdefault(side,{})[m.group(1)]=float(m.group(3))
tests={}
t2=None
for l in txt:
    if l.startswith('### ') and 'BASE' not in l: t2=l[4:].strip()
    m=re.match(r'\s+(\d+)/(\d+) tests passed',l)
    if m and t2: tests.setdefault(t2,[]).append(m.group(0).strip())
    if 'FAIL' in l and t2: tests.setdefault(t2,[]).append('FAIL:'+l[:80])
for t in tests:
    print('##',t,'tests:',tests[t])
    r=res.get(t)
    if not r or 'base' not in r or 'branch' not in r: continue
    ratios=[]; rows=[]
    for c,b in r['branch'].items():
        if c in r['base']:
            ratios.append(r['base'][c]/b); rows.append((r['base'][c]/b,c,r['base'][c],b))
    if not ratios: continue
    print('   cases',len(ratios),'geomean speedup %.3f'%statistics.geometric_mean(ratios),'min %.2f max %.2f'%(min(ratios),max(ratios)))
    rows.sort()
    for x in rows[:3]+rows[-3:]:
        print('   %.2fx  base %.1f -> %.1f us  %s'%(x[0],x[2],x[3],x[1][:110]))
