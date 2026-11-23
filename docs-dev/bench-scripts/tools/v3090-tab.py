import re,collections,sys
log=sys.argv[1] if len(sys.argv)>1 else '/home/zsoltii/llama-bench-results/v3090-perf.log'
res=collections.OrderedDict(); mic=collections.OrderedDict(); cur=None; micl=None
for l in open(log):
    l=l.rstrip('\n')
    m=re.match(r'### mic (\S+)(?: split=(\d))?$',l)
    if m: micl=m.group(1)+('/s'+m.group(2) if m.group(2) else ''); cur=None; continue
    m=re.match(r'### (.*?)(?: :: .*)?$',l)
    if m and not l.startswith('####'):
        lab=m.group(1); cur=(lab.split(' ',1)[0], lab.split(' ',1)[1] if ' ' in lab else ''); micl=None; continue
    m=re.search(r'\| (pp\d+|tg\d+)( @ d\d+)? \| ([\d.]+) ±',l)
    if m and cur: res.setdefault((cur[1],m.group(1)+(m.group(2) or '')),collections.OrderedDict())[cur[0]]=float(m.group(3)); continue
    m=re.search(r'hsk=(\d+),hsv=\d+,nh=(\d+),nr23=\[(\d+),1\],kv=(\d+),nb=(\d+),mask=1 K=(\S+) : \d+ runs - ([\d.]+) us',l)
    if m and micl: mic.setdefault((m.group(1),'g'+m.group(3),'kv'+m.group(4),'nb'+m.group(5),m.group(6)),collections.OrderedDict())[micl]=float(m.group(7))
def pct(x,b): return '%7.2f (%+4.0f%%)'%(x,100*(x/b-1)) if b else '%7.2f'%x
print("MODEL (t/s; higher better)")
for (cfg,test),v in res.items():
    b=v.get('base')
    print('%-46s %-16s '%(cfg[:46],test)+' | '.join('%s %s'%(k[:14], pct(x,b) if k!='base' else '%7.2f'%x) for k,x in v.items()))
print("\nMICRO (us; lower better)")
for k,v in mic.items():
    b=v.get('base')
    print('%-40s '%(' '.join(k))+' | '.join('%s %8.0f%s'%(a[:12],x,(' (%+.0f%%)'%(100*(x/b-1)) if b and a!='base' else '')) for a,x in v.items()))
