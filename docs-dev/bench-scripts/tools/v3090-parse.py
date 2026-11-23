import re,collections,sys
res=collections.OrderedDict(); mic=collections.OrderedDict(); cur=None; micl=None
for l in open('/home/zsoltii/llama-bench-results/v3090-perf.log'):
    m=re.match(r'### mic (\S+)(?: split=(\d))?',l)
    if m: micl=m.group(1)+(('/s'+m.group(2)) if m.group(2) else ''); cur=None; continue
    m=re.match(r'### (\S+(?: \S+)?) (\S+) :: (.*)$',l.rstrip())
    if m: cur=(m.group(1),m.group(2),m.group(3)); micl=None; continue
    m=re.match(r'### (.*)$',l.rstrip())
    if m and not l.startswith('####'): cur=(m.group(1),'',''); micl=None; continue
    m=re.search(r'\| (pp\d+|tg\d+)( @ d\d+)? \| ([\d.]+) ±',l)
    if m and cur:
        key=(cur[0] if cur[2] else cur[0], cur[1], cur[2], m.group(1)+(m.group(2) or ''))
        res[key]=float(m.group(3)); continue
    m=re.search(r'hsk=(\d+),hsv=\d+,nh=(\d+),nr23=\[(\d+),1\],kv=(\d+),nb=(\d+),mask=1 K=(\S+) : \d+ runs - ([\d.]+) us',l)
    if m and micl: mic.setdefault((m.group(1),'nh'+m.group(2),'g'+m.group(3),'kv'+m.group(4),'nb'+m.group(5),m.group(6)),{})[micl]=float(m.group(7))
import json
json.dump({'res':[[list(k),v] for k,v in res.items()],'mic':[[list(k),v] for k,v in mic.items()]},open('/home/zsoltii/llama-bench-results/v3090.json','w'))
print(len(res),len(mic))
labs=sorted({k[0] for k in res})
print(labs)
