import sys,re,collections
d=collections.OrderedDict(); cur=None
for l in open(sys.argv[1]):
    l=l.strip()
    if l.startswith('### '): cur=l[4:]; continue
    if cur and '|' in l:
        f=[x.strip() for x in l.split('|')]
        m=re.match(r'([\d.]+)',f[-2] if f[-1]=='' else f[-1])
        nums=[x for x in f if re.match(r'^[\d.]+ ±',x)]
        name=[x for x in f if re.match(r'^(pp|tg)\d+',x)]
        if nums and name: d[(cur,name[0])]=float(nums[0].split()[0])
import re
keys=set(k[0] for k in d)
for k in d:
    c=k[0]
    if ' base ' in c or c.startswith('hip base'):
        o=c.replace(' base ',' comb ' if 'vk' in c else ' branch ').replace('hip base','hip branch')
        if (o,k[1]) in d: print(f"{c.replace(' base','')[:46]:46} {k[1]:18} {d[k]:8.2f} -> {d[(o,k[1])]:8.2f}  {100*(d[(o,k[1])]/d[k]-1):+5.1f}%")
