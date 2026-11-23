import re,sys
log=open('/home/zsoltii/llama-bench-results/b50-topics.log').read().split('\n')
top='base';cur=None;mic={};mod={};order=[]
for l in log:
    if l.startswith('== BASE'): top='base'
    m=re.match(r'== TOPIC (\S+)',l)
    if m: top=m.group(1).replace('vulkan-','')
    m=re.match(r'### micro (\S+) (\S+)',l)
    if m: cur=('micro',m.group(1)); continue
    m=re.match(r'### (\S+) (.*)$',l)
    if m: cur=('model',m.group(1),m.group(2)); continue
    if cur and cur[0]=='micro':
        m=re.match(r' (FLASH_ATTN_EXT|ADD|MUL)\((.*?)\): +\d+ runs - +([\d.]+) us/run',l)
        if m:
            k=m.group(1)+'('+re.sub(r',(mask|sinks|max_bias|logit_softcap|prec|permute|kv_view|v_is_view_of_k|n_kv_max|q_head_padding|mask_heads|perm1|src_overlap|nf)=[^,)]*(\[[^\]]*\])?','',m.group(2))+')'
            k=k.replace('type_K=','K=').replace('type_V=','V=')
            mic.setdefault(k,{})[top]=float(m.group(3))
            if top not in order: order.append(top)
    if cur and cur[0]=='model' and l.startswith('|'):
        c=[x.strip() for x in l.strip('|').split('|')]
        v=float(c[-1].split('±')[0])
        mod.setdefault((cur[2],c[-2]),{})[(cur[1],top)]=v
want=sys.argv[1:]  # topics to show vs base
print('MICRO us/run (lower is better)')
for k,v in mic.items():
    if 'base' not in v: continue
    cols=[t for t in want if t in v]
    if not cols: continue
    print(f"  {k[:95]:95s} base {v['base']:8.0f} "+' '.join(f"{t}:{v[t]:.0f}({(v[t]/v['base']-1)*100:+.0f}%)" for t in cols))
print('MODEL t/s')
for (cfg,test),v in mod.items():
    b=[x for (l,t),x in v.items() if t=='base']
    if not b: continue
    cols=[(t,x) for (l,t),x in v.items() if t in want]
    if cols: print(f"  {cfg[:34]:34s} {test:18s} base {b[0]:7.2f} "+' '.join(f"{t}:{x:.2f}({(x/b[0]-1)*100:+.0f}%)" for t,x in cols))
