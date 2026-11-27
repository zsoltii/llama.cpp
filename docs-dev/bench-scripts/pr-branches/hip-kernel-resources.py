#!/usr/bin/env python3
# hip-kernel-resources.py FATBIN OUT.json: per-kernel VGPR / SGPR / spill / scratch of the gfx1030 code objects of libggml-hip.so.
# Extract the fat binary first:  llvm-objcopy --dump-section .hip_fatbin=fatbin.bin libggml-hip.so.1.0.0 /dev/null
# (llvm-objcopy and llvm-readelf from /usr/lib64/rocm/llvm/bin). The script walks the concatenated clang offload bundles, runs
# llvm-readelf --notes on every gfx1030 code object and writes [name, vgpr, sgpr, vgpr_spill, sgpr_spill, scratch, lds, wave] rows.
# 2026-11-27 result on the merged build: only flash_attn_ext_vec (hd 256, q4_0/q4_1/iq4_nl-like types), flash_attn_tile hd64 and
# a few mul_mat_q (q2_K ID) instantiations spill; the q4_K/q5_K/q6_K MMQ tiles use up to 255 VGPRs (J 64) without spills.
import struct,subprocess,sys,re,os
L='/usr/lib64/rocm/llvm/bin/llvm-readelf'
d=open(sys.argv[1],'rb').read()
pos=0;out=[];n=0
while True:
    i=d.find(b'__CLANG_OFFLOAD_BUNDLE__',pos)
    if i<0: break
    num=struct.unpack_from('<Q',d,i+24)[0]; p=i+32; end=i+32
    for _ in range(num):
        off,size,idl=struct.unpack_from('<QQQ',d,p); p+=24
        ident=d[p:p+idl].decode(); p+=idl
        end=max(end,i+off+size)
        if 'gfx1030' in ident and size>0:
            open('/tmp/kres.co','wb').write(d[i+off:i+off+size])
            txt=subprocess.run([L,'--notes','/tmp/kres.co'],capture_output=True,text=True).stdout
            m=re.search(r'---\n(.*?)\.\.\.',txt,re.S)
            if not m: continue
            for blk in m.group(1).split('\n  - .args:')[1:]:
                g=lambda key: (lambda r: int(r.group(1)) if r else 0)(re.search(r'\n    '+re.escape(key)+r':\s+(\d+)',blk))
                nm=re.search(r'\n    \.name:\s+(\S+)',blk)
                out.append((nm.group(1) if nm else '?',g('.vgpr_count'),g('.sgpr_count'),g('.vgpr_spill_count'),g('.sgpr_spill_count'),g('.private_segment_fixed_size'),g('.group_segment_fixed_size'),g('.wavefront_size')))
    pos=max(end,i+1); n+=1
print('bundles',n,'kernels',len(out),file=sys.stderr)
import json
json.dump(out,open(sys.argv[2],'w'))
