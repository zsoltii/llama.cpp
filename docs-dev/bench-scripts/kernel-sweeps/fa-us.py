import re,sys
for l in sys.stdin:
    if "FLASH_ATTN_EXT(" not in l: continue
    g=lambda k: (re.search(k+r"=([^,)]+)",l) or [None,"?"])[1]
    us=re.search(r"([\d.]+) us/run",l)
    print("hsk=%s nh=%s gqa=%s kv=%s nb=%s %s: %s us"%(g("hsk"),g("nh"),re.search(r"nr23=\[(\d+)",l).group(1),g("kv"),g("nb"),g("type_K"),us.group(1) if us else "?"))
