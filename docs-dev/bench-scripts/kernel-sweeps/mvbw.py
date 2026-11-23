import re,sys,subprocess
bpw={'iq4_xs':4.25,'iq4_nl':4.5,'iq3_s':3.4375,'iq3_xxs':3.0625,'iq2_s':2.5625,'iq2_xs':2.3125,'iq2_xxs':2.0625,'q4_K':4.5,'q5_K':5.5,'q6_K':6.5625,'q8_0':8.5,'q3_K':3.4375,'q2_K':2.625,'f16':16,'f32':32}
out=subprocess.run(['python3','docs-dev/llama-server-perf/bench/prof/vkprof.py',sys.argv[1],'decode1'],capture_output=True,text=True).stdout
# need full list: patch head limit
