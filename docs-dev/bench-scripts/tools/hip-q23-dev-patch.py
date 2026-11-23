#!/usr/bin/env python3
# DEV ONLY, never commit: lets the RDNA2 q2_K/q3_K MMQ-vs-hipBLAS rule be forced at run time to measure the crossover.
# Usage: hip-q23-dev-patch.py <repo-root>   (git checkout ggml/src/ggml-cuda/mmq.cu to undo)
# GGML_HIP_Q23_MODE=1 forces the dp4a MMQ path, =2 forces dequantization + hipBLAS, unset = the committed thresholds
# (q2_K: ne11 >= 256 -> hipBLAS, q3_K: ne11 >= 1024 -> hipBLAS).
import sys,os
p=os.path.join(sys.argv[1],"ggml/src/ggml-cuda/mmq.cu"); s=open(p).read()
old="""        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 < 256;
            case GGML_TYPE_Q3_K:
                return ne11 < 1024;
            default:
                break;
        }"""
new="""        static const int q23_mode = getenv("GGML_HIP_Q23_MODE") ? atoi(getenv("GGML_HIP_Q23_MODE")) : 0;
        switch (type) {
            case GGML_TYPE_Q2_K:
                return q23_mode == 1 ? true : q23_mode == 2 ? false : ne11 < 256;
            case GGML_TYPE_Q3_K:
                return q23_mode == 1 ? true : q23_mode == 2 ? false : ne11 < 1024;
            default:
                break;
        }"""
assert old in s; open(p,"w").write(s.replace(old,new)); print("patched")
