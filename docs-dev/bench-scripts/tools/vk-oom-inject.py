#!/usr/bin/env python3
# DEV ONLY, never commit: fault injection for the Vulkan backend. Usage: vk-oom-inject.py <repo-root>   (git checkout the two files to undo)
# GGML_VK_FAIL_ALLOC_NTH=N makes the Nth device-buffer allocation made INSIDE ggml_backend_vk_graph_compute throw
# vk::OutOfDeviceMemoryError exactly once (the on-demand scratch buffers prealloc_x/y/split_k/add_rms_partials).
# Needs the vulkan-oom-alloc-failed topic (graph_compute wrapper with try/catch).
import sys,re,os
root=sys.argv[1]
pb=os.path.join(root,"ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp"); pv=os.path.join(root,"ggml/src/ggml-vulkan/ggml-vulkan.cpp")
s=open(pb).read()
m=re.search(r"\nvk_buffer ggml_vk_create_buffer_device\(vk_device ?& device, size_t size\) \{\n",s)
if not m: sys.exit("ggml_vk_create_buffer_device not found in ggml-vulkan-buffers.cpp")
decl="""
// DEV ONLY fault injection (docs-dev/bench-scripts/tools/vk-oom-inject.py)
thread_local bool g_vk_in_compute = false;
static bool ggml_vk_inject_oom() {
    static const int nth = getenv("GGML_VK_FAIL_ALLOC_NTH") ? atoi(getenv("GGML_VK_FAIL_ALLOC_NTH")) : 0;
    static int cnt = 0;
    return nth > 0 && g_vk_in_compute && ++cnt == nth;
}
"""
s=s[:m.start()]+decl+s[m.start():]
m=re.search(r"\nvk_buffer ggml_vk_create_buffer_device\(vk_device ?& device, size_t size\) \{\n",s)
s=s[:m.end()]+'    if (ggml_vk_inject_oom()) { throw vk::OutOfDeviceMemoryError("injected out of device memory"); }\n'+s[m.end():]
open(pb,"w").write(s)
v=open(pv).read()
a="    try {\n        return ggml_backend_vk_graph_compute_impl(backend, cgraph);\n"
assert a in v, "run this on the vulkan-oom-alloc-failed topic (graph_compute wrapper)"
v=v.replace("static ggml_status ggml_backend_vk_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph);\n","static ggml_status ggml_backend_vk_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph);\nextern thread_local bool g_vk_in_compute;\n",1)
v=v.replace(a,"    struct in_compute_guard { in_compute_guard() { g_vk_in_compute = true; } ~in_compute_guard() { g_vk_in_compute = false; } } guard;\n"+a,1)
open(pv,"w").write(v); print("injected")
