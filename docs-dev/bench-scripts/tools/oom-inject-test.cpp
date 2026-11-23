// oom-inject-test.cpp: does llama_decode survive a device OOM in the Vulkan backend's graph compute?
// Run with GGML_VK_FAIL_ALLOC_NTH=N (needs the injection patch tools/vk-oom-inject.patch): the Nth device buffer
// allocation made INSIDE graph_compute (the on-demand scratch buffers prealloc_x/y/split_k/...) throws
// vk::OutOfDeviceMemoryError once. With vulkan-oom-alloc-failed the first llama_decode must return a non-zero code
// (-2 = allocation failure), the process must stay alive and the SAME context must decode normally afterwards.
// Without the topic the exception terminates the process (abort).
// Build: g++ -O1 -I include -I ggml/include oom-inject-test.cpp -o oom-inject-test -L <build>/bin -lllama -lggml -lggml-base -Wl,-rpath,<build>/bin
// Usage: GGML_VK_FAIL_ALLOC_NTH=1 GGML_VK_VISIBLE_DEVICES=1 oom-inject-test model.gguf
#include "llama.h"
#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf\n", argv[0]); return 2; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 2; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 256; cp.n_ubatch = 256;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> toks(64);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = (llama_token) (1000 + 7 * i % (n_vocab / 2));
    int rc[3];
    for (int k = 0; k < 3; ++k) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch b = llama_batch_get_one(toks.data(), (int32_t) toks.size());
        rc[k] = llama_decode(ctx, b);
        printf("decode %d -> %d\n", k, rc[k]);
        fflush(stdout);
    }
    const bool ok = rc[0] != 0 && rc[1] == 0 && rc[2] == 0;
    printf("%s\n", ok ? "OOM-INJECT-PASS (first decode failed cleanly, context usable afterwards)" :
                         (rc[0] == 0 ? "OOM-INJECT-NOT-TRIGGERED (no allocation inside compute at that index)" : "OOM-INJECT-FAIL"));
    llama_free(ctx); llama_model_free(model);
    return ok ? 0 : 1;
}
