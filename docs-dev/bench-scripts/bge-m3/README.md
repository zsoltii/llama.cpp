# bge-m3 embedding

bge-m3 embedding benchmarks (see also `docs-dev/bge-m3/`): load tests for query/index shapes, kernel-swap A/B on CUDA, and encode-and-compare accuracy checks across backends.

## Embedding speed

| Script | What it is for / what it measures |
|---|---|
| `bgerun.sh` | bge-m3 dense/hybrid, CUDA/Vulkan, own vs upstream build: query (128 tokens) and index (32 x 512) load on the RTX 3090. |
| `bgecu.sh` | `bgecu.sh TAG LIB [MODEL]`: CUDA bge-m3 server with a given `libggml-cuda` swapped in (A/B of a CUDA kernel change on embeddings). |
| `bgebench.py` | `bgebench.py URL MODE CLIENTS SECONDS`: bge-m3 embedding server load test. MODE `query` = one short question per request, `index` = 16 chunks of ~500 tokens per request; prints requests/s, texts/s, p50/p95 latency and whether the sparse part is returned. |

## Embedding accuracy

| Script | What it is for / what it measures |
|---|---|
| `bgeacc.sh` | `bgeacc.sh TAG [env]`: encodes the Fundamental Law paragraphs with the hybrid bge-m3 on the CUDA build -> JSON (compare cosine similarity between builds). |
| `bgecmp.sh` | `bgecmp.sh TAG BIN DEV [args]`: encodes the wiki + constitution sets on one server (any backend, incl. OpenVINO) for cross-backend comparison. |
