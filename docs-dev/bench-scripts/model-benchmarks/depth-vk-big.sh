#!/bin/bash
# depth-vk-big.sh BUILD: tg64 at depth 0 and the deepest depth that fits, large models, Vulkan1 (B50), iq4_nl KV, ub 256
cd ~/IdeaProjects/llama.cpp
B=${1:-build-vk}
run() { # model depth
  echo "== $(basename $1) kv=iq4_nl depth $2"
  $B/bin/llama-bench -m $1 -p 0 -n 64 -d 0,$2 -ub 256 -ctk iq4_nl -ctv iq4_nl -fa 1 -ngl 99 -dev Vulkan1 -r 2 2>&1 | grep -E '^\| [a-zA-Z]' | grep -v "^| model" | sed -E 's/ +/ /g' | awk -F'|' '{print $(NF-2), $(NF-1)}'
}
run $H/models--unsloth--gemma-4-26B-A4B-it-GGUF/snapshots/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-IQ4_NL.gguf 100000
run $H/models--unsloth--GLM-4.7-Flash-REAP-23B-A3B-GGUF/snapshots/983a65c63bc7bd37353e5246abc8005b3f72d5ec/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf 100000
run $H/models--unsloth--Devstral-Small-2-24B-Instruct-2512-GGUF/snapshots/6e458b8add42681bfd023de5eab93637694aaf82/Devstral-Small-2-24B-Instruct-2512-UD-Q4_K_XL.gguf 50000
run $H/models--unsloth--Magistral-Small-2509-GGUF/snapshots/77fe877ee8e44eadf97235a1ad77471678eed310/Magistral-Small-2509-UD-Q4_K_XL.gguf 50000
run $H/models--unsloth--flint-GGUF/snapshots/20468edfc38ab43d6914cc88b08cbecb05d0fc62/flint-UD-IQ3_XXS.gguf 100000
run $H/models--unsloth--LFM2.5-24B-A2B-GGUF/snapshots/aacc77834f6aa568c93b4dbd6d295059736be98c/LFM2.5-24B-A2B-UD-Q4_K_XL.gguf 100000
run $H/models--unsloth--Muse-Glimmer-30B-GGUF/snapshots/faa5b025c584459c13febfa5c59883516710ae39/Muse-Glimmer-30B-UD-Q4_K_XL.gguf 100000
echo finished
