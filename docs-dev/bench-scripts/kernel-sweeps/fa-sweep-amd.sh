#!/bin/bash
# FA prefill tuning sweep on the RX 6900 XT: fa-sweep-amd.sh FILTER  (prints config -> us/run per K type)
F=$1
run() { GGML_VK_VISIBLE_DEVICES=2 GGML_VK_FA_SCALAR_TUNE=$1 timeout 120 build-vk/bin/test-backend-ops perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$F" 2>&1 | grep -E "us/run" | sed -E 's/.*type_K=([a-z0-9_]+),.*: +[0-9]+ runs - +([0-9.]+) us\/run.*/\1=\2/' | tr '\n' ' '; }
echo "default $(GGML_VK_VISIBLE_DEVICES=2 timeout 120 build-vk/bin/test-backend-ops perf -b Vulkan0 -o FLASH_ATTN_EXT -p "$F" 2>&1 | grep -E "us/run" | sed -E 's/.*type_K=([a-z0-9_]+),.*: +[0-9]+ runs - +([0-9.]+) us\/run.*/\1=\2/' | tr '\n' ' ')"
for br in 8 16 32; do for bc in 16 32 64; do for rs in 1 4; do for wg in 128 256; do for occ in 0 30; do
  c=$br,$bc,$rs,$wg,$occ; echo "$c $(run $c)"
done; done; done; done; done
