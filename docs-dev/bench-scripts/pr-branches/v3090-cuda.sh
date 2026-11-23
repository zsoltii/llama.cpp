#!/bin/bash
B=$HOME/IdeaProjects; R=$HOME/llama-bench-results; H=$HOME/.cache/huggingface/hub
CB=$B/llama.cpp-upstream/build-cuda/bin; CBR=$B/llama.cpp-pr/build-cuda/bin
M14=$(ls $H/models--unsloth--Qwen3-14B-GGUF/snapshots/*/Qwen3-14B-Q4_K_M.gguf | head -1)
M27=$H/models--unsloth--Qwen3.8-27B-GGUF/snapshots/ce331efc48d5722b4b8041f72793e530eae18d9b/Qwen3.8-27B-UD-IQ4_XS.gguf
MN=$(ls $H/models--unsloth--NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/snapshots/*/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-IQ3_XXS.gguf | head -1)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-24f220e2-728e-8137-f7c9-0a8023f2ff92
tbl() { grep -E '^\|' | grep -vE -- '^\| (model|-)' | sed 's/  */ /g'; }
while ! grep -q V3090-OOM-DONE $R/v3090-oom.log 2>/dev/null; do sleep 20; done
echo "##### 3090 CUDA $(date) base=$(git -C $B/llama.cpp-upstream rev-parse --short HEAD) branch-libs=$(git -C $B/llama.cpp-pr rev-parse --short HEAD)"
for d in $CB $CBR; do echo "ldd check $d: $(ldd $d/test-backend-ops | grep -E 'libggml-cuda' | awk '{print $3}')"; done
perf() { echo "### perf $1 $2"; $3/test-backend-ops perf -b CUDA0 -o $2 ${4:+-p "$4"} 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "^ +[A-Z_]+\(" | sed -E 's/  */ /g' | cut -c1-260; }
echo "== tests (branch libs)"; for op in SET_ROWS MUL_MAT MUL_MAT_ID FLASH_ATTN_EXT; do echo "$op: $($CBR/test-backend-ops test -b CUDA0 -o $op 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'tests passed|FAIL' | head -2)"; done
echo "== SET_ROWS perf"; perf base SET_ROWS $CB; perf branch SET_ROWS $CBR
echo "== MUL_MAT perf (iq3_s iq3_xxs iq2_s q3_K)"; for w in base branch; do d=$CB; [ $w = branch ] && d=$CBR; perf $w MUL_MAT $d 'type_a=(iq3_s|iq3_xxs|iq2_s|q3_K)'; done
echo "== models"
for w in base branch; do d=$CB; [ $w = branch ] && d=$CBR
  echo "### $w Nemotron IQ3_XXS tg128 d0 pp512"; $d/llama-bench -m $MN -ngl 99 -fa 1 -p 512 -n 128 -r 3 2>&1 | tbl
done
for w in base branch; do d=$CB; [ $w = branch ] && d=$CBR
  for kv in f16 q8_0 q4_0; do echo "### $w 14B $kv tg128 d16384 pp2,8"; $d/llama-bench -m $M14 -ngl 99 -fa 1 -ctk $kv -ctv $kv -p 2,8,512 -n 128 -d 16384 -r 2 2>&1 | tbl; done
done
echo "### branch 14B iq4_nl tg128 d16384 (base has no CUDA FA for iq4_nl)"; $CBR/llama-bench -m $M14 -ngl 99 -fa 1 -ctk iq4_nl -ctv iq4_nl -p 2,8,512 -n 128 -d 16384 -r 2 2>&1 | tbl
echo "== sched-input-staging (CUDA)"
for w in base branch; do d=$CB; [ $w = branch ] && d=$CBR
  echo "### $w 14B ngl20"; $d/llama-bench -m $M14 -ngl 20 -fa 1 -p 512,2 -n 64 -r 2 2>&1 | tbl
  echo "### $w 27B ngl30"; $d/llama-bench -m $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 1 2>&1 | tbl
done
echo "### branch 14B ngl20 GGML_SCHED_SYNC_INPUTS=1"; GGML_SCHED_SYNC_INPUTS=1 $CBR/llama-bench -m $M14 -ngl 20 -fa 1 -p 512,2 -n 64 -r 2 2>&1 | tbl
echo "### branch 27B ngl30 GGML_SCHED_SYNC_INPUTS=1"; GGML_SCHED_SYNC_INPUTS=1 $CBR/llama-bench -m $M27 -ngl 30 -fa 1 -p 512,2 -n 32 -r 1 2>&1 | tbl
echo "== test-backend-sched"; ls $CBR/test-backend-sched >/dev/null 2>&1 && $CBR/test-backend-sched 2>&1 | tail -3
echo V3090-CUDA-DONE
