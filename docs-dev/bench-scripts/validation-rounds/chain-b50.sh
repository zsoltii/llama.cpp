#!/bin/bash
# chain-b50.sh: B50 round on the merged tree, one GPU job at a time: command start check, then old/merged A/B.
D=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
SECTION="## Intel Arc Pro B50" bash $D/cmds-start-check.sh Vulkan > $HOME/llama-bench-results/cmds-check-b50.log 2>&1
bash $D/../pr-branches/b50-merged-ab.sh > $HOME/llama-bench-results/b50-merged-ab.log 2>&1
echo CHAIN-B50-DONE >> $HOME/llama-bench-results/b50-merged-ab.log
