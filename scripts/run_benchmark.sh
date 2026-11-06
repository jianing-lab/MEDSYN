#!/usr/bin/env bash
# Main results (Table 2, Tables 8, 10 and 11, Figure 4):
#   1. DDx generation and FDx selection on the English and Chinese subsets;
#   2. GPT-5 scoring of the DDx lists (Section 3.2, Appendix B.1);
#   3. result tables under <output-dir>/tables/.
#
# Usage: scripts/run_benchmark.sh [MODEL ...]   (default: the 18 models of Table 2)
# The output directory defaults to outputs/ (override with OUTPUT_DIR). API keys are read from the
# environment, see medsyn/models.py.
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
if [ "$#" -gt 0 ]; then
    MODELS=("$@")
else
    read -r -a MODELS <<< "$(python -c 'from medsyn.constants import PAPER_MODELS; print(*PAPER_MODELS)')"
fi

for model in "${MODELS[@]}"; do
    for task in ddx fdx; do
        for subset in en zh; do
            python -m medsyn.run_eval --model "$model" --task "$task" --subset "$subset" \
                --output-dir "$OUTPUT_DIR"
        done
    done
done

for model in "${MODELS[@]}"; do
    python -m medsyn.judge --task ddx --setting image --model "$model" --output-dir "$OUTPUT_DIR"
done

python -m medsyn.metrics summary --output-dir "$OUTPUT_DIR"
python -m medsyn.metrics specialty --output-dir "$OUTPUT_DIR"
