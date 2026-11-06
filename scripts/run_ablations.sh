#!/usr/bin/env bash
# Analyses on the English subset (Section 4.3, Appendix B.4):
#   Table 3  visual CE given as expert-derived diagnostic findings instead of raw images;
#   Table 4  REMOVE-TEXT and RANDOM-TEXT perturbations of the clinical history;
#   Table 6  test-time prompt refinement towards microscopy (pathology) images;
#   Table 9  open-ended FDx generation from each model's own DDx, scored by GPT-5.
#
# Run scripts/run_benchmark.sh first: the analyses are compared with its results, and open-ended
# FDx reuses its DDx responses. The output directory defaults to outputs/ (override with OUTPUT_DIR).
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
run_eval() {
    python -m medsyn.run_eval --subset en --output-dir "$OUTPUT_DIR" "$@"
}

TEXT_FINDINGS_MODELS=(GPT-o3 GPT-5.2 Qwen2.5-VL-72B Qwen3-VL-32B InternVL3-78B Qwen3-VL-8B Lingshu-7B
    HuatuoGPT-Vision-7B Qwen2.5-VL-7B)
ANALYSIS_MODELS=(HuatuoGPT-Vision-7B Lingshu-7B Qwen2.5-VL-7B)
read -r -a ALL_MODELS <<< "$(python -c 'from medsyn.constants import PAPER_MODELS; print(*PAPER_MODELS)')"

# Table 3
for model in "${TEXT_FINDINGS_MODELS[@]}"; do
    run_eval --model "$model" --task fdx --evidence text
done

# Tables 4 and 6
for model in "${ANALYSIS_MODELS[@]}"; do
    run_eval --model "$model" --task fdx --history remove
    run_eval --model "$model" --task fdx --history random
    run_eval --model "$model" --task fdx --prompt refined
done

# Table 9
for model in "${ALL_MODELS[@]}"; do
    run_eval --model "$model" --task open_fdx
    python -m medsyn.judge --task open_fdx --setting image --model "$model" --output-dir "$OUTPUT_DIR"
done

python -m medsyn.metrics summary --output-dir "$OUTPUT_DIR"
