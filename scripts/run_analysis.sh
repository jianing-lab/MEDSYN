#!/usr/bin/env bash
# Analyses of Section 4.3 on the three Qwen2.5-VL-based models:
#   Evidence Sensitivity (Tables 5, 12, 13; Figures 6, 13, 14, 15) and RAPT (Figures 5, 12).
# Results are written to <output-dir>/sensitivity (tables and figures in <output-dir>/sensitivity/report)
# and <output-dir>/rapt. The output directory defaults to outputs/ (override with OUTPUT_DIR).
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
MODELS=(Qwen2.5-VL-7B Lingshu-7B HuatuoGPT-Vision-7B)

for model in "${MODELS[@]}"; do
    for evidence in image text; do
        python -m medsyn.analysis.sensitivity compute --model "$model" --evidence "$evidence" \
            --output-dir "$OUTPUT_DIR/sensitivity"
    done
    python -m medsyn.analysis.sensitivity compute --model "$model" --evidence image --prompt refined \
        --output-dir "$OUTPUT_DIR/sensitivity"

    for history in clinical random; do
        python -m medsyn.analysis.rapt compute --model "$model" --history "$history" --output-dir "$OUTPUT_DIR/rapt"
    done
    python -m medsyn.analysis.rapt plot --runs-dir "$OUTPUT_DIR/rapt" --model "$model"
done

python -m medsyn.analysis.sensitivity analyze --runs-dir "$OUTPUT_DIR/sensitivity" --refined \
    --output-dir "$OUTPUT_DIR/sensitivity/report"
