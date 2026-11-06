#!/usr/bin/env bash
# Full-parameter SFT with the configuration of Appendix D.2: AdamW, cosine learning-rate schedule,
# peak learning rate 5e-6, 1 epoch, global batch size 128, maximum sequence length 4,096 tokens,
# bf16 with DeepSpeed ZeRO-2 on 8 GPUs (8x NVIDIA A6000 in the paper).
#
# Run from the repository root after building the training set with sft/prepare_data.py:
#
#   DATA=data/sft_general.json  bash sft/train.sh                    # General SFT (Table 7)
#   DATA=data/sft_targeted.json bash sft/train.sh                    # Targeted SFT (Table 7)
#   MODEL=lingshu-medical-mllm/Lingshu-7B DATA=data/sft_targeted.json bash sft/train.sh   # Table 14
#
# The model and processor are saved to $OUTPUT_DIR (default: checkpoints/<model>-<data>). Then evaluate
# the fine-tuned model on final diagnosis selection (English subset):
#
#   python -m medsyn.run_eval --task fdx --subset en \
#       --model-path checkpoints/Qwen2.5-VL-7B-Instruct-sft_targeted \
#       --model-family qwen2.5-vl --model Qwen2.5-VL-7B-Targeted-SFT
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}
DATA=${DATA:-data/sft_targeted.json}
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/$(basename "$MODEL")-$(basename "$DATA" .json)}
NUM_GPUS=${NUM_GPUS:-8}
GLOBAL_BATCH_SIZE=128
PER_DEVICE_BATCH_SIZE=1

torchrun --nproc_per_node "$NUM_GPUS" sft/train.py \
    --model_name_or_path "$MODEL" \
    --data_path "$DATA" \
    --output_dir "$OUTPUT_DIR" \
    --deepspeed sft/ds_zero2.json \
    --bf16 True \
    --num_train_epochs 1 \
    --per_device_train_batch_size "$PER_DEVICE_BATCH_SIZE" \
    --gradient_accumulation_steps $((GLOBAL_BATCH_SIZE / (NUM_GPUS * PER_DEVICE_BATCH_SIZE))) \
    --optim adamw_torch \
    --learning_rate 5e-6 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --seed 42 \
    --save_strategy no \
    --logging_steps 1 \
    --dataloader_num_workers 4 \
    --report_to none
