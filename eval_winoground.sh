#!/bin/bash
#SBATCH --job-name=eval_winoground
#SBATCH --output=logs/eval_winoground_%j.out
#SBATCH --error=logs/eval_winoground_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --partition=gpusH100
#SBATCH --gres=gpu:1

# ======================================================
# 🔧 WINOGROUND VISUAL BENCHMARK EVALUATION
# ======================================================
# Evaluates T, TI, and TIM models on Winoground dataset
# Requires: HuggingFace authentication (winoground is gated)

MODEL_VERSION="23"
WORDS_M="100"

TASK="winoground"
DATA_PATH="/data1/ososovskyy/babylm_eval/evaluation_data/full_eval/winoground_filtered"
IMAGES_PATH="facebook/winoground"
IMAGE_SPLIT="test"
BATCH_SIZE=1  # Multimodal tasks require batch_size=1
BACKEND="causal"

# ======================================================
# Activate environment
source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate llava-st
mkdir -p logs

echo "============================================"
echo "🖼️  BABYLM WINOGROUND EVALUATION (Visual Benchmark)"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"
echo "Model Version: $MODEL_VERSION"
echo "Checkpoint: ${WORDS_M}Mwords"
echo "Task: $TASK"
echo "Batch Size: $BATCH_SIZE"
echo "============================================"

# Export PYTHONPATH
export PYTHONPATH=/data1/ososovskyy/babylm_eval:${PYTHONPATH:-}

# ⚠️ CRITICAL: Match training configuration (no conversation wrapper)
export USE_PLAIN_LM=1

OUTPUT_ROOT="/data1/ososovskyy/LLaVA-ST-BabyLM-Configuration/output"
WORDS_NUM="${WORDS_M%[Mm]}"

# ======================================================
# Evaluate TI and TIM models (multimodal only)
# ======================================================
for MODEL_VARIANT in "ti" "tim"; do
    echo ""
    echo "============================================"
    echo "Evaluating: ckpt_mixed_${MODEL_VERSION}_${MODEL_VARIANT}"
    echo "============================================"

    MODEL_DIR="$OUTPUT_ROOT/ckpt_mixed_${MODEL_VERSION}_${MODEL_VARIANT}"

    if [ ! -d "$MODEL_DIR" ]; then
        echo "⚠️  Model directory $MODEL_DIR does not exist. Skipping."
        continue
    fi

    # Find checkpoint matching the word count
    MATCH=$(ls -d "$MODEL_DIR"/checkpoint-*"-${WORDS_NUM}"Mwords 2>/dev/null | sort | tail -n1 || true)
    if [ -z "$MATCH" ]; then
        echo "⚠️  No checkpoint matching '*-${WORDS_NUM}Mwords' found in $MODEL_DIR. Skipping."
        continue
    fi

    CHECKPOINT_DIR="$MATCH"
    CKPT_NAME=$(basename "$CHECKPOINT_DIR")

    # Create results directory
    RESULTS_DIR="$MODEL_DIR/results"
    mkdir -p "$RESULTS_DIR"
    CHECKPOINT_OUTPUT_DIR="$RESULTS_DIR/$CKPT_NAME"
    mkdir -p "$CHECKPOINT_OUTPUT_DIR"

    echo "Checkpoint: $CHECKPOINT_DIR"
    echo "Output: $CHECKPOINT_OUTPUT_DIR"

    # Run Winoground evaluation with explicit Python path to ensure correct environment
    /home1/ososovskyy/.conda/envs/llava-st/bin/python -m evaluation_pipeline.sentence_zero_shot.run \
        --model_path_or_name $CHECKPOINT_DIR \
        --backend $BACKEND \
        --task $TASK \
        --data_path $DATA_PATH \
        --images_path=$IMAGES_PATH \
        --image_split=$IMAGE_SPLIT \
        --image_template append_image_token \
        --batch_size $BATCH_SIZE \
        --save_predictions \
        --output_dir $CHECKPOINT_OUTPUT_DIR

    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo "✅ Success: $MODEL_VARIANT completed"
    else
        echo "❌ Error: $MODEL_VARIANT failed with exit code $EXIT_CODE"
    fi
done

echo ""
echo "============================================"
echo "End: $(date)"
echo "============================================"

exit 0
