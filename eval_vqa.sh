#!/bin/bash
#SBATCH --job-name=eval_vqa
#SBATCH --output=logs/eval_vqa_%j.out
#SBATCH --error=logs/eval_vqa_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --partition=gpusH100
#SBATCH --gres=gpu:1

# ======================================================
# 🔧 VQA VISUAL BENCHMARK EVALUATION
# ======================================================
# Evaluates T, TI, and TIM models on VQAv2 dataset
# Dataset: 25,230 filtered validation examples
# Expected time: ~1-2 hours per model on H100

MODEL_VERSION="23"
WORDS_M="100"

TASK="vqa"
DATA_PATH="/data1/ososovskyy/babylm_eval/evaluation_data/full_eval/vqa_filtered"
IMAGES_PATH="HuggingFaceM4/VQAv2"
IMAGE_SPLIT="validation"
BATCH_SIZE=1  # Multimodal tasks require batch_size=1
BACKEND="causal"

# ======================================================
# Activate environment
source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate llava-st
mkdir -p logs

echo "============================================"
echo "🖼️  BABYLM VQA EVALUATION (Visual Question Answering)"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"
echo "Model Version: $MODEL_VERSION"
echo "Checkpoint: ${WORDS_M}Mwords"
echo "Task: $TASK"
echo "Dataset: VQAv2 validation (25,230 filtered examples)"
echo "Batch Size: $BATCH_SIZE"
echo "============================================"

# Export PYTHONPATH
export PYTHONPATH=/data1/ososovskyy/babylm_eval:${PYTHONPATH:-}

# CRITICAL: Models trained with USE_PLAIN_LM=1 (no conversation wrapper)
# Must match training preprocessing to get correct behavior
export USE_PLAIN_LM=1

OUTPUT_ROOT="/data1/ososovskyy/LLaVA-ST-BabyLM-Configuration/output"
WORDS_NUM="${WORDS_M%[Mm]}"

# ======================================================
# Evaluate TI and TIM only (multimodal models)
# T excluded: trained without images, unfair visual comparison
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

    # Run VQA evaluation with explicit Python path to ensure correct environment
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

        # Extract accuracy from predictions
        PRED_FILE="$CHECKPOINT_OUTPUT_DIR/$TASK/${TASK}_filtered/predictions.json"
        if [ -f "$PRED_FILE" ]; then
            echo "📊 Results saved to: $PRED_FILE"
        fi
    else
        echo "❌ Error: $MODEL_VARIANT failed with exit code $EXIT_CODE"
    fi
done

echo ""
echo "============================================"
echo "End: $(date)"
echo "============================================"

# Summary of results
echo ""
echo "📊 RESULTS SUMMARY:"
echo "============================================"
for MODEL_VARIANT in "t" "ti" "tim"; do
    MODEL_DIR="$OUTPUT_ROOT/ckpt_mixed_${MODEL_VERSION}_${MODEL_VARIANT}"
    MATCH=$(ls -d "$MODEL_DIR"/checkpoint-*"-${WORDS_NUM}"Mwords 2>/dev/null | sort | tail -n1 || true)
    if [ -n "$MATCH" ]; then
        CKPT_NAME=$(basename "$MATCH")
        PRED_FILE="$MODEL_DIR/results/$CKPT_NAME/$TASK/${TASK}_filtered/predictions.json"
        if [ -f "$PRED_FILE" ]; then
            echo "$MODEL_VARIANT: $PRED_FILE"
        fi
    fi
done
echo "============================================"

exit 0
