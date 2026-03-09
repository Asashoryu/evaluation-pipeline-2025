#!/bin/bash
#SBATCH --job-name=winoground_test
#SBATCH --output=logs/winoground_test_%j.out
#SBATCH --error=logs/winoground_test_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --partition=gpusH100
#SBATCH --gres=gpu:1

# ======================================================
# 🔧 WINOGROUND TEST EVALUATION (100 examples)
# ======================================================
# Tests fixes on small subset before full evaluation

MODEL_VERSION="23"
WORDS_M="100"

TASK="winoground"
DATA_PATH="/data1/ososovskyy/babylm_eval/evaluation_data/full_eval/winoground_filtered_test"
IMAGES_PATH="facebook/winoground"
IMAGE_SPLIT="test"
BATCH_SIZE=1
BACKEND="causal"

# ======================================================
# Activate environment
source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate llava-st
mkdir -p logs

echo "============================================"
echo "🧪 WINOGROUND TEST (100 examples)"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start: $(date)"
echo "Test Dataset: winoground_test.jsonl (100 examples)"
echo "Python: $(which python)"
echo "Conda env: $CONDA_DEFAULT_ENV"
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

    # Find checkpoint
    MATCH=$(ls -d "$MODEL_DIR"/checkpoint-*"-${WORDS_NUM}"Mwords 2>/dev/null | sort | tail -n1 || true)
    if [ -z "$MATCH" ]; then
        echo "⚠️  No checkpoint found. Skipping."
        continue
    fi

    CHECKPOINT_DIR="$MATCH"
    echo "Checkpoint: $CHECKPOINT_DIR"

    # Run test evaluation with explicit Python path to ensure correct environment
    /home1/ososovskyy/.conda/envs/llava-st/bin/python -m evaluation_pipeline.sentence_zero_shot.run \
        --model_path_or_name $CHECKPOINT_DIR \
        --backend $BACKEND \
        --task $TASK \
        --data_path $DATA_PATH \
        --images_path=$IMAGES_PATH \
        --image_split=$IMAGE_SPLIT \
        --image_template append_image_token \
        --batch_size $BATCH_SIZE

    echo "✅ Success: $MODEL_VARIANT completed"
    echo ""
done

echo "============================================"
echo "End: $(date)"
echo "============================================"
