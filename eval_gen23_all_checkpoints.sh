#!/bin/bash
#SBATCH --job-name=eval_gen23_all
#SBATCH --output=slurm_logs/eval_gen23_%A_%a.out
#SBATCH --error=slurm_logs/eval_gen23_%A_%a.err
#SBATCH --time=2:00:00
#SBATCH --partition=gpusH100
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --array=0-170

# Models: t, ti, tim (3 models)
# Checkpoints: 1-10M, 20-100M (19 checkpoints)
# Tasks: entity_tracking, wug_adj, wug_past (3 tasks)
# Total: 3 * 19 * 3 = 171 jobs (array 0-170)

MODELS=("t" "ti" "tim")
CHECKPOINTS=("142-1Mwords" "280-2Mwords" "420-3Mwords" "560-4Mwords" "700-5Mwords" 
             "840-6Mwords" "980-7Mwords" "1120-8Mwords" "1258-9Mwords" "1398-10Mwords"
             "2796-20Mwords" "4240-30Mwords" "5692-40Mwords" "7144-50Mwords" 
             "8596-60Mwords" "10048-70Mwords" "11494-80Mwords" "12938-90Mwords" "14378-100Mwords")
TASKS=("entity_tracking_fast" "wug_adj_nominalization" "wug_past_tense")
TASK_NAMES=("entity_tracking" "wug_adj" "wug_past")

# Calculate indices
NUM_CHECKPOINTS=${#CHECKPOINTS[@]}
NUM_TASKS=${#TASKS[@]}

MODEL_IDX=$((SLURM_ARRAY_TASK_ID / (NUM_CHECKPOINTS * NUM_TASKS)))
CHECKPOINT_IDX=$(((SLURM_ARRAY_TASK_ID / NUM_TASKS) % NUM_CHECKPOINTS))
TASK_IDX=$((SLURM_ARRAY_TASK_ID % NUM_TASKS))

MODEL=${MODELS[$MODEL_IDX]}
CHECKPOINT=${CHECKPOINTS[$CHECKPOINT_IDX]}
TASK=${TASKS[$TASK_IDX]}
TASK_NAME=${TASK_NAMES[$TASK_IDX]}

MODEL_PATH="/data1/ososovskyy/LLaVA-ST-BabyLM-Configuration/output/ckpt_mixed_23_${MODEL}/checkpoint-${CHECKPOINT}"
DATA_PATH="/data1/ososovskyy/babylm_eval/evaluation_data/fast_eval/${TASK}"

echo "=================================================="
echo "Job: ${SLURM_ARRAY_TASK_ID}"
echo "Model: ${MODEL}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Task: ${TASK_NAME}"
echo "Model Path: ${MODEL_PATH}"
echo "=================================================="

# Activate conda - FIXED PATH
source /shared_software/anaconda3/etc/profile.d/conda.sh
conda activate llava-st

cd /data1/ososovskyy/babylm_eval

export USE_PLAIN_LM=1

python -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name "${MODEL_PATH}" \
    --backend causal \
    --task ${TASK_NAME} \
    --data_path "${DATA_PATH}" \
    --save_predictions \
    --revision_name "${MODEL}_${CHECKPOINT}_original_code"

echo "Evaluation completed!"
