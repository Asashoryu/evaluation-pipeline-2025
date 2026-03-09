#!/bin/bash
#SBATCH --job-name=baseline_flamingo_test
#SBATCH --output=logs/baseline_flamingo_test_%j.out
#SBATCH --error=logs/baseline_flamingo_test_%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8

# Evaluate Flamingo baseline on test sets (same datasets as TI/TIM models)

MODEL_PATH="/data1/ososovskyy/babylm_baselines/flamingo"
BACKEND="causal"

echo "================================================================"
echo "EVALUATING FLAMINGO BASELINE ON TEST SETS"
echo "================================================================"
echo "Model: $MODEL_PATH"
echo "VQA Test: 500 examples"
echo "Winoground Test: 100 examples"
echo ""

# VQA Test (500 examples)
echo "🔍 Running VQA Test..."
/home1/ososovskyy/.conda/envs/llava-st/bin/python -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name $MODEL_PATH \
    --backend $BACKEND \
    --task vqa \
    --data_path "evaluation_data/full_eval/vqa_test" \
    --save_predictions \
    --images_path=HuggingFaceM4/VQAv2 \
    --image_split=validation \
    --batch_size=1

echo ""
echo "---"
echo ""

# Winoground Test (100 examples)
echo "🔍 Running Winoground Test..."
/home1/ososovskyy/.conda/envs/llava-st/bin/python -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name $MODEL_PATH \
    --backend $BACKEND \
    --task winoground \
    --data_path "evaluation_data/full_eval/winoground_test" \
    --save_predictions \
    --images_path=facebook/winoground \
    --image_split=test \
    --batch_size=1

echo ""
echo "================================================================"
echo "FLAMINGO BASELINE TEST EVALUATION COMPLETE"
echo "================================================================"
