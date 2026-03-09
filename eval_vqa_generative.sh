#!/bin/bash
#SBATCH --job-name=vqa_gen
#SBATCH --output=logs/vqa_gen_%j.out
#SBATCH --error=logs/vqa_gen_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=gpusH100
#SBATCH --gres=gpu:1

# ======================================================
# 🔬 VQA GENERATIVE EVALUATION
# ======================================================
# Generate free-form answers instead of ranking candidates
# This may work better for TI since it avoids probability corruption

MODEL_VERSION="23"
WORDS_M="100"

source ~/.bashrc
source $(conda info --base)/etc/profile.d/conda.sh
conda activate llava-st
mkdir -p logs

echo "============================================"
echo "🔬 VQA GENERATIVE EVALUATION"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Start: $(date)"
echo "============================================"

export PYTHONPATH=/data1/ososovskyy/babylm_eval:${PYTHONPATH:-}
export USE_PLAIN_LM=1

OUTPUT_ROOT="/data1/ososovskyy/LLaVA-ST-BabyLM-Configuration/output"
WORDS_NUM="${WORDS_M%[Mm]}"

# Test with first 100 examples
python3 << 'ENDPYTHON'
import torch
from transformers import AutoTokenizer
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM
from PIL import Image
from datasets import load_dataset
import json
from tqdm import tqdm

DEVICE = torch.device('cuda')

def load_model(model_path):
    model = LlavaLlamaForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16
    ).to(DEVICE).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    vision_tower = model.get_model().get_vision_tower()
    image_processor = vision_tower.image_processor
    return model, tokenizer, image_processor

def generate_answer(model, tokenizer, image_processor, question, image, max_new_tokens=10):
    # Format: <image>\nQuestion\n
    prompt = f"<image>\n{question}\n"

    # Expand <image> to 256 tokens
    from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IMAGE_PATCH_TOKEN
    replace_token = DEFAULT_IMAGE_PATCH_TOKEN * 254
    replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
    prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, replace_token)

    # Tokenize
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.to(DEVICE)

    # Process image
    image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].to(DEVICE, dtype=torch.float16)

    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id
        )

    answer = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).strip()
    return answer

# Load VQA test data
with open('/data1/ososovskyy/babylm_eval/evaluation_data/full_eval/vqa_test/vqa_test.jsonl') as f:
    vqa_data = [json.loads(line) for line in f][:100]  # First 100

# Load images
images_ds = load_dataset("HuggingFaceM4/VQAv2", split="validation", trust_remote_code=True)

print("=" * 80)
print("Testing TI model with generative evaluation")
print("=" * 80)

model_path = "/data1/ososovskyy/LLaVA-ST-BabyLM-Configuration/output/ckpt_mixed_23_ti/checkpoint-14378-100Mwords"
model, tokenizer, image_processor = load_model(model_path)

correct = 0
predictions = []

for item in tqdm(vqa_data[:100]):
    image_id = item['image_id']
    question = item['question']
    target = item['target_ans'].lower().strip()

    # Get image
    image = images_ds[item['idx_in_hf_dataset']]['image']

    # Generate answer
    pred = generate_answer(model, tokenizer, image_processor, question, image)
    pred_clean = pred.lower().strip()

    is_correct = pred_clean == target or target in pred_clean
    if is_correct:
        correct += 1

    predictions.append({
        'question': question,
        'target': target,
        'prediction': pred,
        'correct': is_correct
    })

accuracy = 100.0 * correct / len(vqa_data[:100])
print(f"\nGenerative Accuracy: {accuracy:.2f}% ({correct}/{len(vqa_data[:100])})")

# Show some examples
print("\n" + "=" * 80)
print("Sample predictions:")
print("=" * 80)
for i, p in enumerate(predictions[:20]):
    mark = "✓" if p['correct'] else "✗"
    print(f"\n[{i}] {mark} Q: {p['question']}")
    print(f"    Target: '{p['target']}'")
    print(f"    Pred:   '{p['prediction']}'")

# Save results
with open(f'{model_path}/generative_vqa_results.json', 'w') as f:
    json.dump({'accuracy': accuracy, 'predictions': predictions}, f, indent=2)

ENDPYTHON

echo ""
echo "============================================"
echo "End: $(date)"
echo "============================================"
